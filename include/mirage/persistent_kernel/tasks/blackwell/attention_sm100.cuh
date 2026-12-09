/* Copyright 2025 CMU
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once
#include "norm_sm100.cuh"
#include "tasks/ampere/mma.cuh"
#include "tasks/common/common_header.cuh"
#include "tasks/common/kv_tiles.h"
// #include "../element_binary.cuh"
// #include "../element_unary.cuh"
// #include "../reduction.cuh"
#include "rotary_embedding_sm100.cuh"
#include "tasks/ampere/smem_layout.cuh"
#include "tasks/hopper/rotary_embedding_hopper.cuh"
// #include "../utils.cuh"

#include <cutlass/arch/barrier.h>

namespace kernel {

// NOTE(Jinchen): this task implements the paged attention where a causal mask
// is applied. In each task, we process one request with one or more tokens
template <typename T,
          int NUM_QO_HEADS,
          int NUM_KV_HEADS,
          int KV_CACHE_STRIDE,
          int QKV_STRIDE,
          int O_STRIDE,
          int HEAD_DIM,
          int MAX_SEQ_LEN,
          int PAGE_SIZE,
          int PAGE_STRIDE,
          int Q_LEN_OVERRIDE = 0,
          int TAIL_OFFSET = 0,
          // MAX_TOKENS = per-call query rows (= mbt). Must be >= mbt yet small
          // enough that the per-row smem buffers (S_Q/S_O) fit
          // MAX_DYNAMIC_SHARED_MEMORY. The cross-warp reduction buffers (o,
          // and m/d since #740) are chunked per MMA m-tile, so they no longer
          // grow with MAX_TOKENS (issue #702); the default 8 fits smem even
          // for GQA ratios >= 8:1. S_Q and S_O still scale with MAX_TOKENS,
          // so a large enough mbt still trips the static_assert below.
          int MAX_TOKENS = 8,
          // Partial RoPE (GLM-4.6: 64 of 128 dims). Rotates dims
          // [0, ROTARY_DIM), passes the rest through; cos/sin tables are
          // [max_seq_len, ROTARY_DIM]. Default = full-dim NeoX RoPE.
          int ROTARY_DIM = HEAD_DIM,
          // Sliding-window attention. A query at absolute position p attends
          // to keys in (p - WINDOW_SIZE, p]. 0 = no window.
          int WINDOW_SIZE = 0>
__device__ __forceinline__ void multitoken_paged_attention_sm100_task_impl(
    void const *qkv_ptr,
    void *paged_k_cache_ptr,
    void *paged_v_cache_ptr,
    void *output_ptr,
    int const *qo_indptr_buffer_ptr,
    int const *paged_kv_indptr_buffer_ptr,
    int const *paged_kv_indices_buffer_ptr,
    int const *paged_kv_last_page_len_buffer_ptr,
    int16_t request_id,
    bool qk_norm,
    bool rope,
    void const *q_norm_weight_ptr,
    void const *k_norm_weight_ptr,
    void const *cos_ptr,
    void const *sin_ptr,
    float q_eps,
    float k_eps,
    // Attention sinks: NUM_QO_PER_KV learned logits, one per query head of
    // this task's KV head. nullptr = no sinks.
    void const *sink_ptr = nullptr,
    // Absolute page of each segment's first entry. nullptr = page 0.
    int const *paged_kv_first_page_buffer_ptr = nullptr,
    int const *paged_kv_num_pages_buffer_ptr = nullptr) {
  constexpr int CONSUMER_WARPGROUP_SYNC_BARRIER_ID = 6;
  constexpr int ROTARY_SYNC_BARRIER_ID = 7;
  cutlass::arch::NamedBarrier wg_barrier(
      NUM_THREADS, /*bar-id*/ CONSUMER_WARPGROUP_SYNC_BARRIER_ID);
  if (threadIdx.x < NUM_THREADS) {
    constexpr int NUM_QO_PER_KV = NUM_QO_HEADS / NUM_KV_HEADS;

    // NOTE(Jinchen): The input is a packed QKV tensor, which may contain
    // multiple tokens. The shape of the packed QKV tensor is
    // [num_tokens, head_dim * (num_qo_heads + num_kv_heads * 2)]
    // NOTE(Jinchen): assume the layout of KV Cache is NHD,
    // i.e., the shape of KV Cache is
    // [max_num_pages, page_size, num_kv_heads, head_dim]

    constexpr int CP_CHUNK_SIZE = 16 / sizeof(T);
    constexpr int KV_TILE_SIZE = KV_TILE_SM100;
    // NOTE(Jinchen): we use m16n16k16 mma to compute matrix multiplication
    constexpr int MMA_ITERS_M = (MAX_TOKENS * NUM_QO_PER_KV + 15) / 16;

    // the scale factor for normalization in softmax
    float const sm_scale = 1.0f / sqrtf(static_cast<float>(HEAD_DIM));

    int warp_idx = warp_id();
    int lane_idx = lane_id();

    int const first_token_pos = qo_indptr_buffer_ptr[request_id];
    int const last_token_pos = qo_indptr_buffer_ptr[request_id + 1];
    // Exit the current task is number of query tokens is zero
    if (first_token_pos == last_token_pos) {
      return;
    }
    int const num_tokens = (Q_LEN_OVERRIDE > 0)
                               ? Q_LEN_OVERRIDE
                               : (last_token_pos - first_token_pos);

    // NOTE(Jinchen): to simplify the implementation, we assume that the
    // metadata of the paged KV cache includes the new tokens, i.e., spaces are
    // allocated before the request is processed, while the real data is copied
    // into the corresponding pages after that
    int const first_page_pos = paged_kv_indptr_buffer_ptr[request_id];
    int const last_page_pos = kv_segment_end(
        paged_kv_indptr_buffer_ptr, paged_kv_num_pages_buffer_ptr, request_id);
    int const first_page =
        (WINDOW_SIZE > 0 && paged_kv_first_page_buffer_ptr != nullptr)
            ? paged_kv_first_page_buffer_ptr[request_id]
            : 0;
    int const num_pages = first_page + last_page_pos - first_page_pos;
    int const seq_len = (num_pages - 1) * PAGE_SIZE +
                        paged_kv_last_page_len_buffer_ptr[request_id] -
                        TAIL_OFFSET;
    // valid_lens = [seq_len - num_tokens + 1 + i for i in range(num_tokens)]

    // Under a sliding window the task can skip straight to the first tile
    // the EARLIEST query still sees.
    int const first_kv_iter =
        WINDOW_SIZE > 0
            ? max(seq_len - num_tokens - WINDOW_SIZE + 1, 0) / KV_TILE_SIZE
            : 0;

    // Page indices are read directly from global memory (L2-cached),
    // indexed by absolute page number.
    int const *page_indices =
        paged_kv_indices_buffer_ptr + first_page_pos - first_page;
    wg_barrier.arrive_and_wait();

    T const *__restrict__ d_q =
        reinterpret_cast<T const *>(qkv_ptr) + first_token_pos * QKV_STRIDE;
    T const *__restrict__ d_k = d_q + NUM_QO_PER_KV * HEAD_DIM;
    T const *__restrict__ d_v = d_k + HEAD_DIM;
    T const *__restrict__ d_sink = static_cast<T const *>(sink_ptr);
    T *__restrict__ d_paged_k_cache = reinterpret_cast<T *>(paged_k_cache_ptr);
    T *__restrict__ d_paged_v_cache = reinterpret_cast<T *>(paged_v_cache_ptr);
    T *__restrict__ d_output =
        reinterpret_cast<T *>(output_ptr) + first_token_pos * O_STRIDE;

    // DTensors' layouts
    using QDmem =
        dmem_row_const<T, MAX_TOKENS, HEAD_DIM * NUM_QO_PER_KV, QKV_STRIDE>;
    using KVDmem = dmem_row_const<T, MAX_TOKENS, HEAD_DIM, QKV_STRIDE>;
    using KVCacheDmem = dmem_row<T, KV_TILE_SIZE, HEAD_DIM, KV_CACHE_STRIDE>;
    using ODmem = dmem_row<T, MAX_TOKENS, HEAD_DIM * NUM_QO_PER_KV, O_STRIDE>;

    QDmem q_dmem(d_q);
    KVDmem k_dmem(d_k), v_dmem(d_v);
    KVCacheDmem paged_k_cache_dmem(d_paged_k_cache),
        paged_v_cache_dmem(d_paged_v_cache);
    ODmem o_dmem(d_output);

    // STensors' offsets and sizes
    constexpr size_t ZERO_BUFFER_OFFSET = 0;
    constexpr size_t ZERO_BUFFER_SIZE = sizeof(T) * 8;

    constexpr size_t S_Q_OFFSET = ZERO_BUFFER_OFFSET + ZERO_BUFFER_SIZE;
    constexpr size_t S_Q_SIZE =
        sizeof(T) * MAX_TOKENS * NUM_QO_PER_KV * HEAD_DIM;

    constexpr size_t S_K_OFFSET = S_Q_OFFSET + S_Q_SIZE;
    constexpr size_t S_K_SIZE = sizeof(T) * KV_TILE_SIZE * HEAD_DIM;

    constexpr size_t S_K_BUFFER_OFFSET = S_K_OFFSET + S_K_SIZE;
    constexpr size_t S_K_BUFFER_SIZE = S_K_SIZE;

    constexpr size_t S_V_OFFSET = S_K_BUFFER_OFFSET + S_K_BUFFER_SIZE;
    constexpr size_t S_V_SIZE = S_K_SIZE;

    constexpr size_t S_V_BUFFER_OFFSET = S_V_OFFSET + S_V_SIZE;
    constexpr size_t S_V_BUFFER_SIZE = S_K_SIZE;

    // O reuses Q's storage: Q is dead before the epilogue writes O. Q's last
    // read is the QK^T MMA inside the KV loop, and three block-wide barriers
    // separate it from the first o_smem store -- the two remaining in the
    // final KV iteration, plus the one the reduction takes after spilling a
    // tile's accumulator fragments. Both views are QOSmem over the same
    // extents, so the alias is exact. This drops MAX_TOKENS * NUM_QO_PER_KV *
    // HEAD_DIM elements from the budget, which is what lets
    // max_num_batched_tokens go past 25 for GQA 8:1 (issue #740).
    constexpr size_t S_O_OFFSET = S_Q_OFFSET;
    constexpr size_t S_O_SIZE = S_Q_SIZE;

    // align to size of float
    constexpr size_t S_Q_NORM_SUM_OFFSET =
        ((S_V_BUFFER_OFFSET + S_V_BUFFER_SIZE + sizeof(float) - 1) &
         ~size_t(sizeof(float) - 1));
    constexpr size_t S_Q_NORM_SUM_SIZE =
        sizeof(float) * 4; // 4 floats for 4 warps

    constexpr size_t S_K_NORM_SUM_OFFSET =
        S_Q_NORM_SUM_OFFSET + S_Q_NORM_SUM_SIZE;
    constexpr size_t S_K_NORM_SUM_SIZE = sizeof(float) * 4;

    constexpr size_t S_M_BUFFER_OFFSET =
        S_K_NORM_SUM_OFFSET + S_K_NORM_SUM_SIZE;
    // Like S_O_BUFFER below, the m and d buffers hold ONE MMA m-tile at a
    // time: the reduction publishes tile m's per-thread values, consumes
    // them, then reuses the buffer for tile m+1. Sizing them for all
    // MMA_ITERS_M tiles at once made total smem grow with MAX_TOKENS, which
    // capped max_num_batched_tokens at 20 for GQA 8:1 (issue #740).
    constexpr size_t S_M_BUFFER_SIZE = sizeof(float) * NUM_THREADS * 2;

    constexpr size_t S_D_BUFFER_OFFSET = S_M_BUFFER_OFFSET + S_M_BUFFER_SIZE;
    constexpr size_t S_D_BUFFER_SIZE = sizeof(float) * NUM_THREADS * 2;

    constexpr size_t S_O_BUFFER_OFFSET = S_D_BUFFER_OFFSET + S_D_BUFFER_SIZE;
    // The cross-warp output reduction is chunked over MMA m-tiles, so this
    // buffer only holds ONE tile's accumulator fragments at a time
    // (NUM_THREADS * 64 floats) instead of all MMA_ITERS_M tiles. This keeps
    // total smem independent of MAX_TOKENS * NUM_QO_PER_KV so GQA ratios
    // >= 8:1 (e.g. Qwen3-32B, 64 Q / 8 KV heads) fit the Blackwell smem
    // budget (issue #702).
    constexpr size_t S_O_BUFFER_SIZE = sizeof(float) * NUM_THREADS * 64;
    constexpr size_t S_TOTAL_OFFSET = S_O_BUFFER_OFFSET + S_O_BUFFER_SIZE;
    static_assert(S_TOTAL_OFFSET <=
                  mirage::runtime::MAX_DYNAMIC_SHARED_MEMORY_SIZE);

    extern __shared__ char smem[];

    T *zero_buf = reinterpret_cast<T *>(smem + ZERO_BUFFER_OFFSET);
    clear_smem_buffer<T, 8>(zero_buf);
    T *s_q = reinterpret_cast<T *>(smem + S_Q_OFFSET);
    T *s_k = reinterpret_cast<T *>(smem + S_K_OFFSET);
    T *s_k_buffer = reinterpret_cast<T *>(smem + S_K_BUFFER_OFFSET);
    T *s_v = reinterpret_cast<T *>(smem + S_V_OFFSET);
    T *s_v_buffer = reinterpret_cast<T *>(smem + S_V_BUFFER_OFFSET);
    T *s_o = reinterpret_cast<T *>(smem + S_O_OFFSET);
    float *s_q_norm_sum = reinterpret_cast<float *>(smem + S_Q_NORM_SUM_OFFSET);
    float *s_k_norm_sum = reinterpret_cast<float *>(smem + S_K_NORM_SUM_OFFSET);
    float *s_m_buffer = reinterpret_cast<float *>(smem + S_M_BUFFER_OFFSET);
    float *s_d_buffer = reinterpret_cast<float *>(smem + S_D_BUFFER_OFFSET);
    float *s_o_buffer = reinterpret_cast<float *>(smem + S_O_BUFFER_OFFSET);

    // STensors' layouts
    using ZeroBufferSmem = smem_row<T, 0, 0, 0, 1, 8, 8>;
    using QOSmem =
        smem_row<T, 3, 3, 3, MAX_TOKENS * NUM_QO_PER_KV, HEAD_DIM, HEAD_DIM>;
    using KVSmem = smem_row<T, 3, 3, 3, KV_TILE_SIZE, HEAD_DIM, HEAD_DIM>;

    ZeroBufferSmem zero_buffer(zero_buf);
    QOSmem q_smem(s_q), o_smem(s_o);
    KVSmem k_smem(s_k), v_smem(s_v);
    KVSmem k_buffer_smem(s_k_buffer), v_buffer_smem(s_v_buffer);

    int const num_iters = (seq_len + KV_TILE_SIZE - 1) / KV_TILE_SIZE;
    int cp_finished_seq_len = first_kv_iter * KV_TILE_SIZE;
    int curr_iter_len = min(seq_len - cp_finished_seq_len, KV_TILE_SIZE);
    // assert no leafover to be handled when loading qkv
    static_assert(HEAD_DIM % CP_CHUNK_SIZE == 0);

    // Currently assume that PAGE_SIZE is a multiplier of KV_TILE_SIZE
    // so that we access a single page in one iteration
    static_assert(PAGE_SIZE % KV_TILE_SIZE == 0);
    static_assert(WINDOW_SIZE <= 0 || KV_TILE_SIZE == KV_WINDOW_TILE,
                  "a windowed kernel must tile at MPK_KV_WINDOW_TILE");

#pragma unroll
    for (int chunk_idx = threadIdx.x;
         chunk_idx < num_tokens * NUM_QO_PER_KV * HEAD_DIM / CP_CHUNK_SIZE;
         chunk_idx += NUM_THREADS) {
      int src_row = chunk_idx / (NUM_QO_PER_KV * HEAD_DIM / CP_CHUNK_SIZE);
      int src_col = (chunk_idx % (NUM_QO_PER_KV * HEAD_DIM / CP_CHUNK_SIZE)) *
                    CP_CHUNK_SIZE;
      int dst_row = src_row * NUM_QO_PER_KV + src_col / HEAD_DIM;
      int dst_col = src_col % HEAD_DIM;
      load_smem(q_smem(dst_row, dst_col), q_dmem(src_row, src_col));
    }

    int page_idx_0 = page_indices[cp_finished_seq_len / PAGE_SIZE];
#pragma unroll
    for (int chunk_idx = threadIdx.x;
         chunk_idx < curr_iter_len * HEAD_DIM / CP_CHUNK_SIZE;
         chunk_idx += NUM_THREADS) {
      int dst_row = chunk_idx / (HEAD_DIM / CP_CHUNK_SIZE);
      int col = (chunk_idx % (HEAD_DIM / CP_CHUNK_SIZE)) * CP_CHUNK_SIZE;
      if (dst_row + cp_finished_seq_len < seq_len - num_tokens) {
        // load from KV Cache
        // int page_idx = page_indices[(dst_row + cp_finished_seq_len) /
        // PAGE_SIZE];
        int page_offset = (dst_row + cp_finished_seq_len) % PAGE_SIZE;
        load_smem(k_buffer_smem(dst_row, col),
                  paged_k_cache_dmem.paged(
                      page_idx_0, PAGE_STRIDE, page_offset, col));
        load_smem(v_buffer_smem(dst_row, col),
                  paged_v_cache_dmem.paged(
                      page_idx_0, PAGE_STRIDE, page_offset, col));
      } else {
        // load from QKV
        int src_row = dst_row + cp_finished_seq_len - (seq_len - num_tokens);
        load_smem(k_buffer_smem(dst_row, col), k_dmem(src_row, col));
        load_smem(v_buffer_smem(dst_row, col), v_dmem(src_row, col));
      }
    }
    cp_async_fence();
    cp_finished_seq_len += curr_iter_len;

    float m_local[MMA_ITERS_M][2];
#pragma unroll
    for (int m = 0; m < MMA_ITERS_M; m++) {
      m_local[m][0] = -inf;
      m_local[m][1] = -inf;
    }
    float d[MMA_ITERS_M][2];
#pragma unroll
    for (int m = 0; m < MMA_ITERS_M; m++) {
      d[m][0] = 1.f;
      d[m][1] = 1.f;
    }
    float o[MMA_ITERS_M][HEAD_DIM / 16][8];
#pragma unroll
    for (int m = 0; m < MMA_ITERS_M; m++) {
#pragma unroll
      for (int n = 0; n < HEAD_DIM / 16; n++) {
        clear_8_floats(o[m][n]);
      }
    }

    for (int iter = first_kv_iter; iter < num_iters; iter++) {
      int next_iter_len = iter + 1 < num_iters
                              ? min(seq_len - cp_finished_seq_len, KV_TILE_SIZE)
                              : 0;
      if (next_iter_len > 0) {
        int page_idx = page_indices[cp_finished_seq_len / PAGE_SIZE];
        // Prefetch bound must be next_iter_len (tile being loaded), not
        // curr_iter_len (tile being consumed). Using the stale first-iter
        // length OOBs into QKV when next_iter_len < curr_iter_len (#698/#692).
#pragma unroll
        for (int chunk_idx = threadIdx.x;
             chunk_idx < next_iter_len * HEAD_DIM / CP_CHUNK_SIZE;
             chunk_idx += NUM_THREADS) {
          int dst_row = chunk_idx / (HEAD_DIM / CP_CHUNK_SIZE);
          int col = (chunk_idx % (HEAD_DIM / CP_CHUNK_SIZE)) * CP_CHUNK_SIZE;
          if (dst_row + cp_finished_seq_len < seq_len - num_tokens) {
            // load from KV Cache
            // int page_idx =
            //    page_indices[(dst_row + cp_finished_seq_len) / PAGE_SIZE];
            int page_offset = (dst_row + cp_finished_seq_len) % PAGE_SIZE;
            load_smem(k_smem(dst_row, col),
                      paged_k_cache_dmem.paged(
                          page_idx, PAGE_STRIDE, page_offset, col));
            load_smem(v_smem(dst_row, col),
                      paged_v_cache_dmem.paged(
                          page_idx, PAGE_STRIDE, page_offset, col));
          } else {
            // load from QKV
            int src_row =
                dst_row + cp_finished_seq_len - (seq_len - num_tokens);
            load_smem(k_smem(dst_row, col), k_dmem(src_row, col));
            load_smem(v_smem(dst_row, col), v_dmem(src_row, col));
          }
        }
        cp_async_fence();
        cp_async_wait<1>();
        cp_finished_seq_len += next_iter_len;
      } else {
        cp_async_wait<0>();
      }

      // rotate the buffers; parity counts from the first tile visited, which
      // is not tile 0 under a sliding window
      if (((iter - first_kv_iter) & 0x1) == 0) {
        k_smem.set_ptr(s_k_buffer);
        k_buffer_smem.set_ptr(s_k);
        v_smem.set_ptr(s_v_buffer);
        v_buffer_smem.set_ptr(s_v);
      } else {
        k_smem.set_ptr(s_k);
        k_buffer_smem.set_ptr(s_k_buffer);
        v_smem.set_ptr(s_v);
        v_buffer_smem.set_ptr(s_v_buffer);
      }
      wg_barrier.arrive_and_wait();

      int kv_tokens_to_process = min(
          curr_iter_len,
          max(iter * KV_TILE_SIZE + curr_iter_len - (seq_len - num_tokens), 0));
      int first_kv_token_to_process =
          iter * KV_TILE_SIZE + curr_iter_len - kv_tokens_to_process;
      if (qk_norm) {
        // Q norm -- once, on the first tile this task visits
        if (iter == first_kv_iter) {
          rms_norm_sm100<T,
                         QOSmem,
                         NUM_QO_PER_KV,
                         HEAD_DIM,
                         CONSUMER_WARPGROUP_SYNC_BARRIER_ID,
                         ROTARY_SYNC_BARRIER_ID,
                         ROTARY_DIM>(q_smem,
                                     static_cast<T const *>(q_norm_weight_ptr),
                                     s_q_norm_sum,
                                     q_eps,
                                     num_tokens /*window_size*/,
                                     0 /*token_offset*/,
                                     rope,
                                     static_cast<T const *>(cos_ptr) +
                                         (seq_len - num_tokens) * ROTARY_DIM,
                                     static_cast<T const *>(sin_ptr) +
                                         (seq_len - num_tokens) * ROTARY_DIM);
        }
        // K norm
        if (kv_tokens_to_process > 0) {
          rms_norm_sm100<T,
                         KVSmem,
                         1,
                         HEAD_DIM,
                         CONSUMER_WARPGROUP_SYNC_BARRIER_ID,
                         ROTARY_SYNC_BARRIER_ID,
                         ROTARY_DIM>(k_smem,
                                     static_cast<T const *>(k_norm_weight_ptr),
                                     s_k_norm_sum,
                                     k_eps,
                                     kv_tokens_to_process /*window_size*/,
                                     curr_iter_len - kv_tokens_to_process,
                                     rope,
                                     static_cast<T const *>(cos_ptr) +
                                         first_kv_token_to_process * ROTARY_DIM,
                                     static_cast<T const *>(sin_ptr) +
                                         first_kv_token_to_process *
                                             ROTARY_DIM);
        }
      } else if (rope) {
        if (iter == first_kv_iter) {
#pragma unroll
          for (int token_idx = 0; token_idx < num_tokens; token_idx++) {
            // q rope
            rotary_embedding_hopper<T,
                                    QOSmem,
                                    NUM_QO_PER_KV,
                                    1,
                                    HEAD_DIM,
                                    128,
                                    CONSUMER_WARPGROUP_SYNC_BARRIER_ID,
                                    ROTARY_DIM>(
                q_smem,
                static_cast<T const *>(cos_ptr) +
                    (token_idx + seq_len - num_tokens) * ROTARY_DIM,
                static_cast<T const *>(sin_ptr) +
                    (token_idx + seq_len - num_tokens) * ROTARY_DIM,
                token_idx);
          }
        }
        if (kv_tokens_to_process > 0) {
          for (int token_idx = 0; token_idx < kv_tokens_to_process;
               token_idx++) {
            // k rope
            rotary_embedding_hopper<T,
                                    KVSmem,
                                    1,
                                    1,
                                    HEAD_DIM,
                                    128,
                                    CONSUMER_WARPGROUP_SYNC_BARRIER_ID,
                                    ROTARY_DIM>(
                k_smem,
                static_cast<T const *>(cos_ptr) +
                    (token_idx + first_kv_token_to_process) * ROTARY_DIM,
                static_cast<T const *>(sin_ptr) +
                    (token_idx + first_kv_token_to_process) * ROTARY_DIM,
                token_idx + curr_iter_len - kv_tokens_to_process);
          }
        }
      }

      wg_barrier.arrive_and_wait();

      // update the KV Cache
      if (kv_tokens_to_process > 0) {
        int page_idx = page_indices[first_kv_token_to_process / PAGE_SIZE];
        for (int elem_idx = threadIdx.x;
             elem_idx < kv_tokens_to_process * HEAD_DIM;
             elem_idx += NUM_THREADS) {
          int token_idx = elem_idx / HEAD_DIM;
          int col = elem_idx % HEAD_DIM;
          // int page_idx = page_indices[(token_idx + first_kv_token_to_process)
          // / PAGE_SIZE];
          int page_offset = (token_idx + first_kv_token_to_process) % PAGE_SIZE;
          int src_row = (token_idx + first_kv_token_to_process) % KV_TILE_SIZE;
          paged_k_cache_dmem.paged_at(page_idx, PAGE_STRIDE, page_offset, col) =
              k_smem.at(src_row, col);
          paged_v_cache_dmem.paged_at(page_idx, PAGE_STRIDE, page_offset, col) =
              v_smem.at(src_row, col);
        }
      }

      // compute X = QK^T
      // NOTE(Jinchen): we use m16n16k16 mma, and let warp layout be
      // 1x4x1, so mma iterates over m and k dimensions
      float x_frag_f[MMA_ITERS_M][8];
#pragma unroll
      for (int m = 0; m < MMA_ITERS_M; m++) {
        clear_8_floats(x_frag_f[m]);
      }
      uint32_t q_frag[4], kt_frag[4];

      int kt_col = (warp_idx << 4) + ((lane_idx >> 4) << 3) + (lane_idx & 0x7);
#pragma unroll
      for (int m = 0; m < MMA_ITERS_M; m++) {
        // All MMA_ITERS_M tiles compute their full attention. The earlier
        // `if (m > 0) continue;` workaround dropped every tile past the first,
        // sacrificing query slots >= 16/NUM_QO_PER_KV; that corrupted the
        // committed EAGLE3 token stream at K>=2 (the bonus token at ac=K+1 was
        // read from an uncomputed slot). The root cause was the in-place MMA
        // accumulator being declared as a write-only "=f" output with a
        // separate "f" input aliasing the same registers; the compiler could
        // reuse a fragment's registers across unrolled m-iterations and
        // cross-contaminate. Fixed in mma_m16n16k16_bf16bf16bf32 by using a
        // single read-write "+f" accumulator operand, so each x_frag_f[m] keeps
        // an independent def-use chain and no tile is skipped.
        int q_row = (m << 4) + (lane_idx & 0xF);
#pragma unroll
        for (int k = 0; k < HEAD_DIM / 16; k++) {
          int q_col = (k << 4) + ((lane_idx >> 4) << 3);
          int kt_row = (k << 4) + (((lane_idx & 0xF) >> 3) << 3);
          T *src_ptr_Q = q_row < num_tokens * NUM_QO_PER_KV
                             ? q_smem(q_row, q_col)
                             : zero_buffer(0, 0);
          T *src_ptr_KT = kt_col < curr_iter_len ? k_smem(kt_col, kt_row)
                                                 : zero_buffer(0, 0);
          ldsm(src_ptr_Q, q_frag);
          ldsm(src_ptr_KT, kt_frag);
          mma_m16n16k16_bf16bf16bf32(x_frag_f[m], q_frag, kt_frag, x_frag_f[m]);
        }
      }
      wg_barrier.arrive_and_wait();

      // update m_local: get partial max
      // NOTE(Jinchen): each thread maintains MMA_ITERS_M * 2 partial max
      // values. For a given m, the first value is the maximum of
      // x_frag_f[m][0, 1, 4, 5], and the second value is the maximum of
      // x_frag_f[m][2, 3, 6, 7]
      float m_prev[MMA_ITERS_M][2];
#pragma unroll
      for (int m = 0; m < MMA_ITERS_M; m++) {
        m_prev[m][0] = m_local[m][0];
        m_prev[m][1] = m_local[m][1];
#pragma unroll
        for (int frag_idx = 0; frag_idx < 8; frag_idx++) {
          // row_base = (m * 16) + (lane_idx / 4)
          // col_base = (warp_idx * 16) + ((lane_idx % 4) * 2)
          // row_offset = ((frag_idx % 4) / 2) * 8
          // col_offset = ((frag_idx / 4) * 8) + (frag_idx % 2)
          int row = (m << 4) + (lane_idx >> 2) + (((frag_idx & 0x3) >> 1) << 3);
          int col = (warp_idx << 4) + ((lane_idx & 0x3) << 1) +
                    ((frag_idx >> 2) << 3) + (frag_idx & 0x1);
          int token_idx = row / NUM_QO_PER_KV;
          int key_pos = col + iter * KV_TILE_SIZE;
          int query_pos = token_idx + seq_len - num_tokens;
          bool is_valid =
              (row < num_tokens * NUM_QO_PER_KV) && (key_pos <= query_pos) &&
              (WINDOW_SIZE <= 0 || key_pos > query_pos - WINDOW_SIZE);
          x_frag_f[m][frag_idx] = is_valid ? x_frag_f[m][frag_idx] : -inf;
          m_local[m][(frag_idx & 0x3) >> 1] =
              max(m_local[m][(frag_idx & 0x3) >> 1], x_frag_f[m][frag_idx]);
        }
      }

// update m_local: get local max across 4 threads in a row
#pragma unroll
      for (int m = 0; m < MMA_ITERS_M; m++) {
        m_local[m][0] = max(m_local[m][0], shfl_xor_sync(m_local[m][0], 0x1));
        m_local[m][0] = max(m_local[m][0], shfl_xor_sync(m_local[m][0], 0x2));
        m_local[m][1] = max(m_local[m][1], shfl_xor_sync(m_local[m][1], 0x1));
        m_local[m][1] = max(m_local[m][1], shfl_xor_sync(m_local[m][1], 0x2));
      }

      float rescale[MMA_ITERS_M][2];
#pragma unroll
      for (int m = 0; m < MMA_ITERS_M; m++) {
        rescale[m][0] =
            expf(m_prev[m][0] * sm_scale - m_local[m][0] * sm_scale);
        rescale[m][1] =
            expf(m_prev[m][1] * sm_scale - m_local[m][1] * sm_scale);
      }

      // update d: get partial sum
      float d_partial[MMA_ITERS_M][2];
#pragma unroll
      for (int m = 0; m < MMA_ITERS_M; m++) {
        d_partial[m][0] = 0.f;
        d_partial[m][1] = 0.f;
#pragma unroll
        for (int frag_idx = 0; frag_idx < 8; frag_idx++) {
          x_frag_f[m][frag_idx] =
              x_frag_f[m][frag_idx] != -inf
                  ? expf(x_frag_f[m][frag_idx] * sm_scale -
                         m_local[m][(frag_idx & 0x3) >> 1] * sm_scale)
                  : 0.f;
          d_partial[m][(frag_idx & 0x3) >> 1] += x_frag_f[m][frag_idx];
        }
      }
      // update d: get local sum across 4 threads in a row
#pragma unroll
      for (int m = 0; m < MMA_ITERS_M; m++) {
        d_partial[m][0] += shfl_xor_sync(d_partial[m][0], 0x1);
        d_partial[m][0] += shfl_xor_sync(d_partial[m][0], 0x2);
        d_partial[m][1] += shfl_xor_sync(d_partial[m][1], 0x1);
        d_partial[m][1] += shfl_xor_sync(d_partial[m][1], 0x2);
        d[m][0] *= rescale[m][0];
        d[m][1] *= rescale[m][1];
        d[m][0] += d_partial[m][0];
        d[m][1] += d_partial[m][1];
      }

      // update o: rescale
#pragma unroll
      for (int m = 0; m < MMA_ITERS_M; m++) {
#pragma unroll
        for (int n = 0; n < HEAD_DIM / 16; n++) {
#pragma unroll
          for (int frag_idx = 0; frag_idx < 8; frag_idx++) {
            o[m][n][frag_idx] *= rescale[m][(frag_idx & 0x3) >> 1];
          }
        }
      }

      // update o: compute O = exp(X - m) * V and accumulate
      // use m16n16k16 mma to compute and let warp layout be 1x1x4
      uint32_t x_frag[MMA_ITERS_M][4], v_frag[4];
#pragma unroll
      for (int m = 0; m < MMA_ITERS_M; m++) {
        convert_f32_to_bf16_uint32(x_frag_f[m], x_frag[m]);
        int v_row = (warp_idx << 4) + (lane_idx & 0xF);
#pragma unroll
        for (int n = 0; n < HEAD_DIM / 16; n++) {
          int v_col = (n << 4) + ((lane_idx >> 4) << 3);
          T *src_ptr_V =
              v_row < curr_iter_len ? v_smem(v_row, v_col) : zero_buffer(0, 0);
          ldsm_t(src_ptr_V, v_frag);
          mma_m16n16k16_bf16bf16bf32(o[m][n], x_frag[m], v_frag, o[m][n]);
        }
      }
      wg_barrier.arrive_and_wait();

      curr_iter_len = next_iter_len;
    }

    // get global m, d, and o, one MMA m-tile at a time: publish this tile's
    // per-thread m and d, spill its accumulator fragments to the
    // (single-tile) o buffer, reduce across the 4 warps, then reuse all
    // three buffers for the next tile. Both barriers are reached uniformly
    // by all threads since the loop bounds do not depend on threadIdx.
    for (int m = 0; m < MMA_ITERS_M; m++) {
      m_local[m][0] *= m_local[m][0] != -inf ? sm_scale : 1.f;
      m_local[m][1] *= m_local[m][1] != -inf ? sm_scale : 1.f;
      s_m_buffer[threadIdx.x * 2] = m_local[m][0];
      s_m_buffer[threadIdx.x * 2 + 1] = m_local[m][1];
      s_d_buffer[threadIdx.x * 2] = d[m][0];
      s_d_buffer[threadIdx.x * 2 + 1] = d[m][1];
#pragma unroll
      for (int n = 0; n < HEAD_DIM / 16; n++) {
#pragma unroll
        for (int frag_idx = 0; frag_idx < 8; frag_idx++) {
          s_o_buffer[threadIdx.x * 64 + n * 8 + frag_idx] = o[m][n][frag_idx];
        }
      }
      wg_barrier.arrive_and_wait();

      // rows covered by this m-tile, clipped to the valid query rows
      int const row_begin = m * 16;
      int const row_end = min((m + 1) * 16, num_tokens * NUM_QO_PER_KV);
      int const tile_elems = max(row_end - row_begin, 0) * HEAD_DIM;
      // each thread handles an element in o in each iteration
      for (int elem_idx = threadIdx.x; elem_idx < tile_elems;
           elem_idx += NUM_THREADS) {
        int row = row_begin + elem_idx / HEAD_DIM;
        int col = elem_idx % HEAD_DIM;
        int t_idx = (row % 8) * 4 + (col % 8) / 2;
        int mma_iter_n = col / 16;
        /* The fragment layout is as follows:
         *
         * 0 1 0 1 0 1 0 1 4 5 4 5 4 5 4 5
         * 0 1 0 1 0 1 0 1 4 5 4 5 4 5 4 5
         * 0 1 0 1 0 1 0 1 4 5 4 5 4 5 4 5
         * 0 1 0 1 0 1 0 1 4 5 4 5 4 5 4 5
         * 0 1 0 1 0 1 0 1 4 5 4 5 4 5 4 5
         * 0 1 0 1 0 1 0 1 4 5 4 5 4 5 4 5
         * 0 1 0 1 0 1 0 1 4 5 4 5 4 5 4 5
         * 0 1 0 1 0 1 0 1 4 5 4 5 4 5 4 5
         * 2 3 2 3 2 3 2 3 6 7 6 7 6 7 6 7
         * 2 3 2 3 2 3 2 3 6 7 6 7 6 7 6 7
         * 2 3 2 3 2 3 2 3 6 7 6 7 6 7 6 7
         * 2 3 2 3 2 3 2 3 6 7 6 7 6 7 6 7
         * 2 3 2 3 2 3 2 3 6 7 6 7 6 7 6 7
         * 2 3 2 3 2 3 2 3 6 7 6 7 6 7 6 7
         * 2 3 2 3 2 3 2 3 6 7 6 7 6 7 6 7
         * 2 3 2 3 2 3 2 3 6 7 6 7 6 7 6 7
         */
        int frag_idx = ((col % 16) / 8) * 4 + ((row % 16) / 8) * 2 + (col % 2);

        float m_global = -inf;
        float d_global = 1.f;
        float o_global = 0.f;
        // 4 local values per row
#pragma unroll
        for (int local_idx = 0; local_idx < 4; local_idx++) {
          // access the shared memory buffer (it holds only this m-tile)
          int md_smem_offset = local_idx * 32 * 2 // 32 threads per local value
                               + t_idx * 2        // corresponding thread
                               + (frag_idx % 4) / 2; // first or second half
          float m_prev = m_global,
                d_prev = d_global; // save previous values
          float other_m = s_m_buffer[md_smem_offset],
                other_d = s_d_buffer[md_smem_offset];
          m_global = max(m_prev, other_m);
          d_global = d_prev * expf(m_prev - m_global) +
                     other_d * expf(other_m - m_global);
          // accumulate o (buffer holds only the current m-tile)
          float other_o =
              s_o_buffer[local_idx * 32 * 64 // 32 threads per local value
                         + t_idx * 64        // corresponding thread
                         + mma_iter_n * 8    // mma iter n
                         + frag_idx];
          o_global = o_global * expf(m_prev - m_global) +
                     other_o * expf(other_m - m_global);
        }
        // An attention sink is an extra softmax logit that carries no value,
        // so it enters only the denominator. It is stored in sm_scale units,
        // as m_global is.
        if (d_sink != nullptr) {
          d_global += expf(float(d_sink[row % NUM_QO_PER_KV]) - m_global);
        }
        o_smem.at(row, col) = bfloat16(o_global / d_global);
      }
      // protects the o buffer before the next tile overwrites it, and makes
      // o_smem visible to the store below after the last tile
      wg_barrier.arrive_and_wait();
    }

    // store the output
    for (int elem_idx = threadIdx.x;
         elem_idx < num_tokens * NUM_QO_PER_KV * HEAD_DIM;
         elem_idx += NUM_THREADS) {
      int src_row = elem_idx / HEAD_DIM;
      int src_col = elem_idx % HEAD_DIM;
      int dst_row = src_row / NUM_QO_PER_KV;
      int dst_col = src_col + (src_row % NUM_QO_PER_KV) * HEAD_DIM;
      o_dmem.at(dst_row, dst_col) = o_smem.at(src_row, src_col);
    }
  } // threadIdx.x < NUM_THREADS
}

} // namespace kernel

/* Copyright 2026 CMU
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

// tasks/gpt_oss_common.cuh -- synchronization and vector helpers for the GPT-OSS
// static task types. Graph tensors are addressed through node buffer slots.
#pragma once
#include "../core.cuh"
#include <cuda_fp16.h>
#include <cute/numeric/numeric_types.hpp> // cute::bfloat16_t, the bodies' bf16

namespace static_mk {

// the first of a pack of StaticNodes (a task's first input's producer)
template <class A, class... R>
struct GptOssFirst {
  using type = A;
};

// Before the body: every producer node of IN... (a graph input's StaticNode<0,
// 0, 0> has x == 0) has counted all its tasks, and this SM's earlier tasks are
// done with the shared memory (the ring's jobs end with their last warp, so the
// first barrier waits for them too).
template <class... IN>
__device__ __forceinline__ void gpt_oss_task_begin(G const &g) {
  __syncthreads();
  if (threadIdx.x == 0) {
    (
        [&] {
          if constexpr (IN::x > 0 && IN::counter >= 0) {
            cnt_wait(g.cnt + IN::counter, IN::x * IN::y * IN::z);
          }
        }(),
        ...);
  }
  __syncthreads();
}

// Whether the producers of the inputs in MASK (bit i: IN's i-th) have counted
// all their tasks; gpt_oss_wait_inputs: wait until they have (thread 0 spins,
// nothing synchronizes)
template <uint32_t MASK, class... IN>
__device__ __forceinline__ bool gpt_oss_inputs_ready(G const &g) {
  bool ready = true;
  int i = 0;
  (
      [&] {
        if constexpr (IN::x > 0 && IN::counter >= 0) {
          if ((MASK >> i) & 1u) {
            ready =
                ready && cnt_ld(g.cnt + IN::counter) >= IN::x * IN::y * IN::z;
          }
        }
        i++;
      }(),
      ...);
  return ready;
}
template <uint32_t MASK, class... IN>
__device__ __forceinline__ void gpt_oss_wait_inputs(G const &g) {
  while (!gpt_oss_inputs_ready<MASK, IN...>(g)) {
    __nanosleep(200);
  }
}

// After the body: its outputs are written; count the task in its node's
// counter (release: the CTA's stores, ordered by the barrier, before it).
template <class SELF>
__device__ __forceinline__ void gpt_oss_task_end(G const &g) {
  __syncthreads();
  if constexpr (SELF::counter >= 0) {
    if (threadIdx.x == 0) {
      cnt_add(g.cnt + SELF::counter, 1);
    }
  }
}

// the I-th type of a pack
template <int I, class H, class... R>
struct gpt_oss_nth {
  using type = typename gpt_oss_nth<I - 1, R...>::type;
};
template <class H, class... R>
struct gpt_oss_nth<0, H, R...> {
  using type = H;
};

// The block every gpt_oss_* task runs with (static_megakernel.py's block_dim)
constexpr int GPT_OSS_THREADS = 256, GPT_OSS_WARPS = GPT_OSS_THREADS / 32;

// A row of N 16-bit values as 16-B vectors (8 values) over the block: thread
// i takes vectors i, i + GPT_OSS_THREADS, ... (PER of them at most), each load of
// the row issued before the first use (a strided loop waits out the memory
// latency per element)
template <int N>
struct GptOssRow {
  static_assert(N % 8 == 0, "gpt_oss: rows of 16-B vectors");
  static constexpr int VEC = N / 8,
                       PER = (VEC + GPT_OSS_THREADS - 1) / GPT_OSS_THREADS;
  // thread's j-th vector, VEC or past: none
  __device__ __forceinline__ static int vec(int j) {
    return threadIdx.x + GPT_OSS_THREADS * j;
  }
};

__device__ __forceinline__ float gpt_oss_warp_sum(float s) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    s += __shfl_xor_sync(0xffffffffu, s, o);
  }
  return s;
}
// The block's sum of s, in every thread (part: GPT_OSS_WARPS floats of shared
// memory, free again after the next barrier)
__device__ __forceinline__ float gpt_oss_block_sum(float s, float *part) {
  s = gpt_oss_warp_sum(s);
  if ((threadIdx.x & 31) == 0) {
    part[threadIdx.x >> 5] = s;
  }
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int k = 0; k < GPT_OSS_WARPS; k++) {
    tot += part[k];
  }
  return tot;
}

// 8 fp32 (two 16-B vectors): vector v of p
__device__ __forceinline__ void
    f32x8_load(float const *p, int v, float (&f)[8]) {
  float4 const a = reinterpret_cast<float4 const *>(p)[2 * v],
               b = reinterpret_cast<float4 const *>(p)[2 * v + 1];
  f[0] = a.x, f[1] = a.y, f[2] = a.z, f[3] = a.w;
  f[4] = b.x, f[5] = b.y, f[6] = b.z, f[7] = b.w;
}

// 8 bf16 or f16 <-> fp32 (one 16-B vector)
__device__ __forceinline__ void bf16x8_to_f32(uint4 v, float (&f)[8]) {
  __nv_bfloat162 const *h = reinterpret_cast<__nv_bfloat162 const *>(&v);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 const t = __bfloat1622float2(h[i]);
    f[2 * i] = t.x, f[2 * i + 1] = t.y;
  }
}
__device__ __forceinline__ void f16x8_to_f32(uint4 v, float (&f)[8]) {
  __half2 const *h = reinterpret_cast<__half2 const *>(&v);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 const t = __half22float2(h[i]);
    f[2 * i] = t.x, f[2 * i + 1] = t.y;
  }
}
__device__ __forceinline__ uint4 f32_to_f16x8(float const (&f)[8]) {
  uint4 v;
  __half2 *h = reinterpret_cast<__half2 *>(&v);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    h[i] = __floats2half2_rn(f[2 * i], f[2 * i + 1]);
  }
  return v;
}
__device__ __forceinline__ uint4 f32_to_bf16x8(float const (&f)[8]) {
  uint4 v;
  __nv_bfloat162 *h = reinterpret_cast<__nv_bfloat162 *>(&v);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    h[i] = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
  }
  return v;
}

// the dynamic shared memory a GPT-OSS CUDA-core body may take
constexpr int GPT_OSS_BODY_SMEM = 200 * 1024;

// smem_<name>, the dynamic shared memory task type <name> needs
// (static_schedule.py smem_code): BYTES whatever its template arguments
#define GPT_OSS_TASK_SMEM(NAME, BYTES)                                            \
  template <class SELF,                                                        \
            class PARAMS,                                                      \
            class BUF_SLOTS,                                                   \
            class MAP_SLOTS,                                                   \
            class... IN>                                                       \
  constexpr int smem_##NAME() {                                                \
    return BYTES;                                                              \
  }

} // namespace static_mk

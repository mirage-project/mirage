// tasks/allreduce_send.cuh -- the sending half of an all-reduce of a [T][W]
// partial sum over the GPUs: task x of grid (NSLICE, 1, 1) sends slice x of
// this GPU's partial sum (after every task of the node that writes it: its
// counter) as bf16, one multicast store per 16 B, into slot `rank` of the
// node's output on every GPU (an exchange buffer, [GPUS][T][W] bf16). The
// adding half is a reader of that buffer (sum_gpus, sum_rmsnorm: core.cuh
// allreduce_land_bf16): bf16 partials, one multicast store each, the sums in a
// fixed order (the same result every launch). The exchange region has two sets,
// launch n uses set n % 2 (rg_set), so no GPU writes into a set another GPU may
// still read. FX (params[2] = 1): the input is a COMBINE_ADD GEMM's output
// (int64 fixed point [T][W], a counter per 128-column block counting its K
// parts): task x sends column block x of every token once that block's parts
// are added (dsa::fx_wait_cols), so the GEMM can split K.
// STATIC_AR_TWOSHOT (core.cuh): each row goes by one unicast store per 16 B
// to its token's owner GPU only (ar_twoshot_send), not to every GPU.
#pragma once
#include "../core.cuh"
#include "../dsa_common.cuh"

namespace static_mk {

// src = the producer's output, fp32 [T x GROUP][W], complete once its NDONE
// tasks are counted in done_cnt: task x of NSLICE takes slice x of the T x W /
// 8 bf16 vectors (token t: its GROUP rows added in order: moe_experts' rows,
// one per (token, k), GROUP K; the shared down sums, GROUP 1) and multicasts
// each into slot g.rank of the output (OFF: its offset in the exchange region,
// [GPUS][T][W] bf16) of every GPU. RS >= 0: then re-arm slice x of buffer RS
// (an exchange buffer no SM reads any more once the producer is done: z_q after
// moe_experts).
template <int NSLICE, int NDONE, int GROUP, int W, size_t OFF, int RS>
__device__ __forceinline__ void allreduce_send_task(G const &g,
                                                    float const *src,
                                                    uint32_t *done_cnt,
                                                    int x STAGE_STAMP_PARAM) {
  if (threadIdx.x == 0) {
    cnt_wait(done_cnt, NDONE);
  }
  if (threadIdx.x == 0) {
    STAGE_STAMP(true)
  } // timing build: the count was seen complete
  __syncthreads();
  if (threadIdx.x == 0) {
    STAGE_STAMP_AT(1)
  }
  constexpr int C8 = W / 8; // 16-B bf16 vectors per token
  int const nb = T * C8, blo = (int)((long long)nb * x / NSLICE),
            bhi = (int)((long long)nb * (x + 1) / NSLICE);
  for (int i = blo + threadIdx.x; i < bhi; i += 256) {
    int const t = i / C8, c = i - t * C8;
    size_t const dst =
        OFF + (size_t)g.rank * ((size_t)T * W * 2) + ((size_t)t * C8 + c) * 16;
    if constexpr (GROUP > 1) {
      float4 p0 = make_float4(0.f, 0.f, 0.f, 0.f), p1 = p0;
      float4 const *rows = reinterpret_cast<float4 const *>(src) +
                           ((size_t)t * GROUP * W + 8 * c) / 4;
#pragma unroll
      for (int k = 0; k < GROUP; k++) {
        float4 const a = rows[(size_t)k * (W / 4)],
                     b = rows[(size_t)k * (W / 4) + 1];
        p0.x += a.x;
        p0.y += a.y;
        p0.z += a.z;
        p0.w += a.w;
        p1.x += b.x;
        p1.y += b.y;
        p1.z += b.z;
        p1.w += b.w;
      }
      if constexpr (AR_TWOSHOT) {
        ar_twoshot_send<W, OFF>(g, t, c, pack_bf16x8(p0, p1));
      } else {
        push16(g, dst, pack_bf16x8(p0, p1));
      }
    } else {
      float4 const *row =
          reinterpret_cast<float4 const *>(src) + ((size_t)t * W + 8 * c) / 4;
      if constexpr (AR_TWOSHOT) {
        ar_twoshot_send<W, OFF>(g, t, c, pack_bf16x8(row[0], row[1]));
      } else {
        push16(g, dst, pack_bf16x8(row[0], row[1]));
      }
    }
  }
  if constexpr (REARM && RS >= 0) { // the producer is done: no SM reads buffer
                                    // RS any more; slice x of it
    constexpr int NZ = (int)(exchange_bytes[RS] / 16);
    constexpr size_t ZOFF = exchange_offset[RS];
    for (int i = NZ * x / NSLICE + threadIdx.x; i < NZ * (x + 1) / NSLICE;
         i += 256) {
      rearm16(g.rv + ZOFF + (size_t)i * 16 + rg_set());
    }
  }
  __syncthreads();
}

// FX: task x = columns [128 x, 128 x + 128) of all T tokens of the fixed-point
// sums (SRC: a COMBINE_ADD GEMM node), after their K parts: thread i converts
// the 8 columns 8 (i % 16) .. of token i / 16 (T = 32: and of token i / 16 +
// 16) and multicasts them as bf16
template <int W, size_t OFF, class SRC>
__device__ __forceinline__ void
    allreduce_send_fx_task(G const &g, int x STAGE_STAMP_PARAM) {
  static_assert(T * 16 <= 256 || T * 16 % 256 == 0,
                "allreduce_send FX: a thread per 8 columns of a token, whole "
                "rounds of 256");
  int const c0 = 128 * x;
  if (threadIdx.x < 32) {
    dsa::fx_wait_cols<SRC>(g, c0, c0 + 128);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    STAGE_STAMP_AT(0)
  }
#pragma unroll
  for (int v8 = threadIdx.x; v8 < T * 16; v8 += 256) {
    int const t = v8 / 16, c = c0 + 8 * (v8 % 16);
    unsigned long long const *fx =
        buf_at<unsigned long long const>(g, SRC::buf) + (size_t)t * W + c;
    float v[8];
#pragma unroll
    for (int k = 0; k < 8; k += 2) {
      ulonglong2 const a = __ldcg(reinterpret_cast<ulonglong2 const *>(fx + k));
      v[k] = fx_to_float(a.x);
      v[k + 1] = fx_to_float(a.y);
    }
    if constexpr (AR_TWOSHOT) {
      uint4 const pv = pack_bf16x8(make_float4(v[0], v[1], v[2], v[3]),
                                   make_float4(v[4], v[5], v[6], v[7]));
      ar_twoshot_send<W, OFF>(g, t, c / 8, pv);
    } else {
      push16(g,
             OFF + (size_t)g.rank * ((size_t)T * W * 2) +
                 ((size_t)t * W + c) * 2,
             pack_bf16x8(make_float4(v[0], v[1], v[2], v[3]),
                         make_float4(v[4], v[5], v[6], v[7])));
    }
  }
  __syncthreads();
}

// the same from a gemm_tile node's output in slots (COMBINE_SLOTS, src fp32
// [NSPLIT][T][W], 0xFF-prefilled, no counter): each 8-column vector's NSPLIT
// parts are polled until they have landed (all 2 NSPLIT loads in flight at
// once, the parts still missing loaded again) and added in order, then re-armed
// (this task is their one reader: REARM, after the send)
// TO_T: the rows into a graph tensor instead of the
// exchange region: tmc its multicast address, trv its local one ([GPUS][T][W]
// bf16, GPU g.rank's row at its place; one set: the tensor's reader re-arms it)
template <int NSLICE, int NSPLIT, int W, size_t OFF, bool TO_T = false>
__device__ __forceinline__ void
    allreduce_send_slots_task(G const &g,
                              float const *src,
                              int x,
                              unsigned char *tmc = nullptr,
                              unsigned char *trv = nullptr) {
  constexpr int C8 = W / 8;
  int const nb = T * C8, blo = (int)((long long)nb * x / NSLICE),
            bhi = (int)((long long)nb * (x + 1) / NSLICE);
  for (int i = blo + threadIdx.x; i < bhi; i += 256) {
    int const t = i / C8, c = i - t * C8;
    float4 p0 = make_float4(0.f, 0.f, 0.f, 0.f), p1 = p0;
    float4 xa[NSPLIT], xb[NSPLIT];
    bool ok[NSPLIT];
    bool all;
#pragma unroll
    for (int p = 0; p < NSPLIT; p++) {
      ok[p] = false;
    }
    do {
      all = true;
#pragma unroll
      for (int p = 0; p < NSPLIT; p++) {
        if (!ok[p]) {
          float const *s = src + ((size_t)p * T + t) * W + 8 * c;
          xa[p] = ldf4_poll(s);
          xb[p] = ldf4_poll(s + 4);
        }
      }
#pragma unroll
      for (int p = 0; p < NSPLIT; p++) {
        if (!ok[p]) {
          ok[p] = validf4(xa[p]) && validf4(xb[p]);
        }
        all = all && ok[p];
      }
    } while (!all);
#pragma unroll
    for (int p = 0; p < NSPLIT; p++) { // in order
      float4 const a = xa[p], b = xb[p];
      p0.x += a.x;
      p0.y += a.y;
      p0.z += a.z;
      p0.w += a.w;
      p1.x += b.x;
      p1.y += b.y;
      p1.z += b.z;
      p1.w += b.w;
    }
    size_t const dst =
        OFF + (size_t)g.rank * ((size_t)T * W * 2) + ((size_t)t * C8 + c) * 16;
    if constexpr (TO_T) {
      push16_mc(tmc, trv, dst, pack_bf16x8(p0, p1));
    } else if constexpr (AR_TWOSHOT) {
      ar_twoshot_send<W, OFF>(g, t, c, pack_bf16x8(p0, p1));
    } else {
      push16(g, dst, pack_bf16x8(p0, p1));
    }
#pragma unroll 1
    for (int p = 0; p < NSPLIT; p++) {
      float const *s = src + ((size_t)p * T + t) * W + 8 * c;
      rearm16(s);
      rearm16(s + 4);
    }
  }
  __syncthreads();
}

// allreduce_send task x: slice x of SELF::x of its input (the output of node
// SRC, complete once all SRC's tasks are counted; or a gemm_tile node's K
// parts in slots, polled) to every GPU, into the node's output (an exchange
// buffer, [GPUS][T][W] bf16). PARAMS {W (the row width), rows per token in the
// input (GROUP: added in order), FX}; BUF_SLOTS {an exchange buffer to re-arm
// once SRC is done, or -1}
template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class SRC,
          class... REST>
__device__ __forceinline__ void run_allreduce_send(Maps const &,
                                                   G const &g,
                                                   KernelLocals &L,
                                                   StaticTask const &tk) {
  constexpr int W = PARAMS::v[0], GROUP = PARAMS::v[1], FX = PARAMS::v[2];
  static_assert(W % 8 == 0 && GROUP >= 1,
                "allreduce_send: params {row width, rows per token, FX}");
  if constexpr (param_or<PARAMS, 4, 0>() == 1) { // into a
                                                 // graph tensor (TO_T)
    static_assert(SRC::counter < 0 && SRC::buf >= 0 &&
                      SRC::v[0] == COMBINE_SLOTS && SRC::v[2] == W &&
                      GROUP == 1 && !FX,
                  "allreduce_send into a tensor: a GEMM's K parts in slots");
    allreduce_send_slots_task<SELF::x, SRC::y, W, 0, true>(
        g,
        buf_at<float const>(g, SRC::buf),
        tk.x,
        buf_at<unsigned char>(g, slot_at<BUF_SLOTS, 1>()),
        buf_at<unsigned char>(g, slot_at<BUF_SLOTS, 2>()));
    return;
  } else if constexpr (FX) {
    static_assert(SELF::x * 128 == W && GROUP == 1 && SELF::buf >= 0 &&
                      exchange_bytes[SELF::buf] == (size_t)GPUS * T * W * 2,
                  "allreduce_send FX: a task per 128-column block of a "
                  "COMBINE_ADD GEMM's output");
    allreduce_send_fx_task<W, exchange_offset[SELF::buf], SRC>(
        g, tk.x STAGE_STAMP_ARG(L.stage_stamps));
    return;
  } else {
    static_assert(SELF::buf >= 0 &&
                      exchange_bytes[SELF::buf] == (size_t)GPUS * T * W * 2,
                  "allreduce_send: its output, [GPUS][T][W] bf16 in the "
                  "exchange region");
    if constexpr (SRC::counter < 0) {
      static_assert(
          SRC::buf >= 0 && SRC::v[0] == COMBINE_SLOTS &&
              (SRC::v[3] == 0 || GPUS == 1 || param_or<PARAMS, 3, 0>() == 2) &&
              SRC::v[2] == W && GROUP == 1,
          "allreduce_send: an input without a counter must be a "
          "gemm_tile node's output in slots, rows of W (polled: "
          "one GPU, whose rows are all rows)");
      allreduce_send_slots_task<SELF::x, SRC::y, W, exchange_offset[SELF::buf]>(
          g, buf_at<float const>(g, SRC::buf), tk.x);
    } else {
      static_assert(SRC::buf >= 0,
                    "allreduce_send: its input is a node's output buffer");
      allreduce_send_task<SELF::x,
                          SRC::x * SRC::y * SRC::z,
                          GROUP,
                          W,
                          exchange_offset[SELF::buf],
                          slot_at<BUF_SLOTS, 0>()>(
          g,
          buf_at<float const>(g, SRC::buf),
          cnt_now(g) + SRC::counter,
          tk.x STAGE_STAMP_ARG(L.stage_stamps));
    }
  }
}

template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class... IN>
constexpr int smem_allreduce_send() {
  return 0;
}

} // namespace static_mk

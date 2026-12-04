// Static GPT-OSS-120B routed experts.
//
// This is a single StaticMegakernel task node.  It reuses the runtime's
// TCGEN05 MXFP8 x MXFP4 issue path for W13 and uses the same 128x128 MXFP4
// MMA primitive for a serialized, one-K-tile W2 ring.  The W2 streaming is
// deliberate: for the GPT-OSS padded intermediate (2944, 23 K tiles), the
// legacy moe_experts ExpertSmem layout cannot hold its 3-stage W2 ring or its
// full set of TMEM scales.
//
// The arithmetic contract follows GPT-OSS' gated activation and FlashInfer's
// Blackwell block-scaled expert path: W13 gate/up biases, gate clamp [*, 7],
// up clamp [-7, 7], SwiGLU alpha=1.702 and beta=1, then W2 bias.  The W13
// activation is rounded to fp16 before being quantized to E4M3 with UE8M0
// scales per K32 group, matching the GPT-OSS static fallback's intermediate.
#pragma once

#include "../core.cuh"
#include <cuda_fp16.h>

namespace static_mk {

// z_q's layout (as tasks/sum_quant_send.cuh's): [T][L] e4m3, then the scale chunks [L / 128][SF_CHUNK]
__host__ __device__ constexpr size_t gpt_oss_zq_bytes(int L) {
  return (size_t)T * L + (size_t)(L / 128) * SF_CHUNK;
}

// The node's slots and the step's routing table in shared memory (tasks/moe_experts.cuh's ExpertSlots, its own copy:
// this task is built for 8 / 16 / 32 / 64 token rows, moe_experts for 8)
template <int HQ_,
          int HSF_,
          int CNT_,
          int W13_,
          int W13X2_,
          int W13SF_,
          int W13SFX2_,
          int W2_,
          int W2X2_,
          int W2SF_,
          int W2SFX2_,
          int ZQ_,
          int ZQ_KT_,
          int ZQ_SF_,
          int HQ_KT_,
          int HQ_SF_,
          size_t ZOFF_,
          int NE_,
          int K_,
          int LAT_,
          int IR_>
struct GptOssExpertSlots {
  static constexpr int HQ = HQ_, HSF = HSF_, CNT = CNT_, W2NEXT = CNT_ + 32,
                       CHQ = CNT_ + 64;
  static constexpr int W13 = W13_, W13X2 = W13X2_, W13SF = W13SF_,
                       W13SFX2 = W13SFX2_, W2 = W2_, W2X2 = W2X2_, W2SF = W2SF_,
                       W2SFX2 = W2SFX2_;
  static constexpr int ZQ = ZQ_, ZQ_KT = ZQ_KT_, ZQ_SF = ZQ_SF_, HQ_KT = HQ_KT_,
                       HQ_SF = HQ_SF_;
  static constexpr size_t ZOFF = ZOFF_;
  static constexpr int NE = NE_, K = K_, LAT = LAT_, IR = IR_;
  static constexpr int NPAIR = T * K; // routing pairs of a step
  static constexpr int NSLOT =
      T * K; // expert slots: at most every pair its own expert
  static constexpr int KT_LAT = LAT / 128; // K tiles of z_q (W13's K)
  static constexpr int MT13 =
      IR /
      64; // W13 items per expert: 64 features each (64 gate rows + 64 up rows)
  static constexpr int OT2 = LAT / 128; // W2 output tiles per expert
  static constexpr int KT2 = IR / 128;  // W2 K tiles
  static_assert(LAT % 128 == 0 && IR % 128 == 0,
                "gpt_oss_moe_experts: whole 128-wide tiles");
  static_assert(NE % 32 == 0 && NE <= 1024,
                "gpt_oss_moe_experts: build_table's 8 warps x 128 experts");
  // the routing table of this step, built on every SM by build_table (shared
  // memory, one per node)
  static __device__ __forceinline__ int *cnt_e() {
    __shared__ int a[NE];
    return a;
  } // per expert: > 0 if it has tokens, then its slot (build_table)
  static __device__ __forceinline__ int *sel() {
    __shared__ int a[NPAIR];
    return a;
  } // pair (t, k) -> expert
  static __device__ __forceinline__ float *wsel() {
    __shared__ float a[NPAIR];
    return a;
  } // pair (t, k) -> weight
  static __device__ __forceinline__ int *eid() {
    __shared__ int a[NSLOT];
    return a;
  } // per slot: expert id
  static __device__ __forceinline__ int *ntok() {
    __shared__ int a[NSLOT];
    return a;
  } // per slot: token count
  // the pairs grouped by slot (build_table): slot s's are entries start()[s]
  // .. + ntok()[s] - 1 of tok() (token), wt() (weight) and kk() (k: the
  // expert's place in the token's K)
  static __device__ __forceinline__ int *start() {
    __shared__ int a[NSLOT];
    return a;
  } // per slot: its first entry
  static __device__ __forceinline__ int *fill() {
    __shared__ int a[NSLOT];
    return a;
  } // per slot: entries placed so far (build_table)
  static __device__ __forceinline__ int *tok() {
    __shared__ int a[NPAIR];
    return a;
  } // per entry: token
  static __device__ __forceinline__ float *wt() {
    __shared__ float a[NPAIR];
    return a;
  } // per entry: weight
  static __device__ __forceinline__ unsigned char *kk() {
    __shared__ unsigned char a[NPAIR];
    return a;
  } // per entry: k
};

// the step's routing table in shared memory (tasks/moe_experts.cuh build_table, this task's copy)
template <class RES, bool TOKEN_ORDER = false>
__device__ __forceinline__ void
    gpt_oss_build_table(long long *st = nullptr, unsigned long long *tmask = nullptr) {
  constexpr int NE = RES::NE, K = RES::K, NPAIR = RES::NPAIR,
                NSLOT = RES::NSLOT;
  int *const cntE_s = RES::cnt_e(), *const sel_ss = RES::sel(),
             *const eid_s = RES::eid(), *const ntok_s = RES::ntok(),
             *const tok_s = RES::tok(), *const start_s = RES::start(),
             *const fill_s = RES::fill();
  float *const wsel_ss = RES::wsel(), *const w_s = RES::wt();
  unsigned char *const kk_s = RES::kk();
  int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  __syncthreads();
  if (st && threadIdx.x == 0) {
    st[0] = gtime();
  }
  // warp w looks at experts [128 w, 128 w + 128): four 32-expert blocks b, one
  // bit per lane
  int cnt_q[4];
  uint32_t m_q[4];
#pragma unroll
  for (int q = 0; q < 4; q++) {
    int const b = warp * 4 + q;
    bool const live = (b < NE / 32) && cntE_s[b * 32 + lane] > 0;
    m_q[q] = __ballot_sync(0xffffffffu, live);
    cnt_q[q] = __popc(m_q[q]);
  }
  if (lane == 0) {
    s_ints[16 + warp] = cnt_q[0] + cnt_q[1] + cnt_q[2] + cnt_q[3];
  }
  __syncthreads();
  if (st && threadIdx.x == 0) {
    st[1] = gtime();
  }
  int wbase = 0;
  for (int w_ = 0; w_ < warp; w_++) {
    wbase += s_ints[16 + w_];
  }
  int n_live = 0;
  for (int w_ = 0; w_ < 8; w_++) {
    n_live += s_ints[16 + w_];
  }
  {
    int run = wbase;
#pragma unroll
    for (int q = 0; q < 4; q++) {
      int const b = warp * 4 + q;
      if (b < NE / 32) {
        if (cntE_s[b * 32 + lane] > 0) {
          int const slot = run + __popc(m_q[q] & ((1u << lane) - 1u));
          eid_s[slot] = b * 32 + lane;
          ntok_s[slot] = 0;
          cntE_s[b * 32 + lane] = slot; // from here on: the expert's slot
        }
        run += cnt_q[q];
      }
    }
  }
  if (threadIdx.x == 0) {
    s_ints[1] = n_live;
  }
  __syncthreads();
  if (st && threadIdx.x == 0) {
    st[2] = gtime();
  }
  // 1. each pair's slot (kept in sel_ss: the expert id is not needed any
  // more), and the slots' token counts
  for (int i = threadIdx.x; i < NPAIR; i += 256) {
    int const slot = cntE_s[sel_ss[i]];
    sel_ss[i] = slot;
    atomicAdd(&ntok_s[slot], 1);
  }
  __syncthreads();
  // 2. start_s = the exclusive prefix sum of the counts (a block scan: PER
  // slots per thread, a warp scan of the thread sums, the warp sums in s_ints
  // [24, 32))
  {
    constexpr int PER = (NSLOT + 255) / 256;
    int mine[PER], tot = 0;
#pragma unroll
    for (int q = 0; q < PER; q++) {
      int const i = threadIdx.x * PER + q;
      mine[q] = i < n_live ? ntok_s[i] : 0;
      tot += mine[q];
    }
    int inc = tot;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int const u = __shfl_up_sync(0xffffffffu, inc, o);
      if (lane >= o) {
        inc += u;
      }
    }
    if (lane == 31) {
      s_ints[24 + warp] = inc;
    }
    __syncthreads();
    int run = inc - tot;
    for (int w_ = 0; w_ < warp; w_++) {
      run += s_ints[24 + w_];
    }
#pragma unroll
    for (int q = 0; q < PER; q++) {
      int const i = threadIdx.x * PER + q;
      if (i < n_live) {
        start_s[i] = run;
        fill_s[i] = 0;
        if constexpr (TOKEN_ORDER) {
          tmask[i] = 0ull;
        }
      }
      run += mine[q];
    }
  }
  __syncthreads();
  if constexpr (TOKEN_ORDER) {
    // 3. the pairs into their slots' entries in token order: the tokens' bits
    // (bit t & 31 of the slot's 32-bit word t >> 5), then a pair's place = the
    // slot's tokens below its token
    static_assert(!TOKEN_ORDER || T <= 64, "build_table: a slot's tokens in "
                                           "one 64-bit mask");
    for (int i = threadIdx.x; i < NPAIR; i += 256) {
      int const t = i / K;
      uint32_t const a = (uint32_t)__cvta_generic_to_shared(
          reinterpret_cast<unsigned int *>(tmask) + 2 * sel_ss[i] + (t >> 5));
      asm volatile("red.shared.or.b32 [%0], %1;" ::"r"(a), "r"(1u << (t & 31))
                   : "memory");
    }
    __syncthreads();
    for (int i = threadIdx.x; i < NPAIR; i += 256) {
      int const slot = sel_ss[i], t = i / K;
      int const pos_ =
          start_s[slot] + __popcll(tmask[slot] & ((1ull << t) - 1ull));
      tok_s[pos_] = t;
      w_s[pos_] = wsel_ss[i];
      kk_s[pos_] = (unsigned char)(i % K);
    }
  } else {
    // 3. the pairs into their slots' entries (a position by a shared atomic)
    for (int i = threadIdx.x; i < NPAIR; i += 256) {
      int const slot = sel_ss[i],
                pos_ = start_s[slot] + atomicAdd(&fill_s[slot], 1);
      tok_s[pos_] = i / K;
      w_s[pos_] = wsel_ss[i];
      // k: the pair's place in the token's K (its R row)
      kk_s[pos_] = (unsigned char)(i % K);
    }
  }
  __syncthreads();
}

template <class RES>
__device__ __forceinline__ void gpt_oss_wait_z_landed(G const &g) {
  constexpr int NZV = (int)(gpt_oss_zq_bytes(RES::LAT) / 16), PER = (NZV + 255) / 256;
  bool ok[PER];
  bool all;
#pragma unroll
  for (int q = 0; q < PER; q++) {
    ok[q] = (threadIdx.x + 256 * q) >= NZV;
  }
  do {
    uint4 u[PER];
#pragma unroll
    for (int q = 0; q < PER; q++) {
      if (!ok[q]) {
        u[q] = ld16_relaxed(g.rv + RES::ZOFF +
                            (size_t)(threadIdx.x + 256 * q) * 16 + rg_set());
      }
    }
    all = true;
#pragma unroll
    for (int q = 0; q < PER; q++) {
      if (!ok[q]) {
        ok[q] = valid16(u[q]);
      }
      all = all && ok[q];
    }
  } while (!all);
}



// one TMEM column of this warp's 32 lanes (tcgen05.ld 32x32b.x1), waited for
__device__ __forceinline__ float tmem_col(uint32_t addr) {
  uint32_t r;
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];" : "=r"(r) : "r"(addr) : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  return __uint_as_float(r);
}

template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class ZQ,
          class ROUTING>
using GptOssExpertSlotsOf =
    GptOssExpertSlots<slot_at<BUF_SLOTS, 0>(), // h_q: [slot, T, PAD] E4M3
                slot_at<BUF_SLOTS, 1>(), // h_q scales: [slot, KT2, 512]
                SELF::counter,
                slot_at<MAP_SLOTS, 0>(),
                slot_at<MAP_SLOTS, 1>(),
                slot_at<MAP_SLOTS, 2>(),
                slot_at<MAP_SLOTS, 3>(),
                slot_at<MAP_SLOTS, 4>(),
                slot_at<MAP_SLOTS, 5>(),
                slot_at<MAP_SLOTS, 6>(),
                slot_at<MAP_SLOTS, 7>(),
                slot_at<MAP_SLOTS, 8>(),
                slot_at<MAP_SLOTS, 9>(),
                slot_at<MAP_SLOTS, 10>(),
                slot_at<MAP_SLOTS, 11>(),
                slot_at<MAP_SLOTS, 12>(),
                exchange_offset[ZQ::buf],
                ROUTING::v[1], // E from gpt_oss_gate params {H,E,K,eps}
                ROUTING::v[2], // K
                PARAMS::v[1],  // padded hidden width / W13 K
                PARAMS::v[1]>; // padded intermediate width


// S1 streaming ring: stage = [2 x 16 KB weight pieces | 2 x T*128 act | 2 weight-scale chunks | 2 h_q-scale chunks]
constexpr int S1_HX = T >= 32 ? T / 2 : T;
constexpr int S6_MT13L = 45;   // live W13 tiles an expert (46 in the bank; tile 45 is padding)
constexpr int S1_NS = T <= 32 ? 5 : 4, S1_QD = 4, S1_TAKE_AT = 6;
constexpr int S1_ACT = 32768, S1_WSF = S1_ACT + 2 * T * 128, S1_ASF = S1_WSF + 2 * SF_CHUNK,
              S1_STB = ((S1_ASF + 2 * SF_CHUNK + 1023) / 1024) * 1024;
constexpr int S1_ACC = S1_NS * S1_STB, S1_BAR = S1_ACC + 64 * S1_HX * 4;
// TMEM columns: 4 accumulators of T at T a, z_q's 23 scale chunks at S1_TCZ, the ring's weight / h_q scales
constexpr int S1_TCZ = 4 * T > 72 ? 4 * T : 72, S1_TCW = ((S1_TCZ + 4 * 23 + 7) / 8) * 8;
constexpr int S1_SMEM = S1_BAR + 8 * (2 * S1_NS + 2 * S1_QD + 8);
static_assert(S1_TCW + 16 * S1_NS <= 512, "S1 scale columns fit TMEM");
#define S1_FULL(i) (L.base + S1_BAR + 8 * (i))
#define S1_EMPTY(i) (L.base + S1_BAR + 8 * (S1_NS + (i)))
#define S1_QFULL(i) (L.base + S1_BAR + 8 * (2 * S1_NS + (i)))
#define S1_QEMPTY(i) (L.base + S1_BAR + 8 * (2 * S1_NS + S1_QD + (i)))
#define S1_AFULL(i) (L.base + S1_BAR + 8 * (2 * S1_NS + 2 * S1_QD + (i)))
#define S1_AEMPTY(i) (L.base + S1_BAR + 8 * (2 * S1_NS + 2 * S1_QD + 4 + (i)))

namespace gpt_oss_moe_detail {

// Every W13 item covers 64 gate rows and the matching 64 up rows.  The input
// map's piece index is expert-major, then (paired 64-row tile, K128 tile).
template <class RES>
__device__ __forceinline__ TileJob
    w13_job(Maps const &maps, int expert, int tile, int zq_map, int zqkt_map) {
  TileJob j{};
  j.kind = 1;
  j.natoms = RES::KT_LAT;
  j.nst = (RES::KT_LAT + 1) / 2;
  j.k0 = 0;
  j.wmap = &maps.m[RES::W13];
  j.sfmap = &maps.m[RES::W13SF];
  j.wmap2 = &maps.m[RES::W13X2];
  j.sfmap2 = &maps.m[RES::W13SFX2];
  j.amap = &maps.m[zq_map];
  j.amap2 = &maps.m[zqkt_map];
  j.tile0 = j.chunk0 = expert * (RES::MT13 * RES::KT_LAT) + tile * RES::KT_LAT;
  return j;
}

template <class RES>
__device__ __forceinline__ void
    route_table(int const *routing, float const *topk_w, int tokens) {
  int *const cnt_e = RES::cnt_e();
  int *const sel = RES::sel();
  float *const wsel = RES::wsel();
  for (int e = threadIdx.x; e < RES::NE; e += 256) {
    cnt_e[e] = 0;
  }
  __syncthreads();

  // One thread owns each expert; selected (token, rank) pairs are unique
  // under the router contract. Initialize defaults before the parallel scan.
  for (int i = threadIdx.x; i < RES::NPAIR; i += 256) {
    sel[i] = 0;
    wsel[i] = 0.f;
  }
  __syncthreads();
  // routing [E][T] scanned by all threads with 16-byte loads, all issued before any use (T 64: 8 a thread); the
  // (token, rank) pairs are unique (router contract), so the table equals the per-expert scan's
  {
    constexpr int NV = RES::NE * T / 4, PER = (NV + 255) / 256;
    static_assert((RES::NE * T) % 4 == 0, "routing rows pack into int4");
    int4 v[PER];
#pragma unroll
    for (int p = 0; p < PER; p++) {
      int const j4 = threadIdx.x + p * 256;
      v[p] = j4 < NV ? reinterpret_cast<int4 const *>(routing)[j4] : make_int4(0, 0, 0, 0);
    }
#pragma unroll
    for (int p = 0; p < PER; p++) {
      int const r4[4] = {v[p].x, v[p].y, v[p].z, v[p].w};
#pragma unroll
      for (int q = 0; q < 4; q++) {
        int const rank = r4[q];
        if (rank >= 1 && rank <= RES::K) {
          int const j = (threadIdx.x + p * 256) * 4 + q, e = j / T, t = j - e * T, i = t * RES::K + rank - 1;
          sel[i] = e;
          wsel[i] = topk_w[i];
          cnt_e[e] = 1;   // every writer stores 1
        }
      }
    }
  }
  __syncthreads();
  gpt_oss_build_table<RES>();
}

} // namespace gpt_oss_moe_detail

// GPT-OSS task: wait for packed h2, build the route table from rank-coded
// routing, run W13 and W2 from one CTA per SM, then write the final residual
// result to the explicit model tensor slot.
template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class ZQ,
          class ROUTING,
          class... REST>
__device__ __forceinline__ void run_gpt_oss_moe_experts(Maps const &maps,
                                                        G const &g,
                                                        KernelLocals &L,
                                                        StaticTask const &) {
  constexpr int H = PARAMS::v[0], PAD = PARAMS::v[1];
  constexpr int HQ = slot_at<BUF_SLOTS, 0>(), HSF = slot_at<BUF_SLOTS, 1>(),
                PARTIAL = slot_at<BUF_SLOTS, 2>(),
                ROUTE = slot_at<BUF_SLOTS, 3>(),
                TOPK_W = slot_at<BUF_SLOTS, 4>(), X1 = slot_at<BUF_SLOTS, 5>(),
                B13 = slot_at<BUF_SLOTS, 6>(), B2 = slot_at<BUF_SLOTS, 7>(),
                OUT = slot_at<BUF_SLOTS, 8>();
  using RES =
      GptOssExpertSlotsOf<SELF, PARAMS, BUF_SLOTS, MAP_SLOTS, ZQ, ROUTING>;
  static_assert(H == 2880 && PAD == 2944 && RES::LAT == PAD && RES::IR == PAD,
                "gpt_oss_moe_experts: GPT-OSS-120B uses H=2880, PAD=2944");
  static_assert(
      (T == 8 || T == 16 || T == 32 || T == 64) && RES::K == 4 && RES::NE == 128,
      "gpt_oss_moe_experts: T = 8 / 16 / 32 / 64, K = 4, E = 128");
  static_assert(RES::MT13 == 46 && RES::KT_LAT == 23 && RES::KT2 == 23 &&
                    RES::OT2 == 23,
                "gpt_oss_moe_experts: expected 46 paired W13 tiles and 23 "
                "K/output tiles");
  static_assert(
      SELF::counter >= 0 && ROUTE >= 0 && ZQ::buf >= 0 && HQ >= 0 && HSF >= 0 &&
          PARTIAL >= 0 && TOPK_W >= 0 && X1 >= 0 && B13 >= 0 && B2 >= 0 &&
          OUT >= 0,
      "gpt_oss_moe_experts: missing node counter or input/scratch slots");
  static_assert(
      exchange_bytes[ZQ::buf] == gpt_oss_zq_bytes(PAD),
      "gpt_oss_moe_experts: ZQ must be the packed E4M3/UE8M0 exchange bank");

  int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int const tokens = T;
  int const *routing = buf_at<int const>(g, ROUTE);
  float const *topk_w = buf_at<float const>(g, TOPK_W);
  __nv_bfloat16 const *x1 = buf_at<__nv_bfloat16 const>(g, X1);
  __nv_bfloat16 const *b13 = buf_at<__nv_bfloat16 const>(g, B13);
  __nv_bfloat16 const *b2 = buf_at<__nv_bfloat16 const>(g, B2);
  __nv_bfloat16 *output = buf_at<__nv_bfloat16>(g, OUT);
  uint8_t *hq = buf_at<uint8_t>(g, HQ);
  uint8_t *hsf = buf_at<uint8_t>(g, HSF);
  float *partials = buf_at<float>(g, PARTIAL);
  int *const eid = RES::eid(), *const ntok = RES::ntok(),
             *const tok = RES::tok(), *const start = RES::start();
  unsigned char *const kk = RES::kk();
  float *acc_s = reinterpret_cast<float *>(rt_sm() + RING_BYTES);

  // The exchange producer uses 0xFF prefill and writes each 16-byte piece;
  // waiting for the pieces also covers its packed per-token scale chunks.
  __syncthreads();
  for (int e = threadIdx.x; e < RES::NE; e += 256) {
    RES::cnt_e()[e] = 0;
  }
  // z_q from gpt_oss_gate itself (its z_q mode, the routing's node): its
  // counter, waited on below, covers every byte; from gpt_oss_mxfp8_quant: its
  // pieces, polled
  constexpr bool ZQ_FROM_GATE =
      ZQ::counter >= 0 && ZQ::counter == ROUTING::counter;
  if constexpr (!ZQ_FROM_GATE) {
    gpt_oss_wait_z_landed<RES>(g);
    asm volatile("fence.proxy.async.global;" ::: "memory");
  }
  if constexpr (ROUTING::counter >= 0) {
    if (threadIdx.x == 0) {
      cnt_wait(cnt_now(g) + ROUTING::counter,
               ROUTING::x * ROUTING::y * ROUTING::z);
    }
    __syncthreads();
    if constexpr (ZQ_FROM_GATE) { // the gate's stores, before this SM's TMA reads
      asm volatile("fence.proxy.async.global;" ::: "memory");
    }
  }
  static_assert(!ZQ_FROM_GATE || ROUTING::counter >= 0, "");

  // Stage the input's per-K128 scale chunks once in the free TMEM columns.
  // The map pair is set 0/set 1, just like the input activation maps.
  if (threadIdx.x == 0) {
    ring_reinit(true);
    mbar_expect(rt.misc0, RES::KT_LAT * SF_CHUNK);
    tma3(&maps.m[RES::ZQ_SF + dbuf_par],
         rt.misc0,
         L.base + OFF_W,
         0,
         0,
         0,
         EVICT_LAST);
  }
  __syncthreads();
  mbar_wait(rt.misc0, 0);
  fence_after();
  if (warp == 1 && lane == 0) {
    for (int kt = 0; kt < RES::KT_LAT; ++kt) {
      cp_sf(L.tb + S1_TCZ + 4 * kt, L.base + OFF_W + kt * SF_CHUNK);
    }
    tc_commit(rt.misc0 + 16);
  }
  mbar_wait(rt.misc0 + 16, 0);
  fence_after();
  __syncthreads();

  gpt_oss_moe_detail::route_table<RES>(routing, topk_w, tokens);
  int const n_live = s_ints[1], n13 = n_live * S6_MT13L;
  if (threadIdx.x == 0) {
    L.gl = L.gi0 = L.gi1 = L.wt = 0;
  }
  __syncthreads();
  {
    // ---- S1 streaming: one queue (W13 items, then W2 items), a loader that keeps the ring full across items, one
    // MMA issuer, the epilogue decoupled through a shared-memory entry queue (QD) and 4 TMEM accumulators ----
    constexpr int NS = S1_NS, QD = S1_QD, MT13 = RES::MT13, OT2 = RES::OT2, KT = RES::KT_LAT, KT2 = RES::KT2;
    static_assert(KT == KT2, "W13 K tiles == W2 K tiles (GPT-OSS: 23)");
    constexpr int NSTI = (KT + 1) / 2;   // ring stages an item (two K tiles a stage)
    int const n2 = n_live * OT2, ntot = n13 + n2;
    uint32_t const base = L.base;
    __shared__ int qent[S1_QD];
    float *const accs = reinterpret_cast<float *>(rt_sm() + S1_ACC);
    if (threadIdx.x == 0) {
      for (int i = 0; i < NS; i++) {
        mbar_init(S1_FULL(i), 1);
        mbar_init(S1_EMPTY(i), 1);
      }
      for (int i = 0; i < QD; i++) {
        mbar_init(S1_QFULL(i), 1);
        mbar_init(S1_QEMPTY(i), 2);
      }
      for (int i = 0; i < 4; i++) {
        mbar_init(S1_AFULL(i), 1);
        mbar_init(S1_AEMPTY(i), 128);
      }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == 0) {
      if (lane == 0) {   // loader: claim, publish, arm the item's stages
        int gs = 0, chk = -1, nmine13 = 0, nmine2 = 0;
        uint32_t idx = atom_inc_lane0(cnt_now(g) + RES::W2NEXT);
        for (int n = 0;; n++) {
          int const it = (int)idx, qp = n % QD;
          if (n >= QD) {
            mbar_wait(S1_QEMPTY(qp), ((n / QD) - 1) & 1);
          }
          qent[qp] = it < ntot ? it : -1;
          mbar_arrive(S1_QFULL(qp));
          if (it >= ntot) {
            break;
          }
          bool const w13 = it < n13;
          int slot, t0;
          if (w13) {
            slot = it / S6_MT13L;
            t0 = (eid[slot] * MT13 + it % S6_MT13L) * KT;
            ++nmine13;
          } else {
            int const q = it - n13;
            slot = q / OT2;
            t0 = (eid[slot] * OT2 + q % OT2) * KT2;
            ++nmine2;
          }
          for (int s = 0; s < NSTI; s++, gs++) {
            if (s == S1_TAKE_AT) {
              idx = atom_inc_lane0(cnt_now(g) + RES::W2NEXT);   // the next item, claimed mid-item
            }
            int const st = gs % NS, na = (KT - 2 * s < 2) ? KT - 2 * s : 2;
            if (gs >= NS) {
              mbar_wait(S1_EMPTY(st), ((gs / NS) - 1) & 1);
            }
            uint32_t const full = S1_FULL(st), dst = base + st * S1_STB;
            if (w13) {
              mbar_expect(full, na * (8192 + SF_CHUNK + T * 128));
              if (na == 2) {
                tma3(&maps.m[RES::W13X2], full, dst, 0, 0, t0 + 2 * s, EVICT_FIRST);
                tma3(&maps.m[RES::W13SFX2], full, dst + S1_WSF, 0, 0, t0 + 2 * s, EVICT_FIRST);
                tma3(&maps.m[RES::ZQ_KT + dbuf_par], full, dst + S1_ACT, 0, 0, 2 * s, EVICT_LAST);
              } else {
                tma3(&maps.m[RES::W13], full, dst, 0, 0, t0 + 2 * s, EVICT_FIRST);
                tma3(&maps.m[RES::W13SF], full, dst + S1_WSF, 0, 0, t0 + 2 * s, EVICT_FIRST);
                tma2(&maps.m[RES::ZQ + dbuf_par], full, dst + S1_ACT, (2 * s) * 128, 0, EVICT_LAST);
              }
            } else {
              mbar_expect(full, na * (8192 + SF_CHUNK + T * 128 + SF_CHUNK));
              if (na == 2) {
                tma3(&maps.m[RES::W2X2], full, dst, 0, 0, t0 + 2 * s, EVICT_FIRST);
                tma3(&maps.m[RES::W2SFX2], full, dst + S1_WSF, 0, 0, t0 + 2 * s, EVICT_FIRST);
              } else {
                tma3(&maps.m[RES::W2], full, dst, 0, 0, t0 + 2 * s, EVICT_FIRST);
                tma3(&maps.m[RES::W2SF], full, dst + S1_WSF, 0, 0, t0 + 2 * s, EVICT_FIRST);
              }
              if (slot != chk) {   // the slot's W13 items wrote its h_q (acquire, then async-proxy reads)
                cnt_wait(cnt_now(g) + RES::CHQ + slot, S6_MT13L);
                asm volatile("fence.proxy.async.global;" ::: "memory");
                chk = slot;
              }
              for (int i = 0; i < na; i++) {
                tma3(&maps.m[RES::HQ_KT], full, dst + S1_ACT + i * (T * 128), 0, slot * T, 2 * s + i, EVICT_LAST);
                tma3(&maps.m[RES::HQ_SF], full, dst + S1_ASF + i * SF_CHUNK, 0, 0, slot * KT2 + 2 * s + i,
                     EVICT_LAST);
              }
            }
          }
        }
      }
    } else if (warp == 1) {   // MMA issuer: the whole warp runs the loop, one elected lane issues
      int gs = 0;
      for (int n = 0;; n++) {
        int const qp = n % QD;
        mbar_wait(S1_QFULL(qp), (n / QD) & 1);
        int const it = qent[qp];
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(S1_QEMPTY(qp));
        }
        if (it < 0) {
          break;
        }
        bool const w13 = it < n13;
        int const a = n & 3;
        if (n >= 4) {
          mbar_wait(S1_AEMPTY(a), ((n >> 2) - 1) & 1);
        }
        fence_after();
        uint32_t const acc = L.tb + T * a;
        for (int s = 0; s < NSTI; s++, gs++) {
          int const st = gs % NS, na = (KT - 2 * s < 2) ? KT - 2 * s : 2;
          mbar_wait(S1_FULL(st), (gs / NS) & 1);
          fence_after();
          bool const one = issuer_lane<true>();
          if (one) {
            uint32_t const dst = base + st * S1_STB;
            for (int i = 0; i < na; i++) {
              int const kt = 2 * s + i;
              uint32_t const sfa = L.tb + S1_TCW + 16 * st + 4 * i;
              cp_sf(sfa, dst + S1_WSF + i * SF_CHUNK);
              uint32_t sfb = L.tb + S1_TCZ + 4 * kt;
              if (!w13) {
                sfb = sfa + 8;
                cp_sf(sfb, dst + S1_ASF + i * SF_CHUNK);
              }
              uint64_t const dw = mkdesc(dst + i * 16384), dh = mkdesc(dst + S1_ACT + i * (T * 128));
              mma_mx(acc, dw, dh, idesc_mx(0), kt == 0 ? 0u : 1u, sfa, sfb);
              mma_mx(acc, dw + 2, dh + 2, idesc_mx(1), 1u, sfa, sfb);
              mma_mx(acc, dw + 4, dh + 4, idesc_mx(2), 1u, sfa, sfb);
              mma_mx(acc, dw + 6, dh + 6, idesc_mx(3), 1u, sfa, sfb);
            }
            tc_commit(S1_EMPTY(st));
          }
          __syncwarp();
        }
        if (issuer_lane<true>()) {
          tc_commit(S1_AFULL(a));
        }
        __syncwarp();
      }
    } else if (warp >= 2 && warp <= 5) {   // epilogue: 128 threads, one TMEM lane (row) each
      int const row = (warp & 3) * 32 + lane;
      for (int n = 0;; n++) {
        int const qp = n % QD;
        mbar_wait(S1_QFULL(qp), (n / QD) & 1);
        int const it = qent[qp];
        asm volatile("bar.sync 1, 128;" ::: "memory");
        if (threadIdx.x == 64) {
          mbar_arrive(S1_QEMPTY(qp));
        }
        if (it < 0) {
          break;
        }
        int const a = n & 3;
        uint32_t const acol = L.tb + T * a + ((uint32_t)((warp & 3) * 32) << 16);
        mbar_wait(S1_AFULL(a), (n >> 2) & 1);
        fence_after();
        if (it < n13) {
          int const slot = it / S6_MT13L, mt = it % S6_MT13L, expert = eid[slot];
          int const nt = ntok[slot], s0 = start[slot];
          int const f = mt * 64 + (row & 63);
          int const ebase = expert * 2 * PAD;
          float const bg = f < H ? __bfloat162float(b13[ebase + f]) : 0.f;
          float const bu = f < H ? __bfloat162float(b13[ebase + PAD + f]) : 0.f;
          int const kt = f >> 7, k32 = (f >> 5) & 3;
#pragma unroll 1
          for (int h = 0; h < T / S1_HX; ++h) {   // the tokens in halves of S1_HX (the up rows' exchange buffer)
            if (row >= 64) {   // the up rows of the slot's tokens in this half, one TMEM column each
              for (int i = 0; i < nt; ++i) {
                int const t = tok[s0 + i];
                if (t / S1_HX == h) {
                  accs[(row - 64) * S1_HX + t - h * S1_HX] = tmem_col(acol + t);
                }
              }
            }
            asm volatile("bar.sync 1, 128;" ::: "memory");
            if (row < 64) {
              for (int i = 0; i < nt; ++i) {
                int const t = tok[s0 + i];
                if (t / S1_HX != h) {
                  continue;
                }
                float const gate = fminf(tmem_col(acol + t) + bg, 7.0f);
                float const up = fminf(fmaxf(accs[row * S1_HX + t - h * S1_HX] + bu, -7.0f), 7.0f);
                float const hidden =
                    __half2float(__float2half_rn((up + 1.0f) * gate / (1.0f + __expf(-1.702f * gate))));
                float amax = fabsf(hidden);
#pragma unroll
                for (int d = 16; d > 0; d >>= 1) {
                  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
                }
                int ex = ceil_log2_bits(fmaxf(amax, 1.0e-30f) * (1.0f / 448.0f));
                ex = ex < -127 ? -127 : (ex > 127 ? 127 : ex);
                float const inv = __uint_as_float((uint32_t)(127 - ex) << 23);
                hq[((size_t)slot * T + t) * PAD + f] = cvt_e4m3_nv(hidden * inv);
                if (lane == 0) {   // TCGEN05 scale chunk: token t in lane t % 32, word t / 32
                  hsf[((size_t)slot * RES::KT2 + kt) * SF_CHUNK + (t & 31) * 16 + (t >> 5) * 4 + k32] =
                      (uint8_t)(ex + 127);
                }
                if (mt == S6_MT13L - 1) {   // the padding tile's row f + 64 (hidden 0, amax 0), as its own epilogue
                  static_assert(S6_MT13L * 64 == H && (S6_MT13L + 1) * 64 == PAD, "tile 45 is exactly the padding");
                  hq[((size_t)slot * T + t) * PAD + f + 64] = cvt_e4m3_nv(0.0f);
                  if (lane == 0) {
                    int ez = ceil_log2_bits(1.0e-30f * (1.0f / 448.0f));
                    ez = ez < -127 ? -127 : (ez > 127 ? 127 : ez);
                    hsf[((size_t)slot * RES::KT2 + kt) * SF_CHUNK + (t & 31) * 16 + (t >> 5) * 4 + k32 + 2] =
                        (uint8_t)(ez + 127);
                  }
                }
              }
            }
            if (h + 1 < T / S1_HX) {
              asm volatile("bar.sync 1, 128;" ::: "memory");   // the gate rows are done with this half's buffer
            }
          }
          fence_before();
          mbar_arrive(S1_AEMPTY(a));
          asm volatile("fence.proxy.async.global;" ::: "memory");
          __threadfence();
          asm volatile("bar.sync 1, 128;" ::: "memory");
          if (threadIdx.x == 64) {
            cnt_add(cnt_now(g) + RES::CHQ + slot, 1);   // this item's h_q rows are published
          }
        } else {
          int const q = it - n13, slot = q / OT2, ot = q % OT2, expert = eid[slot];
          int const nt = ntok[slot];
          for (int i = start[slot]; i < start[slot] + nt; ++i) {
            int const t = tok[i];
            float const vt = tmem_col(acol + t);
            int const col = ot * 128 + row;
            if (col < H) {
              partials[((size_t)t * RES::K + kk[i]) * H + col] = vt + __bfloat162float(b2[(size_t)expert * PAD + col]);
            }
          }
          fence_before();
          mbar_arrive(S1_AEMPTY(a));
        }
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    cnt_add(cnt_now(g) + SELF::counter + 2, 1);
  }
  cnt_wait(cnt_now(g) + SELF::counter + 2, NSM);
  __syncthreads();

  // Deterministic k-order accumulation mirrors the existing allreduce_send
  // contract and writes each output vector once, including the residual.
  size_t const elements = (size_t)T * H;
  for (size_t i = (size_t)L.sm_id * 256 + threadIdx.x; i < elements;
       i += (size_t)NSM * 256) {
    int const t = (int)(i / H), c = (int)(i - (size_t)t * H);
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < RES::K; ++k) {
      sum += RES::wsel()[t * RES::K + k] *
             partials[((size_t)t * RES::K + k) * H + c];
    }
    output[i] = __float2bfloat16(__bfloat162float(x1[i]) + sum);
  }
  __syncthreads();
  L.ring_relaid = true;
  if (threadIdx.x == 0) {
    cnt_add(cnt_now(g) + SELF::counter, 1);
  }
}

template <class SELF,
          class PARAMS,
          class BUF_SLOTS,
          class MAP_SLOTS,
          class ZQ,
          class ROUTING,
          class... REST>
constexpr int smem_gpt_oss_moe_experts() {
  return S1_SMEM > RING_BYTES + 128 * T * 4 ? S1_SMEM : RING_BYTES + 128 * T * 4;
}

} // namespace static_mk

// this task's private macros end here (other tasks of the layer are included after it)
#undef S1_AEMPTY
#undef S1_AFULL
#undef S1_EMPTY
#undef S1_FULL
#undef S1_QEMPTY
#undef S1_QFULL


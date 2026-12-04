#pragma once

#include "mirage/persistent_kernel/serving_config.h"
#include <climits>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <curand_kernel.h>
#include <limits>
#include <type_traits>

namespace mirage {
namespace serving {

enum class SamplePhase { PREPARE, SCORE, SAMPLE };

struct SamplingWorkspace {
  __device__ SamplingWorkspace(char *buffer, int padded_vocab, int slot) {
    auto *base = reinterpret_cast<unsigned *>(
        buffer + size_t(slot) * sampling_buffer_bytes(padded_vocab));
    greedy_max = reinterpret_cast<unsigned long long *>(base);
    scores = reinterpret_cast<float *>(base + 4);
    int tiles = (padded_vocab + SAMPLING_TILE - 1) / SAMPLING_TILE;
    tile_max = scores + padded_vocab;
    tile_mass = tile_max + tiles;
    tile_cdf = tile_mass + tiles;
    corrected = reinterpret_cast<uint32_t *>(tile_cdf + tiles);
  }
  unsigned long long *greedy_max;
  float *scores, *tile_max, *tile_mass, *tile_cdf;
  uint32_t *corrected;
};

struct TokenMaximum {
  __device__ unsigned long long operator()(unsigned long long a,
                                           unsigned long long b) const {
    return max(a, b);
  }
};

__device__ inline uint32_t score_key(float f) {
  uint32_t bits = __float_as_uint(f);
  bits = (bits == 0x80000000u) ? 0u : bits;
  uint32_t mask = -int32_t(bits >> 31) | 0x80000000u;
  return bits ^ mask;
}

__device__ inline float score_from_key(unsigned key) {
  return __uint_as_float(key & 0x80000000u ? key ^ 0x80000000u : ~key);
}

__device__ inline float weight(float score, float maximum, float temperature) {
  return score == maximum ? 1.f : expf((score - maximum) / temperature);
}

constexpr int BITS_PER_WORD = std::numeric_limits<uint32_t>::digits;

class HistoryBuffer {
public:
  __device__ HistoryBuffer(uint32_t *buffer, int padded_vocab) {
    uint32_t words = (padded_vocab + BITS_PER_WORD - 1) / BITS_PER_WORD;
    frequency_counts = buffer;
    seen_total = buffer + padded_vocab;
    seen_generated = buffer + padded_vocab + words;
  }
  uint32_t *frequency_counts;
  uint32_t *seen_total;
  uint32_t *seen_generated;
};

__device__ inline void
    prepare_history(uint32_t *history_buffer,
                    char *workspace_buffer,
                    int padded_vocab,
                    int slot,
                    mirage::runtime::RuntimeConfig const &config) {
  int row = config.request_ids[slot];
  SamplingWorkspace workspace(workspace_buffer, padded_vocab, slot);

  if (!threadIdx.x) {
    *workspace.greedy_max = 0;
  }
  auto const *cfg = config.generation_config + row;
  bool need_frequency = cfg->frequency_penalty != 0.0f;
  bool need_total = cfg->repetition_penalty != 1.f;
  bool need_generated =
      cfg->presence_penalty != 0.f || cfg->frequency_penalty != 0.f;

  if (!need_total && !need_generated) {
    return;
  }

  int start = config.qo_indptr_buffer[slot];
  int end = config.qo_indptr_buffer[slot + 1];
  int prompt_len = config.prompt_length[row];
  int step = config.step[row];
  int current_len = step + end - start;
  int bitset_words = (padded_vocab + BITS_PER_WORD - 1) / BITS_PER_WORD;
  int history_words = padded_vocab + 2 * bitset_words;

  HistoryBuffer buffer(history_buffer + size_t(row) * history_words,
                       padded_vocab);

  int generation_position = current_len - prompt_len;
  long long const *history_tokens = config.tokens + row * MPK_MAX_SEQ_LENGTH;
  bool cached = generation_position > 0;
  int begin = cached ? step : 0;

  if (!cached) {
    if (need_frequency) {
      for (int i = threadIdx.x; i < padded_vocab; i += blockDim.x) {
        buffer.frequency_counts[i] = 0;
      }
    }

    if (need_total) {
      for (int i = threadIdx.x; i < bitset_words; i += blockDim.x) {
        buffer.seen_total[i] = 0;
      }
    }

    if (need_generated) {
      for (int i = threadIdx.x; i < bitset_words; i += blockDim.x) {
        buffer.seen_generated[i] = 0;
      }
    }
  }

  __syncthreads();

  for (int i = begin + threadIdx.x; i < current_len; i += blockDim.x) {
    long long token = history_tokens[i];
    uint32_t index = static_cast<uint32_t>(token) >> 5;
    uint32_t mask = 1u << (token & 31);

    if (need_total) {
      atomicOr(&buffer.seen_total[index], mask);
    }

    if (i >= prompt_len) {
      if (need_generated) {
        atomicOr(&buffer.seen_generated[index], mask);
      }

      if (need_frequency) {
        atomicAdd(&buffer.frequency_counts[token], 1u);
      }
    }
  }
}

__device__ inline bool plain_logits(ServingConfig const &cfg) {
  return cfg.bias_count == 0 && cfg.repetition_penalty == 1.f &&
         cfg.frequency_penalty == 0.f && cfg.presence_penalty == 0.f;
}

template <typename T>
__device__ inline float4 load_score4(T const *row, int id) {
  if constexpr (std::is_same_v<T, float>) {
    return *reinterpret_cast<float4 const *>(row + id);
  } else {
    static_assert(sizeof(T) == 2);
    uint2 bits = *reinterpret_cast<uint2 const *>(row + id);
    return make_float4(__uint_as_float(bits.x << 16),
                       __uint_as_float(bits.x & 0xffff0000u),
                       __uint_as_float(bits.y << 16),
                       __uint_as_float(bits.y & 0xffff0000u));
  }
}

template <typename T>
struct SamplingScores {
  using Element = T;
  T const *data;
  __device__ float operator[](int id) const {
    return float(data[id]);
  }
  __device__ float4 load4(int id) const {
    return load_score4(data, id);
  }
};

template <typename T>
struct CorrectedScores {
  using Element = T;
  T const *data;
  float const *scores;
  uint32_t const *mask;
  __device__ CorrectedScores(T const *data, SamplingWorkspace buf)
      : data(data), scores(buf.scores), mask(buf.corrected) {}
  __device__ float operator[](int id) const {
    return mask[id / 32] & (1u << (id % 32)) ? scores[id]
                                          : float(data[id]);
  }
  __device__ float4 load4(int id) const {
    float4 value = load_score4(data, id);
    unsigned bits = (mask[id / 32] >> (id % 32)) & 15;
    if (bits & 1) {
      value.x = scores[id];
    }
    if (bits & 2) {
      value.y = scores[id + 1];
    }
    if (bits & 4) {
      value.z = scores[id + 2];
    }
    if (bits & 8) {
      value.w = scores[id + 3];
    }
    return value;
  }
};

template <int Threads, bool Greedy, typename Row>
__device__ __noinline__ void summarize_tiles(Row logits,
                                             ServingConfig const &cfg,
                                             SamplingWorkspace buf,
                                             int part,
                                             int parts) {
  constexpr int Packs = SAMPLING_TILE / (32 * 4);
  using T = typename Row::Element;
  unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  float inv_temperature = Greedy ? 1.f : 1.f / cfg.temperature;
  unsigned long long best = 0;
  int tiles = (cfg.vocab_size + SAMPLING_TILE - 1) / SAMPLING_TILE;
  for (int tile = part + warp * parts; tile < tiles;
       tile += parts * (Threads / 32)) {
    int base = tile * SAMPLING_TILE;
    float4 v[Packs];
    if (base + SAMPLING_TILE <= cfg.vocab_size &&
        (reinterpret_cast<uintptr_t>(logits.data + base) &
         (4 * sizeof(T) - 1)) == 0) {
#pragma unroll
      for (int j = 0; j < Packs; ++j) {
        v[j] = logits.load4(base + 4 * (32 * j + lane));
      }
    } else {
#pragma unroll
      for (int j = 0; j < Packs; ++j) {
        int i = base + 4 * (32 * j + lane);
        v[j] = make_float4(
            i < cfg.vocab_size ? float(logits[i]) : -INFINITY,
            i + 1 < cfg.vocab_size ? float(logits[i + 1]) : -INFINITY,
            i + 2 < cfg.vocab_size ? float(logits[i + 2]) : -INFINITY,
            i + 3 < cfg.vocab_size ? float(logits[i + 3]) : -INFINITY);
      }
    }
    float local = -INFINITY;
#pragma unroll
    for (int j = 0; j < Packs; ++j) {
      auto p = v[j];
      local = fmaxf(local, fmaxf(fmaxf(p.x, p.y), fmaxf(p.z, p.w)));
    }

    float maximum = local;
    for (int d = 16; d; d /= 2) {
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, d));
    }
    unsigned key = score_key(maximum);
    if (local == maximum && key >= unsigned(best >> 32)) {
      int id = INT_MAX;
#pragma unroll
      for (int j = 0; j < Packs; ++j) {
        int i = base + 4 * (32 * j + lane);
        float4 p = v[j];
        int offset = p.x == maximum   ? 0
                     : p.y == maximum ? 1
                     : p.z == maximum ? 2
                     : p.w == maximum ? 3
                                      : 4;
        if (offset < 4 && i + offset < cfg.vocab_size) {
          id = min(id, i + offset);
        }
      }
      if (id < cfg.vocab_size) {
        best = max(
            best, (static_cast<unsigned long long>(key) << 32) | ~unsigned(id));
      }
    }
    if constexpr (!Greedy) {
      float sum = 0.f;
#pragma unroll
      for (int j = 0; j < Packs; ++j) {
        auto p = v[j];
        auto w = [&](float x) {
          return __expf((x - maximum) * inv_temperature);
        };
        sum += (w(p.x) + w(p.y)) + (w(p.z) + w(p.w));
      }
      for (int d = 16; d; d /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, d);
      }

      if (!lane) {
        buf.tile_max[tile] = maximum;
        buf.tile_mass[tile] = sum;
      }
    }
  }
  using Reduce = cub::BlockReduce<unsigned long long, Threads>;
  extern __shared__ __align__(16) char sampling_shared[];
  auto &storage =
      *reinterpret_cast<typename Reduce::TempStorage *>(sampling_shared);
  best = Reduce(storage).Reduce(best, TokenMaximum());
  if (!threadIdx.x) {
    atomicMax(buf.greedy_max, best);
  }
}

template <int Threads, typename Row>
__device__ void summarize_scores(Row row,
                                 ServingConfig const &cfg,
                                 SamplingWorkspace buf,
                                 int part,
                                 int parts) {
  if (cfg.temperature == 0.f || cfg.top_k == 1) {
    summarize_tiles<Threads, true>(row, cfg, buf, part, parts);
  } else {
    summarize_tiles<Threads, false>(row, cfg, buf, part, parts);
  }
}

template <int Threads, typename T>
__device__ void score_tiles(T *logits,
                            ServingConfig const &cfg,
                            HistoryBuffer const &history,
                            SamplingWorkspace buf,
                            int part,
                            int parts) {
  bool inplace = false;
  bool sparse =
      sizeof(T) == 2 && (reinterpret_cast<uintptr_t>(logits) & 7) == 0;
  if constexpr (std::is_same_v<T, float>) {
    inplace = (reinterpret_cast<uintptr_t>(logits) & 15) == 0;
    if (inplace) {
      buf.scores = logits;
    }
  }
  if (plain_logits(cfg) &&
      (reinterpret_cast<uintptr_t>(logits) & (4 * sizeof(T) - 1)) == 0) {
    summarize_scores<Threads>(SamplingScores<T>{logits}, cfg, buf, part, parts);
  } else {
    int vocab = cfg.vocab_size;
    if (sparse) {
      for (int base = part * SAMPLING_TILE; base < vocab;
           base += parts * SAMPLING_TILE) {
        int words = (min(SAMPLING_TILE, vocab - base) + 31) / 32;
        for (int i = threadIdx.x; i < words; i += Threads) {
          buf.corrected[base / 32 + i] = 0;
        }
      }
      __syncthreads();
    } else if (!inplace) {
      for (int base = part * SAMPLING_TILE; base < vocab;
           base += parts * SAMPLING_TILE) {
        for (int id = base + threadIdx.x; id < min(vocab, base + SAMPLING_TILE);
             id += Threads) {
          buf.scores[id] = float(logits[id]);
        }
      }
      __syncthreads();
    }
    for (int j = threadIdx.x; j < cfg.bias_count; j += Threads) {
      auto entry = cfg.biases[j];
      if ((entry.token / SAMPLING_TILE) % parts == part) {
        if (sparse) {
          buf.scores[entry.token] =
              float(logits[entry.token]) + float(entry.value);
          atomicOr(&buf.corrected[entry.token / 32], 1u << (entry.token % 32));
        } else {
          buf.scores[entry.token] += float(entry.value);
        }
      }
    }
    __syncthreads();
    bool repetition = cfg.repetition_penalty != 1.f;
    bool generated =
        cfg.frequency_penalty != 0.f || cfg.presence_penalty != 0.f;
    if (repetition || generated) {
      for (int base = part * SAMPLING_TILE; base < vocab;
           base += parts * SAMPLING_TILE) {
        int words = (min(SAMPLING_TILE, vocab - base) + 31) / 32;
        for (int i = threadIdx.x; i < words; i += Threads) {
          int word = base / 32 + i;
          unsigned seen = repetition ? history.seen_total[word] : 0;
          unsigned output_seen = generated ? history.seen_generated[word] : 0;
          unsigned biased = sparse ? buf.corrected[word] : 0;
          for (unsigned mask = seen | output_seen; mask; mask &= mask - 1) {
            unsigned bit = mask & -mask;
            int id = word * 32 + __ffs(bit) - 1;
            if (id >= vocab) {
              continue;
            }
            float score =
                sparse && !(biased & bit) ? float(logits[id]) : buf.scores[id];
            if (seen & bit) {
              score = score > 0.f ? score / cfg.repetition_penalty
                                  : score * cfg.repetition_penalty;
            }
            if (output_seen & bit) {
              if (cfg.frequency_penalty != 0.f) {
                score -=
                    cfg.frequency_penalty * float(history.frequency_counts[id]);
              }
              score -= cfg.presence_penalty;
            }
            buf.scores[id] = score;
          }
          if (sparse) {
            buf.corrected[word] = biased | seen | output_seen;
          }
        }
      }
      __syncthreads();
    }
    if (sparse) {
      summarize_scores<Threads>(
          CorrectedScores<T>(logits, buf), cfg, buf, part, parts);
    } else {
      summarize_scores<Threads>(
          SamplingScores<float>{buf.scores}, cfg, buf, part, parts);
    }
  }
}

template <int Threads>
__device__ __noinline__ float total_mass(SamplingWorkspace buf,
                                         int tiles,
                                         float maximum,
                                         float temperature) {
  using Reduce = cub::BlockReduce<float, Threads>;
  struct Shared {
    typename Reduce::TempStorage reduce;
    float total;
  };
  extern __shared__ __align__(16) char sampling_shared[];
  auto &s = *reinterpret_cast<Shared *>(sampling_shared);
  float mass = 0.f;
  for (int t = threadIdx.x; t < tiles; t += Threads) {
    float normalized =
        buf.tile_mass[t] * weight(buf.tile_max[t], maximum, temperature);
    buf.tile_mass[t] = normalized;
    mass += normalized;
  }
  mass = Reduce(s.reduce).Sum(mass);
  if (!threadIdx.x) {
    s.total = mass;
  }
  __syncthreads();
  mass = s.total;
  __syncthreads();
  return mass;
}

struct Crossing {
  int first, last;
  __device__ Crossing operator+(Crossing rhs) const {
    return {min(first, rhs.first), max(last, rhs.last)};
  }
};

__device__ inline bool
    eligible_token(float x, int id, float low, int low_token) {
  return x > low || (x == low && id < low_token);
}

template <int Threads>
__device__ __noinline__ float
    build_tile_cdf(float const *masses, float *cdf, int tiles) {
  using Scan = cub::BlockScan<float, Threads>;

  extern __shared__ __align__(16) char sampling_shared[];
  auto &scan = *reinterpret_cast<typename Scan::TempStorage *>(sampling_shared);

  float running = 0.f;
  for (int base = 0; base < tiles; base += Threads) {
    int i = base + threadIdx.x;
    float x = i < tiles ? masses[i] : 0.f;
    float prefix, sum;

    Scan(scan).InclusiveSum(x, prefix, sum);

    if (i < tiles) {
      cdf[i] = running + prefix;
    }

    running += sum;
    __syncthreads();
  }
  return running;
}

template <int Threads, typename Row>
__device__ __noinline__ int draw_from_tile_cdf(Row row,
                                               SamplingWorkspace buf,
                                               ServingConfig const &cfg,
                                               int tiles,
                                               float maximum,
                                               float low,
                                               int low_token,
                                               float target,
                                               float total) {
  using Scan = cub::BlockScan<float, Threads>;
  using Reduce = cub::BlockReduce<Crossing, Threads>;
  struct Shared {
    union {
      typename Scan::TempStorage scan;
      typename Reduce::TempStorage reduce;
    };
    int tile, token;
    float offset;
  };
  extern __shared__ __align__(16) char sampling_shared[];
  auto &sh = *reinterpret_cast<Shared *>(sampling_shared);
  auto const *cdf = buf.tile_cdf;
  if (!threadIdx.x) {
    target = fminf(target, nextafterf(total, 0.f));
    int lo = 0, hi = tiles;
    while (lo < hi) {
      int mid = (lo + hi) / 2;
      if (cdf[mid] > target) {
        hi = mid;
      } else {
        lo = mid + 1;
      }
    }
    sh.tile = min(lo, tiles - 1);
    sh.offset = fmaxf(0.f, target - (sh.tile ? cdf[sh.tile - 1] : 0.f));
  }
  __syncthreads();
  constexpr int Items = SAMPLING_TILE / Threads;
  int base = sh.tile * SAMPLING_TILE;
  int size = min(SAMPLING_TILE, int(cfg.vocab_size) - base);
  int first = threadIdx.x * Items;
  float weights[Items], prefix[Items];
#pragma unroll
  for (int j = 0; j < Items; ++j) {
    int i = first + j;
    float w = 0.f;
    if (i < size) {
      int id = base + i;
      float x = row[id];
      if (eligible_token(x, id, low, low_token)) {
        w = weight(x, maximum, cfg.temperature);
      }
    }
    weights[j] = w;
  }
  Scan(sh.scan).InclusiveSum(weights, prefix);
  Crossing match{INT_MAX, -1};
#pragma unroll
  for (int j = 0; j < Items; ++j) {
    if (weights[j] > 0.f) {
      if (prefix[j] > sh.offset) {
        match.first = min(match.first, first + j);
      }
      match.last = first + j;
    }
  }
  __syncthreads();
  match = Reduce(sh.reduce).Sum(match);
  if (!threadIdx.x) {
    int index = match.first == INT_MAX ? match.last : match.first;
    assert(index >= 0);
    sh.token = base + index;
  }
  __syncthreads();
  int token = sh.token;
  return token;
}

struct PivotTotals {
  float pivot_rank, midpoint_rank, pivot_mass, midpoint_mass;
  __device__ PivotTotals operator+(PivotTotals b) const {
    return {pivot_rank + b.pivot_rank,
            midpoint_rank + b.midpoint_rank,
            pivot_mass + b.pivot_mass,
            midpoint_mass + b.midpoint_mass};
  }
};
template <int Threads>
struct DualPivotShared {
  typename cub::BlockReduce<PivotTotals, Threads>::TempStorage reduce;
  PivotTotals sums;
};

template <int Threads, typename Row>
__device__ __noinline__ int sample_dual_pivot(Row row,
                                              SamplingWorkspace buf,
                                              ServingConfig const &cfg,
                                              int position,
                                              float total) {
  extern __shared__ __align__(16) char sampling_shared[];
  auto &shared = *reinterpret_cast<DualPivotShared<Threads> *>(sampling_shared);
  int tid = threadIdx.x, vocab = cfg.vocab_size;
  int tiles = (vocab + SAMPLING_TILE - 1) / SAMPLING_TILE;
  float maximum = score_from_key(*buf.greedy_max >> 32);
  float temperature = cfg.temperature;
  unsigned k = cfg.top_k ? min(cfg.top_k, cfg.vocab_size) : vocab;
  bool by_rank = k < unsigned(vocab), by_mass = cfg.top_p < 1.f;
  if (k == 1 || cfg.top_p * total <= 1.f) {
    return ~unsigned(*buf.greedy_max);
  }
  float target = cfg.top_p * total;
  float low = -INFINITY, high = maximum, certified_high = maximum;
  int low_token = 0;
  float const *active_mass = buf.tile_mass;
  for (int round = 0;; ++round) {
    float active_total =
        build_tile_cdf<Threads>(active_mass, buf.tile_cdf, tiles);

    curandStatePhilox4_32_10_t rng;
    curand_init(cfg.seed, position, round, &rng);
    float draw = fminf(curand_uniform(&rng), 0x1.fffffep-1f) * active_total;

    int sampled = draw_from_tile_cdf<Threads>(
        row, buf, cfg, tiles, maximum, low, low_token, draw, active_total);
    float sampled_score = row[sampled];
    if (sampled_score > certified_high) {
      return sampled;
    }

    float pivot = sampled_score, midpoint = (pivot + high) * .5f;
    PivotTotals sums{};
    for (int tile = tid / 32; tile < tiles; tile += Threads / 32) {
      if (buf.tile_max[tile] < fminf(pivot, midpoint)) {
        if (tid % 32 == 0) {
          buf.tile_mass[tile] = 0.f;
          buf.tile_cdf[tile] = 0.f;
        }
        continue;
      }
      PivotTotals tile_sums{};
      auto visit = [&](float x, int id) {
        bool precedes_pivot = x > pivot || (x == pivot && id < sampled);
        bool above_midpoint = x > midpoint;
        tile_sums.pivot_rank += precedes_pivot;
        tile_sums.midpoint_rank += above_midpoint;
        if (precedes_pivot || above_midpoint) {
          float w = weight(x, maximum, temperature);
          tile_sums.pivot_mass += precedes_pivot ? w : 0.f;
          tile_sums.midpoint_mass += above_midpoint ? w : 0.f;
        }
      };
      int begin = tile * SAMPLING_TILE;
      int end = min(vocab, begin + SAMPLING_TILE);
#pragma unroll
      for (int j = 0; j < SAMPLING_TILE / (32 * 4); ++j) {
        int id = begin + 4 * (tid % 32 + j * 32);
        if (id + 3 < end) {
          auto value = row.load4(id);
          visit(value.x, id);
          visit(value.y, id + 1);
          visit(value.z, id + 2);
          visit(value.w, id + 3);
        }
      }
      int tail = (end & ~3) + tid % 32;
      if (tail < end) {
        visit(row[tail], tail);
      }
      sums = sums + tile_sums;
      float pivot_mass = tile_sums.pivot_mass;
      float midpoint_mass = tile_sums.midpoint_mass;
      for (int d = 16; d; d /= 2) {
        pivot_mass += __shfl_down_sync(0xffffffff, pivot_mass, d);
        midpoint_mass += __shfl_down_sync(0xffffffff, midpoint_mass, d);
      }
      if (tid % 32 == 0) {
        buf.tile_mass[tile] = pivot_mass;
        buf.tile_cdf[tile] = midpoint_mass;
      }
    }
    sums = cub::BlockReduce<PivotTotals, Threads>(shared.reduce).Sum(sums);
    if (!tid) {
      shared.sums = sums;
    }
    __syncthreads();
    bool accept = (!by_rank || shared.sums.pivot_rank < k) &&
                  (!by_mass || shared.sums.pivot_mass < target);
    bool accept_midpoint = (!by_rank || shared.sums.midpoint_rank < k) &&
                           (!by_mass || shared.sums.midpoint_mass < target);
    if (accept) {
      return sampled;
    }
    if (accept_midpoint) {
      low = pivot;
      low_token = sampled;
      high = midpoint;
      active_mass = buf.tile_mass;
      if (!by_mass || shared.sums.midpoint_mass < target * (1.f - 1.e-5f)) {
        certified_high = fminf(certified_high, midpoint);
      }
    } else {
      low = midpoint;
      low_token = 0;
      active_mass = buf.tile_cdf;
    }
    __syncthreads();
  }
}

template <int Threads, SamplePhase Phase, typename T>
__device__ void run_sampling_task(T *logits,
                                  uint32_t *history,
                                  char *buffer,
                                  long long *output,
                                  int padded_vocab,
                                  int parts,
                                  int grid_x,
                                  int grid_y,
                                  int x,
                                  int y,
                                  int capacity,
                                  mirage::runtime::RuntimeConfig const &config,
                                  size_t row_stride = 0) {
  if (!row_stride) {
    row_stride = padded_vocab;
  }
  auto ready = [&](int slot) {
    int row = config.request_ids[slot];
    int start = config.qo_indptr_buffer[slot];
    int end = config.qo_indptr_buffer[slot + 1];
    return row >= 0 && end > start &&
           config.step[row] + end - start >= config.prompt_length[row];
  };
  if constexpr (Phase == SamplePhase::PREPARE) {
    if (ready(x)) {
      prepare_history(history, buffer, padded_vocab, x, config);
    }
  } else if constexpr (Phase == SamplePhase::SCORE) {
    int slots = min(grid_x / 2, capacity);
    if (config.request_ids[slots - 1] >= 0) {
      parts = min(parts, 2);
    } else if (slots >= 4 && config.request_ids[slots / 4 - 1] >= 0) {
      parts = min(parts, 8);
    }
    for (int task = x; task < capacity * parts; task += grid_x) {
      int slot = task / parts, part = task % parts;
      int row = config.request_ids[slot];
      if (row < 0) {
        break;
      }
      if (!ready(slot)) {
        continue;
      }
      int end = config.qo_indptr_buffer[slot + 1];
      HistoryBuffer penalties(
          history + size_t(row) * sampling_scratch_words(padded_vocab),
          padded_vocab);
      score_tiles<Threads>(logits + size_t(end - 1) * row_stride,
                           config.generation_config[row],
                           penalties,
                           SamplingWorkspace(buffer, padded_vocab, slot),
                           part,
                           parts);
      __syncthreads();
    }
  } else {
    for (int slot = x * grid_y + y; slot < capacity; slot += grid_x * grid_y) {
      int row = config.request_ids[slot];
      if (row < 0) {
        break;
      }
      if (!ready(slot)) {
        continue;
      }
      auto const &cfg = config.generation_config[row];
      int end = config.qo_indptr_buffer[slot + 1];
      SamplingWorkspace buf(buffer, padded_vocab, slot);
      if (cfg.temperature == 0.f || cfg.top_k == 1) {
        if (!threadIdx.x) {
          output[end - 1] = ~unsigned(*buf.greedy_max);
        }
        continue;
      }
      int tiles = (cfg.vocab_size + SAMPLING_TILE - 1) / SAMPLING_TILE;
      float maximum = score_from_key(*buf.greedy_max >> 32);
      float total = total_mass<Threads>(buf, tiles, maximum, cfg.temperature);
      int position = config.step[row] + end - config.qo_indptr_buffer[slot] -
                     config.prompt_length[row];
      auto const *input = logits + size_t(end - 1) * row_stride;
      int token;
      if ((std::is_same_v<T, float> || plain_logits(cfg)) &&
          (reinterpret_cast<uintptr_t>(input) & (4 * sizeof(T) - 1)) == 0) {
        token = sample_dual_pivot<Threads>(
            SamplingScores<T>{input}, buf, cfg, position, total);
      } else if (sizeof(T) == 2 &&
                 (reinterpret_cast<uintptr_t>(input) & 7) == 0) {
        token = sample_dual_pivot<Threads>(
            CorrectedScores<T>(input, buf), buf, cfg, position, total);
      } else {
        token = sample_dual_pivot<Threads>(
            SamplingScores<float>{buf.scores}, buf, cfg, position, total);
      }
      if (!threadIdx.x) {
        output[end - 1] = token;
      }
      __syncthreads();
    }
  }
}

}
}

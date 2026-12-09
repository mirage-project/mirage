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
#pragma once
#include "runtime_header.h"

namespace kernel {

// How many KV tokens a paged-attention kernel loads per iteration.
constexpr int KV_TILE_SM100 = 64;         // attention_sm100, dflash_sm100, tma
constexpr int KV_TILE_HOPPER = 64;        // multitoken_paged_attention_hopper
constexpr int KV_TILE_AMPERE_4_16 = 64;   // multitoken_paged_attention_4_16
constexpr int KV_TILE_AMPERE_32_64 = 128; // multitoken_paged_attention_32_64

// prepare_next_batch frees a window's pages at this granularity, so a
// windowed kernel must tile at exactly this.
constexpr int KV_WINDOW_TILE = MPK_KV_WINDOW_TILE;

// End of request i's segment in a page table. num_pages is null when the
// caller fills a dense CSR table instead of fixed per-slot regions.
__device__ __forceinline__ int
    kv_segment_end(int const *indptr, int const *num_pages, int i) {
  return num_pages != nullptr ? indptr[i] + num_pages[i] : indptr[i + 1];
}

} // namespace kernel

#include "tasks/common/common_header.cuh"
#include "tasks/hopper/tma.cuh"
namespace kernel {
using namespace tma;
}
#include "tasks/ampere/merge_splitkv.cuh"
#include "tasks/hopper/multitoken_paged_attention_hopper.cuh"

constexpr int SMEM_BYTES = 205824;

template <bool SPLIT>
__global__ void attention(void *qkv,
                          void *kc,
                          void *vc,
                          void *out,
                          void *lse,
                          int *qo,
                          int *pi,
                          int *pages,
                          int *last) {
  // Poison shared memory so stale state cannot hide a missing initialization.
  extern __shared__ int poison[];
  for (int i = threadIdx.x; i < SMEM_BYTES / 4; i += blockDim.x) {
    poison[i] = 0x7fffffff;
  }
  __syncthreads();
  constexpr int CHUNKS = SPLIT ? 2 : 1;
  int head = blockIdx.x;
  int chunk = blockIdx.y;
  auto offset = [](void *p, int elements) {
    return static_cast<type::bfloat16_t *>(p) + elements;
  };
  kernel::multitoken_paged_attention_hopper_impl<type::bfloat16_t,
                                                 2,
                                                 1,
                                                 8,
                                                 1024,
                                                 4096,
                                                 2048 * CHUNKS,
                                                 128,
                                                 256,
                                                 512,
                                                 512,
                                                 8,
                                                 SPLIT,
                                                 CHUNKS,
                                                 128,
                                                 0>(
      offset(kc, head * 128),
      offset(vc, head * 128),
      qo,
      pi,
      pages,
      last,
      0,
      false,
      false,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      1e-6f,
      1e-6f,
      offset(qkv, head * 512),
      offset(out, (head * CHUNKS + chunk) * 256),
      static_cast<float *>(lse) + (head * CHUNKS + chunk) * 2,
      chunk);
}

__global__ void
    merge(void *lse, void *partial, int *qo, int *pi, int *last, void *output) {
  int head = blockIdx.x;
  kernel::merge_splitkv<type::bfloat16_t, 2, 1, 8, 128, 8, true, 2, 256, 512>(
      static_cast<float *>(lse) + head * 4,
      static_cast<type::bfloat16_t *>(partial) + head * 512,
      qo,
      pi,
      last,
      0,
      static_cast<type::bfloat16_t *>(output) + head * 256,
      0);
}

extern "C" int enqueue(void *qkv,
                       void *kc,
                       void *vc,
                       void *output,
                       void *partial,
                       void *lse,
                       int *qo,
                       int *pi,
                       int *pages,
                       int *last,
                       int split) {
  void const *kernel =
      split ? (void const *)attention<true> : (void const *)attention<false>;
  auto error = cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
  if (error != cudaSuccess) {
    return error;
  }
  void *out = split ? partial : output;
  void *args[] = {&qkv, &kc, &vc, &out, &lse, &qo, &pi, &pages, &last};
  error = cudaLaunchKernel(
      kernel, dim3(8, split ? 2 : 1), dim3(256), args, SMEM_BYTES, 0);
  if (error != cudaSuccess || !split) {
    return error;
  }
  merge<<<8, 128>>>(lse, partial, qo, pi, last, output);
  return cudaGetLastError();
}

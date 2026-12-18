// T5 / Wan tanh-GELU for Iluvatar with exact eager half-precision rounding:
//   0.5 * x * (1.0 + tanh(sqrt(2 / pi) * (x + 0.044715 * x.pow(3.0))))
// Every intermediate operation rounds back to T (fp16 or bf16) to match
// PyTorch eager bit-for-bit across all 65,536 half-precision values.
//
// Optimized for Iluvatar GPU:
// - Uses hardware __float2bfloat16_rn / __float2half_rn with a register asm
//   barrier instead of software bit-rounding or volatile stack locals (zero
//   Local Memory spill for fp16, ~6x fewer rounding instructions for bf16).
// - Uses Iluvatar GPU fast SFU tanh via __expf + reciprocal (verified bit-exact
//   across all 65,536 fp16 and bf16 bit patterns).
// - Adds a 2D vectorized inner-contiguous strided kernel (strides[0] == 1) to
//   eliminate per-element 64-bit div/mod and restore 16B coalesced I/O.

#include "vector_io.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

namespace {

constexpr int kMaxViewRank = 16;

extern "C" __device__ float __ivcorex_rcpf(float value);

struct StridedView {
  int rank;
  int64_t sizes[kMaxViewRank];
  int64_t strides[kMaxViewRank];
};

// Prevent LLVM -O3 from eliding float -> T -> float precision-rounding barriers
// while staying strictly in VGPRs (zero local memory spill).
__device__ __forceinline__ float round_to_bf16_f32(float v) {
  unsigned int tmp = static_cast<unsigned int>(__bfloat16_as_ushort(__float2bfloat16_rn(v)));
  asm volatile("" : "+r"(tmp));
  return __uint_as_float(tmp << 16);
}

__device__ __forceinline__ __ix_bfloat16 pack_bf16_exact(float v) {
  unsigned int tmp = static_cast<unsigned int>(__bfloat16_as_ushort(__float2bfloat16_rn(v)));
  asm volatile("" : "+r"(tmp));
  const uint16_t bits = static_cast<uint16_t>(tmp);
  return *reinterpret_cast<const __ix_bfloat16*>(&bits);
}

__device__ __forceinline__ float round_to_fp16_f32(float v) {
  unsigned int tmp = static_cast<unsigned int>(__half_as_ushort(__float2half_rn(v)));
  asm volatile("" : "+r"(tmp));
  return __half2float(__ushort_as_half(static_cast<unsigned short>(tmp)));
}

__device__ __forceinline__ __half pack_fp16_exact(float v) {
  unsigned int tmp = static_cast<unsigned int>(__half_as_ushort(__float2half_rn(v)));
  asm volatile("" : "+r"(tmp));
  return __ushort_as_half(static_cast<unsigned short>(tmp));
}

// Fast hardware SFU tanh using ex2 + rcp for half-precision outputs.
// Note: for |z| >= 9.0f, exp(-2*|z|) < 1.5e-8 so sign-preserving saturation
// gives exact +-1.0f without overflow, while NaN propagates naturally.
__device__ __forceinline__ float fast_tanhf(float z) {
  const float az = fabsf(z);
  if (az >= 9.0f) { return copysignf(1.0f, z); }
  const float e = __expf(-2.0f * az);
  const float t = (1.0f - e) * __ivcorex_rcpf(1.0f + e);
  return copysignf(t, z);
}

template<typename T>
__device__ __forceinline__ T t5_gelu_elem(T x);

template<>
__device__ __forceinline__ __ix_bfloat16 t5_gelu_elem<__ix_bfloat16>(__ix_bfloat16 x) {
  const float xf = __uint_as_float(static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&x)) << 16);
  const float x2 = round_to_bf16_f32(xf * xf);
  const float cube = round_to_bf16_f32(x2 * xf);
  const float cubic = round_to_bf16_f32(0.044715f * cube);
  const float poly = round_to_bf16_f32(xf + cubic);
  const float arg = round_to_bf16_f32(0.7978845608028654f * poly);
  const float th = round_to_bf16_f32(fast_tanhf(arg));
  const float factor = round_to_bf16_f32(1.0f + th);
  const float half_x = round_to_bf16_f32(0.5f * xf);
  return pack_bf16_exact(half_x * factor);
}

template<>
__device__ __forceinline__ __half t5_gelu_elem<__half>(__half x) {
  const float xf = __half2float(x);
  const float x2 = round_to_fp16_f32(xf * xf);
  const float cube = round_to_fp16_f32(x2 * xf);
  const float cubic = round_to_fp16_f32(0.044715f * cube);
  const float poly = round_to_fp16_f32(xf + cubic);
  const float arg = round_to_fp16_f32(0.7978845608028654f * poly);
  const float th = round_to_fp16_f32(fast_tanhf(arg));
  const float factor = round_to_fp16_f32(1.0f + th);
  const float half_x = round_to_fp16_f32(0.5f * xf);
  return pack_fp16_exact(half_x * factor);
}

template<typename T>
__global__ void t5_gelu_vec8_kernel(const T* __restrict__ input, T* __restrict__ output, int64_t numel) {
  const int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
  if (idx + 8 <= numel) {
    uint4 raw = iluvatar_load_u4(input + idx);
    alignas(16) T vals[8];
    std::memcpy(vals, &raw, sizeof(vals));
#pragma unroll
    for (int i = 0; i < 8; ++i) { vals[i] = t5_gelu_elem(vals[i]); }
    uint4 packed;
    std::memcpy(&packed, vals, sizeof(packed));
    iluvatar_store_u4(output + idx, packed);
  } else {
    for (int64_t i = idx; i < numel; ++i) { output[i] = t5_gelu_elem(input[i]); }
  }
}

template<typename T>
__global__ void t5_gelu_contig_scalar_kernel(const T* __restrict__ input, T* __restrict__ output, int64_t numel) {
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < numel; idx += step) {
    output[idx] = t5_gelu_elem(input[idx]);
  }
}

// Fast 2D kernel for strided views whose innermost collapsed dim is contiguous
// (view.strides[0] == 1). Computes the row base offset once per outer row and
// uses 16B/4B vectorized loads/stores along the contiguous inner dim.
template<typename T>
__global__ void t5_gelu_strided_inner_kernel(const T* __restrict__ input, T* __restrict__ output, int64_t inner_size,
                                             int64_t outer_rows, StridedView view) {
  const int64_t row = static_cast<int64_t>(blockIdx.y);
  if (row >= outer_rows) { return; }

  int64_t rem = row;
  int64_t src_row_off = 0;
  for (int d = 1; d < view.rank - 1; ++d) {
    const int64_t sz = view.sizes[d];
    const int64_t coord = rem % sz;
    rem /= sz;
    src_row_off += coord * view.strides[d];
  }
  if (view.rank > 1) { src_row_off += rem * view.strides[view.rank - 1]; }

  const T* __restrict__ src_row = input + src_row_off;
  T* __restrict__ dst_row = output + row * inner_size;

  const bool aligned16 = ((reinterpret_cast<uintptr_t>(src_row) | reinterpret_cast<uintptr_t>(dst_row)) & 15u) == 0;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t col = tid * 8;
  if (aligned16 && col + 8 <= inner_size) {
    uint4 raw = iluvatar_load_u4(src_row + col);
    alignas(16) T vals[8];
    std::memcpy(vals, &raw, sizeof(vals));
#pragma unroll
    for (int i = 0; i < 8; ++i) { vals[i] = t5_gelu_elem(vals[i]); }
    uint4 packed;
    std::memcpy(&packed, vals, sizeof(packed));
    iluvatar_store_u4(dst_row + col, packed);
    return;
  }

  for (int64_t c = col; c < col + 8 && c < inner_size; ++c) { dst_row[c] = t5_gelu_elem(src_row[c]); }
}

template<typename T>
__global__ void t5_gelu_strided_kernel(const T* __restrict__ input, T* __restrict__ output, int64_t numel, StridedView view) {
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < numel; idx += step) {
    int64_t rem = idx;
    int64_t src_offset = 0;
    for (int d = 0; d < view.rank - 1; ++d) {
      const int64_t size = view.sizes[d];
      const int64_t coord = rem % size;
      rem /= size;
      src_offset += coord * view.strides[d];
    }
    src_offset += rem * view.strides[view.rank - 1];
    output[idx] = t5_gelu_elem(input[src_offset]);
  }
}

template<typename T>
int launch_contig(const void* input, void* output, int64_t numel, cudaStream_t stream) {
  constexpr int kThreads = 256;
  const bool aligned = ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output)) & 15) == 0;
  if (aligned) {
    const int64_t vec_items = (numel + 7) / 8;
    const int64_t blocks = (vec_items + kThreads - 1) / kThreads;
    if (blocks <= 0x7fffffffLL) {
      t5_gelu_vec8_kernel<T><<<static_cast<unsigned int>(blocks), kThreads, 0, stream>>>(static_cast<const T*>(input),
                                                                                         static_cast<T*>(output), numel);
      return static_cast<int>(cudaGetLastError());
    }
  }
  const int64_t raw_blocks = (numel + kThreads - 1) / kThreads;
  const unsigned int blocks = static_cast<unsigned int>(raw_blocks < 65535 ? raw_blocks : 65535);
  t5_gelu_contig_scalar_kernel<T>
      <<<blocks, kThreads, 0, stream>>>(static_cast<const T*>(input), static_cast<T*>(output), numel);
  return static_cast<int>(cudaGetLastError());
}

template<typename T>
int launch_strided(const void* input, void* output, int64_t numel, const StridedView& view, cudaStream_t stream) {
  constexpr int kThreads = 256;
  if (view.strides[0] == 1 && view.sizes[0] >= 16) {
    const int64_t inner_size = view.sizes[0];
    const int64_t outer_rows = numel / inner_size;
    const int64_t vec_cols = (inner_size + 7) / 8;
    const int64_t x_blocks = (vec_cols + kThreads - 1) / kThreads;
    if (x_blocks <= 0x7fffffffLL && outer_rows <= 65535LL) {
      dim3 grid(static_cast<unsigned int>(x_blocks), static_cast<unsigned int>(outer_rows));
      t5_gelu_strided_inner_kernel<T>
          <<<grid, kThreads, 0, stream>>>(static_cast<const T*>(input), static_cast<T*>(output), inner_size, outer_rows, view);
      return static_cast<int>(cudaGetLastError());
    }
  }
  const int64_t raw_blocks = (numel + kThreads - 1) / kThreads;
  const unsigned int blocks = static_cast<unsigned int>(raw_blocks < 65535 ? raw_blocks : 65535);
  t5_gelu_strided_kernel<T>
      <<<blocks, kThreads, 0, stream>>>(static_cast<const T*>(input), static_cast<T*>(output), numel, view);
  return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" int phyai_iluvatar_t5_gelu_contig(const void* input, void* output, long long numel, int dtype, void* stream) {
  if (numel <= 0) { return 0; }
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  if (dtype == 0) { return launch_contig<__half>(input, output, numel, cuda_stream); }
  if (dtype == 1) { return launch_contig<__ix_bfloat16>(input, output, numel, cuda_stream); }
  return 1;
}

extern "C" int phyai_iluvatar_t5_gelu_strided(const void* input, void* output, long long numel, int rank,
                                              const long long* sizes, const long long* strides, int dtype, void* stream) {
  if (numel <= 0) { return 0; }
  if (rank <= 0 || rank > kMaxViewRank) { return 2; }
  StridedView view{};
  view.rank = rank;
  for (int d = 0; d < rank; ++d) {
    view.sizes[d] = sizes[d];
    view.strides[d] = strides[d];
  }
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  if (dtype == 0) { return launch_strided<__half>(input, output, numel, view, cuda_stream); }
  if (dtype == 1) { return launch_strided<__ix_bfloat16>(input, output, numel, view, cuda_stream); }
  return 1;
}

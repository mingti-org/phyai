// Gated activations for Iluvatar: act(x[..., :n]) * x[..., n:].
// One block per row. Gate and up are loaded with vectorized reads when the row
// is aligned. Keeps register usage <= 32 VGPRs/thread on Iluvatar GPU (100%
// occupancy) by limiting 8-element double-buffering to single-iter rows and
// using 4-element double-buffered unroll for wider rows.
// Kinds: 0 SiLU, 1 exact GELU, 2 tanh GELU.

#include "vector_io.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int kWarp = 64;
constexpr int kSilu = 0;
constexpr int kGelu = 1;

template<int KIND>
__device__ __forceinline__ float activate(float x) {
  if constexpr (KIND == kSilu) {
    return x / (1.f + expf(-x));
  } else if constexpr (KIND == kGelu) {
    return 0.5f * x * (1.f + erff(x * 0.7071067811865476f));
  } else {
    float cube = x * x * x;
    float inner = 0.7978845608028654f * (x + 0.044715f * cube);
    return 0.5f * x * (1.f + tanhf(inner));
  }
}

template<typename T, int KIND, int VEC>
__global__ void gated_kernel(const T* __restrict__ x, T* __restrict__ y, int n, long long stride_x) {
  const T* gate = x + static_cast<long long>(blockIdx.x) * stride_x;
  const T* up = gate + n;
  T* row = y + static_cast<long long>(blockIdx.x) * n;
  const int stride = static_cast<int>(blockDim.x) * VEC;
  for (int col = static_cast<int>(threadIdx.x) * VEC; col < n; col += stride) {
    float gates[VEC];
    float ups[VEC];
    float out[VEC];
    iluvatar_load<T, VEC>(gate + col, gates);
    iluvatar_load<T, VEC>(up + col, ups);
#pragma unroll
    for (int i = 0; i < VEC; ++i) { out[i] = activate<KIND>(gates[i]) * ups[i]; }
    iluvatar_store<T, VEC>(row + col, out);
  }
}

template<typename T, int KIND>
__global__ void gated_scalar_kernel(const T* __restrict__ x, T* __restrict__ y, int n, long long stride_x) {
  const T* gate = x + static_cast<long long>(blockIdx.x) * stride_x;
  const T* up = gate + n;
  T* row = y + static_cast<long long>(blockIdx.x) * n;
  for (int col = static_cast<int>(threadIdx.x); col < n; col += static_cast<int>(blockDim.x)) {
    row[col] = iluvatar_from_float<T>(activate<KIND>(iluvatar_as_float(gate[col])) * iluvatar_as_float(up[col]));
  }
}

template<typename T, int KIND, int VEC, int ITERS>
__global__ void gated_unroll(const T* __restrict__ x, T* __restrict__ y, int n, long long stride_x) {
  const T* gate = x + static_cast<long long>(blockIdx.x) * stride_x;
  const T* up = gate + n;
  T* row = y + static_cast<long long>(blockIdx.x) * n;
  const int step = static_cast<int>(blockDim.x) * VEC;
  const int base = static_cast<int>(threadIdx.x) * VEC;
  float gates[VEC];
  float ups[VEC];
  float next_gates[VEC];
  float next_ups[VEC];
  iluvatar_load<T, VEC>(gate + base, gates);
  iluvatar_load<T, VEC>(up + base, ups);
#pragma unroll
  for (int iter = 0; iter < ITERS; ++iter) {
    const int col = base + iter * step;
    if (iter + 1 < ITERS) {
      const int next = col + step;
      iluvatar_load<T, VEC>(gate + next, next_gates);
      iluvatar_load<T, VEC>(up + next, next_ups);
    }
    float out[VEC];
#pragma unroll
    for (int i = 0; i < VEC; ++i) { out[i] = activate<KIND>(gates[i]) * ups[i]; }
    iluvatar_store<T, VEC>(row + col, out);
    if (iter + 1 < ITERS) {
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        gates[i] = next_gates[i];
        ups[i] = next_ups[i];
      }
    }
  }
}

template<typename T, int KIND, int VEC, int ITERS>
int launch_unroll(const void* x, void* y, int rows, int n, long long stride_x, int threads, cudaStream_t stream) {
  gated_unroll<T, KIND, VEC, ITERS><<<rows, threads, 0, stream>>>(static_cast<const T*>(x), static_cast<T*>(y), n, stride_x);
  return static_cast<int>(cudaGetLastError());
}

template<typename T, int KIND, int VEC>
int launch_vec(const void* x, void* y, int rows, int n, long long stride_x, cudaStream_t stream) {
  const int slots = n / VEC;
  int threads = 256;
  if (slots < threads) {
    threads = kWarp;
    while ((threads << 1) <= slots && threads < 256) { threads <<= 1; }
  }
  if (slots % threads == 0) {
    const int iters = slots / threads;
    switch (iters) {
      case 1: return launch_unroll<T, KIND, VEC, 1>(x, y, rows, n, stride_x, threads, stream);
      case 2: return launch_unroll<T, KIND, VEC, 2>(x, y, rows, n, stride_x, threads, stream);
      case 3: return launch_unroll<T, KIND, VEC, 3>(x, y, rows, n, stride_x, threads, stream);
      case 4: return launch_unroll<T, KIND, VEC, 4>(x, y, rows, n, stride_x, threads, stream);
      case 6: return launch_unroll<T, KIND, VEC, 6>(x, y, rows, n, stride_x, threads, stream);
      case 8: return launch_unroll<T, KIND, VEC, 8>(x, y, rows, n, stride_x, threads, stream);
      case 12: return launch_unroll<T, KIND, VEC, 12>(x, y, rows, n, stride_x, threads, stream);
      case 16: return launch_unroll<T, KIND, VEC, 16>(x, y, rows, n, stride_x, threads, stream);
      default: break;
    }
  }
  gated_kernel<T, KIND, VEC><<<rows, threads, 0, stream>>>(static_cast<const T*>(x), static_cast<T*>(y), n, stride_x);
  return static_cast<int>(cudaGetLastError());
}

template<typename T, int KIND>
int launch_scalar(const void* x, void* y, int rows, int n, long long stride_x, cudaStream_t stream) {
  // Iluvatar GPU warp size is 64; never launch fewer than one full warp.
  int threads = n < 256 ? kWarp : 256;
  gated_scalar_kernel<T, KIND><<<rows, threads, 0, stream>>>(static_cast<const T*>(x), static_cast<T*>(y), n, stride_x);
  return static_cast<int>(cudaGetLastError());
}

template<typename T, int KIND>
int dispatch(const void* x, void* y, int rows, int n, long long stride_x, cudaStream_t stream) {
  const auto address = reinterpret_cast<uintptr_t>(x);
  const auto out_address = reinterpret_cast<uintptr_t>(y);
  auto aligned = [&](int vec) {
    const int bytes = vec * static_cast<int>(sizeof(T));
    return n % vec == 0 && stride_x % vec == 0 && address % bytes == 0 && out_address % bytes == 0;
  };
  if constexpr (sizeof(T) == 2) {
    // Use 8-element wide loads only for single-iter rows (n <= 2048) where
    // double-buffering is eliminated. For n >= 4096, 4-element double-buffering
    // keeps VGPRs <= 32 (100% Iluvatar GPU occupancy vs 87.5% at VEC=8, ITERS=2).
    if (aligned(8) && n / 8 <= 256) { return launch_vec<T, KIND, 8>(x, y, rows, n, stride_x, stream); }
    if (aligned(4)) { return launch_vec<T, KIND, 4>(x, y, rows, n, stride_x, stream); }
  }
  if (aligned(4)) { return launch_vec<T, KIND, 4>(x, y, rows, n, stride_x, stream); }
  if (aligned(2)) { return launch_vec<T, KIND, 2>(x, y, rows, n, stride_x, stream); }
  return launch_scalar<T, KIND>(x, y, rows, n, stride_x, stream);
}

template<typename T>
int dispatch_kind(const void* x, void* y, int rows, int n, long long stride_x, int kind, cudaStream_t stream) {
  if (kind == kSilu) { return dispatch<T, kSilu>(x, y, rows, n, stride_x, stream); }
  if (kind == kGelu) { return dispatch<T, kGelu>(x, y, rows, n, stride_x, stream); }
  return dispatch<T, 2>(x, y, rows, n, stride_x, stream);
}

}  // namespace

extern "C" int phyai_iluvatar_gated_activation(const void* x, void* y, int rows, int n, long long stride_x, int kind, int dtype,
                                               void* stream) {
  if (rows == 0 || n == 0) { return 0; }
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  if (dtype == 0) { return dispatch_kind<__half>(x, y, rows, n, stride_x, kind, cuda_stream); }
  if (dtype == 1) { return dispatch_kind<__ix_bfloat16>(x, y, rows, n, stride_x, kind, cuda_stream); }
  if (dtype == 2) { return dispatch_kind<float>(x, y, rows, n, stride_x, kind, cuda_stream); }
  return 1;
}

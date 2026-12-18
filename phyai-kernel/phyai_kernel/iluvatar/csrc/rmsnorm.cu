// RMSNorm family for Iluvatar GPU (64-lane warp):
// - phyai_iluvatar_rmsnorm:            y = x * rsqrt(mean(x^2) + eps) * weight
// - phyai_iluvatar_rmsnorm_cast_affine: y = T(x * rsqrt(mean(x^2) + eps)) * weight
// - phyai_iluvatar_fused_add_rmsnorm:  residual += x; x = rmsnorm(residual, weight, eps)
// - phyai_iluvatar_rmsnorm_silu_mul:   y = T(x * rsqrt(mean(x^2) + eps)) * weight * silu(gate)
//
// Keeps blockDim.x <= 256 (at most 4 warps/block) so multiple blocks interleave
// on Iluvatar GPU around __syncthreads(), and extends single-pass register caching
// to both exact and predicated rows up to ITERS = 3 (cols <= 6144 at VEC = 8),
// covering non-power-of-2 hidden sizes (2560, 3072, 3584, 5120, 6144).

#include "vector_io.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int kWarp = 64;
constexpr int kMaxWarps = 4;
constexpr int kMaxThreads = kWarp * kMaxWarps;

extern "C" __device__ float __ivcorex_readlanef(float value, int lane);
extern "C" __device__ float __ivcorex_rcpf(float value);

// Butterfly across the whole 64-lane warp. Width is passed explicitly so a
// host-side warpSize macro cannot collapse this to 32 lanes.
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int offset = kWarp / 2; offset > 0; offset >>= 1) { value += __shfl_xor(value, offset, kWarp); }
  return value;
}

// blockDim.x is a multiple of 64 and at most 256 (1..4 warps).
// Lane 0 sums partial[0..nwarps-1] without extra cross-warp __shfl_xor SLB
// bank conflicts, then broadcasts into an SRF scalar via __ivcorex_readlanef.
__device__ __forceinline__ float block_sum(float value) {
  __shared__ float partial[kMaxWarps];
  const int lane = static_cast<int>(threadIdx.x) & (kWarp - 1);
  const int warp = static_cast<int>(threadIdx.x) >> 6;
  const int nwarps = static_cast<int>(blockDim.x) >> 6;
  value = warp_sum(value);
  if (nwarps == 1) { return __ivcorex_readlanef(value, 0); }
  if (lane == 0) { partial[warp] = value; }
  __syncthreads();
  float total = 0.f;
  if (lane == 0) {
    total = partial[0] + partial[1];
    if (nwarps > 2) { total += partial[2]; }
    if (nwarps > 3) { total += partial[3]; }
  }
  return __ivcorex_readlanef(total, 0);
}

__device__ __forceinline__ float rms_scale(float sum, int n, float eps) {
  return rsqrtf(sum * __ivcorex_rcpf(static_cast<float>(n)) + eps);
}

int choose_twopass_threads(int slots) {
  int threads = kMaxThreads;
  while (threads > slots && threads > kWarp) { threads >>= 1; }
  return threads;
}

// Pick threads in {64, 128, 192, 256} and ITERS in {1, 2, 3} for single-pass
// execution. Exact division (zero tail branches) is preferred first; otherwise
// predicated single-pass handles any slots <= 3 * 256 (n <= 6144 at VEC=8).
bool pick_onepass(int slots, int max_iters, int* threads, int* iters, bool* exact) {
  if (slots <= 0) { return false; }
  for (int it = 1; it <= max_iters; ++it) {
    if (slots % it == 0) {
      const int t = slots / it;
      if (t >= kWarp && t <= kMaxThreads && t % kWarp == 0) {
        *threads = t;
        *iters = it;
        *exact = true;
        return true;
      }
    }
  }
  for (int it = 1; it <= max_iters; ++it) {
    const int needed = (slots + it - 1) / it;
    if (needed <= kMaxThreads) {
      *threads = ((needed + kWarp - 1) / kWarp) * kWarp;
      *iters = it;
      *exact = false;
      return true;
    }
  }
  return false;
}

template<typename T, bool CAST_BEFORE_AFFINE, bool GEMMA = false>
__device__ __forceinline__ float apply_affine(float value, float scale, float weight) {
  const float w = GEMMA ? (1.f + weight) : weight;
  if constexpr (CAST_BEFORE_AFFINE) {
    float rounded = iluvatar_round_float<T>(value * scale);
    return rounded * w;
  } else {
    return value * scale * w;
  }
}

// ---------------------------------------------------------------------------
// RMSNorm (standard, Gemma, and cast-before-affine)
// ---------------------------------------------------------------------------

template<typename T, int VEC, int ITERS, bool EXACT, bool CAST_BEFORE_AFFINE, bool GEMMA = false>
__global__ void rmsnorm_onepass(const T* __restrict__ x, const T* __restrict__ weight, T* __restrict__ y, int n,
                                long long stride_x, float eps) {
  const T* row = x + static_cast<long long>(blockIdx.x) * stride_x;
  T* out = y + static_cast<long long>(blockIdx.x) * n;
  const int step = static_cast<int>(blockDim.x) * VEC;
  const int base = static_cast<int>(threadIdx.x) * VEC;
  // For ITERS == 1, preload weight before block_sum so its load overlaps with
  // reduction latency while staying well under Iluvatar GPU's 32-VGPR threshold.
  constexpr bool kPreloadWeight = (ITERS == 1) && (VEC <= 8);
  float values[ITERS][VEC];
  float preloaded_w[kPreloadWeight ? VEC : 1];
  float sum = 0.f;
#pragma unroll
  for (int iter = 0; iter < ITERS; ++iter) {
    const int col = base + iter * step;
    if constexpr (EXACT) {
      iluvatar_load<T, VEC>(row + col, values[iter]);
      if constexpr (kPreloadWeight) { iluvatar_load<T, VEC>(weight + col, preloaded_w); }
#pragma unroll
      for (int i = 0; i < VEC; ++i) { sum += values[iter][i] * values[iter][i]; }
    } else {
      if (col < n) {
        iluvatar_load<T, VEC>(row + col, values[iter]);
        if constexpr (kPreloadWeight) { iluvatar_load<T, VEC>(weight + col, preloaded_w); }
#pragma unroll
        for (int i = 0; i < VEC; ++i) { sum += values[iter][i] * values[iter][i]; }
      }
    }
  }
  const float scale = rms_scale(block_sum(sum), n, eps);
#pragma unroll
  for (int iter = 0; iter < ITERS; ++iter) {
    const int col = base + iter * step;
    if constexpr (EXACT) {
      float stored[VEC];
      if constexpr (kPreloadWeight) {
#pragma unroll
        for (int i = 0; i < VEC; ++i) {
          stored[i] = apply_affine<T, CAST_BEFORE_AFFINE, GEMMA>(values[iter][i], scale, preloaded_w[i]);
        }
      } else {
        float weights[VEC];
        iluvatar_load<T, VEC>(weight + col, weights);
#pragma unroll
        for (int i = 0; i < VEC; ++i) {
          stored[i] = apply_affine<T, CAST_BEFORE_AFFINE, GEMMA>(values[iter][i], scale, weights[i]);
        }
      }
      iluvatar_store<T, VEC>(out + col, stored);
    } else {
      if (col < n) {
        float stored[VEC];
        if constexpr (kPreloadWeight) {
#pragma unroll
          for (int i = 0; i < VEC; ++i) {
            stored[i] = apply_affine<T, CAST_BEFORE_AFFINE, GEMMA>(values[iter][i], scale, preloaded_w[i]);
          }
        } else {
          float weights[VEC];
          iluvatar_load<T, VEC>(weight + col, weights);
#pragma unroll
          for (int i = 0; i < VEC; ++i) {
            stored[i] = apply_affine<T, CAST_BEFORE_AFFINE, GEMMA>(values[iter][i], scale, weights[i]);
          }
        }
        iluvatar_store<T, VEC>(out + col, stored);
      }
    }
  }
}

template<typename T, int VEC, bool CAST_BEFORE_AFFINE, bool GEMMA = false>
__global__ void rmsnorm_twopass(const T* __restrict__ x, const T* __restrict__ weight, T* __restrict__ y, int n,
                                long long stride_x, float eps) {
  const T* row = x + static_cast<long long>(blockIdx.x) * stride_x;
  T* out = y + static_cast<long long>(blockIdx.x) * n;
  float sum = 0.f;
  const int step = static_cast<int>(blockDim.x) * VEC;
  for (int col = static_cast<int>(threadIdx.x) * VEC; col < n; col += step) {
    float values[VEC];
    iluvatar_load<T, VEC>(row + col, values);
#pragma unroll
    for (int i = 0; i < VEC; ++i) { sum += values[i] * values[i]; }
  }
  const float scale = rms_scale(block_sum(sum), n, eps);
  for (int col = static_cast<int>(threadIdx.x) * VEC; col < n; col += step) {
    float values[VEC];
    float scales[VEC];
    float stored[VEC];
    iluvatar_load<T, VEC>(row + col, values);
    iluvatar_load<T, VEC>(weight + col, scales);
#pragma unroll
    for (int i = 0; i < VEC; ++i) { stored[i] = apply_affine<T, CAST_BEFORE_AFFINE, GEMMA>(values[i], scale, scales[i]); }
    iluvatar_store<T, VEC>(out + col, stored);
  }
}

template<typename T, bool CAST_BEFORE_AFFINE, bool GEMMA = false>
__global__ void rmsnorm_scalar(const T* __restrict__ x, const T* __restrict__ weight, T* __restrict__ y, int n,
                               long long stride_x, float eps) {
  const T* row = x + static_cast<long long>(blockIdx.x) * stride_x;
  T* out = y + static_cast<long long>(blockIdx.x) * n;
  float sum = 0.f;
  for (int col = static_cast<int>(threadIdx.x); col < n; col += static_cast<int>(blockDim.x)) {
    float value = iluvatar_as_float(row[col]);
    sum += value * value;
  }
  const float scale = rms_scale(block_sum(sum), n, eps);
  for (int col = static_cast<int>(threadIdx.x); col < n; col += static_cast<int>(blockDim.x)) {
    out[col] = iluvatar_from_float<T>(
        apply_affine<T, CAST_BEFORE_AFFINE, GEMMA>(iluvatar_as_float(row[col]), scale, iluvatar_as_float(weight[col])));
  }
}

template<typename T, int VEC, int ITERS, bool EXACT, bool CAST_BEFORE_AFFINE, bool GEMMA = false>
int launch_onepass(const void* x, const void* weight, void* y, int rows, int n, long long stride_x, float eps, int threads,
                   cudaStream_t stream) {
  rmsnorm_onepass<T, VEC, ITERS, EXACT, CAST_BEFORE_AFFINE, GEMMA><<<rows, threads, 0, stream>>>(
      static_cast<const T*>(x), static_cast<const T*>(weight), static_cast<T*>(y), n, stride_x, eps);
  return static_cast<int>(cudaGetLastError());
}

template<typename T, int VEC, bool CAST_BEFORE_AFFINE, bool GEMMA = false>
int launch_vec(const void* x, const void* weight, void* y, int rows, int n, long long stride_x, float eps,
               cudaStream_t stream) {
  const int slots = n / VEC;
  int threads = 0;
  int iters = 0;
  bool exact = false;
  if (pick_onepass(slots, 3, &threads, &iters, &exact)) {
    if (exact) {
      if (iters == 1) {
        return launch_onepass<T, VEC, 1, true, CAST_BEFORE_AFFINE, GEMMA>(x, weight, y, rows, n, stride_x, eps, threads,
                                                                          stream);
      }
      if (iters == 2) {
        return launch_onepass<T, VEC, 2, true, CAST_BEFORE_AFFINE, GEMMA>(x, weight, y, rows, n, stride_x, eps, threads,
                                                                          stream);
      }
      return launch_onepass<T, VEC, 3, true, CAST_BEFORE_AFFINE, GEMMA>(x, weight, y, rows, n, stride_x, eps, threads, stream);
    }
    if (iters == 1) {
      return launch_onepass<T, VEC, 1, false, CAST_BEFORE_AFFINE, GEMMA>(x, weight, y, rows, n, stride_x, eps, threads,
                                                                         stream);
    }
    if (iters == 2) {
      return launch_onepass<T, VEC, 2, false, CAST_BEFORE_AFFINE, GEMMA>(x, weight, y, rows, n, stride_x, eps, threads,
                                                                         stream);
    }
    return launch_onepass<T, VEC, 3, false, CAST_BEFORE_AFFINE, GEMMA>(x, weight, y, rows, n, stride_x, eps, threads, stream);
  }
  threads = choose_twopass_threads(slots);
  rmsnorm_twopass<T, VEC, CAST_BEFORE_AFFINE, GEMMA><<<rows, threads, 0, stream>>>(
      static_cast<const T*>(x), static_cast<const T*>(weight), static_cast<T*>(y), n, stride_x, eps);
  return static_cast<int>(cudaGetLastError());
}

template<typename T, bool CAST_BEFORE_AFFINE, bool GEMMA = false>
int launch_scalar(const void* x, const void* weight, void* y, int rows, int n, long long stride_x, float eps,
                  cudaStream_t stream) {
  const int threads = choose_twopass_threads(n);
  rmsnorm_scalar<T, CAST_BEFORE_AFFINE, GEMMA><<<rows, threads, 0, stream>>>(
      static_cast<const T*>(x), static_cast<const T*>(weight), static_cast<T*>(y), n, stride_x, eps);
  return static_cast<int>(cudaGetLastError());
}

template<typename T, bool CAST_BEFORE_AFFINE, bool GEMMA = false>
int dispatch_rmsnorm(const void* x, const void* weight, void* y, int rows, int n, long long stride_x, float eps,
                     cudaStream_t stream) {
  const auto address = reinterpret_cast<uintptr_t>(x);
  const auto weight_address = reinterpret_cast<uintptr_t>(weight);
  const auto out_address = reinterpret_cast<uintptr_t>(y);
  auto aligned = [&](int vec) {
    const int bytes = vec * static_cast<int>(sizeof(T));
    return n % vec == 0 && stride_x % vec == 0 && address % bytes == 0 && weight_address % bytes == 0
           && out_address % bytes == 0;
  };
  if (aligned(8)) { return launch_vec<T, 8, CAST_BEFORE_AFFINE, GEMMA>(x, weight, y, rows, n, stride_x, eps, stream); }
  if (aligned(4)) { return launch_vec<T, 4, CAST_BEFORE_AFFINE, GEMMA>(x, weight, y, rows, n, stride_x, eps, stream); }
  if constexpr (sizeof(T) == 2) {
    if (aligned(2)) { return launch_vec<T, 2, CAST_BEFORE_AFFINE, GEMMA>(x, weight, y, rows, n, stride_x, eps, stream); }
  }
  return launch_scalar<T, CAST_BEFORE_AFFINE, GEMMA>(x, weight, y, rows, n, stride_x, eps, stream);
}

// ---------------------------------------------------------------------------
// Fused residual add + RMSNorm (in-place on x and residual; standard & Gemma)
// ---------------------------------------------------------------------------

template<typename T, int VEC, int ITERS, bool EXACT, bool GEMMA>
__global__ void fused_add_rmsnorm_onepass(T* __restrict__ x, T* __restrict__ residual, const T* __restrict__ weight, int n,
                                          long long stride_x, long long stride_r, float eps) {
  T* x_row = x + static_cast<long long>(blockIdx.x) * stride_x;
  T* r_row = residual + static_cast<long long>(blockIdx.x) * stride_r;
  const int step = static_cast<int>(blockDim.x) * VEC;
  const int base = static_cast<int>(threadIdx.x) * VEC;
  constexpr bool kPreloadWeight = (ITERS == 1) && (VEC <= 8);
  float values[ITERS][VEC];
  float preloaded_w[kPreloadWeight ? VEC : 1];
  float sum = 0.f;
#pragma unroll
  for (int iter = 0; iter < ITERS; ++iter) {
    const int col = base + iter * step;
    if constexpr (EXACT) {
      float xv[VEC];
      float rv[VEC];
      iluvatar_load<T, VEC>(x_row + col, xv);
      iluvatar_load<T, VEC>(r_row + col, rv);
      if constexpr (kPreloadWeight) { iluvatar_load<T, VEC>(weight + col, preloaded_w); }
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        float added = xv[i] + rv[i];
        if constexpr (GEMMA) { added = iluvatar_round_float<T>(added); }
        values[iter][i] = added;
        sum += added * added;
      }
      iluvatar_store<T, VEC>(r_row + col, values[iter]);
    } else {
      if (col < n) {
        float xv[VEC];
        float rv[VEC];
        iluvatar_load<T, VEC>(x_row + col, xv);
        iluvatar_load<T, VEC>(r_row + col, rv);
        if constexpr (kPreloadWeight) { iluvatar_load<T, VEC>(weight + col, preloaded_w); }
#pragma unroll
        for (int i = 0; i < VEC; ++i) {
          float added = xv[i] + rv[i];
          if constexpr (GEMMA) { added = iluvatar_round_float<T>(added); }
          values[iter][i] = added;
          sum += added * added;
        }
        iluvatar_store<T, VEC>(r_row + col, values[iter]);
      }
    }
  }
  const float scale = rms_scale(block_sum(sum), n, eps);
#pragma unroll
  for (int iter = 0; iter < ITERS; ++iter) {
    const int col = base + iter * step;
    if constexpr (EXACT) {
      float stored[VEC];
      if constexpr (kPreloadWeight) {
#pragma unroll
        for (int i = 0; i < VEC; ++i) {
          float mult = GEMMA ? (1.f + preloaded_w[i]) : preloaded_w[i];
          stored[i] = values[iter][i] * scale * mult;
        }
      } else {
        float weights[VEC];
        iluvatar_load<T, VEC>(weight + col, weights);
#pragma unroll
        for (int i = 0; i < VEC; ++i) {
          float mult = GEMMA ? (1.f + weights[i]) : weights[i];
          stored[i] = values[iter][i] * scale * mult;
        }
      }
      iluvatar_store<T, VEC>(x_row + col, stored);
    } else {
      if (col < n) {
        float stored[VEC];
        if constexpr (kPreloadWeight) {
#pragma unroll
          for (int i = 0; i < VEC; ++i) {
            float mult = GEMMA ? (1.f + preloaded_w[i]) : preloaded_w[i];
            stored[i] = values[iter][i] * scale * mult;
          }
        } else {
          float weights[VEC];
          iluvatar_load<T, VEC>(weight + col, weights);
#pragma unroll
          for (int i = 0; i < VEC; ++i) {
            float mult = GEMMA ? (1.f + weights[i]) : weights[i];
            stored[i] = values[iter][i] * scale * mult;
          }
        }
        iluvatar_store<T, VEC>(x_row + col, stored);
      }
    }
  }
}

template<typename T, int VEC, bool GEMMA>
__global__ void fused_add_rmsnorm_twopass(T* __restrict__ x, T* __restrict__ residual, const T* __restrict__ weight, int n,
                                          long long stride_x, long long stride_r, float eps) {
  T* x_row = x + static_cast<long long>(blockIdx.x) * stride_x;
  T* r_row = residual + static_cast<long long>(blockIdx.x) * stride_r;
  float sum = 0.f;
  const int step = static_cast<int>(blockDim.x) * VEC;
  for (int col = static_cast<int>(threadIdx.x) * VEC; col < n; col += step) {
    float xv[VEC];
    float rv[VEC];
    iluvatar_load<T, VEC>(x_row + col, xv);
    iluvatar_load<T, VEC>(r_row + col, rv);
#pragma unroll
    for (int i = 0; i < VEC; ++i) {
      float v = xv[i] + rv[i];
      if constexpr (GEMMA) { v = iluvatar_round_float<T>(v); }
      sum += v * v;
    }
  }
  const float scale = rms_scale(block_sum(sum), n, eps);
  for (int col = static_cast<int>(threadIdx.x) * VEC; col < n; col += step) {
    float xv[VEC];
    float rv[VEC];
    float scales[VEC];
    float added[VEC];
    float stored[VEC];
    iluvatar_load<T, VEC>(x_row + col, xv);
    iluvatar_load<T, VEC>(r_row + col, rv);
    iluvatar_load<T, VEC>(weight + col, scales);
#pragma unroll
    for (int i = 0; i < VEC; ++i) {
      float v = xv[i] + rv[i];
      if constexpr (GEMMA) { v = iluvatar_round_float<T>(v); }
      added[i] = v;
      float mult = GEMMA ? (1.f + scales[i]) : scales[i];
      stored[i] = v * scale * mult;
    }
    iluvatar_store<T, VEC>(r_row + col, added);
    iluvatar_store<T, VEC>(x_row + col, stored);
  }
}

template<typename T, bool GEMMA>
__global__ void fused_add_rmsnorm_scalar(T* __restrict__ x, T* __restrict__ residual, const T* __restrict__ weight, int n,
                                         long long stride_x, long long stride_r, float eps) {
  T* x_row = x + static_cast<long long>(blockIdx.x) * stride_x;
  T* r_row = residual + static_cast<long long>(blockIdx.x) * stride_r;
  float sum = 0.f;
  for (int col = static_cast<int>(threadIdx.x); col < n; col += static_cast<int>(blockDim.x)) {
    float v = iluvatar_as_float(x_row[col]) + iluvatar_as_float(r_row[col]);
    if constexpr (GEMMA) { v = iluvatar_round_float<T>(v); }
    sum += v * v;
  }
  const float scale = rms_scale(block_sum(sum), n, eps);
  for (int col = static_cast<int>(threadIdx.x); col < n; col += static_cast<int>(blockDim.x)) {
    float v = iluvatar_as_float(x_row[col]) + iluvatar_as_float(r_row[col]);
    if constexpr (GEMMA) { v = iluvatar_round_float<T>(v); }
    float w = iluvatar_as_float(weight[col]);
    float mult = GEMMA ? (1.f + w) : w;
    r_row[col] = iluvatar_from_float<T>(v);
    x_row[col] = iluvatar_from_float<T>(v * scale * mult);
  }
}

template<typename T, int VEC, bool GEMMA>
int launch_fused_add_vec(void* x, void* residual, const void* weight, int rows, int n, long long stride_x, long long stride_r,
                         float eps, cudaStream_t stream) {
  const int slots = n / VEC;
  int threads = 0;
  int iters = 0;
  bool exact = false;
  if (pick_onepass(slots, 3, &threads, &iters, &exact)) {
    if (exact) {
      if (iters == 1) {
        fused_add_rmsnorm_onepass<T, VEC, 1, true, GEMMA><<<rows, threads, 0, stream>>>(
            static_cast<T*>(x), static_cast<T*>(residual), static_cast<const T*>(weight), n, stride_x, stride_r, eps);
        return static_cast<int>(cudaGetLastError());
      }
      if (iters == 2) {
        fused_add_rmsnorm_onepass<T, VEC, 2, true, GEMMA><<<rows, threads, 0, stream>>>(
            static_cast<T*>(x), static_cast<T*>(residual), static_cast<const T*>(weight), n, stride_x, stride_r, eps);
        return static_cast<int>(cudaGetLastError());
      }
      fused_add_rmsnorm_onepass<T, VEC, 3, true, GEMMA><<<rows, threads, 0, stream>>>(
          static_cast<T*>(x), static_cast<T*>(residual), static_cast<const T*>(weight), n, stride_x, stride_r, eps);
      return static_cast<int>(cudaGetLastError());
    }
    if (iters == 1) {
      fused_add_rmsnorm_onepass<T, VEC, 1, false, GEMMA><<<rows, threads, 0, stream>>>(
          static_cast<T*>(x), static_cast<T*>(residual), static_cast<const T*>(weight), n, stride_x, stride_r, eps);
      return static_cast<int>(cudaGetLastError());
    }
    if (iters == 2) {
      fused_add_rmsnorm_onepass<T, VEC, 2, false, GEMMA><<<rows, threads, 0, stream>>>(
          static_cast<T*>(x), static_cast<T*>(residual), static_cast<const T*>(weight), n, stride_x, stride_r, eps);
      return static_cast<int>(cudaGetLastError());
    }
    fused_add_rmsnorm_onepass<T, VEC, 3, false, GEMMA><<<rows, threads, 0, stream>>>(
        static_cast<T*>(x), static_cast<T*>(residual), static_cast<const T*>(weight), n, stride_x, stride_r, eps);
    return static_cast<int>(cudaGetLastError());
  }
  threads = choose_twopass_threads(slots);
  fused_add_rmsnorm_twopass<T, VEC, GEMMA><<<rows, threads, 0, stream>>>(
      static_cast<T*>(x), static_cast<T*>(residual), static_cast<const T*>(weight), n, stride_x, stride_r, eps);
  return static_cast<int>(cudaGetLastError());
}

template<typename T, bool GEMMA>
int dispatch_fused_add(void* x, void* residual, const void* weight, int rows, int n, long long stride_x, long long stride_r,
                       float eps, cudaStream_t stream) {
  const auto x_addr = reinterpret_cast<uintptr_t>(x);
  const auto r_addr = reinterpret_cast<uintptr_t>(residual);
  const auto w_addr = reinterpret_cast<uintptr_t>(weight);
  auto aligned = [&](int vec) {
    const int bytes = vec * static_cast<int>(sizeof(T));
    return n % vec == 0 && stride_x % vec == 0 && stride_r % vec == 0 && x_addr % bytes == 0 && r_addr % bytes == 0
           && w_addr % bytes == 0;
  };
  if (aligned(8)) { return launch_fused_add_vec<T, 8, GEMMA>(x, residual, weight, rows, n, stride_x, stride_r, eps, stream); }
  if (aligned(4)) { return launch_fused_add_vec<T, 4, GEMMA>(x, residual, weight, rows, n, stride_x, stride_r, eps, stream); }
  if constexpr (sizeof(T) == 2) {
    if (aligned(2)) { return launch_fused_add_vec<T, 2, GEMMA>(x, residual, weight, rows, n, stride_x, stride_r, eps, stream); }
  }
  const int threads = choose_twopass_threads(n);
  fused_add_rmsnorm_scalar<T, GEMMA><<<rows, threads, 0, stream>>>(static_cast<T*>(x), static_cast<T*>(residual),
                                                                   static_cast<const T*>(weight), n, stride_x, stride_r, eps);
  return static_cast<int>(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Fused RMSNorm + SiLU gate multiply (Qwen3.5 / MiniCPM semantics)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float silu_f32(float g) { return g / (1.f + expf(-g)); }

template<typename T, int VEC, int ITERS, bool EXACT>
__global__ void rmsnorm_silu_mul_onepass(const T* __restrict__ x, const T* __restrict__ gate, const T* __restrict__ weight,
                                         T* __restrict__ y, int n, long long stride_x, long long stride_g, float eps) {
  const T* x_row = x + static_cast<long long>(blockIdx.x) * stride_x;
  const T* g_row = gate + static_cast<long long>(blockIdx.x) * stride_g;
  T* out = y + static_cast<long long>(blockIdx.x) * n;
  const int step = static_cast<int>(blockDim.x) * VEC;
  const int base = static_cast<int>(threadIdx.x) * VEC;
  float values[ITERS][VEC];
  float sum = 0.f;
#pragma unroll
  for (int iter = 0; iter < ITERS; ++iter) {
    const int col = base + iter * step;
    if constexpr (EXACT) {
      iluvatar_load<T, VEC>(x_row + col, values[iter]);
#pragma unroll
      for (int i = 0; i < VEC; ++i) { sum += values[iter][i] * values[iter][i]; }
    } else {
      if (col < n) {
        iluvatar_load<T, VEC>(x_row + col, values[iter]);
#pragma unroll
        for (int i = 0; i < VEC; ++i) { sum += values[iter][i] * values[iter][i]; }
      }
    }
  }
  const float scale = rms_scale(block_sum(sum), n, eps);
#pragma unroll
  for (int iter = 0; iter < ITERS; ++iter) {
    const int col = base + iter * step;
    if constexpr (EXACT) {
      float gates[VEC];
      float weights[VEC];
      float stored[VEC];
      iluvatar_load<T, VEC>(g_row + col, gates);
      iluvatar_load<T, VEC>(weight + col, weights);
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        float norm_rounded = iluvatar_round_float<T>(values[iter][i] * scale);
        stored[i] = norm_rounded * weights[i] * silu_f32(gates[i]);
      }
      iluvatar_store<T, VEC>(out + col, stored);
    } else {
      if (col < n) {
        float gates[VEC];
        float weights[VEC];
        float stored[VEC];
        iluvatar_load<T, VEC>(g_row + col, gates);
        iluvatar_load<T, VEC>(weight + col, weights);
#pragma unroll
        for (int i = 0; i < VEC; ++i) {
          float norm_rounded = iluvatar_round_float<T>(values[iter][i] * scale);
          stored[i] = norm_rounded * weights[i] * silu_f32(gates[i]);
        }
        iluvatar_store<T, VEC>(out + col, stored);
      }
    }
  }
}

template<typename T, int VEC>
__global__ void rmsnorm_silu_mul_twopass(const T* __restrict__ x, const T* __restrict__ gate, const T* __restrict__ weight,
                                         T* __restrict__ y, int n, long long stride_x, long long stride_g, float eps) {
  const T* x_row = x + static_cast<long long>(blockIdx.x) * stride_x;
  const T* g_row = gate + static_cast<long long>(blockIdx.x) * stride_g;
  T* out = y + static_cast<long long>(blockIdx.x) * n;
  float sum = 0.f;
  const int step = static_cast<int>(blockDim.x) * VEC;
  for (int col = static_cast<int>(threadIdx.x) * VEC; col < n; col += step) {
    float values[VEC];
    iluvatar_load<T, VEC>(x_row + col, values);
#pragma unroll
    for (int i = 0; i < VEC; ++i) { sum += values[i] * values[i]; }
  }
  const float scale = rms_scale(block_sum(sum), n, eps);
  for (int col = static_cast<int>(threadIdx.x) * VEC; col < n; col += step) {
    float values[VEC];
    float gates[VEC];
    float scales[VEC];
    float stored[VEC];
    iluvatar_load<T, VEC>(x_row + col, values);
    iluvatar_load<T, VEC>(g_row + col, gates);
    iluvatar_load<T, VEC>(weight + col, scales);
#pragma unroll
    for (int i = 0; i < VEC; ++i) {
      float norm_rounded = iluvatar_round_float<T>(values[i] * scale);
      stored[i] = norm_rounded * scales[i] * silu_f32(gates[i]);
    }
    iluvatar_store<T, VEC>(out + col, stored);
  }
}

template<typename T>
__global__ void rmsnorm_silu_mul_scalar(const T* __restrict__ x, const T* __restrict__ gate, const T* __restrict__ weight,
                                        T* __restrict__ y, int n, long long stride_x, long long stride_g, float eps) {
  const T* x_row = x + static_cast<long long>(blockIdx.x) * stride_x;
  const T* g_row = gate + static_cast<long long>(blockIdx.x) * stride_g;
  T* out = y + static_cast<long long>(blockIdx.x) * n;
  float sum = 0.f;
  for (int col = static_cast<int>(threadIdx.x); col < n; col += static_cast<int>(blockDim.x)) {
    float value = iluvatar_as_float(x_row[col]);
    sum += value * value;
  }
  const float scale = rms_scale(block_sum(sum), n, eps);
  for (int col = static_cast<int>(threadIdx.x); col < n; col += static_cast<int>(blockDim.x)) {
    float norm_rounded = iluvatar_round_float<T>(iluvatar_as_float(x_row[col]) * scale);
    float g = iluvatar_as_float(g_row[col]);
    float w = iluvatar_as_float(weight[col]);
    out[col] = iluvatar_from_float<T>(norm_rounded * w * silu_f32(g));
  }
}

template<typename T, int VEC>
int launch_silu_mul_vec(const void* x, const void* gate, const void* weight, void* y, int rows, int n, long long stride_x,
                        long long stride_g, float eps, cudaStream_t stream) {
  const int slots = n / VEC;
  int threads = 0;
  int iters = 0;
  bool exact = false;
  if (pick_onepass(slots, 3, &threads, &iters, &exact)) {
    if (exact) {
      if (iters == 1) {
        rmsnorm_silu_mul_onepass<T, VEC, 1, true>
            <<<rows, threads, 0, stream>>>(static_cast<const T*>(x), static_cast<const T*>(gate), static_cast<const T*>(weight),
                                           static_cast<T*>(y), n, stride_x, stride_g, eps);
        return static_cast<int>(cudaGetLastError());
      }
      if (iters == 2) {
        rmsnorm_silu_mul_onepass<T, VEC, 2, true>
            <<<rows, threads, 0, stream>>>(static_cast<const T*>(x), static_cast<const T*>(gate), static_cast<const T*>(weight),
                                           static_cast<T*>(y), n, stride_x, stride_g, eps);
        return static_cast<int>(cudaGetLastError());
      }
      rmsnorm_silu_mul_onepass<T, VEC, 3, true>
          <<<rows, threads, 0, stream>>>(static_cast<const T*>(x), static_cast<const T*>(gate), static_cast<const T*>(weight),
                                         static_cast<T*>(y), n, stride_x, stride_g, eps);
      return static_cast<int>(cudaGetLastError());
    }
    if (iters == 1) {
      rmsnorm_silu_mul_onepass<T, VEC, 1, false>
          <<<rows, threads, 0, stream>>>(static_cast<const T*>(x), static_cast<const T*>(gate), static_cast<const T*>(weight),
                                         static_cast<T*>(y), n, stride_x, stride_g, eps);
      return static_cast<int>(cudaGetLastError());
    }
    if (iters == 2) {
      rmsnorm_silu_mul_onepass<T, VEC, 2, false>
          <<<rows, threads, 0, stream>>>(static_cast<const T*>(x), static_cast<const T*>(gate), static_cast<const T*>(weight),
                                         static_cast<T*>(y), n, stride_x, stride_g, eps);
      return static_cast<int>(cudaGetLastError());
    }
    rmsnorm_silu_mul_onepass<T, VEC, 3, false>
        <<<rows, threads, 0, stream>>>(static_cast<const T*>(x), static_cast<const T*>(gate), static_cast<const T*>(weight),
                                       static_cast<T*>(y), n, stride_x, stride_g, eps);
    return static_cast<int>(cudaGetLastError());
  }
  threads = choose_twopass_threads(slots);
  rmsnorm_silu_mul_twopass<T, VEC><<<rows, threads, 0, stream>>>(static_cast<const T*>(x), static_cast<const T*>(gate),
                                                                 static_cast<const T*>(weight), static_cast<T*>(y), n, stride_x,
                                                                 stride_g, eps);
  return static_cast<int>(cudaGetLastError());
}

template<typename T>
int dispatch_silu_mul(const void* x, const void* gate, const void* weight, void* y, int rows, int n, long long stride_x,
                      long long stride_g, float eps, cudaStream_t stream) {
  const auto x_addr = reinterpret_cast<uintptr_t>(x);
  const auto g_addr = reinterpret_cast<uintptr_t>(gate);
  const auto w_addr = reinterpret_cast<uintptr_t>(weight);
  const auto y_addr = reinterpret_cast<uintptr_t>(y);
  auto aligned = [&](int vec) {
    const int bytes = vec * static_cast<int>(sizeof(T));
    return n % vec == 0 && stride_x % vec == 0 && stride_g % vec == 0 && x_addr % bytes == 0 && g_addr % bytes == 0
           && w_addr % bytes == 0 && y_addr % bytes == 0;
  };
  if (aligned(8)) { return launch_silu_mul_vec<T, 8>(x, gate, weight, y, rows, n, stride_x, stride_g, eps, stream); }
  if (aligned(4)) { return launch_silu_mul_vec<T, 4>(x, gate, weight, y, rows, n, stride_x, stride_g, eps, stream); }
  if constexpr (sizeof(T) == 2) {
    if (aligned(2)) { return launch_silu_mul_vec<T, 2>(x, gate, weight, y, rows, n, stride_x, stride_g, eps, stream); }
  }
  const int threads = choose_twopass_threads(n);
  rmsnorm_silu_mul_scalar<T><<<rows, threads, 0, stream>>>(static_cast<const T*>(x), static_cast<const T*>(gate),
                                                           static_cast<const T*>(weight), static_cast<T*>(y), n, stride_x,
                                                           stride_g, eps);
  return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" int phyai_iluvatar_rmsnorm(const void* x, const void* weight, void* y, int rows, int n, long long stride_x,
                                      float eps, int dtype, void* stream) {
  if (rows == 0 || n == 0) { return 0; }
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  if (dtype == 0) { return dispatch_rmsnorm<__half, false, false>(x, weight, y, rows, n, stride_x, eps, cuda_stream); }
  if (dtype == 1) { return dispatch_rmsnorm<__ix_bfloat16, false, false>(x, weight, y, rows, n, stride_x, eps, cuda_stream); }
  if (dtype == 2) { return dispatch_rmsnorm<float, false, false>(x, weight, y, rows, n, stride_x, eps, cuda_stream); }
  return 1;
}

extern "C" int phyai_iluvatar_gemma_rmsnorm(const void* x, const void* weight, void* y, int rows, int n, long long stride_x,
                                            float eps, int dtype, void* stream) {
  if (rows == 0 || n == 0) { return 0; }
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  if (dtype == 0) { return dispatch_rmsnorm<__half, false, true>(x, weight, y, rows, n, stride_x, eps, cuda_stream); }
  if (dtype == 1) { return dispatch_rmsnorm<__ix_bfloat16, false, true>(x, weight, y, rows, n, stride_x, eps, cuda_stream); }
  if (dtype == 2) { return dispatch_rmsnorm<float, false, true>(x, weight, y, rows, n, stride_x, eps, cuda_stream); }
  return 1;
}

extern "C" int phyai_iluvatar_rmsnorm_cast_affine(const void* x, const void* weight, void* y, int rows, int n,
                                                  long long stride_x, float eps, int dtype, void* stream) {
  if (rows == 0 || n == 0) { return 0; }
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  if (dtype == 0) { return dispatch_rmsnorm<__half, true>(x, weight, y, rows, n, stride_x, eps, cuda_stream); }
  if (dtype == 1) { return dispatch_rmsnorm<__ix_bfloat16, true>(x, weight, y, rows, n, stride_x, eps, cuda_stream); }
  if (dtype == 2) { return dispatch_rmsnorm<float, true>(x, weight, y, rows, n, stride_x, eps, cuda_stream); }
  return 1;
}

extern "C" int phyai_iluvatar_fused_add_rmsnorm(void* x, void* residual, const void* weight, int rows, int n,
                                                long long stride_x, long long stride_r, float eps, int gemma, int dtype,
                                                void* stream) {
  if (rows == 0 || n == 0) { return 0; }
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  if (dtype == 0) {
    return gemma ? dispatch_fused_add<__half, true>(x, residual, weight, rows, n, stride_x, stride_r, eps, cuda_stream)
                 : dispatch_fused_add<__half, false>(x, residual, weight, rows, n, stride_x, stride_r, eps, cuda_stream);
  }
  if (dtype == 1) {
    return gemma ? dispatch_fused_add<__ix_bfloat16, true>(x, residual, weight, rows, n, stride_x, stride_r, eps, cuda_stream)
                 : dispatch_fused_add<__ix_bfloat16, false>(x, residual, weight, rows, n, stride_x, stride_r, eps, cuda_stream);
  }
  if (dtype == 2) {
    return gemma ? dispatch_fused_add<float, true>(x, residual, weight, rows, n, stride_x, stride_r, eps, cuda_stream)
                 : dispatch_fused_add<float, false>(x, residual, weight, rows, n, stride_x, stride_r, eps, cuda_stream);
  }
  return 1;
}

extern "C" int phyai_iluvatar_rmsnorm_silu_mul(const void* x, const void* gate, const void* weight, void* y, int rows, int n,
                                               long long stride_x, long long stride_g, float eps, int dtype, void* stream) {
  if (rows == 0 || n == 0) { return 0; }
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  if (dtype == 0) { return dispatch_silu_mul<__half>(x, gate, weight, y, rows, n, stride_x, stride_g, eps, cuda_stream); }
  if (dtype == 1) {
    return dispatch_silu_mul<__ix_bfloat16>(x, gate, weight, y, rows, n, stride_x, stride_g, eps, cuda_stream);
  }
  if (dtype == 2) { return dispatch_silu_mul<float>(x, gate, weight, y, rows, n, stride_x, stride_g, eps, cuda_stream); }
  return 1;
}

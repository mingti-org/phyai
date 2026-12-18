// LayerNorm and AdaRMSNorm for Iluvatar GPU (64-lane warp).
// Allows all warp-multiple block sizes in {64, 128, 192, 256} so non-power-of-2
// hidden dimensions like 3072 use 192 threads x 2 iters instead of 128 x 3,
// keeping VGPRs within Iluvatar GPU's 32-VGPR 100%-occupancy budget. Predicated
// register caching covers non-divisible widths (e.g. 2560, 3584) in a single
// global read pass.

#include "vector_io.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int kWarp = 64;
constexpr int kMaxWarps = 4;
constexpr int kMaxThreads = kWarp * kMaxWarps;

extern "C" __device__ float __ivcorex_readlanef(float value, int lane);
extern "C" __device__ float __ivcorex_rcpf(float value);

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
  __syncthreads();
  return __ivcorex_readlanef(total, 0);
}

int choose_loop_threads(int slots) {
  int threads = kWarp;
  while ((threads << 1) <= slots && threads < kMaxThreads) { threads <<= 1; }
  return threads;
}

// Pick warp-multiple threads in {256, 192, 128, 64} and ITERS for single-pass
// register execution. Prefers exact division and minimal ITERS (keeping
// ITERS * VEC <= 16 whenever possible so VGPR <= 32 for 100% occupancy).
bool pick_regs(int slots, int vec, int* threads, int* iters, bool* exact) {
  if (slots <= 0) { return false; }
  constexpr int kCandidates[4] = {256, 192, 128, 64};
  // Pass 1: exact match keeping register footprint <= 16 floats (100% occ).
  for (int c : kCandidates) {
    if (c <= slots && slots % c == 0) {
      const int count = slots / c;
      if (count >= 1 && count <= 16 && count * vec <= 16) {
        *threads = c;
        *iters = count;
        *exact = true;
        return true;
      }
    }
  }
  // Pass 2: predicated single-pass keeping register footprint <= 16 floats
  // (covers e.g. 2560, 3584 at VEC=8 with 256 threads x 2 iters).
  if (vec == 8 || vec == 4) {
    for (int it = 1; it <= 2; ++it) {
      if (it * vec <= 16) {
        const int needed = (slots + it - 1) / it;
        if (needed <= kMaxThreads) {
          *threads = ((needed + kWarp - 1) / kWarp) * kWarp;
          *iters = it;
          *exact = false;
          return true;
        }
      }
    }
  }
  // Pass 3: exact match up to 32 floats per thread (e.g. cols = 6144..8192).
  for (int c : kCandidates) {
    if (c <= slots && slots % c == 0) {
      const int count = slots / c;
      if (count >= 1 && count <= 16 && count * vec <= 32) {
        *threads = c;
        *iters = count;
        *exact = true;
        return true;
      }
    }
  }
  return false;
}

template<typename T, int VEC, int ITERS, bool EXACT>
__global__ void layernorm_regs(const T* __restrict__ x, const T* __restrict__ weight, const T* __restrict__ bias,
                               T* __restrict__ y, int n, long long stride_x, float eps) {
  const T* row = x + static_cast<long long>(blockIdx.x) * stride_x;
  T* out = y + static_cast<long long>(blockIdx.x) * n;
  const int step = static_cast<int>(blockDim.x) * VEC;
  const int base = static_cast<int>(threadIdx.x) * VEC;
  const float inv_n = __ivcorex_rcpf(static_cast<float>(n));
  float values[ITERS][VEC];
  float sum = 0.f;
#pragma unroll
  for (int iter = 0; iter < ITERS; ++iter) {
    const int col = base + iter * step;
    if constexpr (EXACT) {
      iluvatar_load<T, VEC>(row + col, values[iter]);
#pragma unroll
      for (int i = 0; i < VEC; ++i) { sum += values[iter][i]; }
    } else {
      if (col < n) {
        iluvatar_load<T, VEC>(row + col, values[iter]);
#pragma unroll
        for (int i = 0; i < VEC; ++i) { sum += values[iter][i]; }
      }
    }
  }
  const float mean = block_sum(sum) * inv_n;
  float var = 0.f;
#pragma unroll
  for (int iter = 0; iter < ITERS; ++iter) {
    const int col = base + iter * step;
    if constexpr (EXACT) {
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        const float diff = values[iter][i] - mean;
        values[iter][i] = diff;
        var += diff * diff;
      }
    } else {
      if (col < n) {
#pragma unroll
        for (int i = 0; i < VEC; ++i) {
          const float diff = values[iter][i] - mean;
          values[iter][i] = diff;
          var += diff * diff;
        }
      }
    }
  }
  const float rstd = rsqrtf(block_sum(var) * inv_n + eps);
#pragma unroll
  for (int iter = 0; iter < ITERS; ++iter) {
    const int col = base + iter * step;
    if constexpr (EXACT) {
      float scale[VEC];
      float shift[VEC]{};
      float stored[VEC];
      iluvatar_load<T, VEC>(weight + col, scale);
      if (bias != nullptr) { iluvatar_load<T, VEC>(bias + col, shift); }
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        float result = values[iter][i] * rstd * scale[i];
        if (bias != nullptr) { result += shift[i]; }
        stored[i] = result;
      }
      iluvatar_store<T, VEC>(out + col, stored);
    } else {
      if (col < n) {
        float scale[VEC];
        float shift[VEC]{};
        float stored[VEC];
        iluvatar_load<T, VEC>(weight + col, scale);
        if (bias != nullptr) { iluvatar_load<T, VEC>(bias + col, shift); }
#pragma unroll
        for (int i = 0; i < VEC; ++i) {
          float result = values[iter][i] * rstd * scale[i];
          if (bias != nullptr) { result += shift[i]; }
          stored[i] = result;
        }
        iluvatar_store<T, VEC>(out + col, stored);
      }
    }
  }
}

template<typename T, int VEC>
__global__ void layernorm_loop(const T* __restrict__ x, const T* __restrict__ weight, const T* __restrict__ bias,
                               T* __restrict__ y, int n, long long stride_x, float eps) {
  const T* row = x + static_cast<long long>(blockIdx.x) * stride_x;
  T* out = y + static_cast<long long>(blockIdx.x) * n;
  const int step = static_cast<int>(blockDim.x) * VEC;
  const float inv_n = __ivcorex_rcpf(static_cast<float>(n));
  float sum = 0.f;
  for (int col = static_cast<int>(threadIdx.x) * VEC; col < n; col += step) {
    float values[VEC];
    iluvatar_load<T, VEC>(row + col, values);
#pragma unroll
    for (int i = 0; i < VEC; ++i) { sum += values[i]; }
  }
  const float mean = block_sum(sum) * inv_n;
  float var = 0.f;
  for (int col = static_cast<int>(threadIdx.x) * VEC; col < n; col += step) {
    float values[VEC];
    iluvatar_load<T, VEC>(row + col, values);
#pragma unroll
    for (int i = 0; i < VEC; ++i) {
      const float diff = values[i] - mean;
      var += diff * diff;
    }
  }
  const float rstd = rsqrtf(block_sum(var) * inv_n + eps);
  for (int col = static_cast<int>(threadIdx.x) * VEC; col < n; col += step) {
    float values[VEC];
    float scale[VEC];
    float shift[VEC]{};
    float stored[VEC];
    iluvatar_load<T, VEC>(row + col, values);
    iluvatar_load<T, VEC>(weight + col, scale);
    if (bias != nullptr) { iluvatar_load<T, VEC>(bias + col, shift); }
#pragma unroll
    for (int i = 0; i < VEC; ++i) {
      float result = (values[i] - mean) * rstd * scale[i];
      if (bias != nullptr) { result += shift[i]; }
      stored[i] = result;
    }
    iluvatar_store<T, VEC>(out + col, stored);
  }
}

template<typename T>
__global__ void layernorm_scalar(const T* __restrict__ x, const T* __restrict__ weight, const T* __restrict__ bias,
                                 T* __restrict__ y, int n, long long stride_x, float eps) {
  const T* row = x + static_cast<long long>(blockIdx.x) * stride_x;
  T* out = y + static_cast<long long>(blockIdx.x) * n;
  const float inv_n = __ivcorex_rcpf(static_cast<float>(n));
  float sum = 0.f;
  for (int col = static_cast<int>(threadIdx.x); col < n; col += static_cast<int>(blockDim.x)) {
    sum += iluvatar_as_float(row[col]);
  }
  const float mean = block_sum(sum) * inv_n;
  float var = 0.f;
  for (int col = static_cast<int>(threadIdx.x); col < n; col += static_cast<int>(blockDim.x)) {
    const float diff = iluvatar_as_float(row[col]) - mean;
    var += diff * diff;
  }
  const float rstd = rsqrtf(block_sum(var) * inv_n + eps);
  for (int col = static_cast<int>(threadIdx.x); col < n; col += static_cast<int>(blockDim.x)) {
    float result = (iluvatar_as_float(row[col]) - mean) * rstd * iluvatar_as_float(weight[col]);
    if (bias != nullptr) { result += iluvatar_as_float(bias[col]); }
    out[col] = iluvatar_from_float<T>(result);
  }
}

template<typename T, int VEC, int ITERS, bool EXACT>
int launch_layernorm_regs(const void* x, const void* weight, const void* bias, void* y, int rows, int n, long long stride_x,
                          float eps, int threads, cudaStream_t stream) {
  layernorm_regs<T, VEC, ITERS, EXACT><<<rows, threads, 0, stream>>>(static_cast<const T*>(x), static_cast<const T*>(weight),
                                                                     static_cast<const T*>(bias), static_cast<T*>(y), n,
                                                                     stride_x, eps);
  return static_cast<int>(cudaGetLastError());
}

template<typename T, int VEC>
int launch_layernorm_vec(const void* x, const void* weight, const void* bias, void* y, int rows, int n, long long stride_x,
                         float eps, cudaStream_t stream) {
  const int slots = n / VEC;
  int threads = 0;
  int iters = 0;
  bool exact = false;
  if (pick_regs(slots, VEC, &threads, &iters, &exact)) {
    if (!exact) {
      if (iters == 1) {
        return launch_layernorm_regs<T, VEC, 1, false>(x, weight, bias, y, rows, n, stride_x, eps, threads, stream);
      }
      if constexpr (VEC * 2 <= 16) {
        if (iters == 2) {
          return launch_layernorm_regs<T, VEC, 2, false>(x, weight, bias, y, rows, n, stride_x, eps, threads, stream);
        }
      }
    } else {
      if constexpr (VEC * 1 <= 32) {
        if (iters == 1) {
          return launch_layernorm_regs<T, VEC, 1, true>(x, weight, bias, y, rows, n, stride_x, eps, threads, stream);
        }
      }
      if constexpr (VEC * 2 <= 32) {
        if (iters == 2) {
          return launch_layernorm_regs<T, VEC, 2, true>(x, weight, bias, y, rows, n, stride_x, eps, threads, stream);
        }
      }
      if constexpr (VEC * 3 <= 32) {
        if (iters == 3) {
          return launch_layernorm_regs<T, VEC, 3, true>(x, weight, bias, y, rows, n, stride_x, eps, threads, stream);
        }
      }
      if constexpr (VEC * 4 <= 32) {
        if (iters == 4) {
          return launch_layernorm_regs<T, VEC, 4, true>(x, weight, bias, y, rows, n, stride_x, eps, threads, stream);
        }
      }
      if constexpr (VEC * 8 <= 32) {
        if (iters == 8) {
          return launch_layernorm_regs<T, VEC, 8, true>(x, weight, bias, y, rows, n, stride_x, eps, threads, stream);
        }
      }
      if constexpr (VEC * 9 <= 32) {
        if (iters == 9) {
          return launch_layernorm_regs<T, VEC, 9, true>(x, weight, bias, y, rows, n, stride_x, eps, threads, stream);
        }
      }
      if constexpr (VEC * 16 <= 32) {
        if (iters == 16) {
          return launch_layernorm_regs<T, VEC, 16, true>(x, weight, bias, y, rows, n, stride_x, eps, threads, stream);
        }
      }
    }
  }
  threads = choose_loop_threads(slots);
  layernorm_loop<T, VEC><<<rows, threads, 0, stream>>>(static_cast<const T*>(x), static_cast<const T*>(weight),
                                                       static_cast<const T*>(bias), static_cast<T*>(y), n, stride_x, eps);
  return static_cast<int>(cudaGetLastError());
}

template<typename T>
int dispatch_layernorm(const void* x, const void* weight, const void* bias, void* y, int rows, int n, long long stride_x,
                       float eps, cudaStream_t stream) {
  const auto address = reinterpret_cast<uintptr_t>(x);
  const auto weight_address = reinterpret_cast<uintptr_t>(weight);
  const auto bias_address = reinterpret_cast<uintptr_t>(bias);
  const auto out_address = reinterpret_cast<uintptr_t>(y);
  auto aligned = [&](int vec) {
    const int bytes = vec * static_cast<int>(sizeof(T));
    const bool bias_ok = bias == nullptr || bias_address % static_cast<uintptr_t>(bytes) == 0;
    return n % vec == 0 && stride_x % vec == 0 && address % static_cast<uintptr_t>(bytes) == 0
           && weight_address % static_cast<uintptr_t>(bytes) == 0 && out_address % static_cast<uintptr_t>(bytes) == 0
           && bias_ok;
  };
  if constexpr (sizeof(T) == 2) {
    if (aligned(8)) { return launch_layernorm_vec<T, 8>(x, weight, bias, y, rows, n, stride_x, eps, stream); }
    if (aligned(4)) { return launch_layernorm_vec<T, 4>(x, weight, bias, y, rows, n, stride_x, eps, stream); }
    if (aligned(2)) { return launch_layernorm_vec<T, 2>(x, weight, bias, y, rows, n, stride_x, eps, stream); }
  } else if (aligned(4)) {
    return launch_layernorm_vec<T, 4>(x, weight, bias, y, rows, n, stride_x, eps, stream);
  }
  const int threads = choose_loop_threads(n);
  layernorm_scalar<T><<<rows, threads, 0, stream>>>(static_cast<const T*>(x), static_cast<const T*>(weight),
                                                    static_cast<const T*>(bias), static_cast<T*>(y), n, stride_x, eps);
  return static_cast<int>(cudaGetLastError());
}

template<typename T, int VEC, int ITERS, bool EXACT>
__global__ void adarms_regs(const T* __restrict__ x, const T* __restrict__ modulation, T* __restrict__ y, T* __restrict__ gate,
                            int n, long long stride_x, long long stride_mod, int group_size, float eps) {
  const int row = static_cast<int>(blockIdx.x);
  const T* src = x + static_cast<long long>(row) * stride_x;
  T* out = y + static_cast<long long>(row) * n;
  const T* mod = modulation + static_cast<long long>(row / group_size) * stride_mod;
  const int step = static_cast<int>(blockDim.x) * VEC;
  const int base = static_cast<int>(threadIdx.x) * VEC;
  float values[ITERS][VEC];
  float sum = 0.f;
#pragma unroll
  for (int iter = 0; iter < ITERS; ++iter) {
    const int col = base + iter * step;
    if constexpr (EXACT) {
      iluvatar_load<T, VEC>(src + col, values[iter]);
#pragma unroll
      for (int i = 0; i < VEC; ++i) { sum += values[iter][i] * values[iter][i]; }
    } else {
      if (col < n) {
        iluvatar_load<T, VEC>(src + col, values[iter]);
#pragma unroll
        for (int i = 0; i < VEC; ++i) { sum += values[iter][i] * values[iter][i]; }
      }
    }
  }
  const float rstd = rsqrtf(block_sum(sum) * __ivcorex_rcpf(static_cast<float>(n)) + eps);
  T* gate_row = gate + static_cast<long long>(row / group_size) * n;
  const bool write_gate = row % group_size == 0;
#pragma unroll
  for (int iter = 0; iter < ITERS; ++iter) {
    const int col = base + iter * step;
    if constexpr (EXACT) {
      float scale[VEC];
      float shift[VEC];
      float stored[VEC];
      iluvatar_load<T, VEC>(mod + col, scale);
      iluvatar_load<T, VEC>(mod + n + col, shift);
#pragma unroll
      for (int i = 0; i < VEC; ++i) { stored[i] = values[iter][i] * rstd * (1.f + scale[i]) + shift[i]; }
      iluvatar_store<T, VEC>(out + col, stored);
      if (write_gate) {
        float gate_values[VEC];
        iluvatar_load<T, VEC>(mod + 2 * n + col, gate_values);
        iluvatar_store<T, VEC>(gate_row + col, gate_values);
      }
    } else {
      if (col < n) {
        float scale[VEC];
        float shift[VEC];
        float stored[VEC];
        iluvatar_load<T, VEC>(mod + col, scale);
        iluvatar_load<T, VEC>(mod + n + col, shift);
#pragma unroll
        for (int i = 0; i < VEC; ++i) { stored[i] = values[iter][i] * rstd * (1.f + scale[i]) + shift[i]; }
        iluvatar_store<T, VEC>(out + col, stored);
        if (write_gate) {
          float gate_values[VEC];
          iluvatar_load<T, VEC>(mod + 2 * n + col, gate_values);
          iluvatar_store<T, VEC>(gate_row + col, gate_values);
        }
      }
    }
  }
}

template<typename T, int VEC>
__global__ void adarms_loop(const T* __restrict__ x, const T* __restrict__ modulation, T* __restrict__ y, T* __restrict__ gate,
                            int n, long long stride_x, long long stride_mod, int group_size, float eps) {
  const int row = static_cast<int>(blockIdx.x);
  const T* src = x + static_cast<long long>(row) * stride_x;
  T* out = y + static_cast<long long>(row) * n;
  const T* mod = modulation + static_cast<long long>(row / group_size) * stride_mod;
  const int step = static_cast<int>(blockDim.x) * VEC;
  float sum = 0.f;
  for (int col = static_cast<int>(threadIdx.x) * VEC; col < n; col += step) {
    float values[VEC];
    iluvatar_load<T, VEC>(src + col, values);
#pragma unroll
    for (int i = 0; i < VEC; ++i) { sum += values[i] * values[i]; }
  }
  const float rstd = rsqrtf(block_sum(sum) * __ivcorex_rcpf(static_cast<float>(n)) + eps);
  T* gate_row = gate + static_cast<long long>(row / group_size) * n;
  const bool write_gate = row % group_size == 0;
  for (int col = static_cast<int>(threadIdx.x) * VEC; col < n; col += step) {
    float values[VEC];
    float scale[VEC];
    float shift[VEC];
    float stored[VEC];
    iluvatar_load<T, VEC>(src + col, values);
    iluvatar_load<T, VEC>(mod + col, scale);
    iluvatar_load<T, VEC>(mod + n + col, shift);
#pragma unroll
    for (int i = 0; i < VEC; ++i) { stored[i] = values[i] * rstd * (1.f + scale[i]) + shift[i]; }
    iluvatar_store<T, VEC>(out + col, stored);
    if (write_gate) {
      float gate_values[VEC];
      iluvatar_load<T, VEC>(mod + 2 * n + col, gate_values);
      iluvatar_store<T, VEC>(gate_row + col, gate_values);
    }
  }
}

template<typename T>
__global__ void adarms_scalar(const T* __restrict__ x, const T* __restrict__ modulation, T* __restrict__ y,
                              T* __restrict__ gate, int n, long long stride_x, long long stride_mod, int group_size,
                              float eps) {
  const int row = static_cast<int>(blockIdx.x);
  const T* src = x + static_cast<long long>(row) * stride_x;
  T* out = y + static_cast<long long>(row) * n;
  const T* mod = modulation + static_cast<long long>(row / group_size) * stride_mod;
  float sum = 0.f;
  for (int col = static_cast<int>(threadIdx.x); col < n; col += static_cast<int>(blockDim.x)) {
    const float value = iluvatar_as_float(src[col]);
    sum += value * value;
  }
  const float rstd = rsqrtf(block_sum(sum) * __ivcorex_rcpf(static_cast<float>(n)) + eps);
  T* gate_row = gate + static_cast<long long>(row / group_size) * n;
  const bool write_gate = row % group_size == 0;
  for (int col = static_cast<int>(threadIdx.x); col < n; col += static_cast<int>(blockDim.x)) {
    const float value = iluvatar_as_float(src[col]);
    const float scale = iluvatar_as_float(mod[col]);
    const float shift = iluvatar_as_float(mod[n + col]);
    out[col] = iluvatar_from_float<T>(value * rstd * (1.f + scale) + shift);
    if (write_gate) { gate_row[col] = iluvatar_from_float<T>(iluvatar_as_float(mod[2 * n + col])); }
  }
}

template<typename T, int VEC, int ITERS, bool EXACT>
int launch_adarms_regs(const void* x, const void* modulation, void* y, void* gate, int rows, int n, long long stride_x,
                       long long stride_mod, int group_size, float eps, int threads, cudaStream_t stream) {
  adarms_regs<T, VEC, ITERS, EXACT><<<rows, threads, 0, stream>>>(static_cast<const T*>(x), static_cast<const T*>(modulation),
                                                                  static_cast<T*>(y), static_cast<T*>(gate), n, stride_x,
                                                                  stride_mod, group_size, eps);
  return static_cast<int>(cudaGetLastError());
}

template<typename T, int VEC>
int launch_adarms_vec(const void* x, const void* modulation, void* y, void* gate, int rows, int n, long long stride_x,
                      long long stride_mod, int group_size, float eps, cudaStream_t stream) {
  const int slots = n / VEC;
  int threads = 0;
  int iters = 0;
  bool exact = false;
  if (pick_regs(slots, VEC, &threads, &iters, &exact)) {
    if (!exact) {
      if (iters == 1) {
        return launch_adarms_regs<T, VEC, 1, false>(x, modulation, y, gate, rows, n, stride_x, stride_mod, group_size, eps,
                                                    threads, stream);
      }
      if constexpr (VEC * 2 <= 16) {
        if (iters == 2) {
          return launch_adarms_regs<T, VEC, 2, false>(x, modulation, y, gate, rows, n, stride_x, stride_mod, group_size, eps,
                                                      threads, stream);
        }
      }
    } else {
      if constexpr (VEC * 1 <= 32) {
        if (iters == 1) {
          return launch_adarms_regs<T, VEC, 1, true>(x, modulation, y, gate, rows, n, stride_x, stride_mod, group_size, eps,
                                                     threads, stream);
        }
      }
      if constexpr (VEC * 2 <= 32) {
        if (iters == 2) {
          return launch_adarms_regs<T, VEC, 2, true>(x, modulation, y, gate, rows, n, stride_x, stride_mod, group_size, eps,
                                                     threads, stream);
        }
      }
      if constexpr (VEC * 3 <= 32) {
        if (iters == 3) {
          return launch_adarms_regs<T, VEC, 3, true>(x, modulation, y, gate, rows, n, stride_x, stride_mod, group_size, eps,
                                                     threads, stream);
        }
      }
      if constexpr (VEC * 4 <= 32) {
        if (iters == 4) {
          return launch_adarms_regs<T, VEC, 4, true>(x, modulation, y, gate, rows, n, stride_x, stride_mod, group_size, eps,
                                                     threads, stream);
        }
      }
      if constexpr (VEC * 8 <= 32) {
        if (iters == 8) {
          return launch_adarms_regs<T, VEC, 8, true>(x, modulation, y, gate, rows, n, stride_x, stride_mod, group_size, eps,
                                                     threads, stream);
        }
      }
      if constexpr (VEC * 9 <= 32) {
        if (iters == 9) {
          return launch_adarms_regs<T, VEC, 9, true>(x, modulation, y, gate, rows, n, stride_x, stride_mod, group_size, eps,
                                                     threads, stream);
        }
      }
      if constexpr (VEC * 16 <= 32) {
        if (iters == 16) {
          return launch_adarms_regs<T, VEC, 16, true>(x, modulation, y, gate, rows, n, stride_x, stride_mod, group_size, eps,
                                                      threads, stream);
        }
      }
    }
  }
  threads = choose_loop_threads(slots);
  adarms_loop<T, VEC><<<rows, threads, 0, stream>>>(static_cast<const T*>(x), static_cast<const T*>(modulation),
                                                    static_cast<T*>(y), static_cast<T*>(gate), n, stride_x, stride_mod,
                                                    group_size, eps);
  return static_cast<int>(cudaGetLastError());
}

template<typename T>
int dispatch_adarms(const void* x, const void* modulation, void* y, void* gate, int rows, int n, long long stride_x,
                    long long stride_mod, int group_size, float eps, cudaStream_t stream) {
  const auto address = reinterpret_cast<uintptr_t>(x);
  const auto mod_address = reinterpret_cast<uintptr_t>(modulation);
  const auto out_address = reinterpret_cast<uintptr_t>(y);
  const auto gate_address = reinterpret_cast<uintptr_t>(gate);
  auto aligned = [&](int vec) {
    const int bytes = vec * static_cast<int>(sizeof(T));
    return n % vec == 0 && stride_x % vec == 0 && stride_mod % vec == 0 && address % static_cast<uintptr_t>(bytes) == 0
           && mod_address % static_cast<uintptr_t>(bytes) == 0 && out_address % static_cast<uintptr_t>(bytes) == 0
           && gate_address % static_cast<uintptr_t>(bytes) == 0;
  };
  if constexpr (sizeof(T) == 2) {
    if (aligned(8)) {
      return launch_adarms_vec<T, 8>(x, modulation, y, gate, rows, n, stride_x, stride_mod, group_size, eps, stream);
    }
    if (aligned(4)) {
      return launch_adarms_vec<T, 4>(x, modulation, y, gate, rows, n, stride_x, stride_mod, group_size, eps, stream);
    }
    if (aligned(2)) {
      return launch_adarms_vec<T, 2>(x, modulation, y, gate, rows, n, stride_x, stride_mod, group_size, eps, stream);
    }
  } else if (aligned(4)) {
    return launch_adarms_vec<T, 4>(x, modulation, y, gate, rows, n, stride_x, stride_mod, group_size, eps, stream);
  }
  const int threads = choose_loop_threads(n);
  adarms_scalar<T><<<rows, threads, 0, stream>>>(static_cast<const T*>(x), static_cast<const T*>(modulation),
                                                 static_cast<T*>(y), static_cast<T*>(gate), n, stride_x, stride_mod, group_size,
                                                 eps);
  return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" int phyai_iluvatar_layernorm(const void* x, const void* weight, const void* bias, void* y, int rows, int n,
                                        long long stride_x, float eps, int dtype, void* stream) {
  if (rows == 0 || n == 0) { return 0; }
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  if (dtype == 0) { return dispatch_layernorm<__half>(x, weight, bias, y, rows, n, stride_x, eps, cuda_stream); }
  if (dtype == 1) { return dispatch_layernorm<__ix_bfloat16>(x, weight, bias, y, rows, n, stride_x, eps, cuda_stream); }
  if (dtype == 2) { return dispatch_layernorm<float>(x, weight, bias, y, rows, n, stride_x, eps, cuda_stream); }
  return 1;
}

extern "C" int phyai_iluvatar_adarmsnorm(const void* x, const void* modulation, void* y, void* gate, int rows, int n,
                                         long long stride_x, long long stride_mod, int group_size, float eps, int dtype,
                                         void* stream) {
  if (group_size <= 0) { return 2; }
  if (rows == 0 || n == 0) { return 0; }
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  if (dtype == 0) {
    return dispatch_adarms<__half>(x, modulation, y, gate, rows, n, stride_x, stride_mod, group_size, eps, cuda_stream);
  }
  if (dtype == 1) {
    return dispatch_adarms<__ix_bfloat16>(x, modulation, y, gate, rows, n, stride_x, stride_mod, group_size, eps, cuda_stream);
  }
  if (dtype == 2) {
    return dispatch_adarms<float>(x, modulation, y, gate, rows, n, stride_x, stride_mod, group_size, eps, cuda_stream);
  }
  return 1;
}

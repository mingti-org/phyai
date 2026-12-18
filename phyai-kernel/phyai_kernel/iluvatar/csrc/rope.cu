// Cached RoPE (full and partial rotary_dim <= head_dim) for Iluvatar GPU.
// The cache is fp32 [cos | sin].
//
// Optimized for Iluvatar GPU (64-lane warp, 16-lane sub-warp 64B coalescing):
// - Fused Q+K launch (phyai_iluvatar_rope_qk) eliminates the low-occupancy K
//   kernel in GQA and shares block-uniform positions[blockIdx.x] and cos/sin
//   pointers in SRF across all Q and K heads of a token.
// - 2D grid (tokens, head_blocks) uses shift/mask indexing (zero integer div).
// - Vectorized 4B/lane (bf16x2 / fp16x2) NeoX rotation packs 16, 32, or 64
//   lanes per head for head_dim 64, 128, and 256 so zero lanes sit idle and
//   every 16-lane sub-warp issues full 64B memory transactions.

#include "vector_io.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int kWarp = 64;
constexpr int kMaxThreads = 1024;

__device__ __forceinline__ int resolve_rope_pos(int64_t raw_pos, int cache_rows) {
  int64_t pos = raw_pos;
  if (pos < 0) { pos += static_cast<int64_t>(cache_rows); }
  if (pos < 0 || pos >= static_cast<int64_t>(cache_rows)) { return -1; }
  return static_cast<int>(pos);
}

template<typename T, bool INTERLEAVE>
__device__ __forceinline__ void rotate_one(const T* src, T* dst, const float* cos, const float* sin, int col, int half) {
  const float c = cos[col];
  const float s = sin[col];
  if constexpr (INTERLEAVE) {
    float even;
    float odd;
    if constexpr (sizeof(T) == 2) {
      if ((reinterpret_cast<uintptr_t>(src) & 3u) == 0) {
        float packed[2];
        iluvatar_load<T, 2>(src + col * 2, packed);
        even = packed[0];
        odd = packed[1];
      } else {
        even = iluvatar_as_float(src[col * 2]);
        odd = iluvatar_as_float(src[col * 2 + 1]);
      }
    } else {
      even = src[col * 2];
      odd = src[col * 2 + 1];
    }
    const float y_even = even * c - odd * s;
    const float y_odd = odd * c + even * s;
    if constexpr (sizeof(T) == 2) {
      float stored[2] = {y_even, y_odd};
      iluvatar_store<T, 2>(dst + col * 2, stored);
    } else {
      dst[col * 2] = y_even;
      dst[col * 2 + 1] = y_odd;
    }
  } else {
    const float left = iluvatar_as_float(src[col]);
    const float right = iluvatar_as_float(src[half + col]);
    dst[col] = iluvatar_from_float<T>(left * c - right * s);
    dst[half + col] = iluvatar_from_float<T>(right * c + left * s);
  }
}

// Vectorized 2-element NeoX rotation for fp16/bf16 (4B/lane coalesced I/O).
template<typename T>
__device__ __forceinline__ void rotate_neox_pair(const T* src, T* dst, const float* cos, const float* sin, int col2, int half) {
  const uint2 c2 = iluvatar_load_u2(cos + col2);
  const uint2 s2 = iluvatar_load_u2(sin + col2);
  const float c0 = __uint_as_float(c2.x);
  const float c1 = __uint_as_float(c2.y);
  const float s0 = __uint_as_float(s2.x);
  const float s1 = __uint_as_float(s2.y);
  float l[2];
  float r[2];
  iluvatar_load<T, 2>(src + col2, l);
  iluvatar_load<T, 2>(src + half + col2, r);
  float out_l[2] = {l[0] * c0 - r[0] * s0, l[1] * c1 - r[1] * s1};
  float out_r[2] = {r[0] * c0 + l[0] * s0, r[1] * c1 + l[1] * s1};
  iluvatar_store<T, 2>(dst + col2, out_l);
  iluvatar_store<T, 2>(dst + half + col2, out_r);
}

// 2D grid (tokens, head_blocks): block-uniform token/pos/cos/sin in SRF,
// shift-mask head/lane indexing (zero integer division), 4B/lane coalescing.
template<typename T, int HALF, int LANES_SHIFT>
__global__ void rope_qk_neox_vec2(const T* __restrict__ q_in, T* __restrict__ q_out, const T* __restrict__ k_in,
                                  T* __restrict__ k_out, const int64_t* __restrict__ positions, const float* __restrict__ cache,
                                  int n_q_heads, int n_k_heads, int cache_rows, long long q_stride, long long k_stride,
                                  long long cache_stride) {
  constexpr int kLanes = 1 << LANES_SHIFT;
  const int heads_per_block = static_cast<int>(blockDim.x) >> LANES_SHIFT;
  const int head = static_cast<int>(blockIdx.y) * heads_per_block + (static_cast<int>(threadIdx.x) >> LANES_SHIFT);
  const int total_heads = n_q_heads + n_k_heads;
  if (head >= total_heads) { return; }

  const int lane = static_cast<int>(threadIdx.x) & (kLanes - 1);
  const int token = static_cast<int>(blockIdx.x);
  const int pos = resolve_rope_pos(positions[token], cache_rows);

  const T* src;
  T* dst;
  if (head < n_q_heads) {
    src = q_in + static_cast<long long>(token) * q_stride + static_cast<long long>(head) * (HALF * 2);
    dst = q_out + (static_cast<long long>(token) * n_q_heads + head) * (HALF * 2);
  } else {
    const int k_head = head - n_q_heads;
    src = k_in + static_cast<long long>(token) * k_stride + static_cast<long long>(k_head) * (HALF * 2);
    dst = k_out + (static_cast<long long>(token) * n_k_heads + k_head) * (HALF * 2);
  }

  if (pos < 0) {
    // Out-of-range position: deterministic identity passthrough (cos=1, sin=0).
    const int col2 = lane * 2;
    iluvatar_store_u1(dst + col2, iluvatar_load_u1(src + col2));
    iluvatar_store_u1(dst + HALF + col2, iluvatar_load_u1(src + HALF + col2));
    return;
  }

  const float* cos = cache + static_cast<long long>(pos) * cache_stride;
  const float* sin = cos + HALF;
  rotate_neox_pair<T>(src, dst, cos, sin, lane * 2, HALF);
}

template<typename T, int HALF, int LANES_SHIFT>
__global__ void rope_qk_interleave_vec2(const T* __restrict__ q_in, T* __restrict__ q_out, const T* __restrict__ k_in,
                                        T* __restrict__ k_out, const int64_t* __restrict__ positions,
                                        const float* __restrict__ cache, int n_q_heads, int n_k_heads, int cache_rows,
                                        long long q_stride, long long k_stride, long long cache_stride) {
  constexpr int kLanes = 1 << LANES_SHIFT;
  const int heads_per_block = static_cast<int>(blockDim.x) >> LANES_SHIFT;
  const int head = static_cast<int>(blockIdx.y) * heads_per_block + (static_cast<int>(threadIdx.x) >> LANES_SHIFT);
  const int total_heads = n_q_heads + n_k_heads;
  if (head >= total_heads) { return; }

  const int lane = static_cast<int>(threadIdx.x) & (kLanes - 1);
  const int token = static_cast<int>(blockIdx.x);
  const int pos = resolve_rope_pos(positions[token], cache_rows);

  const T* src;
  T* dst;
  if (head < n_q_heads) {
    src = q_in + static_cast<long long>(token) * q_stride + static_cast<long long>(head) * (HALF * 2);
    dst = q_out + (static_cast<long long>(token) * n_q_heads + head) * (HALF * 2);
  } else {
    const int k_head = head - n_q_heads;
    src = k_in + static_cast<long long>(token) * k_stride + static_cast<long long>(k_head) * (HALF * 2);
    dst = k_out + (static_cast<long long>(token) * n_k_heads + k_head) * (HALF * 2);
  }

  constexpr int kSteps = HALF / kLanes;
  if (pos < 0) {
#pragma unroll
    for (int step = 0; step < kSteps; ++step) {
      const int col = lane + step * kLanes;
      dst[col * 2] = src[col * 2];
      dst[col * 2 + 1] = src[col * 2 + 1];
    }
    return;
  }

  const float* cos = cache + static_cast<long long>(pos) * cache_stride;
  const float* sin = cos + HALF;
#pragma unroll
  for (int step = 0; step < kSteps; ++step) { rotate_one<T, true>(src, dst, cos, sin, lane + step * kLanes, HALF); }
}

template<typename T, bool INTERLEAVE>
__global__ void rope_qk_general(const T* __restrict__ q_in, T* __restrict__ q_out, const T* __restrict__ k_in,
                                T* __restrict__ k_out, const int64_t* __restrict__ positions, const float* __restrict__ cache,
                                int n_q_heads, int n_k_heads, int head_dim, int rotary_dim, int cache_rows, long long q_stride,
                                long long k_stride, long long cache_stride) {
  const int heads_per_block = static_cast<int>(blockDim.x) >> 6;
  const int head = static_cast<int>(blockIdx.y) * heads_per_block + (static_cast<int>(threadIdx.x) >> 6);
  const int total_heads = n_q_heads + n_k_heads;
  if (head >= total_heads) { return; }

  const int lane = static_cast<int>(threadIdx.x) & (kWarp - 1);
  const int token = static_cast<int>(blockIdx.x);
  const int half = rotary_dim >> 1;

  const int pos = resolve_rope_pos(positions[token], cache_rows);

  const T* src;
  T* dst;
  if (head < n_q_heads) {
    src = q_in + static_cast<long long>(token) * q_stride + static_cast<long long>(head) * head_dim;
    dst = q_out + (static_cast<long long>(token) * n_q_heads + head) * head_dim;
  } else {
    const int k_head = head - n_q_heads;
    src = k_in + static_cast<long long>(token) * k_stride + static_cast<long long>(k_head) * head_dim;
    dst = k_out + (static_cast<long long>(token) * n_k_heads + k_head) * head_dim;
  }

  if (pos < 0) {
    for (int col = lane; col < head_dim; col += kWarp) { dst[col] = src[col]; }
    return;
  }

  const float* cos = cache + static_cast<long long>(pos) * cache_stride;
  const float* sin = cos + half;

  if constexpr (!INTERLEAVE && sizeof(T) == 2) {
    if ((half & 1) == 0 && (head_dim & 1) == 0 && (reinterpret_cast<uintptr_t>(src) & 3u) == 0
        && (reinterpret_cast<uintptr_t>(cos) & 7u) == 0 && (reinterpret_cast<uintptr_t>(sin) & 7u) == 0) {
      const int half_pairs = half >> 1;
      for (int p = lane; p < half_pairs; p += kWarp) { rotate_neox_pair<T>(src, dst, cos, sin, p * 2, half); }
      const int tail_pairs = (head_dim - rotary_dim) >> 1;
      for (int p = lane; p < tail_pairs; p += kWarp) {
        const int off = rotary_dim + p * 2;
        iluvatar_store_u1(dst + off, iluvatar_load_u1(src + off));
      }
      return;
    }
  }

  for (int col = lane; col < half; col += kWarp) { rotate_one<T, INTERLEAVE>(src, dst, cos, sin, col, half); }
  for (int col = rotary_dim + lane; col < head_dim; col += kWarp) { dst[col] = src[col]; }
}

template<typename T, bool INTERLEAVE, int HALF>
__global__ void rope_fixed(const T* __restrict__ x, T* __restrict__ y, const int64_t* __restrict__ positions,
                           const float* __restrict__ cache, int n_heads, int cache_rows, long long x_stride,
                           long long cache_stride) {
  const int heads_per_block = static_cast<int>(blockDim.x) >> 6;
  const int head = static_cast<int>(blockIdx.y) * heads_per_block + (static_cast<int>(threadIdx.x) >> 6);
  if (head >= n_heads) { return; }
  const int lane = static_cast<int>(threadIdx.x) & (kWarp - 1);
  const int token = static_cast<int>(blockIdx.x);
  const int pos = resolve_rope_pos(positions[token], cache_rows);
  const T* src = x + static_cast<long long>(token) * x_stride + static_cast<long long>(head) * (HALF * 2);
  T* dst = y + (static_cast<long long>(token) * n_heads + head) * (HALF * 2);
  if (pos < 0) {
    for (int col = lane; col < HALF * 2; col += kWarp) { dst[col] = src[col]; }
    return;
  }
  const float* cos = cache + static_cast<long long>(pos) * cache_stride;
  const float* sin = cos + HALF;
  if constexpr (!INTERLEAVE && sizeof(T) == 2 && HALF == 128) {
    if ((reinterpret_cast<uintptr_t>(src) & 3u) == 0 && (reinterpret_cast<uintptr_t>(cos) & 7u) == 0
        && (reinterpret_cast<uintptr_t>(sin) & 7u) == 0) {
      rotate_neox_pair<T>(src, dst, cos, sin, lane * 2, HALF);
      return;
    }
  }
#pragma unroll
  for (int step = 0; step < HALF / kWarp; ++step) { rotate_one<T, INTERLEAVE>(src, dst, cos, sin, lane + step * kWarp, HALF); }
}

template<typename T, bool INTERLEAVE>
__global__ void rope_general(const T* __restrict__ x, T* __restrict__ y, const int64_t* __restrict__ positions,
                             const float* __restrict__ cache, int n_heads, int head_dim, int rotary_dim, int cache_rows,
                             long long x_stride, long long cache_stride) {
  const int half = rotary_dim >> 1;
  const int heads_per_block = static_cast<int>(blockDim.x) >> 6;
  const int head = static_cast<int>(blockIdx.y) * heads_per_block + (static_cast<int>(threadIdx.x) >> 6);
  if (head >= n_heads) { return; }
  const int lane = static_cast<int>(threadIdx.x) & (kWarp - 1);
  const int token = static_cast<int>(blockIdx.x);
  const int pos = resolve_rope_pos(positions[token], cache_rows);
  const T* src = x + static_cast<long long>(token) * x_stride + static_cast<long long>(head) * head_dim;
  T* dst = y + (static_cast<long long>(token) * n_heads + head) * head_dim;
  if (pos < 0) {
    for (int col = lane; col < head_dim; col += kWarp) { dst[col] = src[col]; }
    return;
  }
  const float* cos = cache + static_cast<long long>(pos) * cache_stride;
  const float* sin = cos + half;
  if constexpr (!INTERLEAVE && sizeof(T) == 2) {
    if ((half & 1) == 0 && (head_dim & 1) == 0 && (reinterpret_cast<uintptr_t>(src) & 3u) == 0
        && (reinterpret_cast<uintptr_t>(cos) & 7u) == 0 && (reinterpret_cast<uintptr_t>(sin) & 7u) == 0) {
      const int half_pairs = half >> 1;
      for (int p = lane; p < half_pairs; p += kWarp) { rotate_neox_pair<T>(src, dst, cos, sin, p * 2, half); }
      const int tail_pairs = (head_dim - rotary_dim) >> 1;
      for (int p = lane; p < tail_pairs; p += kWarp) {
        const int off = rotary_dim + p * 2;
        iluvatar_store_u1(dst + off, iluvatar_load_u1(src + off));
      }
      return;
    }
  }
  for (int col = lane; col < half; col += kWarp) { rotate_one<T, INTERLEAVE>(src, dst, cos, sin, col, half); }
  for (int col = rotary_dim + lane; col < head_dim; col += kWarp) { dst[col] = src[col]; }
}

void launch_shape_lanes(int total_heads, int lanes_per_head, int* threads, int* head_blocks) {
  const int needed = total_heads * lanes_per_head;
  const int capped = needed < kMaxThreads ? needed : kMaxThreads;
  const int t = ((capped + kWarp - 1) / kWarp) * kWarp;
  const int heads_per_block = t / lanes_per_head;
  *threads = t;
  *head_blocks = (total_heads + heads_per_block - 1) / heads_per_block;
}

template<typename T, bool INTERLEAVE, int HALF>
int launch_fixed(const void* x, void* y, const int64_t* positions, const float* cache, int tokens, int n_heads, int cache_rows,
                 long long x_stride, long long cache_stride, cudaStream_t stream) {
  int threads = 0;
  int head_blocks = 0;
  launch_shape_lanes(n_heads, kWarp, &threads, &head_blocks);
  rope_fixed<T, INTERLEAVE, HALF><<<dim3(tokens, head_blocks), threads, 0, stream>>>(
      static_cast<const T*>(x), static_cast<T*>(y), positions, cache, n_heads, cache_rows, x_stride, cache_stride);
  return static_cast<int>(cudaGetLastError());
}

template<typename T, bool INTERLEAVE>
int launch_general(const void* x, void* y, const int64_t* positions, const float* cache, int tokens, int n_heads, int head_dim,
                   int rotary_dim, int cache_rows, long long x_stride, long long cache_stride, cudaStream_t stream) {
  int threads = 0;
  int head_blocks = 0;
  launch_shape_lanes(n_heads, kWarp, &threads, &head_blocks);
  rope_general<T, INTERLEAVE><<<dim3(tokens, head_blocks), threads, 0, stream>>>(
      static_cast<const T*>(x), static_cast<T*>(y), positions, cache, n_heads, head_dim, rotary_dim, cache_rows, x_stride,
      cache_stride);
  return static_cast<int>(cudaGetLastError());
}

template<typename T>
int dispatch(const void* x, void* y, const int64_t* positions, const float* cache, int tokens, int n_heads, int head_dim,
             int rotary_dim, int cache_rows, long long x_stride, long long cache_stride, int interleave, cudaStream_t stream) {
  if (head_dim == 256 && rotary_dim == 256) {
    if (interleave) {
      return launch_fixed<T, true, 128>(x, y, positions, cache, tokens, n_heads, cache_rows, x_stride, cache_stride, stream);
    }
    return launch_fixed<T, false, 128>(x, y, positions, cache, tokens, n_heads, cache_rows, x_stride, cache_stride, stream);
  }
  if (interleave) {
    return launch_general<T, true>(x, y, positions, cache, tokens, n_heads, head_dim, rotary_dim, cache_rows, x_stride,
                                   cache_stride, stream);
  }
  return launch_general<T, false>(x, y, positions, cache, tokens, n_heads, head_dim, rotary_dim, cache_rows, x_stride,
                                  cache_stride, stream);
}

template<typename T>
int dispatch_qk(const void* q_in, void* q_out, const void* k_in, void* k_out, const int64_t* positions, const float* cache,
                int tokens, int n_q_heads, int n_k_heads, int head_dim, int rotary_dim, int cache_rows, long long q_stride,
                long long k_stride, long long cache_stride, int interleave, cudaStream_t stream) {
  const int total_heads = n_q_heads + n_k_heads;
  const auto q_in_ptr = static_cast<const T*>(q_in);
  const auto q_out_ptr = static_cast<T*>(q_out);
  const auto k_in_ptr = static_cast<const T*>(k_in);
  const auto k_out_ptr = static_cast<T*>(k_out);

  int threads = 0;
  int head_blocks = 0;

  if constexpr (sizeof(T) == 2) {
    const bool aligned_ptrs = ((reinterpret_cast<uintptr_t>(q_in) | reinterpret_cast<uintptr_t>(q_out)
                                | reinterpret_cast<uintptr_t>(k_in) | reinterpret_cast<uintptr_t>(k_out))
                               & 3u)
                                  == 0
                              && ((q_stride | k_stride) & 1) == 0;
    const bool aligned_cache = (reinterpret_cast<uintptr_t>(cache) & 7u) == 0 && (cache_stride & 1) == 0;
    if (rotary_dim == head_dim && aligned_ptrs) {
      if (!interleave && aligned_cache) {
        if (head_dim == 64) {
          launch_shape_lanes(total_heads, 16, &threads, &head_blocks);
          rope_qk_neox_vec2<T, 32, 4><<<dim3(tokens, head_blocks), threads, 0, stream>>>(
              q_in_ptr, q_out_ptr, k_in_ptr, k_out_ptr, positions, cache, n_q_heads, n_k_heads, cache_rows, q_stride, k_stride,
              cache_stride);
          return static_cast<int>(cudaGetLastError());
        }
        if (head_dim == 128) {
          launch_shape_lanes(total_heads, 32, &threads, &head_blocks);
          rope_qk_neox_vec2<T, 64, 5><<<dim3(tokens, head_blocks), threads, 0, stream>>>(
              q_in_ptr, q_out_ptr, k_in_ptr, k_out_ptr, positions, cache, n_q_heads, n_k_heads, cache_rows, q_stride, k_stride,
              cache_stride);
          return static_cast<int>(cudaGetLastError());
        }
        if (head_dim == 256) {
          launch_shape_lanes(total_heads, 64, &threads, &head_blocks);
          rope_qk_neox_vec2<T, 128, 6><<<dim3(tokens, head_blocks), threads, 0, stream>>>(
              q_in_ptr, q_out_ptr, k_in_ptr, k_out_ptr, positions, cache, n_q_heads, n_k_heads, cache_rows, q_stride, k_stride,
              cache_stride);
          return static_cast<int>(cudaGetLastError());
        }
      } else if (interleave) {
        if (head_dim == 64) {
          launch_shape_lanes(total_heads, 32, &threads, &head_blocks);
          rope_qk_interleave_vec2<T, 32, 5><<<dim3(tokens, head_blocks), threads, 0, stream>>>(
              q_in_ptr, q_out_ptr, k_in_ptr, k_out_ptr, positions, cache, n_q_heads, n_k_heads, cache_rows, q_stride, k_stride,
              cache_stride);
          return static_cast<int>(cudaGetLastError());
        }
        if (head_dim == 128) {
          launch_shape_lanes(total_heads, 64, &threads, &head_blocks);
          rope_qk_interleave_vec2<T, 64, 6><<<dim3(tokens, head_blocks), threads, 0, stream>>>(
              q_in_ptr, q_out_ptr, k_in_ptr, k_out_ptr, positions, cache, n_q_heads, n_k_heads, cache_rows, q_stride, k_stride,
              cache_stride);
          return static_cast<int>(cudaGetLastError());
        }
        if (head_dim == 256) {
          launch_shape_lanes(total_heads, 64, &threads, &head_blocks);
          rope_qk_interleave_vec2<T, 128, 6><<<dim3(tokens, head_blocks), threads, 0, stream>>>(
              q_in_ptr, q_out_ptr, k_in_ptr, k_out_ptr, positions, cache, n_q_heads, n_k_heads, cache_rows, q_stride, k_stride,
              cache_stride);
          return static_cast<int>(cudaGetLastError());
        }
      }
    }
  }

  launch_shape_lanes(total_heads, kWarp, &threads, &head_blocks);
  if (interleave) {
    rope_qk_general<T, true><<<dim3(tokens, head_blocks), threads, 0, stream>>>(
        q_in_ptr, q_out_ptr, k_in_ptr, k_out_ptr, positions, cache, n_q_heads, n_k_heads, head_dim, rotary_dim, cache_rows,
        q_stride, k_stride, cache_stride);
  } else {
    rope_qk_general<T, false><<<dim3(tokens, head_blocks), threads, 0, stream>>>(
        q_in_ptr, q_out_ptr, k_in_ptr, k_out_ptr, positions, cache, n_q_heads, n_k_heads, head_dim, rotary_dim, cache_rows,
        q_stride, k_stride, cache_stride);
  }
  return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" int phyai_iluvatar_rope(const void* x, void* y, const int64_t* positions, const float* cache, int tokens,
                                   int n_heads, int head_dim, int rotary_dim, int cache_rows, long long x_stride,
                                   long long cache_stride, int interleave, int dtype, void* stream) {
  if (tokens == 0 || n_heads == 0) { return 0; }
  if (rotary_dim <= 0 || rotary_dim > head_dim || (rotary_dim & 1) != 0 || cache_rows <= 0) { return 2; }
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  if (dtype == 0) {
    return dispatch<__half>(x, y, positions, cache, tokens, n_heads, head_dim, rotary_dim, cache_rows, x_stride, cache_stride,
                            interleave, cuda_stream);
  }
  if (dtype == 1) {
    return dispatch<__ix_bfloat16>(x, y, positions, cache, tokens, n_heads, head_dim, rotary_dim, cache_rows, x_stride,
                                   cache_stride, interleave, cuda_stream);
  }
  if (dtype == 2) {
    return dispatch<float>(x, y, positions, cache, tokens, n_heads, head_dim, rotary_dim, cache_rows, x_stride, cache_stride,
                           interleave, cuda_stream);
  }
  return 1;
}

extern "C" int phyai_iluvatar_rope_qk(const void* q_in, void* q_out, const void* k_in, void* k_out, const int64_t* positions,
                                      const float* cache, int tokens, int n_q_heads, int n_k_heads, int head_dim,
                                      int rotary_dim, int cache_rows, long long q_stride, long long k_stride,
                                      long long cache_stride, int interleave, int dtype, void* stream) {
  if (tokens == 0 || (n_q_heads == 0 && n_k_heads == 0)) { return 0; }
  if (rotary_dim <= 0 || rotary_dim > head_dim || (rotary_dim & 1) != 0 || cache_rows <= 0) { return 2; }
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  if (dtype == 0) {
    return dispatch_qk<__half>(q_in, q_out, k_in, k_out, positions, cache, tokens, n_q_heads, n_k_heads, head_dim, rotary_dim,
                               cache_rows, q_stride, k_stride, cache_stride, interleave, cuda_stream);
  }
  if (dtype == 1) {
    return dispatch_qk<__ix_bfloat16>(q_in, q_out, k_in, k_out, positions, cache, tokens, n_q_heads, n_k_heads, head_dim,
                                      rotary_dim, cache_rows, q_stride, k_stride, cache_stride, interleave, cuda_stream);
  }
  if (dtype == 2) {
    return dispatch_qk<float>(q_in, q_out, k_in, k_out, positions, cache, tokens, n_q_heads, n_k_heads, head_dim, rotary_dim,
                              cache_rows, q_stride, k_stride, cache_stride, interleave, cuda_stream);
  }
  return 1;
}

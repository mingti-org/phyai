// Iluvatar CUDA kernel for Gated DeltaNet (GDN) recurrent decode and short
// sequence fallback (chunked prefill runs via Triton in gdn_triton.py).
//
// Tuned for Iluvatar GPU (ivcore11, 64-lane warp, 64-bank SLB, 64B coalescing).

#include "vector_io.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace {

constexpr int kWarp = 64;
constexpr int kRecWarps = 4;

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int offset = kWarp / 2; offset > 0; offset >>= 1) { value += __shfl_xor(value, offset, kWarp); }
  return value;
}

template<typename T, int ITERS>
__device__ __forceinline__ void normalize_row(float (&values)[ITERS], float partial_sq, float eps) {
  float norm_sq = warp_sum(partial_sq);
  if constexpr (!std::is_same_v<T, __half>) {
    // With at most 256 elements, scaling by 2^-72 keeps even FLT_MAX rows in range.
    if (norm_sq == INFINITY) {
      constexpr float scale = 0x1p-72f;
      partial_sq = 0.0f;
#pragma unroll
      for (int r = 0; r < ITERS; ++r) {
        values[r] *= scale;
        partial_sq += values[r] * values[r];
      }
      norm_sq = warp_sum(partial_sq);
      eps = eps * scale * scale;
    }
  }
  const float inv = rsqrtf(norm_sq + eps);
#pragma unroll
  for (int r = 0; r < ITERS; ++r) { values[r] *= inv; }
}

__device__ __forceinline__ float stable_softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

__device__ __forceinline__ float sigmoid_f32(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float load_typed_scalar(const void* ptr, long long idx, int dtype) {
  if (dtype == 0) { return iluvatar_as_float(static_cast<const __half*>(ptr)[idx]); }
  if (dtype == 1) { return iluvatar_as_float(static_cast<const __ix_bfloat16*>(ptr)[idx]); }
  return static_cast<const float*>(ptr)[idx];
}

// ---------------------------------------------------------------------------
// Fused recurrent GDN kernel (decode, short padded prefill, ragged fallback)
// ---------------------------------------------------------------------------
// Grid: (B * HV, ceil(V / 4)), Block: 256 (4 warps, 1 warp per V row).
// Zero block barriers: each warp runs independently so state HBM fetches
// overlap with q/k/gate math. Packed metadata keeps scalar registers (SRF)
// below Iluvatar GPU's 100% occupancy threshold, and even-K rows use vectorized
// float2 state I/O and 4B/lane q/k loads.
// State layout is state_v_first: [pool_or_B, HV, V, K] in fp32.
struct GdnRecurrentMeta {
  int batch_size;
  int seq_len;
  int input_rows;
  int output_rows;
  int num_k_heads;
  int num_v_heads;
  int head_k_dim;
  int head_v_dim;
  float scale;
  float l2norm_eps;
  int flags;  // bit 0: use_qk_l2norm, bits 1..2: gate_dtype, bits 3..4: dt_bias_dtype
};

template<typename T, int ITERS, bool HAS_INDICES>
__global__ void __launch_bounds__(kRecWarps* kWarp, 4)
    gdn_recurrent_kernel(const T* __restrict__ q, const T* __restrict__ k, const T* __restrict__ v, const void* __restrict__ a,
                         const void* __restrict__ b, const float* __restrict__ a_log, const void* __restrict__ dt_bias,
                         const float* __restrict__ state, float* __restrict__ out_state, T* __restrict__ out,
                         const int* __restrict__ cu_seqlens, const int* __restrict__ state_indices,
                         const int* __restrict__ out_state_indices, GdnRecurrentMeta meta) {
  const int bh = static_cast<int>(blockIdx.x);
  const int batch = bh / meta.num_v_heads;
  const int hv = bh % meta.num_v_heads;
  const int group_size = meta.num_v_heads / meta.num_k_heads;
  const int hk = hv / group_size;

  const int warp = static_cast<int>(threadIdx.x) >> 6;
  const int lane = static_cast<int>(threadIdx.x) & (kWarp - 1);
  const int v_idx = static_cast<int>(blockIdx.y) * kRecWarps + warp;
  if (batch >= meta.batch_size || v_idx >= meta.head_v_dim) { return; }

  const int seq_start = (HAS_INDICES && cu_seqlens != nullptr) ? cu_seqlens[batch] : batch * meta.seq_len;
  const int seq_end = (HAS_INDICES && cu_seqlens != nullptr) ? cu_seqlens[batch + 1] : seq_start + meta.seq_len;
  if (HAS_INDICES && seq_start < 0) { return; }  // Invalid ragged metadata on replay.

  const int in_slot = (HAS_INDICES && state_indices != nullptr) ? state_indices[batch] : batch;
  const int out_slot = (HAS_INDICES && out_state_indices != nullptr) ? out_state_indices[batch] : in_slot;

  if constexpr (HAS_INDICES) {
    // Unsigned comparisons also reject negative (inactive) slots.
    if (static_cast<unsigned>(in_slot) >= static_cast<unsigned>(meta.input_rows)) {
      if (lane == 0) {
        const T zero = iluvatar_from_float<T>(0.0f);
        for (int t = seq_start; t < seq_end; ++t) {
          out[(static_cast<long long>(t) * meta.num_v_heads + hv) * meta.head_v_dim + v_idx] = zero;
        }
      }
      return;
    }
  }

  // Vectorized float2 path for the common exact head_k_dim == 128 case:
  // one 8B coalesced load/store per lane covers the entire 512B state row.
  // Require aligned base pointers so sliced views with unaligned offsets safely
  // fall back to scalar loads/stores.
  const auto ptr_aligned = [](const void* ptr, uintptr_t align) -> bool {
    return (reinterpret_cast<uintptr_t>(ptr) & (align - 1)) == 0;
  };
  constexpr uintptr_t kQkAlign = sizeof(T) * 2;
  const bool paired = (ITERS == 2) && (meta.head_k_dim == 128);
  const bool vec_k128 = paired && ptr_aligned(q, kQkAlign) && ptr_aligned(k, kQkAlign)
                        && (state == nullptr || ptr_aligned(state, 8)) && (out_state == nullptr || ptr_aligned(out_state, 8));
  // Alignment changes the load instruction, not the warp reduction order.
  const auto column = [=](int r) { return paired ? lane * 2 + r : lane + r * kWarp; };

  float s[ITERS];
#pragma unroll
  for (int r = 0; r < ITERS; ++r) { s[r] = 0.0f; }

  if (state != nullptr) {
    const float* state_row =
        state + ((static_cast<long long>(in_slot) * meta.num_v_heads + hv) * meta.head_v_dim + v_idx) * meta.head_k_dim;
    if constexpr (ITERS == 2) {
      if (vec_k128) {
        const uint2 raw = iluvatar_load_u2(state_row + lane * 2);
        s[0] = __uint_as_float(raw.x);
        s[1] = __uint_as_float(raw.y);
      } else {
#pragma unroll
        for (int r = 0; r < ITERS; ++r) {
          const int k_idx = column(r);
          if (k_idx < meta.head_k_dim) { s[r] = state_row[k_idx]; }
        }
      }
    } else {
#pragma unroll
      for (int r = 0; r < ITERS; ++r) {
        const int k_idx = lane + r * kWarp;
        if (k_idx < meta.head_k_dim) { s[r] = state_row[k_idx]; }
      }
    }
  }

  const int use_qk_l2norm = meta.flags & 1;
  const int gate_dtype = (meta.flags >> 1) & 3;
  const int dt_bias_dtype = (meta.flags >> 3) & 3;
  const float neg_exp_a_log = -expf(a_log[hv]);
  const float bias_val = load_typed_scalar(dt_bias, hv, dt_bias_dtype);

  for (int t = seq_start; t < seq_end; ++t) {
    const long long qk_base = (static_cast<long long>(t) * meta.num_k_heads + hk) * meta.head_k_dim;
    const long long gv_idx = static_cast<long long>(t) * meta.num_v_heads + hv;

    float q_reg[ITERS];
    float k_reg[ITERS];
    float q_sq = 0.0f;
    float k_sq = 0.0f;

    if constexpr (ITERS == 2) {
      if (vec_k128) {
        if constexpr (sizeof(T) == 2) {
          iluvatar_load<T, 2>(q + qk_base + lane * 2, q_reg);
          iluvatar_load<T, 2>(k + qk_base + lane * 2, k_reg);
        } else {
          const uint2 rq = iluvatar_load_u2(q + qk_base + lane * 2);
          const uint2 rk = iluvatar_load_u2(k + qk_base + lane * 2);
          q_reg[0] = __uint_as_float(rq.x);
          q_reg[1] = __uint_as_float(rq.y);
          k_reg[0] = __uint_as_float(rk.x);
          k_reg[1] = __uint_as_float(rk.y);
        }
      } else {
#pragma unroll
        for (int r = 0; r < ITERS; ++r) {
          const int k_idx = column(r);
          q_reg[r] = k_idx < meta.head_k_dim ? iluvatar_as_float(q[qk_base + k_idx]) : 0.0f;
          k_reg[r] = k_idx < meta.head_k_dim ? iluvatar_as_float(k[qk_base + k_idx]) : 0.0f;
        }
      }
      q_sq = q_reg[0] * q_reg[0] + q_reg[1] * q_reg[1];
      k_sq = k_reg[0] * k_reg[0] + k_reg[1] * k_reg[1];
    } else {
#pragma unroll
      for (int r = 0; r < ITERS; ++r) {
        const int k_idx = lane + r * kWarp;
        if (k_idx < meta.head_k_dim) {
          const float qv = iluvatar_as_float(q[qk_base + k_idx]);
          const float kv = iluvatar_as_float(k[qk_base + k_idx]);
          q_reg[r] = qv;
          k_reg[r] = kv;
          q_sq += qv * qv;
          k_sq += kv * kv;
        } else {
          q_reg[r] = 0.0f;
          k_reg[r] = 0.0f;
        }
      }
    }

    if (use_qk_l2norm != 0) {
      normalize_row<T>(q_reg, q_sq, meta.l2norm_eps);
      normalize_row<T>(k_reg, k_sq, meta.l2norm_eps);
    }

    const float a_val = load_typed_scalar(a, gv_idx, gate_dtype);
    const float b_val = load_typed_scalar(b, gv_idx, gate_dtype);
    const float decay = expf(neg_exp_a_log * stable_softplus(a_val + bias_val));
    const float beta = sigmoid_f32(b_val);
    const float v_val = iluvatar_as_float(v[gv_idx * meta.head_v_dim + v_idx]);

    float dot_sk = 0.0f;
#pragma unroll
    for (int r = 0; r < ITERS; ++r) {
      s[r] *= decay;
      dot_sk += s[r] * k_reg[r];
    }
    const float memory = warp_sum(dot_sk);
    const float delta = (v_val - memory) * beta;

    float dot_sq = 0.0f;
#pragma unroll
    for (int r = 0; r < ITERS; ++r) {
      s[r] += delta * k_reg[r];
      dot_sq += s[r] * q_reg[r];
    }
    const float out_val = warp_sum(dot_sq) * meta.scale;
    if (lane == 0) { out[gv_idx * meta.head_v_dim + v_idx] = iluvatar_from_float<T>(out_val); }
  }

  if (out_state != nullptr && static_cast<unsigned>(out_slot) < static_cast<unsigned>(meta.output_rows)) {
    float* out_row =
        out_state + ((static_cast<long long>(out_slot) * meta.num_v_heads + hv) * meta.head_v_dim + v_idx) * meta.head_k_dim;
    if constexpr (ITERS == 2) {
      if (vec_k128) {
        uint2 raw;
        raw.x = __float_as_uint(s[0]);
        raw.y = __float_as_uint(s[1]);
        iluvatar_store_u2(out_row + lane * 2, raw);
      } else {
#pragma unroll
        for (int r = 0; r < ITERS; ++r) {
          const int k_idx = column(r);
          if (k_idx < meta.head_k_dim) { out_row[k_idx] = s[r]; }
        }
      }
    } else {
#pragma unroll
      for (int r = 0; r < ITERS; ++r) {
        const int k_idx = lane + r * kWarp;
        if (k_idx < meta.head_k_dim) { out_row[k_idx] = s[r]; }
      }
    }
  }
}

template<typename T, bool HAS_INDICES>
int dispatch_recurrent_iters_mode(const T* q, const T* k, const T* v, const void* a, const void* b, const float* a_log,
                                  const void* dt_bias, const float* state, float* out_state, T* out, const int* cu_seqlens,
                                  const int* state_indices, const int* out_state_indices, GdnRecurrentMeta meta,
                                  cudaStream_t stream) {
  const int64_t grid_x = static_cast<int64_t>(meta.batch_size) * meta.num_v_heads;
  const int64_t grid_y = (static_cast<int64_t>(meta.head_v_dim) + kRecWarps - 1) / kRecWarps;
  if (grid_x > INT32_MAX || grid_y > 65535) { return static_cast<int>(cudaErrorInvalidConfiguration); }
  dim3 grid(static_cast<unsigned>(grid_x), static_cast<unsigned>(grid_y));
  dim3 block(kRecWarps * kWarp);
  if (meta.head_k_dim <= kWarp) {
    gdn_recurrent_kernel<T, 1, HAS_INDICES><<<grid, block, 0, stream>>>(q, k, v, a, b, a_log, dt_bias, state, out_state, out,
                                                                        cu_seqlens, state_indices, out_state_indices, meta);
  } else if (meta.head_k_dim <= 2 * kWarp) {
    gdn_recurrent_kernel<T, 2, HAS_INDICES><<<grid, block, 0, stream>>>(q, k, v, a, b, a_log, dt_bias, state, out_state, out,
                                                                        cu_seqlens, state_indices, out_state_indices, meta);
  } else if (meta.head_k_dim <= 4 * kWarp) {
    gdn_recurrent_kernel<T, 4, HAS_INDICES><<<grid, block, 0, stream>>>(q, k, v, a, b, a_log, dt_bias, state, out_state, out,
                                                                        cu_seqlens, state_indices, out_state_indices, meta);
  } else {
    return -2;
  }
  return static_cast<int>(cudaGetLastError());
}

template<typename T>
int dispatch_recurrent_iters(const T* q, const T* k, const T* v, const void* a, const void* b, const float* a_log,
                             const void* dt_bias, const float* state, float* out_state, T* out, const int* cu_seqlens,
                             const int* state_indices, const int* out_state_indices, GdnRecurrentMeta meta,
                             cudaStream_t stream) {
  const bool has_indices = (cu_seqlens != nullptr) || (state_indices != nullptr) || (out_state_indices != nullptr);
  if (has_indices) {
    return dispatch_recurrent_iters_mode<T, true>(q, k, v, a, b, a_log, dt_bias, state, out_state, out, cu_seqlens,
                                                  state_indices, out_state_indices, meta, stream);
  }
  return dispatch_recurrent_iters_mode<T, false>(q, k, v, a, b, a_log, dt_bias, state, out_state, out, cu_seqlens,
                                                 state_indices, out_state_indices, meta, stream);
}

}  // namespace

extern "C" {

int phyai_iluvatar_gdn_recurrent(const void* q, const void* k, const void* v, const void* a, const void* b, const float* a_log,
                                 const void* dt_bias, const float* state, float* out_state, void* out, const int* cu_seqlens,
                                 const int* state_indices, const int* out_state_indices, int batch_size, int seq_len,
                                 int input_rows, int output_rows, int num_k_heads, int num_v_heads, int head_k_dim,
                                 int head_v_dim, float scale, int use_qk_l2norm, float l2norm_eps, int io_dtype, int gate_dtype,
                                 int dt_bias_dtype, void* stream_handle) {
  if (batch_size <= 0 || num_k_heads <= 0 || num_v_heads <= 0 || head_k_dim <= 0 || head_v_dim <= 0) { return 0; }
  auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
  const GdnRecurrentMeta meta{
      batch_size,
      seq_len,
      input_rows,
      output_rows,
      num_k_heads,
      num_v_heads,
      head_k_dim,
      head_v_dim,
      scale,
      l2norm_eps,
      (use_qk_l2norm != 0 ? 1 : 0) | ((gate_dtype & 3) << 1) | ((dt_bias_dtype & 3) << 3),
  };
  switch (io_dtype) {
    case 0:
      return dispatch_recurrent_iters(static_cast<const __half*>(q), static_cast<const __half*>(k),
                                      static_cast<const __half*>(v), a, b, a_log, dt_bias, state, out_state,
                                      static_cast<__half*>(out), cu_seqlens, state_indices, out_state_indices, meta, stream);
    case 1:
      return dispatch_recurrent_iters(static_cast<const __ix_bfloat16*>(q), static_cast<const __ix_bfloat16*>(k),
                                      static_cast<const __ix_bfloat16*>(v), a, b, a_log, dt_bias, state, out_state,
                                      static_cast<__ix_bfloat16*>(out), cu_seqlens, state_indices, out_state_indices, meta,
                                      stream);
    case 2:
      return dispatch_recurrent_iters(static_cast<const float*>(q), static_cast<const float*>(k), static_cast<const float*>(v),
                                      a, b, a_log, dt_bias, state, out_state, static_cast<float*>(out), cu_seqlens,
                                      state_indices, out_state_indices, meta, stream);
    default: return -1;
  }
}

}  // extern "C"

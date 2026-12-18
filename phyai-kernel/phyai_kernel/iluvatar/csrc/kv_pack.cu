// Paged-KV unit-page write, pack, and refresh kernels for Iluvatar GPU.
//
// - phyai_iluvatar_write_kv_unit:
//     Scatter K and V (N, H_kv, D) into page-size-1 k_cache/v_cache
//     (num_slots, 1, H_kv, D) at slot_indices, optionally refreshing packed
//     tokens_k/tokens_v at slot_to_pos[slot] in the same launch.
// - phyai_iluvatar_pack_unit_pages:
//     Compute cu_seqlens_k, fill the identity block table, build slot_to_pos,
//     and gather/zero-pad page-size-1 KV tokens into 16-token packed pages.
// - phyai_iluvatar_refresh_unit_pages:
//     Refresh packed tokens_k/tokens_v from k_cache/v_cache for dirty_slots.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {

constexpr int kWarp = 64;
constexpr int kMaxThreads = 256;

inline int choose_threads(int total_items) {
  if (total_items <= kWarp) { return kWarp; }
  if (total_items <= kWarp * 2) { return kWarp * 2; }
  return kMaxThreads;
}

inline bool is_aligned_16(const void* ptr) { return (reinterpret_cast<std::uintptr_t>(ptr) & 15u) == 0; }

inline bool is_aligned_2(const void* ptr) { return (reinterpret_cast<std::uintptr_t>(ptr) & 1u) == 0; }

// Normalize a slot index into [0, num_slots), matching PyTorch negative
// indexing. Per KVCachePool.write_kv, padding sentinels use a valid reserved
// slot (e.g. 0) rather than -1; out-of-range slots return -1 and are skipped.
__device__ __forceinline__ int normalize_slot(int64_t raw_slot, int num_slots) {
  int64_t slot = raw_slot;
  if (slot < 0) { slot += num_slots; }
  if (slot < 0 || slot >= num_slots) { return -1; }
  return static_cast<int>(slot);
}

// ---------------------------------------------------------------------------
// Fused write_kv (+ optional packed-page refresh)
// ---------------------------------------------------------------------------

template<bool REFRESH>
__global__ void write_kv_flat_u4_kernel(char* __restrict__ k_cache, char* __restrict__ v_cache, char* __restrict__ tokens_k,
                                        char* __restrict__ tokens_v, const int32_t* __restrict__ slot_to_pos,
                                        const int64_t* __restrict__ slot_indices, const char* __restrict__ k_in,
                                        const char* __restrict__ v_in, int num_slots, int row_vecs, size_t row_bytes,
                                        int64_t stride_k_tok_bytes, int64_t stride_v_tok_bytes) {
  const int tok = static_cast<int>(blockIdx.x);
  const int slot = normalize_slot(slot_indices[tok], num_slots);
  if (slot < 0) { return; }

  int dst_pos = -1;
  if constexpr (REFRESH) { dst_pos = slot_to_pos[slot]; }

  const int total_vecs = row_vecs * 2;
  const uint4* src_k = reinterpret_cast<const uint4*>(k_in + static_cast<int64_t>(tok) * stride_k_tok_bytes);
  const uint4* src_v = reinterpret_cast<const uint4*>(v_in + static_cast<int64_t>(tok) * stride_v_tok_bytes);
  uint4* cache_k = reinterpret_cast<uint4*>(k_cache + static_cast<size_t>(slot) * row_bytes);
  uint4* cache_v = reinterpret_cast<uint4*>(v_cache + static_cast<size_t>(slot) * row_bytes);
  uint4* pack_k =
      REFRESH && dst_pos >= 0 ? reinterpret_cast<uint4*>(tokens_k + static_cast<size_t>(dst_pos) * row_bytes) : nullptr;
  uint4* pack_v =
      REFRESH && dst_pos >= 0 ? reinterpret_cast<uint4*>(tokens_v + static_cast<size_t>(dst_pos) * row_bytes) : nullptr;

  for (int idx = static_cast<int>(threadIdx.x); idx < total_vecs; idx += static_cast<int>(blockDim.x)) {
    const bool is_v = idx >= row_vecs;
    const int vec = is_v ? (idx - row_vecs) : idx;
    const uint4 val = is_v ? src_v[vec] : src_k[vec];
    if (is_v) {
      cache_v[vec] = val;
      if constexpr (REFRESH) {
        if (pack_v != nullptr) { pack_v[vec] = val; }
      }
    } else {
      cache_k[vec] = val;
      if constexpr (REFRESH) {
        if (pack_k != nullptr) { pack_k[vec] = val; }
      }
    }
  }
}

template<bool REFRESH>
__global__ void write_kv_strided_u4_kernel(char* __restrict__ k_cache, char* __restrict__ v_cache, char* __restrict__ tokens_k,
                                           char* __restrict__ tokens_v, const int32_t* __restrict__ slot_to_pos,
                                           const int64_t* __restrict__ slot_indices, const char* __restrict__ k_in,
                                           const char* __restrict__ v_in, int num_slots, int num_kv_heads, int head_vecs,
                                           size_t row_bytes, int64_t stride_k_tok_bytes, int64_t stride_k_head_bytes,
                                           int64_t stride_v_tok_bytes, int64_t stride_v_head_bytes) {
  const int tok = static_cast<int>(blockIdx.x);
  const int slot = normalize_slot(slot_indices[tok], num_slots);
  if (slot < 0) { return; }

  int dst_pos = -1;
  if constexpr (REFRESH) { dst_pos = slot_to_pos[slot]; }

  const int row_vecs = num_kv_heads * head_vecs;
  const int total_vecs = row_vecs * 2;
  const char* tok_k = k_in + static_cast<int64_t>(tok) * stride_k_tok_bytes;
  const char* tok_v = v_in + static_cast<int64_t>(tok) * stride_v_tok_bytes;
  uint4* cache_k = reinterpret_cast<uint4*>(k_cache + static_cast<size_t>(slot) * row_bytes);
  uint4* cache_v = reinterpret_cast<uint4*>(v_cache + static_cast<size_t>(slot) * row_bytes);
  uint4* pack_k =
      REFRESH && dst_pos >= 0 ? reinterpret_cast<uint4*>(tokens_k + static_cast<size_t>(dst_pos) * row_bytes) : nullptr;
  uint4* pack_v =
      REFRESH && dst_pos >= 0 ? reinterpret_cast<uint4*>(tokens_v + static_cast<size_t>(dst_pos) * row_bytes) : nullptr;

  for (int idx = static_cast<int>(threadIdx.x); idx < total_vecs; idx += static_cast<int>(blockDim.x)) {
    const bool is_v = idx >= row_vecs;
    const int vec = is_v ? (idx - row_vecs) : idx;
    const int h = vec / head_vecs;
    const int d = vec - h * head_vecs;
    if (is_v) {
      const uint4 val = reinterpret_cast<const uint4*>(tok_v + static_cast<int64_t>(h) * stride_v_head_bytes)[d];
      cache_v[vec] = val;
      if constexpr (REFRESH) {
        if (pack_v != nullptr) { pack_v[vec] = val; }
      }
    } else {
      const uint4 val = reinterpret_cast<const uint4*>(tok_k + static_cast<int64_t>(h) * stride_k_head_bytes)[d];
      cache_k[vec] = val;
      if constexpr (REFRESH) {
        if (pack_k != nullptr) { pack_k[vec] = val; }
      }
    }
  }
}

template<typename Unit, bool REFRESH>
__global__ void write_kv_generic_kernel(char* __restrict__ k_cache, char* __restrict__ v_cache, char* __restrict__ tokens_k,
                                        char* __restrict__ tokens_v, const int32_t* __restrict__ slot_to_pos,
                                        const int64_t* __restrict__ slot_indices, const char* __restrict__ k_in,
                                        const char* __restrict__ v_in, int num_slots, int num_kv_heads, int head_units,
                                        size_t row_bytes, int64_t stride_k_tok_bytes, int64_t stride_k_head_bytes,
                                        int64_t stride_v_tok_bytes, int64_t stride_v_head_bytes) {
  const int tok = static_cast<int>(blockIdx.x);
  const int slot = normalize_slot(slot_indices[tok], num_slots);
  if (slot < 0) { return; }

  int dst_pos = -1;
  if constexpr (REFRESH) { dst_pos = slot_to_pos[slot]; }

  const int row_units = num_kv_heads * head_units;
  const int total_units = row_units * 2;
  const char* tok_k = k_in + static_cast<int64_t>(tok) * stride_k_tok_bytes;
  const char* tok_v = v_in + static_cast<int64_t>(tok) * stride_v_tok_bytes;
  Unit* cache_k = reinterpret_cast<Unit*>(k_cache + static_cast<size_t>(slot) * row_bytes);
  Unit* cache_v = reinterpret_cast<Unit*>(v_cache + static_cast<size_t>(slot) * row_bytes);
  Unit* pack_k =
      REFRESH && dst_pos >= 0 ? reinterpret_cast<Unit*>(tokens_k + static_cast<size_t>(dst_pos) * row_bytes) : nullptr;
  Unit* pack_v =
      REFRESH && dst_pos >= 0 ? reinterpret_cast<Unit*>(tokens_v + static_cast<size_t>(dst_pos) * row_bytes) : nullptr;

  for (int idx = static_cast<int>(threadIdx.x); idx < total_units; idx += static_cast<int>(blockDim.x)) {
    const bool is_v = idx >= row_units;
    const int u = is_v ? (idx - row_units) : idx;
    const int h = u / head_units;
    const int d = u - h * head_units;
    if (is_v) {
      const Unit val = reinterpret_cast<const Unit*>(tok_v + static_cast<int64_t>(h) * stride_v_head_bytes)[d];
      cache_v[u] = val;
      if constexpr (REFRESH) {
        if (pack_v != nullptr) { pack_v[u] = val; }
      }
    } else {
      const Unit val = reinterpret_cast<const Unit*>(tok_k + static_cast<int64_t>(h) * stride_k_head_bytes)[d];
      cache_k[u] = val;
      if constexpr (REFRESH) {
        if (pack_k != nullptr) { pack_k[u] = val; }
      }
    }
  }
}

template<bool REFRESH>
int launch_write_kv(void* k_cache, void* v_cache, void* tokens_k, void* tokens_v, const int32_t* slot_to_pos,
                    const int64_t* slot_indices, const void* k_in, const void* v_in, int num_tokens, int num_slots,
                    int num_kv_heads, int head_bytes, int64_t stride_k_tok_bytes, int64_t stride_k_head_bytes,
                    int64_t stride_v_tok_bytes, int64_t stride_v_head_bytes, cudaStream_t stream) {
  if (num_tokens <= 0 || num_kv_heads <= 0 || head_bytes <= 0) { return 0; }
  const size_t row_bytes = static_cast<size_t>(num_kv_heads) * static_cast<size_t>(head_bytes);
  const bool align16 = (head_bytes % 16 == 0) && is_aligned_16(k_cache) && is_aligned_16(v_cache) && is_aligned_16(k_in)
                       && is_aligned_16(v_in) && (!REFRESH || (is_aligned_16(tokens_k) && is_aligned_16(tokens_v)))
                       && ((stride_k_tok_bytes & 15) == 0) && ((stride_k_head_bytes & 15) == 0)
                       && ((stride_v_tok_bytes & 15) == 0) && ((stride_v_head_bytes & 15) == 0);
  if (align16) {
    const int head_vecs = head_bytes / 16;
    const int row_vecs = num_kv_heads * head_vecs;
    const int threads = choose_threads(row_vecs * 2);
    const bool flat = (num_kv_heads == 1) || (stride_k_head_bytes == head_bytes && stride_v_head_bytes == head_bytes);
    if (flat) {
      write_kv_flat_u4_kernel<REFRESH><<<num_tokens, threads, 0, stream>>>(
          static_cast<char*>(k_cache), static_cast<char*>(v_cache), static_cast<char*>(tokens_k), static_cast<char*>(tokens_v),
          slot_to_pos, slot_indices, static_cast<const char*>(k_in), static_cast<const char*>(v_in), num_slots, row_vecs,
          row_bytes, stride_k_tok_bytes, stride_v_tok_bytes);
    } else {
      write_kv_strided_u4_kernel<REFRESH><<<num_tokens, threads, 0, stream>>>(
          static_cast<char*>(k_cache), static_cast<char*>(v_cache), static_cast<char*>(tokens_k), static_cast<char*>(tokens_v),
          slot_to_pos, slot_indices, static_cast<const char*>(k_in), static_cast<const char*>(v_in), num_slots, num_kv_heads,
          head_vecs, row_bytes, stride_k_tok_bytes, stride_k_head_bytes, stride_v_tok_bytes, stride_v_head_bytes);
    }
  } else if ((head_bytes % 2 == 0) && is_aligned_2(k_cache) && is_aligned_2(v_cache) && is_aligned_2(k_in) && is_aligned_2(v_in)
             && (!REFRESH || (is_aligned_2(tokens_k) && is_aligned_2(tokens_v))) && ((stride_k_tok_bytes & 1) == 0)
             && ((stride_k_head_bytes & 1) == 0) && ((stride_v_tok_bytes & 1) == 0) && ((stride_v_head_bytes & 1) == 0)) {
    const int head_units = head_bytes / 2;
    const int threads = choose_threads(num_kv_heads * head_units * 2);
    write_kv_generic_kernel<uint16_t, REFRESH><<<num_tokens, threads, 0, stream>>>(
        static_cast<char*>(k_cache), static_cast<char*>(v_cache), static_cast<char*>(tokens_k), static_cast<char*>(tokens_v),
        slot_to_pos, slot_indices, static_cast<const char*>(k_in), static_cast<const char*>(v_in), num_slots, num_kv_heads,
        head_units, row_bytes, stride_k_tok_bytes, stride_k_head_bytes, stride_v_tok_bytes, stride_v_head_bytes);
  } else {
    const int threads = choose_threads(num_kv_heads * head_bytes * 2);
    write_kv_generic_kernel<uint8_t, REFRESH><<<num_tokens, threads, 0, stream>>>(
        static_cast<char*>(k_cache), static_cast<char*>(v_cache), static_cast<char*>(tokens_k), static_cast<char*>(tokens_v),
        slot_to_pos, slot_indices, static_cast<const char*>(k_in), static_cast<const char*>(v_in), num_slots, num_kv_heads,
        head_bytes, row_bytes, stride_k_tok_bytes, stride_k_head_bytes, stride_v_tok_bytes, stride_v_head_bytes);
  }
  return static_cast<int>(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Full unit-page pack: cu_k + table + slot_to_pos + gather/zero-pad KV
// ---------------------------------------------------------------------------

template<typename Unit>
__global__ void pack_unit_pages_kernel(const char* __restrict__ k_cache, const char* __restrict__ v_cache,
                                       const int32_t* __restrict__ kv_indptr, const int32_t* __restrict__ kv_indices,
                                       const int32_t* __restrict__ kv_last_page_lens, char* __restrict__ tokens_k,
                                       char* __restrict__ tokens_v, int32_t* __restrict__ cu_k, int32_t* __restrict__ table,
                                       int32_t* __restrict__ slot_to_pos, int batch, int max_blocks, int max_tokens,
                                       int kv_indices_len, int num_slots, int row_units, size_t row_bytes) {
  const int dst_pos = static_cast<int>(blockIdx.x);
  if (dst_pos == 0) {
    if (threadIdx.x == 0) {
      cu_k[0] = 0;
      int acc = 0;
      for (int bi = 0; bi < batch; ++bi) {
        const int cnt = kv_indptr[bi + 1] - kv_indptr[bi];
        int len = (cnt > 0) ? (cnt - 1 + kv_last_page_lens[bi]) : 0;
        if (len < 0) { len = 0; }
        if (len > max_tokens) { len = max_tokens; }
        acc += len;
        cu_k[bi + 1] = acc;
      }
    }
    const int total_blocks = batch * max_blocks;
    for (int i = static_cast<int>(threadIdx.x); i < total_blocks; i += static_cast<int>(blockDim.x)) { table[i] = i; }
  }

  const int b = dst_pos / max_tokens;
  const int t = dst_pos - b * max_tokens;
  const int start = kv_indptr[b];
  const int cnt = kv_indptr[b + 1] - start;
  int len = (cnt > 0) ? (cnt - 1 + kv_last_page_lens[b]) : 0;
  if (len < 0) { len = 0; }
  if (len > max_tokens) { len = max_tokens; }

  int slot = -1;
  if (t < len) {
    const int idx = start + t;
    if (idx >= 0 && idx < kv_indices_len) {
      int raw = kv_indices[idx];
      if (raw < 0) { raw += num_slots; }
      if (raw >= 0 && raw < num_slots) { slot = raw; }
    }
  }

  const int total_units = row_units * 2;
  Unit* dst_k = reinterpret_cast<Unit*>(tokens_k + static_cast<size_t>(dst_pos) * row_bytes);
  Unit* dst_v = reinterpret_cast<Unit*>(tokens_v + static_cast<size_t>(dst_pos) * row_bytes);

  if (slot >= 0) {
    if (threadIdx.x == 0) { slot_to_pos[slot] = dst_pos; }
    const Unit* src_k = reinterpret_cast<const Unit*>(k_cache + static_cast<size_t>(slot) * row_bytes);
    const Unit* src_v = reinterpret_cast<const Unit*>(v_cache + static_cast<size_t>(slot) * row_bytes);
    for (int idx = static_cast<int>(threadIdx.x); idx < total_units; idx += static_cast<int>(blockDim.x)) {
      const bool is_v = idx >= row_units;
      const int u = is_v ? (idx - row_units) : idx;
      if (is_v) {
        dst_v[u] = src_v[u];
      } else {
        dst_k[u] = src_k[u];
      }
    }
  } else {
    const Unit zero{};
    for (int idx = static_cast<int>(threadIdx.x); idx < total_units; idx += static_cast<int>(blockDim.x)) {
      const bool is_v = idx >= row_units;
      const int u = is_v ? (idx - row_units) : idx;
      if (is_v) {
        dst_v[u] = zero;
      } else {
        dst_k[u] = zero;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Cache-to-pack refresh for callers that already wrote k_cache/v_cache
// ---------------------------------------------------------------------------

template<typename Unit>
__global__ void refresh_unit_pages_kernel(const char* __restrict__ k_cache, const char* __restrict__ v_cache,
                                          char* __restrict__ tokens_k, char* __restrict__ tokens_v,
                                          const int32_t* __restrict__ slot_to_pos, const int64_t* __restrict__ dirty_slots,
                                          int num_slots, int row_units, size_t row_bytes) {
  const int slot = normalize_slot(dirty_slots[blockIdx.x], num_slots);
  if (slot < 0) { return; }
  const int dst_pos = slot_to_pos[slot];
  if (dst_pos < 0) { return; }

  const int total_units = row_units * 2;
  const Unit* src_k = reinterpret_cast<const Unit*>(k_cache + static_cast<size_t>(slot) * row_bytes);
  const Unit* src_v = reinterpret_cast<const Unit*>(v_cache + static_cast<size_t>(slot) * row_bytes);
  Unit* dst_k = reinterpret_cast<Unit*>(tokens_k + static_cast<size_t>(dst_pos) * row_bytes);
  Unit* dst_v = reinterpret_cast<Unit*>(tokens_v + static_cast<size_t>(dst_pos) * row_bytes);
  for (int idx = static_cast<int>(threadIdx.x); idx < total_units; idx += static_cast<int>(blockDim.x)) {
    const bool is_v = idx >= row_units;
    const int u = is_v ? (idx - row_units) : idx;
    if (is_v) {
      dst_v[u] = src_v[u];
    } else {
      dst_k[u] = src_k[u];
    }
  }
}

}  // namespace

extern "C" int phyai_iluvatar_write_kv_unit(void* k_cache, void* v_cache, const void* slot_indices, const void* k_in,
                                            const void* v_in, int num_tokens, int num_slots, int num_kv_heads, int head_bytes,
                                            long long stride_k_tok_bytes, long long stride_k_head_bytes,
                                            long long stride_v_tok_bytes, long long stride_v_head_bytes, void* stream) {
  return launch_write_kv<false>(k_cache, v_cache, nullptr, nullptr, nullptr, static_cast<const int64_t*>(slot_indices), k_in,
                                v_in, num_tokens, num_slots, num_kv_heads, head_bytes, stride_k_tok_bytes, stride_k_head_bytes,
                                stride_v_tok_bytes, stride_v_head_bytes, static_cast<cudaStream_t>(stream));
}

extern "C" int phyai_iluvatar_write_kv_and_refresh_unit_pages(void* k_cache, void* v_cache, void* tokens_k, void* tokens_v,
                                                              const void* slot_to_pos, const void* slot_indices,
                                                              const void* k_in, const void* v_in, int num_tokens, int num_slots,
                                                              int num_kv_heads, int head_bytes, long long stride_k_tok_bytes,
                                                              long long stride_k_head_bytes, long long stride_v_tok_bytes,
                                                              long long stride_v_head_bytes, void* stream) {
  return launch_write_kv<true>(k_cache, v_cache, tokens_k, tokens_v, static_cast<const int32_t*>(slot_to_pos),
                               static_cast<const int64_t*>(slot_indices), k_in, v_in, num_tokens, num_slots, num_kv_heads,
                               head_bytes, stride_k_tok_bytes, stride_k_head_bytes, stride_v_tok_bytes, stride_v_head_bytes,
                               static_cast<cudaStream_t>(stream));
}

extern "C" int phyai_iluvatar_pack_unit_pages(const void* k_cache, const void* v_cache, const void* kv_indptr,
                                              const void* kv_indices, const void* kv_last_page_lens, void* tokens_k,
                                              void* tokens_v, void* cu_k, void* table, void* slot_to_pos, int batch,
                                              int max_blocks, int max_tokens, int kv_indices_len, int num_slots, int row_bytes,
                                              void* stream) {
  if (batch <= 0 || max_blocks <= 0 || max_tokens <= 0 || row_bytes <= 0) { return 0; }
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (num_slots > 0) {
    cudaError_t err = cudaMemsetAsync(slot_to_pos, 0xFF, static_cast<size_t>(num_slots) * sizeof(int32_t), s);
    if (err != cudaSuccess) { return static_cast<int>(err); }
  }
  const int total_tokens = batch * max_tokens;
  const size_t row_sz = static_cast<size_t>(row_bytes);
  if ((row_bytes % 16 == 0) && is_aligned_16(k_cache) && is_aligned_16(v_cache) && is_aligned_16(tokens_k)
      && is_aligned_16(tokens_v)) {
    const int row_units = row_bytes / 16;
    const int threads = choose_threads(row_units * 2);
    pack_unit_pages_kernel<uint4><<<total_tokens, threads, 0, s>>>(
        static_cast<const char*>(k_cache), static_cast<const char*>(v_cache), static_cast<const int32_t*>(kv_indptr),
        static_cast<const int32_t*>(kv_indices), static_cast<const int32_t*>(kv_last_page_lens), static_cast<char*>(tokens_k),
        static_cast<char*>(tokens_v), static_cast<int32_t*>(cu_k), static_cast<int32_t*>(table),
        static_cast<int32_t*>(slot_to_pos), batch, max_blocks, max_tokens, kv_indices_len, num_slots, row_units, row_sz);
  } else if ((row_bytes % 2 == 0) && is_aligned_2(k_cache) && is_aligned_2(v_cache) && is_aligned_2(tokens_k)
             && is_aligned_2(tokens_v)) {
    const int row_units = row_bytes / 2;
    const int threads = choose_threads(row_units * 2);
    pack_unit_pages_kernel<uint16_t><<<total_tokens, threads, 0, s>>>(
        static_cast<const char*>(k_cache), static_cast<const char*>(v_cache), static_cast<const int32_t*>(kv_indptr),
        static_cast<const int32_t*>(kv_indices), static_cast<const int32_t*>(kv_last_page_lens), static_cast<char*>(tokens_k),
        static_cast<char*>(tokens_v), static_cast<int32_t*>(cu_k), static_cast<int32_t*>(table),
        static_cast<int32_t*>(slot_to_pos), batch, max_blocks, max_tokens, kv_indices_len, num_slots, row_units, row_sz);
  } else {
    const int threads = choose_threads(row_bytes * 2);
    pack_unit_pages_kernel<uint8_t><<<total_tokens, threads, 0, s>>>(
        static_cast<const char*>(k_cache), static_cast<const char*>(v_cache), static_cast<const int32_t*>(kv_indptr),
        static_cast<const int32_t*>(kv_indices), static_cast<const int32_t*>(kv_last_page_lens), static_cast<char*>(tokens_k),
        static_cast<char*>(tokens_v), static_cast<int32_t*>(cu_k), static_cast<int32_t*>(table),
        static_cast<int32_t*>(slot_to_pos), batch, max_blocks, max_tokens, kv_indices_len, num_slots, row_bytes, row_sz);
  }
  return static_cast<int>(cudaGetLastError());
}

extern "C" int phyai_iluvatar_refresh_unit_pages(const void* k_cache, const void* v_cache, void* tokens_k, void* tokens_v,
                                                 const void* slot_to_pos, const void* dirty_slots, int num_dirty, int num_slots,
                                                 int row_bytes, void* stream) {
  if (num_dirty <= 0 || row_bytes <= 0) { return 0; }
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  const size_t row_sz = static_cast<size_t>(row_bytes);
  if ((row_bytes % 16 == 0) && is_aligned_16(k_cache) && is_aligned_16(v_cache) && is_aligned_16(tokens_k)
      && is_aligned_16(tokens_v)) {
    const int row_units = row_bytes / 16;
    const int threads = choose_threads(row_units * 2);
    refresh_unit_pages_kernel<uint4><<<num_dirty, threads, 0, s>>>(
        static_cast<const char*>(k_cache), static_cast<const char*>(v_cache), static_cast<char*>(tokens_k),
        static_cast<char*>(tokens_v), static_cast<const int32_t*>(slot_to_pos), static_cast<const int64_t*>(dirty_slots),
        num_slots, row_units, row_sz);
  } else if ((row_bytes % 2 == 0) && is_aligned_2(k_cache) && is_aligned_2(v_cache) && is_aligned_2(tokens_k)
             && is_aligned_2(tokens_v)) {
    const int row_units = row_bytes / 2;
    const int threads = choose_threads(row_units * 2);
    refresh_unit_pages_kernel<uint16_t><<<num_dirty, threads, 0, s>>>(
        static_cast<const char*>(k_cache), static_cast<const char*>(v_cache), static_cast<char*>(tokens_k),
        static_cast<char*>(tokens_v), static_cast<const int32_t*>(slot_to_pos), static_cast<const int64_t*>(dirty_slots),
        num_slots, row_units, row_sz);
  } else {
    const int threads = choose_threads(row_bytes * 2);
    refresh_unit_pages_kernel<uint8_t><<<num_dirty, threads, 0, s>>>(
        static_cast<const char*>(k_cache), static_cast<const char*>(v_cache), static_cast<char*>(tokens_k),
        static_cast<char*>(tokens_v), static_cast<const int32_t*>(slot_to_pos), static_cast<const int64_t*>(dirty_slots),
        num_slots, row_bytes, row_sz);
  }
  return static_cast<int>(cudaGetLastError());
}

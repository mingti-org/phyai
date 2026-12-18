// Host launch of Iluvatar ixinfer FMHA (paged, ragged varlen, and padded).
// ixinfer is CoreX's own library; this file only turns its C++ calls into C
// entries the Python adapter can load.

#include <ixinfer.h>

#include <cstdio>

namespace {

void set_error(char* err, int err_cap, const char* what, cuinferStatus_t status) {
  if (err == nullptr || err_cap <= 0) { return; }
  std::snprintf(err, static_cast<size_t>(err_cap), "%s: %s", what, cuinferGetErrorString(status));
}

int check(cuinferStatus_t status, const char* what, char* err, int err_cap) {
  if (status == CUINFER_STATUS_SUCCESS) { return 0; }
  set_error(err, err_cap, what, status);
  return static_cast<int>(status);
}

}  // namespace

extern "C" int phyai_iluvatar_fmha_paged(const void* q, const int* q_shape, const size_t* q_stride, const void* k,
                                         const int* k_shape, const size_t* k_stride, const void* v, const int* v_shape,
                                         const size_t* v_stride, void* o, const int* o_shape, const size_t* o_stride,
                                         const void* cu_seqlens_q, int cu_q_len, const void* cu_seqlens_k, int cu_k_len,
                                         const void* block_table, const int* table_shape, const size_t* table_stride, void* lse,
                                         const int* lse_shape, const size_t* lse_stride, int dtype, int batch, int max_seqlen_q,
                                         int max_seqlen_k, int causal, float scale, void* stream, char* err, int err_cap) {
  if (err != nullptr && err_cap > 0) { err[0] = '\0'; }

  cuinferHandle_t handle = nullptr;
  int status = check(cuinferCreate(&handle), "cuinferCreate", err, err_cap);
  if (status != 0) { return status; }
  status = check(cuinferSetStream(handle, static_cast<cudaStream_t>(stream)), "cuinferSetStream", err, err_cap);
  if (status != 0) {
    cuinferDestroy(handle);
    return status;
  }

  cuinferTensorDescriptor_t q_desc = nullptr, k_desc = nullptr, v_desc = nullptr;
  cuinferTensorDescriptor_t o_desc = nullptr, cu_q_desc = nullptr, cu_k_desc = nullptr;
  cuinferTensorDescriptor_t table_desc = nullptr, alibi_desc = nullptr, lse_desc = nullptr;
  cuinferCreateTensorDescriptor(&q_desc);
  cuinferCreateTensorDescriptor(&k_desc);
  cuinferCreateTensorDescriptor(&v_desc);
  cuinferCreateTensorDescriptor(&o_desc);
  cuinferCreateTensorDescriptor(&cu_q_desc);
  cuinferCreateTensorDescriptor(&cu_k_desc);
  cuinferCreateTensorDescriptor(&table_desc);
  cuinferCreateTensorDescriptor(&alibi_desc);
  cuinferCreateTensorDescriptor(&lse_desc);

  const auto data_type = static_cast<cuinferDataType_t>(dtype);
  const int cu_q_shape[] = {cu_q_len};
  const int cu_k_shape[] = {cu_k_len};
  const size_t unit_stride[] = {1};
  // No alibi. The descriptor still has to be a real object; the pointer is null.
  const int alibi_shape[] = {1};

  status =
      check(cuinferSetTensorNdDescriptorWithLargeStride(q_desc, data_type, 3, q_shape, q_stride), "q descriptor", err, err_cap);
  if (status == 0) {
    status = check(cuinferSetTensorNdDescriptorWithLargeStride(k_desc, data_type, 4, k_shape, k_stride), "k descriptor", err,
                   err_cap);
  }
  if (status == 0) {
    status = check(cuinferSetTensorNdDescriptorWithLargeStride(v_desc, data_type, 4, v_shape, v_stride), "v descriptor", err,
                   err_cap);
  }
  if (status == 0) {
    status = check(cuinferSetTensorNdDescriptorWithLargeStride(o_desc, data_type, 3, o_shape, o_stride), "o descriptor", err,
                   err_cap);
  }
  if (status == 0) {
    status = check(cuinferSetTensorNdDescriptorWithLargeStride(cu_q_desc, CUINFER_DATA_INT32, 1, cu_q_shape, unit_stride),
                   "cu_seqlens_q descriptor", err, err_cap);
  }
  if (status == 0) {
    status = check(cuinferSetTensorNdDescriptorWithLargeStride(cu_k_desc, CUINFER_DATA_INT32, 1, cu_k_shape, unit_stride),
                   "cu_seqlens_k descriptor", err, err_cap);
  }
  if (status == 0) {
    status = check(cuinferSetTensorNdDescriptorWithLargeStride(table_desc, CUINFER_DATA_INT32, 2, table_shape, table_stride),
                   "block table descriptor", err, err_cap);
  }
  if (status == 0) {
    status = check(cuinferSetTensorNdDescriptorWithLargeStride(alibi_desc, CUINFER_DATA_FLOAT, 1, alibi_shape, unit_stride),
                   "alibi descriptor", err, err_cap);
  }
  if (status == 0) {
    status = check(cuinferSetTensorNdDescriptorWithLargeStride(lse_desc, CUINFER_DATA_FLOAT, 2, lse_shape, lse_stride),
                   "lse descriptor", err, err_cap);
  }

  if (status == 0) {
    FmhaFwdFuncArguments args{};
    args.batch = batch;
    args.max_seqlen_q = max_seqlen_q;
    args.max_seqlen_k = max_seqlen_k;
    args.is_causal = causal != 0;
    args.scaling = scale;
    args.window_size_left = -1;
    args.window_size_right = -1;
    args.softcap = 0.f;
    args.is_persistent = false;
    args.alibi_mode = CUINFER_FATTN_ALIBI_MODE_NONE;
    status =
        check(cuinferFmhaFwdLseFunc(handle, q_desc, q, k_desc, k, v_desc, v, cu_q_desc, cu_seqlens_q, cu_k_desc, cu_seqlens_k,
                                    table_desc, block_table, alibi_desc, nullptr, o_desc, o, lse_desc, lse, args),
              "cuinferFmhaFwdLseFunc", err, err_cap);
  }

  cuinferDestroyTensorDescriptor(q_desc);
  cuinferDestroyTensorDescriptor(k_desc);
  cuinferDestroyTensorDescriptor(v_desc);
  cuinferDestroyTensorDescriptor(o_desc);
  cuinferDestroyTensorDescriptor(cu_q_desc);
  cuinferDestroyTensorDescriptor(cu_k_desc);
  cuinferDestroyTensorDescriptor(table_desc);
  cuinferDestroyTensorDescriptor(alibi_desc);
  cuinferDestroyTensorDescriptor(lse_desc);
  cuinferDestroy(handle);
  return status;
}

extern "C" int phyai_iluvatar_fmha_ragged(const void* q, const int* q_shape, const size_t* q_stride, const void* k,
                                          const int* k_shape, const size_t* k_stride, const void* v, const int* v_shape,
                                          const size_t* v_stride, void* o, const int* o_shape, const size_t* o_stride,
                                          const void* cu_seqlens_q, int cu_q_len, const void* cu_seqlens_k, int cu_k_len,
                                          int dtype, int batch, int max_seqlen_q, int max_seqlen_k, int causal, float scale,
                                          int window_size_left, int window_size_right, float softcap, void* stream, char* err,
                                          int err_cap) {
  if (err != nullptr && err_cap > 0) { err[0] = '\0'; }

  cuinferHandle_t handle = nullptr;
  int status = check(cuinferCreate(&handle), "cuinferCreate", err, err_cap);
  if (status != 0) { return status; }
  status = check(cuinferSetStream(handle, static_cast<cudaStream_t>(stream)), "cuinferSetStream", err, err_cap);
  if (status != 0) {
    cuinferDestroy(handle);
    return status;
  }

  cuinferTensorDescriptor_t q_desc = nullptr, k_desc = nullptr, v_desc = nullptr;
  cuinferTensorDescriptor_t o_desc = nullptr, cu_q_desc = nullptr, cu_k_desc = nullptr;
  cuinferTensorDescriptor_t table_desc = nullptr, alibi_desc = nullptr;
  cuinferCreateTensorDescriptor(&q_desc);
  cuinferCreateTensorDescriptor(&k_desc);
  cuinferCreateTensorDescriptor(&v_desc);
  cuinferCreateTensorDescriptor(&o_desc);
  cuinferCreateTensorDescriptor(&cu_q_desc);
  cuinferCreateTensorDescriptor(&cu_k_desc);
  cuinferCreateTensorDescriptor(&table_desc);
  cuinferCreateTensorDescriptor(&alibi_desc);

  const auto data_type = static_cast<cuinferDataType_t>(dtype);
  const int cu_q_shape[] = {cu_q_len};
  const int cu_k_shape[] = {cu_k_len};
  const int dummy_table_shape[] = {1, 1};
  const int alibi_shape[] = {1};
  const size_t unit_stride[] = {1};
  const size_t dummy_table_stride[] = {1, 1};

  status =
      check(cuinferSetTensorNdDescriptorWithLargeStride(q_desc, data_type, 3, q_shape, q_stride), "q descriptor", err, err_cap);
  if (status == 0) {
    status = check(cuinferSetTensorNdDescriptorWithLargeStride(k_desc, data_type, 3, k_shape, k_stride), "k descriptor", err,
                   err_cap);
  }
  if (status == 0) {
    status = check(cuinferSetTensorNdDescriptorWithLargeStride(v_desc, data_type, 3, v_shape, v_stride), "v descriptor", err,
                   err_cap);
  }
  if (status == 0) {
    status = check(cuinferSetTensorNdDescriptorWithLargeStride(o_desc, data_type, 3, o_shape, o_stride), "o descriptor", err,
                   err_cap);
  }
  if (status == 0) {
    status = check(cuinferSetTensorNdDescriptorWithLargeStride(cu_q_desc, CUINFER_DATA_INT32, 1, cu_q_shape, unit_stride),
                   "cu_seqlens_q descriptor", err, err_cap);
  }
  if (status == 0) {
    status = check(cuinferSetTensorNdDescriptorWithLargeStride(cu_k_desc, CUINFER_DATA_INT32, 1, cu_k_shape, unit_stride),
                   "cu_seqlens_k descriptor", err, err_cap);
  }
  if (status == 0) {
    status = check(
        cuinferSetTensorNdDescriptorWithLargeStride(table_desc, CUINFER_DATA_INT32, 2, dummy_table_shape, dummy_table_stride),
        "block table descriptor", err, err_cap);
  }
  if (status == 0) {
    status = check(cuinferSetTensorNdDescriptorWithLargeStride(alibi_desc, CUINFER_DATA_FLOAT, 1, alibi_shape, unit_stride),
                   "alibi descriptor", err, err_cap);
  }

  if (status == 0) {
    FmhaFwdFuncArguments args{};
    args.batch = batch;
    args.max_seqlen_q = max_seqlen_q;
    args.max_seqlen_k = max_seqlen_k;
    args.is_causal = causal != 0;
    args.scaling = scale;
    args.window_size_left = window_size_left;
    args.window_size_right = window_size_right;
    args.softcap = softcap;
    args.is_persistent = false;
    args.alibi_mode = CUINFER_FATTN_ALIBI_MODE_NONE;
    status = check(cuinferFmhaFwdFunc(handle, q_desc, q, k_desc, k, v_desc, v, cu_q_desc, cu_seqlens_q, cu_k_desc, cu_seqlens_k,
                                      table_desc, nullptr, alibi_desc, nullptr, o_desc, o, args),
                   "cuinferFmhaFwdFunc", err, err_cap);
  }

  cuinferDestroyTensorDescriptor(q_desc);
  cuinferDestroyTensorDescriptor(k_desc);
  cuinferDestroyTensorDescriptor(v_desc);
  cuinferDestroyTensorDescriptor(o_desc);
  cuinferDestroyTensorDescriptor(cu_q_desc);
  cuinferDestroyTensorDescriptor(cu_k_desc);
  cuinferDestroyTensorDescriptor(table_desc);
  cuinferDestroyTensorDescriptor(alibi_desc);
  cuinferDestroy(handle);
  return status;
}

extern "C" int phyai_iluvatar_fmha_padded(const void* q, const int* q_shape, const size_t* q_stride, const void* k,
                                          const int* k_shape, const size_t* k_stride, const void* v, const int* v_shape,
                                          const size_t* v_stride, const void* mask, const int* mask_shape,
                                          const size_t* mask_stride, int mask_dtype, void* o, const int* o_shape,
                                          const size_t* o_stride, void* lse, const int* lse_shape, const size_t* lse_stride,
                                          int dtype, int causal, float scale, int window_size_left, int window_size_right,
                                          float softcap, void* stream, char* err, int err_cap) {
  if (err != nullptr && err_cap > 0) { err[0] = '\0'; }

  cuinferHandle_t handle = nullptr;
  int status = check(cuinferCreate(&handle), "cuinferCreate", err, err_cap);
  if (status != 0) { return status; }
  status = check(cuinferSetStream(handle, static_cast<cudaStream_t>(stream)), "cuinferSetStream", err, err_cap);
  if (status != 0) {
    cuinferDestroy(handle);
    return status;
  }

  cuinferTensorDescriptor_t q_desc = nullptr, k_desc = nullptr, v_desc = nullptr;
  cuinferTensorDescriptor_t o_desc = nullptr, mask_desc = nullptr, alibi_desc = nullptr, lse_desc = nullptr;
  cuinferCreateTensorDescriptor(&q_desc);
  cuinferCreateTensorDescriptor(&k_desc);
  cuinferCreateTensorDescriptor(&v_desc);
  cuinferCreateTensorDescriptor(&o_desc);
  cuinferCreateTensorDescriptor(&mask_desc);
  cuinferCreateTensorDescriptor(&alibi_desc);
  cuinferCreateTensorDescriptor(&lse_desc);

  const auto data_type = static_cast<cuinferDataType_t>(dtype);
  const int alibi_shape[] = {1};
  const size_t unit_stride[] = {1};
  const int dummy_mask_shape[] = {1, 1, 1, 1};
  const size_t dummy_mask_stride[] = {1, 1, 1, 1};

  status =
      check(cuinferSetTensorNdDescriptorWithLargeStride(q_desc, data_type, 4, q_shape, q_stride), "q descriptor", err, err_cap);
  if (status == 0) {
    status = check(cuinferSetTensorNdDescriptorWithLargeStride(k_desc, data_type, 4, k_shape, k_stride), "k descriptor", err,
                   err_cap);
  }
  if (status == 0) {
    status = check(cuinferSetTensorNdDescriptorWithLargeStride(v_desc, data_type, 4, v_shape, v_stride), "v descriptor", err,
                   err_cap);
  }
  if (status == 0) {
    status = check(cuinferSetTensorNdDescriptorWithLargeStride(o_desc, data_type, 4, o_shape, o_stride), "o descriptor", err,
                   err_cap);
  }
  if (status == 0) {
    status = check(cuinferSetTensorNdDescriptorWithLargeStride(alibi_desc, CUINFER_DATA_FLOAT, 1, alibi_shape, unit_stride),
                   "alibi descriptor", err, err_cap);
  }
  if (status == 0) {
    status = check(cuinferSetTensorNdDescriptorWithLargeStride(lse_desc, CUINFER_DATA_FLOAT, 3, lse_shape, lse_stride),
                   "lse descriptor", err, err_cap);
  }
  if (status == 0) {
    if (mask != nullptr) {
      status = check(cuinferSetTensorNdDescriptorWithLargeStride(mask_desc, static_cast<cuinferDataType_t>(mask_dtype), 4,
                                                                 mask_shape, mask_stride),
                     "mask descriptor", err, err_cap);
    } else {
      status = check(
          cuinferSetTensorNdDescriptorWithLargeStride(mask_desc, CUINFER_DATA_BOOL, 4, dummy_mask_shape, dummy_mask_stride),
          "mask descriptor", err, err_cap);
    }
  }

  if (status == 0) {
    status = check(cuinferFmhaFwdFp16UnpadEQLenFuncV2(handle, q_desc, q, k_desc, k, v_desc, v, alibi_desc, nullptr, mask_desc,
                                                      mask, CUINFER_FATTN_ALIBI_MODE_NONE, window_size_left, window_size_right,
                                                      scale, softcap, causal != 0, o_desc, o, lse_desc, lse),
                   "cuinferFmhaFwdFp16UnpadEQLenFuncV2", err, err_cap);
  }

  cuinferDestroyTensorDescriptor(q_desc);
  cuinferDestroyTensorDescriptor(k_desc);
  cuinferDestroyTensorDescriptor(v_desc);
  cuinferDestroyTensorDescriptor(o_desc);
  cuinferDestroyTensorDescriptor(mask_desc);
  cuinferDestroyTensorDescriptor(alibi_desc);
  cuinferDestroyTensorDescriptor(lse_desc);
  cuinferDestroy(handle);
  return status;
}

// SPDX-License-Identifier: Apache-2.0
// Rowwise quantization derived from flashrt/int8-transformer-primitives.
// Original notices and source revision are recorded in THIRD_PARTY.md.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>
namespace {
__device__ __forceinline__ float warp_max(float v) {
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
  }
  return v;
}

__device__ __forceinline__ float block_max(float v, float* shared) {
  v = warp_max(v);
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  if (lane == 0) shared[wid] = v;
  __syncthreads();
  v = (threadIdx.x < (blockDim.x >> 5)) ? shared[lane] : 0.0f;
  if (wid == 0) v = warp_max(v);
  if (threadIdx.x == 0) shared[0] = v;
  __syncthreads();
  return shared[0];
}

__device__ __forceinline__ int8_t quant_i8(float v) {
  int q = __float2int_rn(v);
  q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
  return static_cast<int8_t>(q);
}

__global__ void quantize_int8_rowwise_kernel(
    const __nv_bfloat16* __restrict__ input,
    int8_t* __restrict__ output,
    float* __restrict__ scales,
    int rows, int cols) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const __nv_bfloat16* in = input + static_cast<int64_t>(row) * cols;
  int8_t* out = output + static_cast<int64_t>(row) * cols;

  float local_max = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    local_max = fmaxf(local_max, fabsf(__bfloat162float(in[col])));
  }
  __shared__ float partial[8];
  const float max_abs = block_max(local_max, partial);
  __shared__ float scale_s;
  if (threadIdx.x == 0) {
    scale_s = fmaxf(max_abs / 127.0f, 1e-10f);
    scales[row] = scale_s;
  }
  __syncthreads();
  const float inv_s = 1.0f / scale_s;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    out[col] = quant_i8(__bfloat162float(in[col]) * inv_s);
  }
}


void quantize(torch::Tensor x, torch::Tensor q, torch::Tensor scales) {
 TORCH_CHECK(x.is_cuda() && q.is_cuda() && scales.is_cuda(), "CUDA tensors required");
 TORCH_CHECK(x.device()==q.device() && x.device()==scales.device(), "device mismatch");
 TORCH_CHECK(x.scalar_type()==at::kBFloat16 && q.scalar_type()==at::kChar && scales.scalar_type()==at::kFloat, "dtype mismatch");
 TORCH_CHECK(x.dim()==2 && q.sizes()==x.sizes() && scales.dim()==1 && scales.numel()==x.size(0), "shape mismatch");
 TORCH_CHECK(x.is_contiguous() && q.is_contiguous() && scales.is_contiguous(), "contiguous tensors required");
 TORCH_CHECK(x.size(0)>0 && x.size(0)<=INT32_MAX && x.size(1)>0 && x.size(1)<=INT32_MAX, "invalid dimensions");
 c10::cuda::CUDAGuard guard(x.device());
 quantize_int8_rowwise_kernel<<<int(x.size(0)),256,0,at::cuda::getCurrentCUDAStream()>>>(
 reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),q.data_ptr<int8_t>(),scales.data_ptr<float>(),int(x.size(0)),int(x.size(1)));
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {m.def("quantize_int8_rowwise_bf16", &quantize);}

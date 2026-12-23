// Standalone BF16 channel scaling + rowwise INT8 quantization.
// No external quantizer or GEMM implementation is linked or called.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/utils/pybind.h>

#include <cstdint>
#include <limits>

namespace phyai36_scaled_quant {
namespace {
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxK = 8192;
constexpr int kAlignment = 16;

// The BF16 boundary is intentional. Empty inv_scale dispatches Identity=true,
// which only widens the original BF16 value, exactly as the HF quantizer does.
template <bool Identity>
__device__ __forceinline__ float load_scaled(
    const __nv_bfloat16* row, const float* inv_scale, int col) {
  const float value = __bfloat162float(row[col]);
  if constexpr (Identity) {
    return value;
  } else {
    return __bfloat162float(__float2bfloat16_rn(__fmul_rn(value, inv_scale[col])));
  }
}

__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, offset));
  }
  return value;
}

template <bool Identity>
__global__ __launch_bounds__(kThreads) void quant_kernel(
    const __nv_bfloat16* x, const float* inv_scale,
    int8_t* q, float* sa, int k) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tid = threadIdx.x;
  const auto* row_x = x + row * k;
  auto* row_q = q + row * k;

  float maximum = 0.0f;
  for (int col = tid; col < k; col += kThreads) {
    maximum = fmaxf(maximum, fabsf(load_scaled<Identity>(row_x, inv_scale, col)));
  }
  maximum = warp_max(maximum);
  __shared__ float warp_maxima[kWarps];
  __shared__ float row_scale;
  if ((tid & 31) == 0) warp_maxima[tid >> 5] = maximum;
  __syncthreads();
  if (tid < 32) {
    maximum = tid < kWarps ? warp_maxima[tid] : 0.0f;
    maximum = warp_max(maximum);
    if (tid == 0) {
      // Ordinary divisions match the HF -O3, no-fast-math source expression.
      row_scale = fmaxf(maximum / 127.0f, 1e-10f);
      sa[row] = row_scale;
    }
  }
  __syncthreads();

  const float inv = 1.0f / row_scale;
  for (int col = tid; col < k; col += kThreads) {
    const float value = load_scaled<Identity>(row_x, inv_scale, col);
    int rounded = __float2int_rn(__fmul_rn(value, inv));
    rounded = rounded < -127 ? -127 : (rounded > 127 ? 127 : rounded);
    row_q[col] = static_cast<int8_t>(rounded);
  }
}

void check_tensor(const at::Tensor& t, const char* name, at::Device device,
                  at::ScalarType dtype, int rank) {
  TORCH_CHECK(t.is_cuda() && t.device() == device, name, " must be on ", device);
  TORCH_CHECK(t.scalar_type() == dtype && t.dim() == rank,
              name, " must have dtype ", dtype, " and rank ", rank);
  TORCH_CHECK(t.layout() == at::kStrided && t.is_contiguous() &&
              !t.is_conj() && !t.is_neg(),
              name, " must be contiguous row-major with resolved view bits");
  TORCH_CHECK(t.numel() == 0 || reinterpret_cast<uintptr_t>(t.data_ptr()) % kAlignment == 0,
              name, " requires a 16-byte aligned pointer");
}

void check_disjoint(const at::Tensor& a, const char* a_name,
                    const at::Tensor& b, const char* b_name) {
  if (a.numel() == 0 || b.numel() == 0) return;
  const auto a_ptr = reinterpret_cast<uintptr_t>(a.data_ptr());
  const auto b_ptr = reinterpret_cast<uintptr_t>(b.data_ptr());
  TORCH_CHECK(a_ptr < b_ptr ? b_ptr - a_ptr >= a.nbytes() : a_ptr - b_ptr >= b.nbytes(),
              a_name, " overlaps ", b_name);
}

void quant(const at::Tensor& x, const at::Tensor& inv_scale,
           const at::Tensor& q, const at::Tensor& sa) {
  TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
  const auto device = x.device();
  check_tensor(x, "x", device, at::kBFloat16, 2);
  check_tensor(inv_scale, "inv_scale", device, at::kFloat, 1);
  check_tensor(q, "q", device, at::kChar, 2);
  check_tensor(sa, "sa", device, at::kFloat, 1);
  const int64_t m = x.size(0), k = x.size(1);
  TORCH_CHECK(m > 0 && m <= std::numeric_limits<int32_t>::max() &&
              k > 0 && k <= kMaxK && k % kAlignment == 0,
              "require positive M <= INT32_MAX and positive K <= 8192 divisible by 16");
  TORCH_CHECK(q.size(0) == m && q.size(1) == k && sa.numel() == m &&
              (inv_scale.numel() == 0 || inv_scale.numel() == k),
              "expected x[M,K], inv_scale[K] or inv_scale[0], q[M,K], sa[M]");
  check_disjoint(q, "q", x, "x");
  check_disjoint(q, "q", inv_scale, "inv_scale");
  check_disjoint(sa, "sa", x, "x");
  check_disjoint(sa, "sa", inv_scale, "inv_scale");
  check_disjoint(q, "q", sa, "sa");

  c10::cuda::CUDAGuard guard(device);
  const auto* prop = at::cuda::getDeviceProperties(x.get_device());
  TORCH_CHECK(prop->major == 8 && prop->minor == 7, "phyai36_scaled_quant requires SM87");
  TORCH_CHECK(m <= prop->maxGridSize[0], "M exceeds the device grid.x limit");
  const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device());
  const auto* input = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  if (inv_scale.numel() == 0) {
    quant_kernel<true><<<static_cast<unsigned int>(m), kThreads, 0, stream.stream()>>>(
        input, nullptr, q.data_ptr<int8_t>(), sa.data_ptr<float>(), int(k));
  } else {
    quant_kernel<false><<<static_cast<unsigned int>(m), kThreads, 0, stream.stream()>>>(
        input, inv_scale.data_ptr<float>(), q.data_ptr<int8_t>(), sa.data_ptr<float>(), int(k));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace
}  // namespace phyai36_scaled_quant

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("quant", &phyai36_scaled_quant::quant, pybind11::arg("x"),
             pybind11::arg("inv_scale"), pybind11::arg("q"), pybind11::arg("sa"),
             "BF16 channel rescaling followed by HF-order rowwise INT8 quantization; writes q and sa");
}

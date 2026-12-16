#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/utils/pybind.h>

#include <cstdint>

namespace {
constexpr int threads = 256;
constexpr int warps = threads / 32;
constexpr int max_k = 8192;

// PyTorch df5bbc09d1, GeluCUDAKernelImpl (BF16 opmath is float):
// https://github.com/pytorch/pytorch/blob/df5bbc09d1/aten/src/ATen/native/cuda/ActivationGeluKernel.cu#L19-L28
// c10/cuda/CUDAMathCompat.h maps the float overload to ::tanhf.
// beta is float(M_SQRT2 * M_2_SQRTPI * 0.5), rounded once from double.
template <bool Contract>
__device__ __forceinline__ __nv_bfloat16 gelu_bf16(__nv_bfloat16 input) {
  constexpr float beta = 0x1.988454p-1f;
  constexpr float kappa = 0.044715f;
  const float x = __bfloat162float(input);
  const float cube = __fmul_rn(__fmul_rn(x, x), x);
  const float sum = Contract ? __fmaf_rn(kappa, cube, x)
                             : __fadd_rn(x, __fmul_rn(kappa, cube));
  const float right = __fadd_rn(1.0f, ::tanhf(__fmul_rn(beta, sum)));
  return __float2bfloat16_rn(__fmul_rn(__fmul_rn(0.5f, x), right));
}

__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
  for (int offset = 16; offset; offset /= 2) {
    value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, offset));
  }
  return value;
}

template <bool Contract, bool Diagnostic>
__global__ __launch_bounds__(threads) void gelu_row(
    const __nv_bfloat16* x, __nv_bfloat16* h, int8_t* q, float* sa, int k) {
  const int tid = threadIdx.x;
  const int64_t base = static_cast<int64_t>(blockIdx.x) * k;
  // One 32-bit shared word per column holds the widened, already rounded BF16.
  extern __shared__ float cache[];
  float maximum = 0.0f;
  for (int col = tid; col < k; col += threads) {
    const auto rounded = gelu_bf16<Contract>(x[base + col]);
    if constexpr (Diagnostic) {
      h[base + col] = rounded;
    } else {
      const float value = __bfloat162float(rounded);
      cache[col] = value;
      maximum = fmaxf(maximum, fabsf(value));
    }
  }
  if constexpr (!Diagnostic) {
    __shared__ float warp_maxima[warps];
    __shared__ float inv;
    maximum = warp_max(maximum);
    if ((tid & 31) == 0) warp_maxima[tid / 32] = maximum;
    __syncthreads();
    if (tid < 32) {
      maximum = warp_max(tid < warps ? warp_maxima[tid] : 0.0f);
      if (tid == 0) {
        const float scale = fmaxf(__fdiv_rn(maximum, 127.0f), 1e-10f);
        sa[blockIdx.x] = scale;
        inv = __fdiv_rn(1.0f, scale);
      }
    }
    __syncthreads();
    for (int col = tid; col < k; col += threads) {
      const int n = __float2int_rn(__fmul_rn(cache[col], inv));
      q[base + col] = static_cast<int8_t>(n < -127 ? -127 : n > 127 ? 127 : n);
    }
  }
}

void check_tensor(const at::Tensor& t, const char* name, at::Device device,
                  at::ScalarType dtype, int rank) {
  TORCH_CHECK(t.is_cuda() && t.device() == device, name, " must be on ", device);
  TORCH_CHECK(t.scalar_type() == dtype && t.dim() == rank,
              name, " must have dtype ", dtype, " and rank ", rank);
  TORCH_CHECK(t.layout() == at::kStrided && t.is_contiguous() && !t.is_neg() && !t.is_conj(),
              name, " must be contiguous row-major with resolved view bits");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % t.element_size() == 0,
              name, " requires natural element alignment");
}

void check_disjoint(const at::Tensor& a, const at::Tensor& b, const char* names) {
  if (a.numel() == 0 || b.numel() == 0) return;
  const auto p = reinterpret_cast<uintptr_t>(a.data_ptr());
  const auto r = reinterpret_cast<uintptr_t>(b.data_ptr());
  TORCH_CHECK(p < r ? r - p >= a.nbytes() : p - r >= b.nbytes(), "overlap between ", names);
}

// out is h for the diagnostic specialization and q for production.
template <bool Diagnostic>
void dispatch(const at::Tensor& x, const at::Tensor& out, const at::Tensor* sa, int variant) {
  TORCH_CHECK(variant == 0 || variant == 1, "variant must be 0 (FMA) or 1 (split)");
  check_tensor(x, "x", x.device(), at::kBFloat16, 2);
  check_tensor(out, Diagnostic ? "h" : "q", x.device(), Diagnostic ? at::kBFloat16 : at::kChar, 2);
  const int64_t m = x.size(0), k = x.size(1);
  TORCH_CHECK(k > 0 && k <= max_k, "require 1 <= K <= 8192");
  TORCH_CHECK(out.sizes() == x.sizes(), "output shape must match x[M,K]");
  check_disjoint(x, out, "x and output");
  __nv_bfloat16* h = nullptr;
  int8_t* q = nullptr;
  float* scales = nullptr;
  if constexpr (Diagnostic) {
    h = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  } else {
    check_tensor(*sa, "sa", x.device(), at::kFloat, 1);
    TORCH_CHECK(sa->size(0) == m, "expected sa[M]");
    check_disjoint(*sa, x, "sa and x");
    check_disjoint(*sa, out, "sa and q");
    q = out.data_ptr<int8_t>();
    scales = sa->data_ptr<float>();
  }
  c10::cuda::CUDAGuard guard(x.device());
  const auto* prop = at::cuda::getDeviceProperties(x.get_device());
  TORCH_CHECK(prop->major == 8 && prop->minor == 7, "gelu_quant requires SM87");
  TORCH_CHECK(m <= prop->maxGridSize[0], "M exceeds grid.x limit");
  if (m == 0) return;
  const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
  const auto* input = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  const size_t shared_bytes = Diagnostic ? 0 : k * sizeof(float);
  const auto blocks = static_cast<unsigned int>(m);
  if (variant == 0) {
    gelu_row<true, Diagnostic><<<blocks, threads, shared_bytes, stream>>>(input, h, q, scales, int(k));
  } else {
    gelu_row<false, Diagnostic><<<blocks, threads, shared_bytes, stream>>>(input, h, q, scales, int(k));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gelu_quant(const at::Tensor& x, const at::Tensor& q, const at::Tensor& sa, int variant) {
  dispatch<false>(x, q, &sa, variant);
}

void gelu(const at::Tensor& x, const at::Tensor& h, int variant) {
  dispatch<true>(x, h, nullptr, variant);
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  namespace py = pybind11;
  m.def("gelu_quant", &gelu_quant, py::arg("x"), py::arg("q"), py::arg("sa"), py::arg("variant") = 0);
  m.def("gelu", &gelu, py::arg("x"), py::arg("h"), py::arg("variant") = 0);
}

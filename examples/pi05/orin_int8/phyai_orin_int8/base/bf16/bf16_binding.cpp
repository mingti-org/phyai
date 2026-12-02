#include "bf16_api.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/utils/pybind.h>
#include <cstdint>
#include <limits>

namespace phyai30::bf16 {
namespace {

void check_tensor(const at::Tensor& t, const char* name, at::Device device, int rank) {
  TORCH_CHECK(t.is_cuda() && t.device() == device, name, " must be on ", device);
  TORCH_CHECK(t.layout() == at::kStrided && t.is_contiguous(), name, " must be contiguous strided");
  TORCH_CHECK(!t.is_conj() && !t.is_neg(), name, " must have resolved view bits");
  TORCH_CHECK(t.scalar_type() == at::kBFloat16 && t.dim() == rank, name, " must be BF16 with rank ", rank);
  TORCH_CHECK(!t.numel() || reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, name, " requires a 16-byte aligned pointer");
}

void check_disjoint(const at::Tensor& y, const at::Tensor& input, const char* name) {
  if (!input.numel()) return;
  const auto out_ptr = reinterpret_cast<uintptr_t>(y.data_ptr());
  const auto in_ptr = reinterpret_cast<uintptr_t>(input.data_ptr());
  TORCH_CHECK(out_ptr < in_ptr ? in_ptr - out_ptr >= y.nbytes() : out_ptr - in_ptr >= input.nbytes(), "Y overlaps ", name);
}

void mm(const at::Tensor& a, const at::Tensor& w, const at::Tensor& bias, const at::Tensor& y, int64_t variant) {
  TORCH_CHECK(variant >= 0 && variant <= 3, "BF16 GEMM variant must be 0, 1, 2 or 3");
  TORCH_CHECK(a.is_cuda(), "A must be a CUDA tensor");
  const auto device = a.device();
  check_tensor(a, "A", device, 2);
  check_tensor(w, "W", device, 2);
  check_tensor(bias, "bias", device, 1);
  check_tensor(y, "Y", device, 2);
  const int64_t m = a.size(0), k = a.size(1), n = w.size(0);
  TORCH_CHECK(m > 0 && n > 0 && k > 0 && n % 8 == 0 && k % 8 == 0, "require M > 0, N and K positive multiples of 8");
  TORCH_CHECK(w.size(1) == k && y.size(0) == m && y.size(1) == n && (bias.numel() == 0 || bias.numel() == n),
              "BF16 GEMM shape mismatch");
  // Bound byte offsets used by CUTLASS's int32 matrix iterators, and grid.y
  // even for the narrowest (BN=32) candidate. Production shapes are far below.
  constexpr int64_t byte_bound = std::numeric_limits<int>::max() / 2;
  TORCH_CHECK(m <= byte_bound && n <= 32LL * 65535 && k <= byte_bound && m <= byte_bound / k && n <= byte_bound / k
                  && m <= byte_bound / n,
              "BF16 dimensions exceed supported iterator or CUDA grid bounds");
  check_disjoint(y, a, "A");
  check_disjoint(y, w, "W");
  check_disjoint(y, bias, "bias");

  c10::cuda::CUDAGuard guard(device);
  const auto* prop = at::cuda::getDeviceProperties(a.get_device());
  TORCH_CHECK(prop->major == 8 && prop->minor == 7, "PhyAI30 BF16 GEMM requires SM87");
  const Problem problem{a.data_ptr(), w.data_ptr(), bias.numel() ? bias.data_ptr() : nullptr, y.data_ptr(), int(m),
                        int(n),       int(k)};
  const auto stream = c10::cuda::getCurrentCUDAStream(a.get_device());
  const char* error = launch(problem, int(variant), stream.stream());
  TORCH_CHECK(!error, "PhyAI30 BF16 GEMM launch failed (variant ", variant, "): ", error);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace phyai30::bf16

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("mm", &phyai30::bf16::mm, pybind11::arg("A"), pybind11::arg("W"), pybind11::arg("bias"), pybind11::arg("Y"),
             pybind11::arg("variant"), "SM87 BF16 GEMM with FP32 accumulation and optional FP32 bias addition, BF16 store");
}

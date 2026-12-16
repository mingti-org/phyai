#include "paired_api.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/utils/pybind.h>
#include <limits>

namespace phyai30::paired {
namespace {

void check_tensor(const at::Tensor& t, const char* name, at::Device device, at::ScalarType dtype, int rank,
                  uintptr_t alignment) {
  TORCH_CHECK(t.is_cuda() && t.device() == device, name, " must be on ", device);
  TORCH_CHECK(t.layout() == at::kStrided && t.is_contiguous(), name, " must be contiguous strided");
  TORCH_CHECK(!t.is_neg() && !t.is_conj(), name, " must have resolved view bits");
  TORCH_CHECK(t.scalar_type() == dtype && t.dim() == rank, name, " expected ", dtype, " rank ", rank);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % alignment == 0, name, " requires a ", alignment,
              "-byte aligned data pointer");
}

// Every tensor has a dense contiguous byte interval after check_tensor().
void check_out_disjoint(const at::Tensor& out, const at::Tensor& input, const char* name) {
  auto o = reinterpret_cast<uintptr_t>(out.data_ptr());
  auto i = reinterpret_cast<uintptr_t>(input.data_ptr());
  TORCH_CHECK(o < i ? i - o >= out.nbytes() : o - i >= input.nbytes(), "actOut overlaps ", name);
}

void gate_up(const at::Tensor& qA, const at::Tensor& interleavedW, const at::Tensor& sa, const at::Tensor& interleavedSw,
             const at::Tensor& actOut, int64_t variant) {
  TORCH_CHECK(variant >= 0 && variant <= 2, "paired gate/up variant must be 0, 1 or 2");
  TORCH_CHECK(qA.is_cuda(), "qA must be a CUDA tensor");
  const auto device = qA.device();
  check_tensor(qA, "qA", device, at::kChar, 2, 16);
  check_tensor(interleavedW, "interleavedW", device, at::kChar, 2, 16);
  check_tensor(sa, "sa", device, at::kFloat, 1, alignof(float));
  check_tensor(interleavedSw, "interleavedSw", device, at::kFloat, 1, 16);
  check_tensor(actOut, "actOut", device, at::kBFloat16, 2, 8);

  const auto m = qA.size(0), k = qA.size(1), n = interleavedW.size(0);
  TORCH_CHECK(m > 0 && n >= 8 && n % 8 == 0 && k > 0 && k % 16 == 0,
              "require M > 0, logical N = 2H a positive multiple of 8, K a positive multiple of 16");
  TORCH_CHECK(interleavedW.size(1) == k && sa.size(0) == m && interleavedSw.size(0) == n && actOut.size(0) == m
                  && actOut.size(1) == n / 2,
              "paired gate/up shape mismatch");
  // Bound int32 coordinates/grid and prevent saturation even for all -128 * -128.
  constexpr int64_t imax = std::numeric_limits<int>::max();
  TORCH_CHECK(k <= imax / (128 * 128) && n <= 128LL * 65535 && m <= imax / k && n <= imax / k,
              "dimensions exceed SM87 grid/index or exact INT32 accumulation bounds");
  check_out_disjoint(actOut, qA, "qA");
  check_out_disjoint(actOut, interleavedW, "interleavedW");
  check_out_disjoint(actOut, sa, "sa");
  check_out_disjoint(actOut, interleavedSw, "interleavedSw");

  c10::cuda::CUDAGuard guard(device);
  const auto* props = at::cuda::getDeviceProperties(qA.get_device());
  TORCH_CHECK(props->major == 8 && props->minor == 7, "paired gate/up requires SM87");
  Problem p{qA.data_ptr<int8_t>(),
            interleavedW.data_ptr<int8_t>(),
            sa.data_ptr<float>(),
            interleavedSw.data_ptr<float>(),
            actOut.data_ptr(),
            int(m),
            int(n),
            int(k)};
  auto stream = c10::cuda::getCurrentCUDAStream(qA.get_device());
  const char* error = launch(p, int(variant), stream.stream());
  TORCH_CHECK(!error, "PhyAI30 paired gate/up launch failed (variant ", variant, "): ", error);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace phyai30::paired

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gate_up", &phyai30::paired::gate_up, pybind11::arg("qA"), pybind11::arg("interleavedW"), pybind11::arg("sa"),
        pybind11::arg("interleavedSw"), pybind11::arg("actOut"), pybind11::arg("variant"),
        "SM87 signed INT8 gate/up GEMM to a caller-owned BF16 GeGLU output");
}

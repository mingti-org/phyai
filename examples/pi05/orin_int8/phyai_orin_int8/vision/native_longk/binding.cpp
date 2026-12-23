#include "api.h"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/utils/pybind.h>
#include <limits>

namespace phyai36_longk {
namespace {
void check_tensor(const at::Tensor& t, const char* name, at::Device device, at::ScalarType dtype, int rank) {
  TORCH_CHECK(t.is_cuda() && t.device() == device, name, " must be on ", device);
  TORCH_CHECK(t.scalar_type() == dtype && t.dim() == rank, name, " must have dtype ", dtype, " and rank ", rank);
  TORCH_CHECK(t.layout() == at::kStrided && t.is_contiguous() && !t.is_neg() && !t.is_conj(), name,
              " must have resolved view bits and contiguous row-major storage");
  TORCH_CHECK(!t.numel() || reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, name, " requires 16-byte alignment");
}

void check_disjoint(const at::Tensor& y, const at::Tensor& input, const char* name) {
  if (input.numel() == 0) return;
  const auto dst = reinterpret_cast<uintptr_t>(y.data_ptr());
  const auto src = reinterpret_cast<uintptr_t>(input.data_ptr());
  TORCH_CHECK(dst < src ? src - dst >= y.nbytes() : dst - src >= input.nbytes(), "y overlaps ", name);
}

void mm(const at::Tensor& q, const at::Tensor& w, const at::Tensor& sa, const at::Tensor& sw, const at::Tensor& bias,
        const at::Tensor& y, int64_t variant) {
  static constexpr Launcher* tiles[] = {tile_0, tile_1, tile_2};
  TORCH_CHECK(variant >= 0 && variant < 3, "invalid phyai36_longk variant ", variant);
  TORCH_CHECK(q.is_cuda(), "q must be on CUDA");
  const auto device = q.device();
  check_tensor(q, "q", device, at::kChar, 2);
  check_tensor(w, "w", device, at::kChar, 2);
  check_tensor(sa, "sa", device, at::kFloat, 1);
  check_tensor(sw, "sw", device, at::kFloat, 1);
  check_tensor(bias, "bias", device, at::kBFloat16, 1);
  check_tensor(y, "y", device, at::kBFloat16, 2);
  const int64_t m = q.size(0), k = q.size(1), n = w.size(0);
  TORCH_CHECK(m > 0 && m <= 4096 && n > 0 && n % 16 == 0 && k > 0 && k % 16 == 0,
              "require 1 <= M <= 4096 and positive multiples of 16 for N and K");
  TORCH_CHECK(w.size(1) == k && sa.numel() == m && sw.numel() == n && (bias.numel() == 0 || bias.numel() == n) && y.size(0) == m
                  && y.size(1) == n,
              "expected q[M,K], w[N,K], sa[M], sw[N], bias[N] or bias[0], y[M,N]");
  constexpr int64_t limit = std::numeric_limits<int32_t>::max();
  TORCH_CHECK(k <= limit / (128 * 128), "K can overflow signed int32 dot product");
  // Allow full CTA rounding at edge tiles in signed iterator arithmetic.
  TORCH_CHECK(n <= 64LL * 65535 && (n + 127) * k <= limit && (m + 127) * n * 2 <= limit,
              "dimensions exceed iterator or CUDA grid bounds");
  check_disjoint(y, q, "q");
  check_disjoint(y, w, "w");
  check_disjoint(y, sa, "sa");
  check_disjoint(y, sw, "sw");
  check_disjoint(y, bias, "bias");

  c10::cuda::CUDAGuard guard(device);
  const auto* prop = at::cuda::getDeviceProperties(q.get_device());
  TORCH_CHECK(prop->major == 8 && prop->minor == 7, "phyai36_longk requires SM87");
  const Problem p{q.data_ptr<int8_t>(),
                  w.data_ptr<int8_t>(),
                  sa.data_ptr<float>(),
                  sw.data_ptr<float>(),
                  bias.numel() ? bias.data_ptr() : nullptr,
                  y.data_ptr(),
                  int(m),
                  int(n),
                  int(k)};
  const auto stream = c10::cuda::getCurrentCUDAStream(q.get_device());
  const char* error = tiles[variant](p, stream.stream());
  TORCH_CHECK(!error, "phyai36_longk variant ", variant, " rejected or failed for (M,N,K)=(", m, ",", n, ",", k, "): ", error);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace
}  // namespace phyai36_longk

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("mm", &phyai36_longk::mm, pybind11::arg("q"), pybind11::arg("w"), pybind11::arg("sa"), pybind11::arg("sw"),
             pybind11::arg("bias"), pybind11::arg("y"), pybind11::arg("variant"));
}

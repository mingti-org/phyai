#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "gemm_api.h"
void gemm(torch::Tensor a, torch::Tensor w, torch::Tensor sa, torch::Tensor sw, torch::Tensor y, torch::Tensor scratch,
          int64_t variant) {
  TORCH_CHECK(a.is_cuda() && w.is_cuda() && sa.is_cuda() && sw.is_cuda() && y.is_cuda() && scratch.is_cuda(),
              "CUDA tensors required");
  for (auto t : {w, sa, sw, y, scratch}) TORCH_CHECK(t.device() == a.device(), "device mismatch");
  for (auto t : {a, w, sa, sw, y, scratch}) TORCH_CHECK(t.is_contiguous(), "contiguous tensors required");
  TORCH_CHECK(a.scalar_type() == torch::kInt8 && w.scalar_type() == torch::kInt8 && sa.scalar_type() == torch::kFloat32
                  && sw.scalar_type() == torch::kFloat32 && y.scalar_type() == torch::kBFloat16
                  && scratch.scalar_type() == torch::kInt32,
              "dtype mismatch");
  TORCH_CHECK(a.dim() == 2 && w.dim() == 2 && y.dim() == 2 && sa.dim() == 1 && sw.dim() == 1, "rank mismatch");
  int64_t m = a.size(0), k = a.size(1), n = w.size(0);
  TORCH_CHECK(m > 0 && m <= 4096 && n > 0 && n <= 65536 && k > 0 && k <= 16384, "unsupported dimensions");
  TORCH_CHECK(w.size(1) == k && y.size(0) == m && y.size(1) == n && sa.numel() == m && sw.numel() == n, "shape mismatch");
  TORCH_CHECK(k % 16 == 0 && n % 8 == 0 && variant >= 0 && variant <= 12, "alignment/variant mismatch");
  for (auto t : {a, w, y}) TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, "unaligned tensor address");
  if (variant >= 10) {
    int splits = 1 << (variant - 9);
    TORCH_CHECK(k % (splits * 32) == 0 && scratch.numel() >= splits * m * n, "split-K workspace/alignment mismatch");
  }
  c10::cuda::CUDAGuard guard(a.device());
  auto prop = at::cuda::getDeviceProperties(a.get_device());
  TORCH_CHECK(prop->major == 8 && prop->minor == 7, "qualified for SM87 only");
  int rc = phyai_gemm_dispatch(variant, a.data_ptr<int8_t>(), w.data_ptr<int8_t>(), sa.data_ptr<float>(), sw.data_ptr<float>(),
                               y.data_ptr(), scratch.numel() ? scratch.data_ptr<int32_t>() : nullptr, int(m), int(n), int(k),
                               at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(rc == 0, "PhyAI INT8 GEMM launch failed: ", rc);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("gemm", &gemm); }

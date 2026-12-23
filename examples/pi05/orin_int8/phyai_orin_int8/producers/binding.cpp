#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
void launch_quant(const void*, void*, float*, int, int, int, cudaStream_t);
void launch_geglu_quant(const void*, void*, float*, void*, int, int, int, cudaStream_t);

void check(const torch::Tensor& input, const torch::Tensor& q, const torch::Tensor& scales, bool gated) {
  TORCH_CHECK(input.is_cuda() && q.is_cuda() && scales.is_cuda(), "CUDA tensors required");
  TORCH_CHECK(input.device() == q.device() && input.device() == scales.device(), "device mismatch");
  TORCH_CHECK(input.scalar_type() == at::kBFloat16 && q.scalar_type() == at::kChar && scales.scalar_type() == at::kFloat,
              "dtype mismatch");
  TORCH_CHECK(input.is_contiguous() && q.is_contiguous() && scales.is_contiguous(), "contiguous tensors required");
  TORCH_CHECK(input.dim() == 2 && q.dim() == 2 && scales.dim() == 1, "matrix/scale rank mismatch");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(q.data_ptr()) % 8 == 0,
              "input/q vector address alignment mismatch");
  auto rows = input.size(0);
  auto k = input.size(1) / (gated ? 2 : 1);
  TORCH_CHECK(rows > 0 && input.size(1) == k * (gated ? 2 : 1), "invalid shape");
  TORCH_CHECK(k == 1024 || k == 2048 || k == 4096 || k == 16384, "unsupported K");
  TORCH_CHECK(q.size(0) == rows && q.size(1) == k && scales.numel() == rows, "output shape mismatch");
}
void quant(torch::Tensor input, torch::Tensor q, torch::Tensor scales, int64_t variant) {
  check(input, q, scales, false);
  TORCH_CHECK(variant >= 0 && variant <= 3, "variant 0..3 required");
  c10::cuda::CUDAGuard guard(input.device());
  launch_quant(input.data_ptr(), q.data_ptr(), scales.data_ptr<float>(), input.size(0), input.size(1), variant,
               c10::cuda::getCurrentCUDAStream(input.get_device()).stream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void fused(torch::Tensor input, torch::Tensor q, torch::Tensor scales, torch::Tensor materialized, int64_t variant) {
  check(input, q, scales, true);
  TORCH_CHECK(variant >= 0 && variant <= 3, "variant 0..3 required");
  void* debug = nullptr;
  if (materialized.numel()) {
    TORCH_CHECK(materialized.device() == input.device() && materialized.scalar_type() == at::kBFloat16
                    && materialized.is_contiguous() && materialized.sizes() == q.sizes(),
                "invalid diagnostic BF16 output");
    debug = materialized.data_ptr();
  }
  c10::cuda::CUDAGuard guard(input.device());
  launch_geglu_quant(input.data_ptr(), q.data_ptr(), scales.data_ptr<float>(), debug, input.size(0), input.size(1) / 2, variant,
                     c10::cuda::getCurrentCUDAStream(input.get_device()).stream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("quant", &quant, "Exact HF rowwise quant, cached vector load");
  m.def("geglu_quant", &fused, "FlashInfer-equivalent BF16 GeGLU plus exact HF rowwise quant");
}

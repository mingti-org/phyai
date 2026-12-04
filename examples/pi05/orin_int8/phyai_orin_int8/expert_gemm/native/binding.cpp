#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <array>
#include <cstdint>
#include <limits>
#include <vector>
#include "api.h"
namespace {
namespace py = pybind11;
// CUTLASS caches the most recent device per variant in thread-local storage.
thread_local std::array<int, phyai41::kConfigCount> ready_device = {-1, -1, -1, -1, -1, -1, -1, -1};
void check_variant(int64_t variant) {
  TORCH_CHECK(variant >= 0 && variant < phyai41::kConfigCount, "variant must be in [0,7]");
}
void check_device(int device) {
  auto prop = at::cuda::getDeviceProperties(device);
  TORCH_CHECK(prop->major == 8 && prop->minor == 7, "stage41 is qualified for SM87 only");
}
cudaStreamCaptureStatus capture_status(cudaStream_t stream) {
  cudaStreamCaptureStatus status;
  auto err = cudaStreamIsCapturing(stream, &status);
  TORCH_CHECK(err == cudaSuccess, "cudaStreamIsCapturing: ", cudaGetErrorString(err));
  return status;
}
py::dict config_dict(const phyai41::ConfigInfo& c) {
  py::dict d;
  d["id"] = c.id;
  d["tile"] = py::make_tuple(c.bm, c.bn, c.bk);
  d["warp"] = py::make_tuple(c.wm, c.wn, c.wk);
  d["stages"] = c.stages;
  d["warps"] = c.threads / 32;
  d["threads"] = c.threads;
  d["shared_storage_bytes"] = c.shared_storage_bytes;
  d["mainloop_operand_bytes_estimate"] = size_t(c.bm + c.bn) * c.bk * c.stages;
  d["cutlass_version"] = py::make_tuple(c.cutlass_major, c.cutlass_minor, c.cutlass_patch);
  return d;
}
py::dict runtime_dict(int id, int device, const phyai41::RuntimeInfo& r) {
  auto d = config_dict(phyai41::config(id));
  d["device"] = device;
  d["registers_per_thread"] = r.attrs.numRegs;
  d["static_shared_bytes"] = r.attrs.sharedSizeBytes;
  d["local_bytes_per_thread"] = r.attrs.localSizeBytes;
  d["max_threads_per_block"] = r.attrs.maxThreadsPerBlock;
  d["max_dynamic_shared_bytes"] = r.attrs.maxDynamicSharedSizeBytes;
  d["ptx_version"] = r.attrs.ptxVersion;
  d["binary_version"] = r.attrs.binaryVersion;
  d["max_active_blocks_per_sm"] = r.max_active_blocks_per_sm;
  d["resource_source"] = "sizeof(Kernel::SharedStorage) and cudaFuncGetAttributes(Kernel2<Kernel>)";
  return d;
}
phyai41::RuntimeInfo prepare_one(int id, int device) {
  phyai41::RuntimeInfo r;
  const char* error = phyai41::prepare(id, r);
  TORCH_CHECK(error == nullptr, "stage41 prepare variant ", id, ": ", error ? error : "");
  ready_device[id] = device;
  return r;
}
py::list configs() {
  py::list result;
  for (int id = 0; id < phyai41::kConfigCount; ++id) result.append(config_dict(phyai41::config(id)));
  return result;
}
py::list prepare(int device, const std::vector<int64_t>& variants) {
  TORCH_CHECK(device >= 0 && device < c10::cuda::device_count(), "invalid CUDA device ordinal");
  c10::cuda::CUDAGuard guard{c10::Device(c10::DeviceType::CUDA, device)};
  check_device(device);
  auto stream = at::cuda::getCurrentCUDAStream(device);
  TORCH_CHECK(capture_status(stream) == cudaStreamCaptureStatusNone,
              "prepare must run before CUDA Graph capture on the capture host thread/device");
  for (auto v : variants) check_variant(v);
  py::list result;
  for (auto v : variants) result.append(runtime_dict(int(v), device, prepare_one(int(v), device)));
  return result;
}
bool overlaps(const torch::Tensor& x, const torch::Tensor& y) {
  auto xp = reinterpret_cast<uintptr_t>(x.data_ptr());
  auto yp = reinterpret_cast<uintptr_t>(y.data_ptr());
  const auto xb = size_t(x.numel()) * x.element_size();
  const auto yb = size_t(y.numel()) * y.element_size();
  TORCH_CHECK(xb <= std::numeric_limits<uintptr_t>::max() - xp && yb <= std::numeric_limits<uintptr_t>::max() - yp,
              "tensor byte range overflow");
  return xp < yp + yb && yp < xp + xb;
}
void gemm(torch::Tensor q, torch::Tensor w, torch::Tensor sa, torch::Tensor sw, torch::Tensor y, int64_t variant) {
  check_variant(variant);
  const std::array<torch::Tensor, 5> tensors = {q, w, sa, sw, y};
  for (const auto& t : tensors) {
    TORCH_CHECK(t.defined() && t.is_cuda(), "all tensors must be defined CUDA tensors");
    TORCH_CHECK(t.layout() == c10::kStrided && t.is_contiguous(), "dense contiguous tensors required");
    TORCH_CHECK(t.device() == q.device(), "all tensors must be on the same CUDA device");
    TORCH_CHECK(t.numel() > 0, "empty tensors are unsupported");
    TORCH_CHECK(!t.is_conj() && !t.is_neg(), "lazy conjugate/negative tensor views unsupported");
    TORCH_CHECK(!t.requires_grad(), "stage41 inference API does not support autograd");
  }
  TORCH_CHECK(q.scalar_type() == torch::kInt8 && w.scalar_type() == torch::kInt8 && sa.scalar_type() == torch::kFloat32
                  && sw.scalar_type() == torch::kFloat32 && y.scalar_type() == torch::kBFloat16,
              "expected int8 q/w, float32 sa/sw, bfloat16 y");
  TORCH_CHECK(q.dim() == 2 && w.dim() == 2 && y.dim() == 2 && sa.dim() == 1 && sw.dim() == 1,
              "expected q/w/y rank 2 and sa/sw rank 1");
  const int64_t m = q.size(0), k = q.size(1), n = w.size(0);
  TORCH_CHECK(m == 1 || m == 10 || m == 16, "M must be 1, 10, or 16");
  TORCH_CHECK((n == 8192 && k == 1024) || (n == 2560 && k == 1024) || (n == 1024 && k == 2048) || (n == 1024 && k == 4096),
              "unsupported expert (N,K); expected (8192,1024), (2560,1024), (1024,2048), (1024,4096)");
  TORCH_CHECK(w.size(1) == k && y.size(0) == m && y.size(1) == n && sa.numel() == m && sw.numel() == n,
              "tensor shapes/scales mismatch");
  TORCH_CHECK(k % 16 == 0 && n % 8 == 0, "K16/N8 alignment required");
  for (const auto& t : {q, w, sw, y})
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "q/w/sw/y pointers must be 16-byte aligned (sw uses vectorized loads)");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(sa.data_ptr()) % alignof(float) == 0, "sa pointer must be float32 aligned");
  for (const auto& input : {q, w, sa, sw}) TORCH_CHECK(!overlaps(y, input), "output y must not overlap any input byte range");
  c10::cuda::CUDAGuard guard(q.device());
  const int device = q.get_device();
  check_device(device);
  auto stream = at::cuda::getCurrentCUDAStream(device);
  if (ready_device[variant] != device) {
    TORCH_CHECK(capture_status(stream) == cudaStreamCaptureStatusNone,
                "variant/device not prepared on this host thread; call prepare before CUDA Graph capture");
    prepare_one(int(variant), device);
  }
  phyai41::Problem p{q.data_ptr<int8_t>(),
                     w.data_ptr<int8_t>(),
                     sa.data_ptr<float>(),
                     sw.data_ptr<float>(),
                     y.data_ptr(),
                     int(m),
                     int(n),
                     int(k)};
  int rc = phyai41::launch(int(variant), p, stream);
  TORCH_CHECK(rc == 0, "stage41 variant ", variant, " CUTLASS launch status ", rc,
              " (100+can_implement, 200=unexpected workspace, 300+initialize, 400+run)");
}
}  // namespace
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemm", &gemm, py::arg("q"), py::arg("w"), py::arg("sa"), py::arg("sw"), py::arg("y"), py::arg("variant") = 0);
  m.def("run", &gemm, py::arg("q"), py::arg("w"), py::arg("sa"), py::arg("sw"), py::arg("y"), py::arg("variant") = 0);
  m.def("configs", &configs);
  m.def("prepare", &prepare, py::arg("device"), py::arg("variants"));
}

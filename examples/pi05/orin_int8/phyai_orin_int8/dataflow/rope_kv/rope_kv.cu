#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/utils/pybind.h>
#include <flashinfer/pos_enc.cuh>

#include <cstdint>

namespace {
using bf16 = __nv_bfloat16;
using Vec = flashinfer::vec_t<float, 8>;
constexpr int D = 256, Q = 8, Packed = (Q + 2) * D;

// NeoX rotation and the final rounding are from the installed FI header.
__device__ __forceinline__ void rotate(const bf16* src, bf16* dst,
                                       const Vec& cos, const Vec& sin) {
  auto rotated = flashinfer::vec_apply_llama_rope_cos_sin<8, 32>(src, cos, sin, D);
  rotated.cast_store(dst + threadIdx.x * 8);
}

template <bool PerToken>
__global__ void rope_kv(const bf16* __restrict__ fused, const int32_t* __restrict__ pos,
                        const float* __restrict__ table, const int64_t* __restrict__ indices,
                        bf16* __restrict__ q, bf16* __restrict__ k, bf16* __restrict__ v,
                        int64_t m, int64_t slots) {
  const int64_t row = int64_t(blockIdx.x) * blockDim.y + threadIdx.y;
  if (row >= m) return;
  const int lane_offset = threadIdx.x * 8;
  const float* trig = table + int64_t(pos[row]) * D + lane_offset % (D / 2);
  Vec cos, sin;
  cos.load(trig);
  sin.load(trig + D / 2);
  const bf16* in = fused + row * Packed;
  bf16* out = q + row * Q * D;
  if constexpr (PerToken) {
    for (int head = 0; head < Q; ++head) rotate(in + head * D, out + head * D, cos, sin);
  } else if (blockIdx.y < Q) {
    rotate(in + blockIdx.y * D, out + blockIdx.y * D, cos, sin);
    return;
  }
  const int64_t slot = indices[row];
  if (slot <= 0 || slot >= slots) return;
  rotate(in + Q * D, k + slot * D, cos, sin);
  flashinfer::vec_t<bf16, 8> raw_v;
  raw_v.load(in + (Q + 1) * D + lane_offset);
  raw_v.store(v + slot * D + lane_offset);
}

void check(const at::Tensor& t, const char* name, at::Device device, at::ScalarType type,
           int rank, uintptr_t alignment) {
  TORCH_CHECK(t.is_cuda() && t.device() == device, name, " must be on CUDA device ", device);
  TORCH_CHECK(t.scalar_type() == type && t.dim() == rank, name, " expected ", type,
              " of rank ", rank);
  TORCH_CHECK(t.layout() == at::kStrided && t.is_contiguous() && !t.is_conj() && !t.is_neg(),
              name, " must be contiguous with resolved view bits");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % alignment == 0, name,
              " requires ", alignment, "-byte alignment");
}

void forward(const at::Tensor& fused, const at::Tensor& positions, const at::Tensor& cos_sin,
             const at::Tensor& write_indices, const at::Tensor& q_out, const at::Tensor& kcache,
             const at::Tensor& vcache, int variant) {
  TORCH_CHECK(variant == 0 || variant == 1, "variant must be 0 or 1");
  const auto dev = fused.device();
  check(fused, "fused", dev, at::kBFloat16, 2, 16);
  check(positions, "positions", dev, at::kInt, 1, 4);
  check(cos_sin, "cos_sin", dev, at::kFloat, 2, 16);
  check(write_indices, "write_indices", dev, at::kLong, 1, 8);
  check(q_out, "q_out", dev, at::kBFloat16, 3, 16);
  check(kcache, "kcache", dev, at::kBFloat16, 4, 16);
  check(vcache, "vcache", dev, at::kBFloat16, 4, 16);
  const int64_t m = fused.size(0), slots = kcache.size(0);
  TORCH_CHECK(m > 0 && fused.size(1) == Packed, "expected fused[M,2560], M > 0");
  TORCH_CHECK(positions.size(0) == m && write_indices.size(0) == m, "expected both indices[M]");
  TORCH_CHECK(cos_sin.size(0) > 0 && cos_sin.size(1) == D, "expected cos_sin[L,256], L > 0");
  TORCH_CHECK(q_out.size(0) == m && q_out.size(1) == Q && q_out.size(2) == D,
              "expected q_out[M,8,256]");
  TORCH_CHECK(slots > 0 && kcache.size(1) == 1 && kcache.size(2) == 1 && kcache.size(3) == D &&
              kcache.sizes() == vcache.sizes(), "expected kcache and vcache[Nslots,1,1,256]");

  const at::Tensor* args[] = {&fused, &positions, &cos_sin, &write_indices, &q_out, &kcache, &vcache};
  const char* names[] = {"fused", "positions", "cos_sin", "write_indices", "q_out", "kcache", "vcache"};
  uintptr_t starts[7];
  size_t bytes[7];
  for (int i = 0; i < 7; ++i) {
    starts[i] = reinterpret_cast<uintptr_t>(args[i]->data_ptr());
    bytes[i] = args[i]->nbytes();
    for (int j = 0; j < i; ++j) {
      TORCH_CHECK(starts[i] < starts[j] ? starts[j] - starts[i] >= bytes[i]
                                        : starts[i] - starts[j] >= bytes[j],
                  "overlap between ", names[j], " and ", names[i]);
    }
  }

  c10::cuda::CUDAGuard guard(dev);
  const auto* prop = at::cuda::getDeviceProperties(fused.get_device());
  TORCH_CHECK(prop->major == 8 && prop->minor == 7, "requires SM87");
  const int64_t blocks = variant == 0 ? (m + 3) / 4 : m;
  TORCH_CHECK(blocks <= prop->maxGridSize[0], "M exceeds grid.x limit");
  const dim3 grid(static_cast<unsigned>(blocks), variant == 0 ? Q + 1 : 1);
  const dim3 threads(32, variant == 0 ? 4 : 1);
  const auto stream = c10::cuda::getCurrentCUDAStream(fused.get_device()).stream();
  const auto* input = reinterpret_cast<const bf16*>(fused.data_ptr<at::BFloat16>());
  const auto* pos = positions.data_ptr<int32_t>();
  const auto* table = cos_sin.data_ptr<float>();
  const auto* indices = write_indices.data_ptr<int64_t>();
  auto* q = reinterpret_cast<bf16*>(q_out.data_ptr<at::BFloat16>());
  auto* k = reinterpret_cast<bf16*>(kcache.data_ptr<at::BFloat16>());
  auto* v = reinterpret_cast<bf16*>(vcache.data_ptr<at::BFloat16>());
  if (variant == 0) {
    rope_kv<false><<<grid, threads, 0, stream>>>(input, pos, table, indices, q, k, v, m, slots);
  } else {
    rope_kv<true><<<grid, threads, 0, stream>>>(input, pos, table, indices, q, k, v, m, slots);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  namespace py = pybind11;
  m.def("forward", &forward, py::arg("fused"), py::arg("positions"), py::arg("cos_sin"),
        py::arg("write_indices"), py::arg("q_out"), py::arg("kcache"), py::arg("vcache"),
        py::arg("variant") = 0);
}

#include "paired_api.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "cutlass/version.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"
#include "cute/tensor.hpp"

namespace phyai30::paired {

static_assert(CUTLASS_MAJOR == 4 && CUTLASS_MINOR == 4 && CUTLASS_PATCH == 2,
              "The paired visitor uses the CUTLASS 4.4.2 SM80 EVT thread map");
namespace evt = cutlass::epilogue::threadblock;
using namespace cute;

// Distinct from stage 29 and from the stage 30 plain-GEMM DSO. The type is
// present in both the host launch stub and the registered CUDA kernel name.
struct PhyAI30PairedGateUpSwizzle : cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<> {};

CUTLASS_DEVICE float scale_mul_rn(float a, float b) {
  // Stage 29 uses ordinary IEEE RN scaling. Explicit PTX also preserves
  // subnormals in these two operations under this TU's --use_fast_math.
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

CUTLASS_DEVICE float gemm_bf16(int acc, float sa, float sw) {
  const float row_scaled = scale_mul_rn(__int2float_rn(acc), sa);
  const float scaled = scale_mul_rn(row_scaled, sw);
  return __bfloat162float(__float2bfloat16_rn(scaled));
}

CUTLASS_DEVICE float activation(float x) {
  // Same expression, operand order, PTX instruction and fast-math flags as
  // stage 28 fusion.cu::activation. Keep the result in FP32 until gated.
  float z = 0.7978845608028654f * (x + 0.044715f * x * x * x);
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(z));
  const float cdf = 0.5f * (1.0f + t);
  return x * cdf;
}

template <class ThreadMap>
struct PhyAI30PairedStore {
  struct Arguments {
    void* out;
  };
  using Params = Arguments;
  struct SharedStorage {};

  template <class Shape>
  static constexpr Params to_underlying_arguments(const Shape&, const Arguments& args, void*) {
    return args;
  }
  template <class Shape>
  static size_t get_workspace_size(const Shape&, const Arguments&) { return 0; }

  void* out_;
  CUTLASS_HOST_DEVICE PhyAI30PairedStore() = default;
  CUTLASS_HOST_DEVICE PhyAI30PairedStore(const Params& params, const SharedStorage&) : out_(params.out) {}

  template <class Coords>
  struct Callbacks : evt::detail::EmptyCallbacks {
    Coords coords;
    uint2* out;
    int m, n;

    CUTLASS_DEVICE Callbacks(Coords c, void* p, int m_, int n_)
        : coords(c), out(static_cast<uint2*>(p)), m(m_), n(n_) {}

    template <int Size>
    CUTLASS_DEVICE auto visit(int step, int row_idx, int col_idx, int,
                              const cutlass::Array<int32_t, Size>& acc,
                              const cutlass::Array<float, Size>& row_scale,
                              const cutlass::Array<float, Size>& weight_scale) {
      static_assert(Size == 8 && ThreadMap::kElementsPerAccess == 8);
      const auto mn = coords(_0{}, col_idx, row_idx, step);
      const int row = get<0>(mn), col = get<1>(mn);
      // The vector mode is unit-stride in logical N. Its initial column is
      // always 8-aligned, and the API checks N % 8 == 0. Predicate before
      // forming a global pointer, including on the M=10/M=522 residue CTAs.
      if (row < m && col < n) {
        using Packed = cutlass::AlignedArray<uint16_t, 4, 8>;
        static_assert(sizeof(Packed) == sizeof(uint2));
        Packed packed;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < 4; ++i) {
          const float gate = gemm_bf16(acc[2 * i], row_scale[0], weight_scale[2 * i]);
          const float up = gemm_bf16(acc[2 * i + 1], row_scale[0], weight_scale[2 * i + 1]);
          packed[i] = __bfloat16_as_ushort(__float2bfloat16_rn(activation(gate) * up));
        }
        // In BF16 elements this is row * H + col / 2. Each valid
        // visit owns exactly one aligned, disjoint, 8-byte global store.
        const int64_t vec = int64_t(row) * (n / 8) + col / 8;
        cutlass::arch::global_store<Packed, sizeof(Packed)>(packed, out + vec, true);
      }
      return acc;  // Required visit-interface result, unused at the EVT root.
    }
  };

  template <class Shape>
  CUTLASS_DEVICE auto get_callbacks(cutlass::gemm::GemmCoord tile, int tid, Shape problem) {
    auto id = make_identity_tensor(problem);
    auto coords = group_modes<3, 6>(ThreadMap::partition(id, tid, tile));
    return Callbacks<decltype(coords)>(coords, out_, get<0>(problem), get<1>(problem));
  }
};

template <int BM, int BK, int WM, int Stages>
const char* launch_tile(const Problem& p, cudaStream_t stream) {
  using TB = cutlass::gemm::GemmShape<BM, 128, BK>;
  using Warp = cutlass::gemm::GemmShape<WM, 64, BK>;
  using TM = evt::OutputTileThreadLayout<TB, Warp, cutlass::bfloat16_t, 8, 1>;
  using SA = evt::VisitorColBroadcast<TM, float, Stride<_1, _0, _0>, false>;
  using SW = evt::VisitorRowBroadcast<TM, float, Stride<_0, _1, _0>, false>;
  using Epi = evt::Sm80EVT<PhyAI30PairedStore<TM>, SA, SW>;
  using Kernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      int8_t, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, 16,
      int8_t, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, 16,
      cutlass::bfloat16_t, cutlass::layout::RowMajor, 8, int32_t, float,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, TB, Warp,
      cutlass::gemm::GemmShape<16, 8, 32>, Epi, PhyAI30PairedGateUpSwizzle, Stages,
      cutlass::arch::OpMultiplyAddSaturate, 1>::GemmKernel;
  using Device = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

  typename Epi::Arguments epi{{p.sa, 1.0f, {}}, {p.interleaved_sw, 1.0f, {}}, {p.out}};
  typename Device::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm,
      {p.m, p.n, p.k}, 1, epi, p.a, p.interleaved_w, nullptr, nullptr,
      int64_t(p.m) * p.k, int64_t(p.n) * p.k, 0, 0, p.k, p.k, p.n, p.n);
  Device op;
  auto status = op.can_implement(args);
  if (status != cutlass::Status::kSuccess) return cutlassGetStatusString(status);
  if (Device::get_workspace_size(args) != 0) return "unexpected CUTLASS workspace";
  status = op.initialize(args, nullptr, stream);
  if (status == cutlass::Status::kSuccess) status = op.run(stream);
  return status == cutlass::Status::kSuccess ? nullptr : cutlassGetStatusString(status);
}

const char* launch(const Problem& p, int variant, cudaStream_t stream) {
  switch (variant) {
    case 0: return launch_tile<128, 64, 64, 4>(p, stream);
    case 1: return launch_tile<128, 128, 64, 3>(p, stream);
    case 2: return launch_tile<16, 64, 16, 3>(p, stream);
    default: return "invalid paired variant";
  }
}

}  // namespace phyai30::paired

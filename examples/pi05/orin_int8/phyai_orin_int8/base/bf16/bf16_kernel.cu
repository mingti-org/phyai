#include "bf16_api.h"

#include "cutlass/version.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"
#include "cute/tensor.hpp"

namespace phyai30::bf16 {

static_assert(CUTLASS_MAJOR == 4 && CUTLASS_MINOR == 4 && CUTLASS_PATCH == 2,
              "This finite BF16 candidate family is pinned to CUTLASS 4.4.2");
using namespace cute;
namespace evt = cutlass::epilogue::threadblock;
using BF16 = cutlass::bfloat16_t;
constexpr auto RN = cutlass::FloatRoundStyle::round_to_nearest;

// Unique CUDA registration type, disjoint from paired and plain INT8 DSOs.
struct PhyAI30BF16Swizzle : cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<> {};

// Keep four GEMM instantiations for both optional-bias modes. When no bias is
// supplied the broadcast visitor loads its zero fallback, but this node passes
// the accumulator through unchanged (including the sign of zero).
struct PhyAI30BF16OptionalBiasAdd {
  using Compute = evt::VisitorCompute<cutlass::plus, float, float, RN>;
  struct Arguments { bool has_bias = false; };
  using Params = Arguments;
  struct SharedStorage {};
  Params params;

  template <class Shape>
  static constexpr Params to_underlying_arguments(const Shape&, const Arguments& args, void*) { return args; }
  template <class Shape>
  static size_t get_workspace_size(const Shape&, const Arguments&) { return 0; }

  CUTLASS_HOST_DEVICE PhyAI30BF16OptionalBiasAdd() = default;
  CUTLASS_HOST_DEVICE PhyAI30BF16OptionalBiasAdd(const Params& p, const SharedStorage&) : params(p) {}

  struct Callbacks : Compute::Callbacks {
    bool has_bias;
    CUTLASS_DEVICE explicit Callbacks(bool enabled) : has_bias(enabled) {}

    template <class ElementAccumulator, int Size>
    CUTLASS_DEVICE cutlass::Array<float, Size> visit(
        int iter, int row, int col, int frag,
        const cutlass::Array<ElementAccumulator, Size>& acc,
        const cutlass::Array<float, Size>& value,
        const cutlass::Array<BF16, Size>& bias) {
      if (!has_bias) return value;
      return Compute::Callbacks::visit(iter, row, col, frag, acc, value, bias);
    }
  };

  template <class Shape>
  CUTLASS_DEVICE auto get_callbacks(cutlass::gemm::GemmCoord, int, const Shape&) {
    return Callbacks(params.has_bias);
  }
};

template <int BM, int BN, int BK, int WM, int WN>
const char* launch_tile(const Problem& p, cudaStream_t stream) {
  using TB = cutlass::gemm::GemmShape<BM, BN, BK>;
  using Warp = cutlass::gemm::GemmShape<WM, WN, BK>;
  using ThreadMap = evt::OutputTileThreadLayout<TB, Warp, BF16, 8, 1>;
  using Acc = evt::VisitorAccFetch;
  using Bias = evt::VisitorRowBroadcast<ThreadMap, BF16, Stride<_0, _1, _0>>;
  using AddBias = evt::Sm80EVT<PhyAI30BF16OptionalBiasAdd, Acc, Bias>;
  using Store = evt::VisitorAuxStore<ThreadMap, BF16, RN, Stride<int64_t, _1, int64_t>>;
  using Epi = evt::Sm80EVT<Store, AddBias>;
  using Kernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      BF16, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, 8,
      BF16, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, 8,
      BF16, cutlass::layout::RowMajor, 8, float, float,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, TB, Warp,
      cutlass::gemm::GemmShape<16, 8, 16>, Epi, PhyAI30BF16Swizzle, 3,
      cutlass::arch::OpMultiplyAdd, 1>::GemmKernel;
  using Device = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

  typename Epi::Arguments epi{
      {{}, {static_cast<const BF16*>(p.bias), BF16(0), {}}, {p.bias != nullptr}},
      {static_cast<BF16*>(p.y), {int64_t(p.n), _1{}, int64_t(p.m) * p.n}}};
  typename Device::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm,
      {p.m, p.n, p.k}, 1, epi, p.a, p.w, nullptr, nullptr,
      int64_t(p.m) * p.k, int64_t(p.n) * p.k, 0, 0, p.k, p.k, p.n, p.n);
  Device op;
  auto status = op.can_implement(args);
  if (status != cutlass::Status::kSuccess) return cutlassGetStatusString(status);
  if (Device::get_workspace_size(args)) return "unexpected CUTLASS workspace requirement";
  status = op.initialize(args, nullptr, stream);
  if (status == cutlass::Status::kSuccess) status = op.run(stream);
  return status == cutlass::Status::kSuccess ? nullptr : cutlassGetStatusString(status);
}

const char* launch(const Problem& p, int variant, cudaStream_t stream) {
  switch (variant) {
    case 0: return launch_tile<128, 32, 32, 64, 32>(p, stream);
    case 1: return launch_tile<128, 128, 32, 64, 64>(p, stream);
    case 2: return launch_tile<64, 128, 32, 32, 64>(p, stream);
    case 3: return launch_tile<128, 64, 64, 64, 32>(p, stream);
    default: return "invalid BF16 GEMM variant";
  }
}

}  // namespace phyai30::bf16

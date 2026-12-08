#pragma once
#include "api.h"
#include "cutlass/version.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"
#include "cute/tensor.hpp"

namespace phyai36_longk {
static_assert(CUTLASS_MAJOR == 4 && CUTLASS_MINOR == 4 && CUTLASS_PATCH == 2,
              "phyai36_longk requires public CUTLASS 4.4.2");
using namespace cute;
namespace evt = cutlass::epilogue::threadblock;
using BF16 = cutlass::bfloat16_t;
constexpr auto RN = cutlass::FloatRoundStyle::round_to_nearest;
struct PhyAI36LongKSwizzle : cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<> {};

// Bypass the add for an absent bias to preserve signed zero. The broadcast
// visitor supplies its null default without reading global memory in that case.
struct OptionalBiasAdd {
  using Compute = evt::VisitorCompute<cutlass::plus, float, float, RN>;
  struct Arguments { bool enabled = false; };
  using Params = Arguments;
  struct SharedStorage {};
  Params params;

  template <class Shape>
  static constexpr Params to_underlying_arguments(const Shape&, const Arguments& a, void*) { return a; }
  template <class Shape>
  static size_t get_workspace_size(const Shape&, const Arguments&) { return 0; }
  CUTLASS_HOST_DEVICE OptionalBiasAdd() = default;
  CUTLASS_HOST_DEVICE OptionalBiasAdd(const Params& p, const SharedStorage&) : params(p) {}

  struct Callbacks : Compute::Callbacks {
    bool enabled;
    CUTLASS_DEVICE explicit Callbacks(bool enabled) : enabled(enabled) {}
    template <class Acc, int Size>
    CUTLASS_DEVICE cutlass::Array<float, Size> visit(
        int iter, int row, int col, int frag, const cutlass::Array<Acc, Size>& acc,
        const cutlass::Array<float, Size>& scaled, const cutlass::Array<BF16, Size>& bias) {
      if (!enabled) return scaled;
      return Compute::Callbacks::visit(iter, row, col, frag, acc, scaled, bias);
    }
  };
  template <class Shape>
  CUTLASS_DEVICE auto get_callbacks(cutlass::gemm::GemmCoord, int, const Shape&) {
    return Callbacks(params.enabled);
  }
};

template <int BM, int BN, int BK, int WM, int WN, int Stages>
const char* launch(const Problem& p, cudaStream_t stream) {
  using TB = cutlass::gemm::GemmShape<BM, BN, BK>;
  using Warp = cutlass::gemm::GemmShape<WM, WN, BK>;
  using TM = evt::OutputTileThreadLayout<TB, Warp, BF16, 8, 1>;
  using Sa = evt::VisitorColBroadcast<TM, float, Stride<_1, _0, _0>>;
  using Sw = evt::VisitorRowBroadcast<TM, float, Stride<_0, _1, _0>>;
  using Bias = evt::VisitorRowBroadcast<TM, BF16, Stride<_0, _1, _0>>;
  using Mul = evt::VisitorCompute<cutlass::multiplies, float, float, RN>;
  using ActScaled = evt::Sm80EVT<Mul, evt::VisitorAccFetch, Sa>;
  using Dequant = evt::Sm80EVT<Mul, ActScaled, Sw>;
  using Biased = evt::Sm80EVT<OptionalBiasAdd, Dequant, Bias>;
  using Store = evt::VisitorAuxStore<TM, BF16, RN, Stride<int64_t, _1, int64_t>>;
  using Epi = evt::Sm80EVT<Store, Biased>;

  // Both contiguous K axes use predicated 16-byte transfers. The multistage
  // prologue zero-fills the masked part of the residue tile before MMA.
  // For BK=128 and K=4304, the residue tile holds 80 valid K elements.
  using Kernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      int8_t, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, 16,
      int8_t, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, 16,
      BF16, cutlass::layout::RowMajor, 8, int32_t, float,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, TB, Warp,
      cutlass::gemm::GemmShape<16, 8, 32>, Epi, PhyAI36LongKSwizzle, Stages,
      cutlass::arch::OpMultiplyAddSaturate, 1>::GemmKernel;
  using Device = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

  typename ActScaled::Arguments first{{}, {p.sa, 1.0f, {}}, {}};
  typename Dequant::Arguments second{first, {p.sw, 1.0f, {}}, {}};
  typename Biased::Arguments biased{second, {static_cast<const BF16*>(p.bias), BF16(0), {}},
                                    {p.bias != nullptr}};
  typename Epi::Arguments epi{biased, {static_cast<BF16*>(p.y),
                                      {int64_t(p.n), _1{}, int64_t(p.m) * p.n}}};
  typename Device::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm,
      {p.m, p.n, p.k}, 1, epi, p.q, p.w, nullptr, nullptr,
      int64_t(p.m) * p.k, int64_t(p.n) * p.k, 0, 0, p.k, p.k, p.n, p.n);
  Device op;
  auto status = op.can_implement(args);
  if (status != cutlass::Status::kSuccess) return cutlassGetStatusString(status);
  if (Device::get_workspace_size(args) != 0) return "unexpected CUTLASS workspace requirement";
  status = op.initialize(args, nullptr, stream);
  if (status == cutlass::Status::kSuccess) status = op.run(stream);
  return status == cutlass::Status::kSuccess ? nullptr : cutlassGetStatusString(status);
}
}  // namespace phyai36_longk

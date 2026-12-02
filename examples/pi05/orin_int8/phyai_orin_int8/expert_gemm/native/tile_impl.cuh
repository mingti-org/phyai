// Public NVIDIA CUTLASS primitives; no FlashRT private operators.
#pragma once
#include "api.h"
#include "cutlass/version.h"
#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/device_kernel.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"
#include "cutlass/epilogue/threadblock/epilogue_with_visitor_callbacks.h"
#include "cute/tensor.hpp"
namespace phyai41 {
using namespace cute;
namespace evt = cutlass::epilogue::threadblock;
using BF16 = cutlass::bfloat16_t;
constexpr auto RN = cutlass::FloatRoundStyle::round_to_nearest;
// Unique stage and candidate types isolate CUDA symbols from other DSOs.
// Identity scheduling preserves the stage29 control's CTA order.
template <int Id>
struct PhyAI41ExpertSwizzle : cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<> {};

template <int Id, int BM, int BN, int BK, int WM, int WN, int Stages>
struct Candidate {
  static_assert((BM == 16 || BM == 32) && WM == 16, "bounded small-M family only");
  static_assert(BN == 64 || BN == 128 || BN == 256, "unsupported N tile");
  static_assert(BK == 64 || BK == 128, "unsupported K tile");
  static_assert(BM % WM == 0 && BN % WN == 0, "warp divisibility");
  static_assert((BM / WM) * (BN / WN) >= 2 && (BM / WM) * (BN / WN) <= 4,
                "one-warp mainloop/EVT maps unqualified; only two/four warps supported");
  static_assert(Stages >= 2 && Stages <= 3, "bounded pipeline depth");
  static_assert(BM == 16 || (BN == 128 && BK == 64 && WN == 64),
                "M32 is reserved for the two M-partition latency-hiding candidates");
  static_assert(WN == 32 || WN == 64, "stage41 EVT layout qualified only for warp N32/64");
  using TB = cutlass::gemm::GemmShape<BM, BN, BK>;
  using Warp = cutlass::gemm::GemmShape<WM, WN, BK>;
  using TM = evt::OutputTileThreadLayout<TB, Warp, BF16, 8, 1>;
  static_assert(TM::kThreads == (BM / WM) * (BN / WN) * 32, "unexpected epilogue thread count");
  static_assert(TM::Iterations::kRow > 0 && TM::Iterations::kColumn > 0,
                "empty epilogue partition");
  static_assert(TM::Detail::kAccessWidth > 0 && TM::Detail::kAccessRows > 0,
                "invalid epilogue access map");
  using Acc = evt::VisitorAccFetch;
  using Row = evt::VisitorColBroadcast<TM, float, Stride<_1, _0, _0>>;
  using Col = evt::VisitorRowBroadcast<TM, float, Stride<_0, _1, int32_t>>;
  // Same nested visitor tree as stage29: float(acc), then sa, then sw.
  // Do not combine scales or introduce bias/FMA; preserve both FP32 RN steps.
  using Mul = evt::VisitorCompute<cutlass::multiplies, float, float, RN>;
  using AScaled = evt::Sm80EVT<Mul, Acc, Row>;
  using Both = evt::Sm80EVT<Mul, AScaled, Col>;
  using Store = evt::VisitorAuxStore<TM, BF16, RN, Stride<int64_t, _1, int64_t>>;
  using Epi = evt::Sm80EVT<Store, Both>;
  using Kernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      int8_t, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, 16,
      int8_t, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, 16,
      BF16, cutlass::layout::RowMajor, 8, int32_t, float,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, TB, Warp,
      cutlass::gemm::GemmShape<16, 8, 32>, Epi, PhyAI41ExpertSwizzle<Id>,
      Stages, cutlass::arch::OpMultiplyAddSaturate, 1>::GemmKernel;
  using Device = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
  static_assert(Kernel::kThreadCount == TM::kThreads, "unexpected mainloop thread count");
  static ConfigInfo config() {
    return {Id, BM, BN, BK, WM, WN, BK, Stages, Kernel::kThreadCount,
            sizeof(typename Kernel::SharedStorage),
            CUTLASS_MAJOR, CUTLASS_MINOR, CUTLASS_PATCH};
  }
  // Queries/configuration only: no launch, allocation or synchronization.
  // CUTLASS warms its thread-local device/occupancy cache here before Graph.
  static const char* prepare(RuntimeInfo& out) {
    // Call the underlying 2.x base directly: adapter releases differ in the
    // type of the optional occupancy argument they forward. No-arg base API
    // preserves the same thread-local initialization used by initialize().
    out.max_active_blocks_per_sm =
        cutlass::gemm::device::GemmUniversalBase<Kernel>::maximum_active_blocks();
    if (out.max_active_blocks_per_sm <= 0)
      return "CUTLASS initialization/occupancy failed; inspect shared memory and CUDA errors";
    auto err = cudaFuncGetAttributes(&out.attrs, cutlass::Kernel2<Kernel>);
    return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
  }
  static int launch(const Problem& p, cudaStream_t stream) {
    typename Epi::Arguments epi{
        {{{}, {p.sa, 1.0f, {}}, {}}, {p.sw, 1.0f, {_0{}, _1{}, int32_t(p.n)}}, {}},
        {static_cast<BF16*>(p.y), {int64_t(p.n), _1{}, int64_t(p.m) * p.n}}};
    typename Device::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm,
        {p.m, p.n, p.k}, 1, epi, p.q, p.w, nullptr, nullptr,
        int64_t(p.m) * p.k, int64_t(p.n) * p.k, 0, 0, p.k, p.k, p.n, p.n);
    Device op;
    auto status = op.can_implement(args);
    if (status != cutlass::Status::kSuccess) return 100 + int(status);
    if (Device::get_workspace_size(args) != 0) return 200;
    status = op.initialize(args, nullptr, stream);
    if (status != cutlass::Status::kSuccess) return 300 + int(status);
    status = op.run(stream);
    return status == cutlass::Status::kSuccess ? 0 : 400 + int(status);
  }
};
} // namespace phyai41

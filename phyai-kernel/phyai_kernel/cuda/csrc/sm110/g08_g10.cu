// SigLIP projections with a dense tile scheduler.
#include <cuda_runtime.h>
#include <stdexcept>
#include <type_traits>
#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/kernel/tile_scheduler.hpp"
#include "cutlass/util/packed_stride.hpp"
#ifndef TM
#define TM 128
#define TN 64
#define TK 64
#define ORIENT 0
#define PACKED 0
#define TWO 0
#define STAGES 0
#define BIAS 1
#endif
#ifndef BIAS
#define BIAS 1
#endif
using namespace cute;
using Element = cutlass::bfloat16_t;
#ifndef KEEP_A
#define KEEP_A 1
#endif
#ifndef NO_C
#define NO_C 0
#endif
using ElementSource = std::conditional_t<NO_C, void, Element>;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using LA = std::conditional_t<ORIENT && PACKED, Col, Row>;
using LB = std::conditional_t<!ORIENT && PACKED, Row, Col>;
using LD = std::conditional_t<ORIENT, Col, Row>;
using GemmTile = Shape<Int<TM>, Int<TN>, Int<TK>>;
#ifndef CM
#define CM (TWO ? 2 : 1)
#endif
#ifndef CN
#define CN 1
#endif
using Cluster = Shape<Int<CM>, Int<CN>, _1>;
using Fusion = std::conditional_t<BIAS,
                                  std::conditional_t<ORIENT, cutlass::epilogue::fusion::LinCombPerRowBias<Element, float>,
                                                     cutlass::epilogue::fusion::LinCombPerColBias<Element, float>>,
                                  cutlass::epilogue::fusion::LinearCombination<Element, float>>;
using ES = std::conditional_t<TWO, cutlass::epilogue::TmaWarpSpecialized2Sm, cutlass::epilogue::TmaWarpSpecialized1Sm>;
using MS =
    std::conditional_t<TWO, cutlass::gemm::KernelTmaWarpSpecialized2SmSm100, cutlass::gemm::KernelTmaWarpSpecialized1SmSm100>;
using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, GemmTile, Cluster, cutlass::epilogue::collective::EpilogueTileAuto,
    float, float, ElementSource, LD, 8, Element, LD, 8, ES, Fusion>::CollectiveOp;
using Stage =
    std::conditional_t<STAGES == 0, cutlass::gemm::collective::StageCountAutoCarveout<sizeof(typename Epi::SharedStorage)>,
                       cutlass::gemm::collective::StageCount<STAGES>>;
using BaseMain =
    typename cutlass::gemm::collective::CollectiveBuilder<cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, Element, LA, 8,
                                                          Element, LB, 8, float, GemmTile, Cluster, Stage, MS>::CollectiveOp;
// Prioritize reused activations in L2.
struct Main : BaseMain {
  using BaseMain::BaseMain;
  template<class LoadParams, class TileCoordMNKL, class KTileIterator>
  CUTLASS_DEVICE auto load(MainloopPipeline pipeline, MainloopPipelineState state, LoadParams const& inputs,
                           TileCoordMNKL const& coord, KTileIterator iter, int count) {
    auto [unused, tAgA_mkl, tBgB_nkl, tAsA, tBsB, mask_a, mask_b] = inputs;
    Tensor tAgA = tAgA_mkl(_, get<0>(coord) / size(typename TiledMma::AtomThrID{}), _, get<3>(coord));
    Tensor tBgB = tBgB_nkl(_, get<1>(coord), _, get<3>(coord));
    auto token = pipeline.producer_try_acquire(state);
    CUTLASS_PRAGMA_NO_UNROLL
    while (count > 0) {
      pipeline.producer_acquire(state, token);
      auto* barrier = pipeline.producer_get_barrier(state);
      int write_stage = state.index();
      ++state;
      token = pipeline.producer_try_acquire(state);
      if (cute::elect_one_sync()) {
#if KEEP_A
        copy(observed_tma_load_a_->with(*barrier, mask_a, cute::TMA::CacheHintSm100::EVICT_LAST), tAgA(_, *iter),
             tAsA(_, write_stage));
#else
        copy(observed_tma_load_a_->with(*barrier, mask_a), tAgA(_, *iter), tAsA(_, write_stage));
#endif
        copy(observed_tma_load_b_->with(*barrier, mask_b), tBgB(_, *iter), tBsB(_, write_stage));
      }
      --count;
      ++iter;
    }
    return cute::make_tuple(state, iter);
  }
};
// Dense arbitrary-width N groups avoid SM100 residual-strip fallback.
struct ThorDenseSchedulerTag {};
namespace cutlass::gemm::kernel::detail {
template<class CS, uint32_t S>
struct ThorDenseScheduler : PersistentTileSchedulerSm100<CS, S> {
  using Base = PersistentTileSchedulerSm100<CS, S>;
  using typename Base::CLCResponse;
  using typename Base::Params;
  using typename Base::WorkTileInfo;
  Params const& p_;
  template<class... Args>
  static Params to_underlying_arguments(Args&&... args) {
    Params p = Base::to_underlying_arguments(std::forward<Args>(args)...);
    p.log_swizzle_size_ = p.divmod_swizzle_size_.divisor > 0 ? p.divmod_swizzle_size_.divisor : 1;
    p.divmod_swizzle_size_.divisor = 0;
    return p;
  }
  CUTLASS_DEVICE ThorDenseScheduler(CLCResponse* r, Params const& p, dim3 bid) : Base(r, p, bid), p_(p) {}
  CUTLASS_DEVICE auto work_tile_to_cta_coord(WorkTileInfo w) {
    int cm = size<0>(CS{}), cn = size<1>(CS{});
    int nm = p_.problem_tiles_m_, nn = p_.problem_tiles_n_;
    int wm = w.M_idx, wn = w.N_idx;
    if (w.is_valid()) {
      int linear = (wm / cm) + nm * (wn / cn);
      int width = p_.log_swizzle_size_;
      int group = linear / (nm * width);
      int first = group * width;
      int actual = cute::min(width, nn - first);
      int offset = linear - group * nm * width;
      int mi = offset / actual, ni = first + offset % actual;
      if (group % 2) mi = nm - 1 - mi;
      wm = mi * cm + wm % cm;
      wn = ni * cn + wn % cn;
    }
    return make_coord(wm, wn, _, w.L_idx);
  }
};
template<class TS, class CS, uint32_t S>
struct TileSchedulerSelector<ThorDenseSchedulerTag, cutlass::arch::Sm100, TS, CS, S> {
  using Scheduler = ThorDenseScheduler<CS, S>;
};
}  // namespace cutlass::gemm::kernel::detail
using Scheduler = ThorDenseSchedulerTag;
using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Main, Epi, Scheduler>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
#define PHYAI_DENSE_SCHEDULER
#ifdef CUTLASS_ENABLE_GDC_FOR_SM100
constexpr bool kLaunchWithPdl = true;
#else
constexpr bool kLaunchWithPdl = false;
#endif

template<class Thread>
static void set_bias(Thread& thread, Element* bias) {
  thread.alpha = 1;
  thread.beta = 0;
  thread.bias_ptr = bias;
}

#include "gemm_plan.cuh"

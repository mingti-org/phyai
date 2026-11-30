// SigLIP down projection with a fixed reduction tail.
/***************************************************************************************************
 * Copyright (c) 2024 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

// Thor: one M128 and one M64 UMMA per K fragment, instead of three M64.
// Independent native TMEM fragments retain their documented hardware layouts.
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
static_assert(BIAS == 1 && NO_C == 1);
// Pair the FP32 bias additions before the standard BF16 vector conversion.
// Scalar fallback is only for host compilation and odd fragment lengths.
template<class T>
struct PairPlus : cutlass::plus<T> {};
template<int Count>
struct PairPlus<cutlass::Array<float, Count>> {
  CUTLASS_HOST_DEVICE cutlass::Array<float, Count> operator()(cutlass::Array<float, Count> const& a,
                                                              cutlass::Array<float, Count> const& b) const {
    cutlass::Array<float, Count> out;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i + 1 < Count; i += 2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
      asm("{.reg .b64 a,b,c; mov.b64 a,{%2,%3}; mov.b64 b,{%4,%5}; add.rn.f32x2 c,a,b; mov.b64 {%0,%1},c;}"
          : "=f"(out[i]), "=f"(out[i + 1])
          : "f"(a[i]), "f"(a[i + 1]), "f"(b[i]), "f"(b[i + 1]));
#else
      out[i] = a[i] + b[i];
      out[i + 1] = a[i + 1] + b[i + 1];
#endif
    }
    if constexpr (Count % 2) out[Count - 1] = a[Count - 1] + b[Count - 1];
    return out;
  }
};
using BiasNode =
    std::conditional_t<ORIENT,
                       cutlass::epilogue::fusion::Sm90ColBroadcast<0, GemmTile, Element, float, Stride<_1, _0, int64_t>, 8>,
                       cutlass::epilogue::fusion::Sm90RowBroadcast<0, GemmTile, Element, float, Stride<_0, _1, int64_t>, 8>>;
using Fusion = cutlass::epilogue::fusion::Sm90EVT<
    cutlass::epilogue::fusion::Sm90Compute<PairPlus, Element, float, cutlass::FloatRoundStyle::round_to_nearest>,
    cutlass::epilogue::fusion::Sm90AccFetch, BiasNode>;
using ES = std::conditional_t<TWO, cutlass::epilogue::TmaWarpSpecialized2Sm, cutlass::epilogue::TmaWarpSpecialized1Sm>;
using MS =
    std::conditional_t<TWO, cutlass::gemm::KernelTmaWarpSpecialized2SmSm100, cutlass::gemm::KernelTmaWarpSpecialized1SmSm100>;
using BaseEpi =
    typename cutlass::epilogue::collective::CollectiveBuilder<cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, GemmTile,
                                                              Cluster, Shape<Int<EPI_M>, Int<EPI_N>>, float, float,
                                                              ElementSource, LD, 8, Element, LD, 8, ES, Fusion>::CollectiveOp;
// Reassemble repeated MMA-M fragments for the standard epilogue tile_slice loop.
struct Epi : BaseEpi {
  using BaseEpi::BaseEpi;
  template<bool ReuseTmem = false, class AP, class APS, class PS, class CT, class CC, class MT, class MMA, class AE, class AL>
  CUTLASS_DEVICE auto store(LoadPipeline lp, LoadPipelineState ls, StorePipeline sp, StorePipelineState ss, AP ap, APS as,
                            PS ps, CT ct, CC cc, MT mt, MMA mma, cute::Tensor<AE, AL> acc, TensorStorage& shared) {
    static_assert(!ReuseTmem);
    auto s = acc.shape();
    auto d = acc.stride();
    auto mn_shape = make_shape(make_shape(get<0, 0>(s), get<1>(s)), get<0, 1>(s));
    auto mn_stride = make_stride(make_stride(get<0, 0>(d), get<1>(d)), get<0, 1>(d));
    auto folded = make_tensor(acc.data(), make_layout(make_shape(mn_shape, _1{}, _1{}), make_stride(mn_stride, _0{}, _0{})));
    return BaseEpi::template store<false>(lp, ls, sp, ss, ap, as, ps, ct, cc, mt, mma, folded, shared);
  }
};
using Stage =
    std::conditional_t<STAGES == 0, cutlass::gemm::collective::StageCountAutoCarveout<sizeof(typename Epi::SharedStorage)>,
                       cutlass::gemm::collective::StageCount<STAGES>>;
// Repeat native 128-row-per-SM atoms.
static_assert((TWO && TM % 256 == 0) || (!TWO && TM % 128 == 0));
constexpr int RepeatM = TM / (TWO ? 256 : 128);
using AtomTile = Shape<Int<TWO ? 256 : 128>, Int<TN>, _64>;
using AtomMain =
    typename cutlass::gemm::collective::CollectiveBuilder<cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, Element, LA, 8,
                                                          Element, LB, 8, float, AtomTile, Cluster,
                                                          cutlass::gemm::collective::StageCount<STAGES>, MS>::CollectiveOp;
// Domain = (native128, CTA, repetition); each CTA owns contiguous128*RepeatM rows.
using RepeatedMma = decltype(make_tiled_mma(
    typename AtomMain::TiledMma::Atom{}, Layout<Shape<_1, _1, _1>>{},
    make_tile(Layout<Shape<_128, Int<TWO ? 2 : 1>, Int<RepeatM>>, Stride<_1, Int<128 * RepeatM>, _128>>{}, _, _)));
using RepeatedPolicy = cutlass::gemm::MainloopSm100TmaUmmaWarpSpecialized<STAGES, 2, ACC_STAGES, Cluster, cutlass::arch::Sm100>;
using BaseMain = cutlass::gemm::collective::CollectiveMma<
    RepeatedPolicy, GemmTile, Element, typename AtomMain::StrideA, Element, typename AtomMain::StrideB, RepeatedMma,
    typename AtomMain::GmemTiledCopyA, typename AtomMain::SmemLayoutAtomA, typename AtomMain::SmemCopyAtomA,
    typename AtomMain::TransformA, typename AtomMain::GmemTiledCopyB, typename AtomMain::SmemLayoutAtomB,
    typename AtomMain::SmemCopyAtomB, typename AtomMain::TransformB>;
// For this registered shape the final64-wide input tile contains only16
// valid K values. TMA still fills its complete tile; only zero-product MMA
// instructions are omitted. No split-K or partial work-unit scheduling.
static_assert(FIXED_K == 4304 && TK == 64);
struct Main : BaseMain {
  using BaseMain::BaseMain;
  template<class AP, class AE, class AL, class MP, class CC>
  CUTLASS_DEVICE auto mma(cute::tuple<MainloopPipeline, AP> pipelines,
                          cute::tuple<MainloopPipelineState, typename AP::PipelineState> states,
                          cute::tuple<cute::Tensor<AE, AL>> const& accumulator_pair, MP const& inputs, CC cta_coord,
                          int k_tile_count) {
    auto acc = get<0>(accumulator_pair);
    auto [mma, ra, rb] = inputs;
    auto [pipe, acc_pipe] = pipelines;
    auto [state, acc_state] = states;
    auto token = pipe.consumer_try_wait(state, k_tile_count <= 0);
    mma.accumulate_ = UMMA::ScaleOut::Zero;
    acc_pipe.producer_acquire(acc_state);
    auto consume = [&](auto blocks) CUTLASS_LAMBDA_FUNC_INLINE {
      pipe.consumer_wait(state, token);
      int read = state.index();
      auto current = state;
      ++state;
      --k_tile_count;
      token = pipe.consumer_try_wait(state, k_tile_count <= 0);
      CUTLASS_PRAGMA_UNROLL
      for (int kb = 0; kb < decltype(blocks)::value; ++kb) {
        cute::gemm(mma, ra(_, _, kb, read), rb(_, _, kb, read), acc);
        mma.accumulate_ = UMMA::ScaleOut::One;
      }
      pipe.consumer_release(current);
    };
    constexpr int Full = decltype(size<2>(ra))::value;
    constexpr int Tail = (FIXED_K % TK) / 16;
    static_assert(Full == 4 && Tail == 1 && FIXED_K % 16 == 0);
    // Group full iterations while preserving the original barrier/token order.
    // The final partial tile is kept outside this group.
    CUTLASS_PRAGMA_NO_UNROLL
    while (k_tile_count > CONSUMER_GROUP) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < CONSUMER_GROUP; ++i) consume(Int<Full>{});
    }
    CUTLASS_PRAGMA_NO_UNROLL
    while (k_tile_count > 1) consume(Int<Full>{});
    if (k_tile_count > 0) consume(Int < TAIL_SKIP ? Tail : Full > {});
    return state;
  }
};
using Scheduler = cutlass::gemm::PersistentScheduler;
using ProblemShape = Shape<int, int, Int<FIXED_K>, int>;
using Kernel = cutlass::gemm::kernel::GemmUniversal<ProblemShape, Main, Epi, Scheduler>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
constexpr bool kLaunchWithPdl = true;

template<class Thread>
static void set_bias(Thread& thread, Element* bias) {
  thread = typename Fusion::Arguments{{}, {bias, Element(0), {}}, {}};
}

#include "gemm_plan.cuh"

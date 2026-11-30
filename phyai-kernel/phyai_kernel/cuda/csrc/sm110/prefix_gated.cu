// Prefix projection with interleaved gate/up weights and a BF16 GeGLU epilogue.
/***************************************************************************************************
 * Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#ifndef GATED_CHUNK
#define GATED_CHUNK 32
#endif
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
#define PHYAI_GATED_OUTPUT
#include "prefix_gemm_kernel.cuh"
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
// All supported model paths have alpha=1,beta=0; convert accumulated FP32 directly.
// This removes runtime scalar broadcasts and FFMA with unit/zero coefficients.
static_assert(BIAS == 0 && NO_C == 1);
using Fusion = cutlass::epilogue::fusion::Sm90EVT<
    cutlass::epilogue::fusion::Sm90Compute<cutlass::epilogue::thread::Identity, Element, float,
                                           cutlass::FloatRoundStyle::round_to_nearest>,
    cutlass::epilogue::fusion::Sm90AccFetch>;
using ES = std::conditional_t<TWO, cutlass::epilogue::TmaWarpSpecialized2Sm, cutlass::epilogue::TmaWarpSpecialized1Sm>;
using MS =
    std::conditional_t<TWO, cutlass::gemm::KernelTmaWarpSpecialized2SmSm100, cutlass::gemm::KernelTmaWarpSpecialized1SmSm100>;
using BaseEpi =
    typename cutlass::epilogue::collective::CollectiveBuilder<cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, GemmTile,
                                                              Cluster, Shape<_128, _32>, float, float, ElementSource, LD, 8,
                                                              Element, LD, 8, ES, Fusion>::CollectiveOp;
// Reassemble repeated MMA-M fragments for the standard epilogue tile_slice loop.
struct Epi : BaseEpi {
  using BaseEpi::BaseEpi;
#if PHYAI_GATED_EPI16
  // Each group of 128 epilogue threads owns one of four 48-column slices.
  static constexpr int ThreadCount = 512;
#endif
  template<bool ReuseTmem = false, class AP, class APS, class PS, class CT, class CC, class MT, class MMA, class AE, class AL>
  CUTLASS_DEVICE auto store_gated(Element* output, float const* table, LoadPipeline lp, LoadPipelineState ls, StorePipeline sp,
                                  StorePipelineState ss, AP ap, APS as, PS ps, CT ct, CC cc, MT mt, MMA mma,
                                  cute::Tensor<AE, AL> acc, TensorStorage& shared) {
    static_assert(!ReuseTmem && TM == 256 && ORIENT == 1 && TN % GATED_CHUNK == 0);
    auto acc_shape = acc.shape();
    auto acc_stride = acc.stride();
    auto matrix = make_tensor(acc.data(), make_layout(make_shape(get<0, 0>(acc_shape), get<0, 1>(acc_shape)),
                                                      make_stride(get<0, 0>(acc_stride), get<0, 1>(acc_stride))));
    using GatedTile = Shape<_128, Int<GATED_CHUNK>>;
    auto acc_tiles = flat_divide(matrix, GatedTile{});
    auto coordinate_tiles = flat_divide(make_identity_tensor(shape(matrix)), GatedTile{});
    auto tiled_copy = make_tmem_copy(SM100_TMEM_LOAD_32dp32b16x{}, acc_tiles(_, _, _0{}, _0{}));
    auto thread_copy = tiled_copy.get_slice(threadIdx.x % BaseEpi::ThreadCount);
    auto source = thread_copy.partition_S(acc_tiles);
    auto coordinates = thread_copy.partition_D(coordinate_tiles);
    auto values = make_tensor<float>(shape(coordinates(_, _, _, _0{}, _0{})));
    auto wait_token = ap.consumer_try_wait(as);
    ap.consumer_wait(as, wait_token);
    CUTLASS_PRAGMA_UNROLL
#if PHYAI_GATED_EPI16
    for (int group_subtile = 0; group_subtile < 1; ++group_subtile) {
      static_assert(GATED_CHUNK == 48 && TN == 192 && BaseEpi::ThreadCount == 128);
      int tile_slice = (int(threadIdx.x) - 128) / 128;
#else
    for (int tile_slice = 0; tile_slice < TN / GATED_CHUNK; ++tile_slice) {
#endif
      copy(tiled_copy, source(_, _, _, _0{}, tile_slice), values);
      cutlass::arch::fence_view_async_tmem_load();
#if PHYAI_GATED_EPI16
      if (group_subtile == 0) {
#else
      if (tile_slice == TN / GATED_CHUNK - 1) {
#endif
        ap.consumer_release(as);
        ++as;
      }
      auto locations = coordinates(_, _, _, _0{}, tile_slice);
      CUTLASS_PRAGMA_UNROLL
      for (int element = 0; element < size(values); ++element) {
        float gate_accumulator = values(element);
        float up_accumulator = __shfl_xor_sync(0xffffffff, gate_accumulator, 1);
        auto location = locations(element);
        int packed_row = get<0>(cc) * size<0>(ct) + get<0>(location);
        int token = get<1>(cc) * size<1>(ct) + get<1>(location);
        if (packed_row < get<0>(ps) && token < get<1>(ps) && packed_row % 2 == 0) {
          auto gate = cutlass::NumericConverter<Element, float>{}(gate_accumulator);
          auto up = cutlass::NumericConverter<Element, float>{}(up_accumulator);
          float gelu = table[gate.raw()];
          float expanded_up = float(up);
          float activated;
          asm("mul.ftz.f32 %0,%1,%2;" : "=f"(activated) : "f"(gelu), "f"(expanded_up));
          output[int64_t(token) * (get<0>(ps) / 2) + packed_row / 2] = cutlass::NumericConverter<Element, float>{}(activated);
        }
      }
    }
    return cute::make_tuple(ls, ss, as);
  }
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
// Repeat native 128-row-per-SM atoms. Larger tiles mirror measured FlashRT geometry.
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
using Main = cutlass::gemm::collective::CollectiveMma<
    RepeatedPolicy, GemmTile, Element, typename AtomMain::StrideA, Element, typename AtomMain::StrideB, RepeatedMma,
    typename AtomMain::GmemTiledCopyA, typename AtomMain::SmemLayoutAtomA, typename AtomMain::SmemCopyAtomA,
    typename AtomMain::TransformA, typename AtomMain::GmemTiledCopyB, typename AtomMain::SmemLayoutAtomB,
    typename AtomMain::SmemCopyAtomB, typename AtomMain::TransformB>;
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
using Kernel = cutlass::gemm::kernel::ThorCompactNativeGemmUniversal<Shape<int, int, int, int>, Main, Epi, Scheduler>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
static void ck(cutlass::Status s) {
  if (s != cutlass::Status::kSuccess) throw std::runtime_error(cutlassGetStatusString(s));
}
static void cu(cudaError_t s) {
  if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}
template<bool HasBias, class ThreadArgs>
static void set_bias(ThreadArgs& thread, Element* bias) {
  if constexpr (HasBias) thread.bias_ptr = bias;
}
struct Plan {
  void* workspace = nullptr;
  Gemm gemm;
  Gemm::Arguments args;
  Plan(int m, int n, int k, void* x, void* w, void* b, void* y, cudaStream_t stream, int swizzle, int raster) {
    int mm = ORIENT ? n : m, nn = ORIENT ? m : n;
    auto sa = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideA{}, make_shape(mm, k, 1));
    auto sb = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideB{}, make_shape(nn, k, 1));
    auto sd = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideD{}, make_shape(mm, nn, 1));
    int active_device = 0;
    cu(cudaGetDevice(&active_device));
    int sms = 0;
    cu(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, active_device));
    cutlass::KernelHardwareInfo hw;
    hw.device_id = active_device;
    hw.sm_count = sms;
    args = {cutlass::gemm::GemmUniversalMode::kGemm,
            {mm, nn, k, 1},
            {(Element*)(ORIENT ? w : x), sa, (Element*)(ORIENT ? x : w), sb},
            {{}, b, sd, (Element*)y, sd},
            hw};
#if PHYAI_GATED_EPI16
    if (m != 560 || n != 32768 || k != 2048 || !b) throw std::runtime_error("Invalid gated G14 contract");
#else
    if ((m != 528 && m != 560 && m != 624 && m != 712) || n != 32768 || k != 2048 || !b)
      throw std::runtime_error("Invalid gated G14 contract");
#endif
    // Group neighboring output tiles for L2 reuse.
    if (swizzle < 0 || swizzle > 32 || raster < 0 || raster > 2) throw std::runtime_error("Invalid scheduler configuration");
    args.scheduler.max_swizzle_size = swizzle;
    using Raster = decltype(args.scheduler.raster_order);
    if (raster != 0) throw std::runtime_error("Dense scheduler requires raster0");
    args.scheduler.raster_order = Raster::AlongM;

    set_bias<BIAS>(args.epilogue.thread, (Element*)b);
    ck(Gemm::can_implement(args));
    size_t bytes = Gemm::get_workspace_size(args);
    if (bytes) cu(cudaMalloc(&workspace, bytes));
    try {
      ck(gemm.initialize(args, workspace, stream));
    } catch (...) {
      if (workspace) cudaFree(workspace);
      throw;
    }
  }
  ~Plan() {
    if (workspace) cudaFree(workspace);
  }
  void run(void* x, void* w, void* b, void* y, cudaStream_t stream) {
    args.mainloop.ptr_A = (Element*)(ORIENT ? w : x);
    args.mainloop.ptr_B = (Element*)(ORIENT ? x : w);
    args.epilogue.ptr_C = b;
    args.epilogue.ptr_D = (Element*)y;
    set_bias<BIAS>(args.epilogue.thread, (Element*)b);
    ck(Kernel::initialize_workspace(args, workspace, stream));
    ck(gemm.update(args, workspace));
    ck(gemm.run(stream, nullptr, true));
  }
};

#include "gemm_ffi.cuh"

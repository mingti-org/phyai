// PhyAI shape-specialized INT8 GEMM, using NVIDIA CUTLASS public primitives.
// Independently assembled parameterized launcher; no FlashRT code/library call.
#pragma once
#include "gemm_api.h"
#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"
#include "cutlass/epilogue/threadblock/epilogue_with_visitor_callbacks.h"
#include "cute/tensor.hpp"
namespace phyai_orin {
using namespace cute;
// A unique kernel type also isolates CUDA registration from other CUTLASS DSOs.
struct PhyAISwizzle : cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<> {};
template<int BM,int BN,int BK,int WM,int WN,int STAGES>
int launch(const int8_t* a,const int8_t* w,const float* sa,const float* sw,void* out,int m,int n,int k,cudaStream_t stream) {
 using TB=cutlass::gemm::GemmShape<BM,BN,BK>;
 using Warp=cutlass::gemm::GemmShape<WM,WN,BK>;
 using TM=cutlass::epilogue::threadblock::OutputTileThreadLayout<TB,Warp,cutlass::bfloat16_t,8,1>;
 using Acc=cutlass::epilogue::threadblock::VisitorAccFetch;
 using Row=cutlass::epilogue::threadblock::VisitorColBroadcast<TM,float,Stride<_1,_0,_0>>;
 using Col=cutlass::epilogue::threadblock::VisitorRowBroadcast<TM,float,Stride<_0,_1,int32_t>>;
 using Mul=cutlass::epilogue::threadblock::VisitorCompute<cutlass::multiplies,float,float,cutlass::FloatRoundStyle::round_to_nearest>;
 using AScaled=cutlass::epilogue::threadblock::Sm80EVT<Mul,Acc,Row>;
 using Both=cutlass::epilogue::threadblock::Sm80EVT<Mul,AScaled,Col>;
 using Store=cutlass::epilogue::threadblock::VisitorAuxStore<TM,cutlass::bfloat16_t,cutlass::FloatRoundStyle::round_to_nearest,Stride<int64_t,_1,int64_t>>;
 using Epi=cutlass::epilogue::threadblock::Sm80EVT<Store,Both>;
 using Kernel=typename cutlass::gemm::kernel::DefaultGemmWithVisitor<int8_t,cutlass::layout::RowMajor,cutlass::ComplexTransform::kNone,16,int8_t,cutlass::layout::ColumnMajor,cutlass::ComplexTransform::kNone,16,cutlass::bfloat16_t,cutlass::layout::RowMajor,8,int32_t,float,cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,TB,Warp,cutlass::gemm::GemmShape<16,8,32>,Epi,PhyAISwizzle,STAGES,cutlass::arch::OpMultiplyAddSaturate,1>::GemmKernel;
 using Device=cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
 typename Epi::Arguments epi{{{{},{sa,1.0f,{}},{}},{sw,1.0f,{_0{},_1{},int32_t(n)}},{}},{static_cast<cutlass::bfloat16_t*>(out),{int64_t(n),_1{},int64_t(m)*n}}};
 typename Device::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm,{m,n,k},1,epi,a,w,nullptr,nullptr,int64_t(m)*k,int64_t(n)*k,0,0,k,k,n,n);
 Device op;
 auto status=op.can_implement(args);if(status!=cutlass::Status::kSuccess)return 100+int(status);
 if(Device::get_workspace_size(args)!=0)return 200;
 status=op.initialize(args,nullptr,stream);if(status!=cutlass::Status::kSuccess)return 300+int(status);
 status=op.run(stream);return status==cutlass::Status::kSuccess?0:400+int(status);
}
}

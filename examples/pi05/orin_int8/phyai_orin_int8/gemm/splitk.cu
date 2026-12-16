// Small-M dataflow: independent INT32 K slices, exact INT32 reduction,
// then (float(acc) * activation_scale) * weight_scale -> BF16 once.
#include "gemm_api.h"
#include <cuda_bf16.h>
#include "cutlass/gemm/device/gemm_batched.h"
#include "cutlass/epilogue/thread/linear_combination.h"
namespace {
struct PhyAIBatchedSwizzle : cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle {};
__global__ void reduce_scale(const int32_t* p,const float* sa,const float* sw,__nv_bfloat16* y,int m,int n,int splits){
 int idx=blockIdx.x*blockDim.x+threadIdx.x;if(idx>=m*n)return;
 int32_t sum=0;for(int z=0;z<splits;++z)sum+=p[z*m*n+idx];
 float value=__fmul_rn(__fmul_rn(__int2float_rn(sum),sa[idx/n]),sw[idx%n]);
 y[idx]=__float2bfloat16_rn(value);
}
}
int phyai_splitk(int splits,const int8_t* a,const int8_t* w,const float* sa,const float* sw,void* y,int32_t* scratch,int m,int n,int k,cudaStream_t stream){
 using Op=cutlass::gemm::device::GemmBatched<int8_t,cutlass::layout::RowMajor,int8_t,cutlass::layout::ColumnMajor,int32_t,cutlass::layout::RowMajor,int32_t,cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,cutlass::gemm::GemmShape<32,64,64>,cutlass::gemm::GemmShape<16,32,64>,cutlass::gemm::GemmShape<16,8,32>,cutlass::epilogue::thread::LinearCombination<int32_t,4,int32_t,int32_t>,PhyAIBatchedSwizzle,3,16,16,cutlass::arch::OpMultiplyAddSaturate>;
 int part=k/splits;
 typename Op::Arguments args({m,n,part},{a,k},int64_t(part),{w,k},int64_t(part),{scratch,n},int64_t(m)*n,{scratch,n},int64_t(m)*n,{1,0},splits);
 Op op;auto status=op.can_implement(args);if(status!=cutlass::Status::kSuccess)return 500+int(status);
 if(Op::get_workspace_size(args)!=0)return 600;
 status=op.initialize(args,nullptr,stream);if(status!=cutlass::Status::kSuccess)return 700+int(status);
 status=op.run(stream);if(status!=cutlass::Status::kSuccess)return 800+int(status);
 reduce_scale<<<(m*n+255)/256,256,0,stream>>>(scratch,sa,sw,static_cast<__nv_bfloat16*>(y),m,n,splits);
 return cudaGetLastError()==cudaSuccess?0:900;
}

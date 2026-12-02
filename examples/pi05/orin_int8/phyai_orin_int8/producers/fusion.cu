// PhyAI experimental fusion. FlashInfer's gelu_tanh formula is reproduced
// here with the same PTX tanh approximation and BF16 output rounding.
// Quantization matches the HF rowwise scale clamp, exact divisions, RN-even.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

__device__ __forceinline__ float activation(float x) {
 float z=0.7978845608028654f*(x+0.044715f*x*x*x);
 float t; asm("tanh.approx.f32 %0, %1;":"=f"(t):"f"(z));
 const float cdf=0.5f*(1.0f+t);
 return x*cdf;
}
__device__ __forceinline__ float warp_max(float v) {
 #pragma unroll
 for(int off=16;off;off>>=1) v=fmaxf(v,__shfl_xor_sync(0xffffffff,v,off));
 return v;
}
template<int K,int THREADS,bool GATED>
__global__ void quant_cached_kernel(const __nv_bfloat16* __restrict__ x,
 int8_t* __restrict__ q,float* __restrict__ scales,__nv_bfloat16* __restrict__ materialized) {
 constexpr int V=8;
 constexpr int ITERS=(K+THREADS*V-1)/(THREADS*V);
 float values[ITERS][V];
 int row=blockIdx.x;
 const __nv_bfloat16 *xr=x+int64_t(row)*K*(GATED?2:1);
 float local=0.0f;
 #pragma unroll
 for(int i=0;i<ITERS;++i) {
  int col=(threadIdx.x+i*THREADS)*V;
  if(col<K) {
   uint4 a=*reinterpret_cast<const uint4*>(xr+col);
   const __nv_bfloat16 *ap=reinterpret_cast<const __nv_bfloat16*>(&a);
   uint4 u;
   if constexpr(GATED) u=*reinterpret_cast<const uint4*>(xr+K+col);
   const __nv_bfloat16 *up=reinterpret_cast<const __nv_bfloat16*>(&u);
   #pragma unroll
   for(int j=0;j<V;++j) {
    float value=__bfloat162float(ap[j]);
    if constexpr(GATED) value=__bfloat162float(__float2bfloat16_rn(activation(value)*__bfloat162float(up[j])));
    values[i][j]=value;
    local=fmaxf(local,fabsf(value));
    if constexpr(GATED) if(materialized) materialized[int64_t(row)*K+col+j]=__float2bfloat16_rn(value);
   }
  }
 }
 __shared__ float warp[THREADS/32];
 __shared__ float scale;
 local=warp_max(local);
 if((threadIdx.x&31)==0) warp[threadIdx.x>>5]=local;
 __syncthreads();
 if(threadIdx.x<32) {
  float v=threadIdx.x<THREADS/32?warp[threadIdx.x]:0.0f;
  v=warp_max(v);
  if(threadIdx.x==0) {
   scale=fmaxf(__fdiv_rn(v,127.0f),1e-10f);scales[row]=scale;
  }
 }
 __syncthreads();
 float inverse=__fdiv_rn(1.0f,scale);
 #pragma unroll
 for(int i=0;i<ITERS;++i) {
  int col=(threadIdx.x+i*THREADS)*V;
  if(col<K) {
   uint2 packed;
   int8_t *bytes=reinterpret_cast<int8_t*>(&packed);
   #pragma unroll
   for(int j=0;j<V;++j) {
    int v=__float2int_rn(__fmul_rn(values[i][j],inverse));
    bytes[j]=static_cast<int8_t>(max(-127,min(127,v)));
   }
   *reinterpret_cast<uint2*>(q+int64_t(row)*K+col)=packed;
  }
 }
}

template<int K,bool GATED>
void dispatch_threads(const void* x,void* q,float* s,void* debug,int m,int variant,cudaStream_t stream) {
 #define RUN(T) quant_cached_kernel<K,T,GATED><<<m,T,0,stream>>>(static_cast<const __nv_bfloat16*>(x),static_cast<int8_t*>(q),s,static_cast<__nv_bfloat16*>(debug))
 if(variant==0) {RUN(128);}
 else if(variant==1) {RUN(256);}
 else if(variant==2) {RUN(512);}
 else {RUN(1024);}
 #undef RUN
}
template<bool GATED>
void dispatch(const void* x,void* q,float* s,void* debug,int m,int k,int variant,cudaStream_t stream) {
 if(k==1024) dispatch_threads<1024,GATED>(x,q,s,debug,m,variant,stream);
 else if(k==2048) dispatch_threads<2048,GATED>(x,q,s,debug,m,variant,stream);
 else if(k==4096) dispatch_threads<4096,GATED>(x,q,s,debug,m,variant,stream);
 else if(k==16384) dispatch_threads<16384,GATED>(x,q,s,debug,m,variant,stream);
}
void launch_quant(const void* x,void* q,float* s,int m,int k,int variant,cudaStream_t stream) {dispatch<false>(x,q,s,nullptr,m,k,variant,stream);}
void launch_geglu_quant(const void* x,void* q,float* s,void* debug,int m,int k,int variant,cudaStream_t stream) {dispatch<true>(x,q,s,debug,m,k,variant,stream);}

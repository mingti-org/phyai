#include "gemm_api.h"
int phyai_tile_0(const int8_t*,const int8_t*,const float*,const float*,void*,int,int,int,cudaStream_t);
int phyai_tile_1(const int8_t*,const int8_t*,const float*,const float*,void*,int,int,int,cudaStream_t);
int phyai_tile_2(const int8_t*,const int8_t*,const float*,const float*,void*,int,int,int,cudaStream_t);
int phyai_tile_3(const int8_t*,const int8_t*,const float*,const float*,void*,int,int,int,cudaStream_t);
int phyai_tile_4(const int8_t*,const int8_t*,const float*,const float*,void*,int,int,int,cudaStream_t);
int phyai_tile_5(const int8_t*,const int8_t*,const float*,const float*,void*,int,int,int,cudaStream_t);
int phyai_tile_6(const int8_t*,const int8_t*,const float*,const float*,void*,int,int,int,cudaStream_t);
int phyai_tile_7(const int8_t*,const int8_t*,const float*,const float*,void*,int,int,int,cudaStream_t);
int phyai_tile_8(const int8_t*,const int8_t*,const float*,const float*,void*,int,int,int,cudaStream_t);
int phyai_tile_9(const int8_t*,const int8_t*,const float*,const float*,void*,int,int,int,cudaStream_t);
int phyai_splitk(int,const int8_t*,const int8_t*,const float*,const float*,void*,int32_t*,int,int,int,cudaStream_t);
int phyai_gemm_dispatch(int variant,const int8_t* a,const int8_t* w,const float* sa,const float* sw,void* y,int32_t* scratch,int m,int n,int k,cudaStream_t stream){switch(variant){case 0:return phyai_tile_0(a,w,sa,sw,y,m,n,k,stream);
case 1:return phyai_tile_1(a,w,sa,sw,y,m,n,k,stream);
case 2:return phyai_tile_2(a,w,sa,sw,y,m,n,k,stream);
case 3:return phyai_tile_3(a,w,sa,sw,y,m,n,k,stream);
case 4:return phyai_tile_4(a,w,sa,sw,y,m,n,k,stream);
case 5:return phyai_tile_5(a,w,sa,sw,y,m,n,k,stream);
case 6:return phyai_tile_6(a,w,sa,sw,y,m,n,k,stream);
case 7:return phyai_tile_7(a,w,sa,sw,y,m,n,k,stream);
case 8:return phyai_tile_8(a,w,sa,sw,y,m,n,k,stream);
case 9:return phyai_tile_9(a,w,sa,sw,y,m,n,k,stream);
case 10:case 11:case 12:return phyai_splitk(1<<(variant-9),a,w,sa,sw,y,scratch,m,n,k,stream);default:return 999;}}

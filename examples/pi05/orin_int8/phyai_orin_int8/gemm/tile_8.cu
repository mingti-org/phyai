#include "tile_impl.cuh"
int phyai_tile_8(const int8_t* a,const int8_t* w,const float* sa,const float* sw,void* y,int m,int n,int k,cudaStream_t stream){return phyai_orin::launch<128,128,128,64,64,3>(a,w,sa,sw,y,m,n,k,stream);}

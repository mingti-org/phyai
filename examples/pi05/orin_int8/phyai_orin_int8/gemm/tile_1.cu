#include "tile_impl.cuh"
int phyai_tile_1(const int8_t* a,const int8_t* w,const float* sa,const float* sw,void* y,int m,int n,int k,cudaStream_t stream){return phyai_orin::launch<64,64,64,32,32,3>(a,w,sa,sw,y,m,n,k,stream);}

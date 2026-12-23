#include "tile_impl.cuh"
int phyai_tile_2(const int8_t* a,const int8_t* w,const float* sa,const float* sw,void* y,int m,int n,int k,cudaStream_t stream){return phyai_orin::launch<32,64,64,16,32,3>(a,w,sa,sw,y,m,n,k,stream);}

#pragma once
#include <cuda_runtime.h>
#include <cstdint>
int phyai_gemm_dispatch(int variant, const int8_t* a, const int8_t* w, const float* sa, const float* sw, void* y,
                        int32_t* scratch, int m, int n, int k, cudaStream_t stream);

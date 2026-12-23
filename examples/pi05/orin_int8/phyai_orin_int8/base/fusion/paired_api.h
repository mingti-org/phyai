#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

namespace phyai30::paired {

struct Problem {
  const int8_t* a;
  const int8_t* interleaved_w;
  const float* sa;
  const float* interleaved_sw;
  void* out;
  int m;
  int n;  // Logical GEMM N = 2 * physical output width.
  int k;
};

// Returns null on success. Each diagnostic is a static string.
const char* launch(const Problem& p, int variant, cudaStream_t stream);

}  // namespace phyai30::paired

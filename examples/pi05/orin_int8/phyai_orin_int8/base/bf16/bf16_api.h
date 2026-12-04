#pragma once

#include <cuda_runtime_api.h>

namespace phyai30::bf16 {

struct Problem {
  const void* a;     // BF16 [M,K], row major.
  const void* w;     // BF16 [N,K], row major == GEMM B [K,N], column major.
  const void* bias;  // BF16 [N], or nullptr for no bias.
  void* y;           // BF16 [M,N], row major, caller-owned.
  int m, n, k;
};

// No workspace allocation. A null diagnostic means success.
const char* launch(const Problem& problem, int variant, cudaStream_t stream);

}  // namespace phyai30::bf16

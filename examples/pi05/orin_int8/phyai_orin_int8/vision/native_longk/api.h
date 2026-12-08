#pragma once
#include <cstdint>
#include <cuda_runtime_api.h>

namespace phyai36_longk {
struct Problem {
  const int8_t* q;
  const int8_t* w;
  const float* sa;
  const float* sw;
  const void* bias;
  void* y;
  int m, n, k;
};
using Launcher = const char*(const Problem&, cudaStream_t);
extern Launcher tile_0, tile_1, tile_2;
}  // namespace phyai36_longk

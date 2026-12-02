#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
namespace phyai41 {
constexpr int kConfigCount = 8;
struct Problem {
  const int8_t* q;
  const int8_t* w;
  const float* sa;
  const float* sw;
  void* y;
  int m, n, k;
};
struct ConfigInfo {
  int id, bm, bn, bk, wm, wn, wk, stages, threads;
  size_t shared_storage_bytes;
  int cutlass_major, cutlass_minor, cutlass_patch;
};
struct RuntimeInfo {
  cudaFuncAttributes attrs{};
  int max_active_blocks_per_sm = 0;
};
#define PHYAI41_CONFIG(id, bm, bn, bk, wm, wn, stages) \
  ConfigInfo config_##id();                            \
  const char* prepare_##id(RuntimeInfo& info);         \
  int launch_##id(const Problem& p, cudaStream_t stream);
#include "configs.def"
#undef PHYAI41_CONFIG
ConfigInfo config(int id);
const char* prepare(int id, RuntimeInfo& info);
int launch(int id, const Problem& p, cudaStream_t stream);
}  // namespace phyai41

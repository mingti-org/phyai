#pragma once

#include <cstdint>

namespace phyai_sm110 {

inline void* Pointer(int64_t address) { return reinterpret_cast<void*>(address); }

inline int64_t Create(int64_t m, int64_t n, int64_t k, int64_t x, int64_t w, int64_t b, int64_t y, int64_t stream,
                      int64_t swizzle, int64_t raster) {
  auto* plan = new Plan(m, n, k, Pointer(x), Pointer(w), Pointer(b), Pointer(y), reinterpret_cast<cudaStream_t>(stream),
                        swizzle, raster);
  return reinterpret_cast<int64_t>(plan);
}

inline void Run(int64_t plan, int64_t x, int64_t w, int64_t b, int64_t y, int64_t stream) {
  reinterpret_cast<Plan*>(plan)->run(Pointer(x), Pointer(w), Pointer(b), Pointer(y), reinterpret_cast<cudaStream_t>(stream));
}

inline void Destroy(int64_t plan) { delete reinterpret_cast<Plan*>(plan); }

}  // namespace phyai_sm110

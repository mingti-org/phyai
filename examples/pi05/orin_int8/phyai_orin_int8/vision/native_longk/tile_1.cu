#include "tile_impl.cuh"

namespace phyai36_longk {
const char* tile_1(const Problem& p, cudaStream_t stream) {
  return launch<128, 64, 128, 64, 32, 3>(p, stream);
}
}  // namespace phyai36_longk

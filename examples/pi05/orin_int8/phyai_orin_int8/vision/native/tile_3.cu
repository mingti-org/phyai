#include "tile_impl.cuh"

namespace phyai36 {
const char* tile_3(const Problem& p, cudaStream_t stream) {
  return launch<64, 64, 32, 32, 3>(p, stream);
}
}  // namespace phyai36

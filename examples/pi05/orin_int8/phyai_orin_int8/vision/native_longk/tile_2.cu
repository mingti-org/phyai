#include "tile_impl.cuh"

namespace phyai36_longk {
const char* tile_2(const Problem& p, cudaStream_t stream) {
  return launch<64, 128, 128, 32, 64, 3>(p, stream);
}
}  // namespace phyai36_longk

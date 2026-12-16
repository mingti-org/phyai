#include "tile_impl.cuh"

namespace phyai36_longk {
const char* tile_0(const Problem& p, cudaStream_t stream) {
  return launch<128, 128, 128, 64, 64, 3>(p, stream);
}
}  // namespace phyai36_longk

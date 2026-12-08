#include "tile_impl.cuh"
namespace phyai41 {
using Tile2 = Candidate<2, 16, 64, 128, 16, 32, 3>;
ConfigInfo config_2() { return Tile2::config(); }
const char* prepare_2(RuntimeInfo& info) { return Tile2::prepare(info); }
int launch_2(const Problem& p, cudaStream_t stream) { return Tile2::launch(p, stream); }
} // namespace phyai41

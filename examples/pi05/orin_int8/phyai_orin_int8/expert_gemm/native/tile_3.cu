#include "tile_impl.cuh"
namespace phyai41 {
using Tile3 = Candidate<3, 32, 128, 64, 16, 64, 2>;
ConfigInfo config_3() { return Tile3::config(); }
const char* prepare_3(RuntimeInfo& info) { return Tile3::prepare(info); }
int launch_3(const Problem& p, cudaStream_t stream) { return Tile3::launch(p, stream); }
} // namespace phyai41

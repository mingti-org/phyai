#include "tile_impl.cuh"
namespace phyai41 {
using Tile0 = Candidate<0, 16, 128, 64, 16, 64, 3>;
ConfigInfo config_0() { return Tile0::config(); }
const char* prepare_0(RuntimeInfo& info) { return Tile0::prepare(info); }
int launch_0(const Problem& p, cudaStream_t stream) { return Tile0::launch(p, stream); }
} // namespace phyai41

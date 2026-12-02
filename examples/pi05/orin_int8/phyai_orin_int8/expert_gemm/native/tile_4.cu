#include "tile_impl.cuh"
namespace phyai41 {
using Tile4 = Candidate<4, 16, 128, 128, 16, 64, 3>;
ConfigInfo config_4() { return Tile4::config(); }
const char* prepare_4(RuntimeInfo& info) { return Tile4::prepare(info); }
int launch_4(const Problem& p, cudaStream_t stream) { return Tile4::launch(p, stream); }
} // namespace phyai41

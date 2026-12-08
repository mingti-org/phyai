#include "tile_impl.cuh"
namespace phyai41 {
using Tile6 = Candidate<6, 16, 256, 128, 16, 64, 3>;
ConfigInfo config_6() { return Tile6::config(); }
const char* prepare_6(RuntimeInfo& info) { return Tile6::prepare(info); }
int launch_6(const Problem& p, cudaStream_t stream) { return Tile6::launch(p, stream); }
} // namespace phyai41

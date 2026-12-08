#include "tile_impl.cuh"
namespace phyai41 {
using Tile7 = Candidate<7, 32, 128, 64, 16, 64, 3>;
ConfigInfo config_7() { return Tile7::config(); }
const char* prepare_7(RuntimeInfo& info) { return Tile7::prepare(info); }
int launch_7(const Problem& p, cudaStream_t stream) { return Tile7::launch(p, stream); }
} // namespace phyai41

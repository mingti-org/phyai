#include "tile_impl.cuh"
namespace phyai41 {
using Tile1 = Candidate<1, 16, 64, 64, 16, 32, 3>;
ConfigInfo config_1() { return Tile1::config(); }
const char* prepare_1(RuntimeInfo& info) { return Tile1::prepare(info); }
int launch_1(const Problem& p, cudaStream_t stream) { return Tile1::launch(p, stream); }
} // namespace phyai41

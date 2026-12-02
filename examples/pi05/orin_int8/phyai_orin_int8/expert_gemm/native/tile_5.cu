#include "tile_impl.cuh"
namespace phyai41 {
using Tile5 = Candidate<5, 16, 128, 64, 16, 64, 2>;
ConfigInfo config_5() { return Tile5::config(); }
const char* prepare_5(RuntimeInfo& info) { return Tile5::prepare(info); }
int launch_5(const Problem& p, cudaStream_t stream) { return Tile5::launch(p, stream); }
} // namespace phyai41

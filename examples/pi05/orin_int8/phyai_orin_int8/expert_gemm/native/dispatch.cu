#include "api.h"
namespace phyai41 {
ConfigInfo config(int id) {
  switch (id) {
#define PHYAI41_CONFIG(id, bm, bn, bk, wm, wn, stages) case id: return config_##id();
#include "configs.def"
#undef PHYAI41_CONFIG
    default: return ConfigInfo{};
  }
}
const char* prepare(int id, RuntimeInfo& info) {
  switch (id) {
#define PHYAI41_CONFIG(id, bm, bn, bk, wm, wn, stages) case id: return prepare_##id(info);
#include "configs.def"
#undef PHYAI41_CONFIG
    default: return "unsupported variant";
  }
}
int launch(int id, const Problem& p, cudaStream_t stream) {
  switch (id) {
#define PHYAI41_CONFIG(id, bm, bn, bk, wm, wn, stages) case id: return launch_##id(p, stream);
#include "configs.def"
#undef PHYAI41_CONFIG
    default: return -1;
  }
}
} // namespace phyai41

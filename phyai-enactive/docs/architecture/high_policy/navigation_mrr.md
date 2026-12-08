# MRR

`mrr` 是导航的 Mapping-Rendering-Reasoning provider。它先从历史视觉构建地图候选，再把候选路径渲染成可比较证据，最后选择一个局部 frontier 交给 Low Policy。

## 处理链

```text
recent RGB + pose + optional depth
        |
        v
LingBot-Map / depth point map
        |
        v
local grid + frontier candidates + A* paths
        |
        v
top-down / virtual-camera path rendering
        |
        v
MLLM candidate selection
        |
        v
local_waypoint_xyyaw + route_hint
```

MRR 输出显式 `local_waypoint_xyyaw`，因此它和以语义 segment 为主的 Codex Agent 不同。waypoint 位于 Enactive 局部坐标合同中；地图坐标对齐、yaw 变换和候选路径保存都由 MRR owner 完成，不写入模型或 simulator。

## 关键边界

| 能力 | Owner |
|---|---|
| 地图重建与 persistent KV | `mrr/lingbot_map.py` |
| 点云/pose 对齐 | `mrr/align.py` |
| local grid、frontier、fallback candidate | `mrr/grid.py` |
| A* 路径 | `mrr/astar.py` |
| top-down 与虚拟相机渲染 | `mrr/render.py`、`point_render.py` |
| 多模态候选选择 | `mrr/mlm.py` |
| provider 生命周期 | `mrr/policy.py` |

外部 LingBot-Map 是可选地图实现，不是 policy server，也不能加载 Enactive checkpoint。`require_lingbot`、depth fallback 和 directional fallback 必须由 MRR YAML 显式决定，不能在 handler 中按场景名切换。

MRR 导入已安装的 [LingBot-Map 代码包](https://github.com/Robbyant/lingbot-map)。同步 Enactive 环境后，安装锁定版本的可选地图后端：

```bash
uv pip install --no-deps 'lingbot-map @ https://github.com/Robbyant/lingbot-map/archive/849e690bb086103637e44b1e91878d9d43a8bf0c.tar.gz'
```

其运行时依赖由 Enactive 环境提供。权重通过 `mrr.lingbot.model_path` 指定；源码 checkout 与 `code_path` 均不属于配置输入。虚拟相机渲染使用仓库自带的 CPU 点投影器，上游未打包的 Open3D demo 不作为运行时后端。渲染参数仅控制图像证据与采样，不提供后端选择或回退开关。

## 配置与启动

Canonical 配置：

```text
scripts/configs/high_policy/navigation__mrr.yaml
```

在部署配方中设置 `mrr.lingbot.model_path`，或通过对应的环境变量覆盖传入。默认附带的配方依赖地图后端；仅使用深度的运行可将 `mrr.require_lingbot: false` 与 `mrr.lingbot.enabled: false` 同时关闭。

```bash
ENACTIVE_SIM_HIGH_POLICY_MRR_LINGBOT_MODEL_PATH=/path/to/lingbot-map.pt \
  enactive online server <checkpoint> \
  --high-policy-config scripts/configs/high_policy/navigation__mrr.yaml
```

常用配置组：

| Section | 作用 |
|---|---|
| `mrr.lingbot` | 地图 backend、帧数、尺度与 persistent KV |
| `mrr.render_*` | 路径采样、渲染质量和相似图裁剪 |
| `mrr.align_*` / `scale_*` | 地图点到 Enactive 局部坐标的对齐 |
| `mrr.mllm_provider` / `codex_*` | 候选路径的多模态选择器 |
| `blacklist_*` | 对已验证为退化的候选进行 episode-local 屏蔽 |

MRR 默认使用 `env_steps` 调度。它不支持 `segment` scheduler，也不管理 Evidence Notebook 或 history profile catalog。

`lingbot_ground_axes` 与 `lingbot_height_axis` 合计必须恰好各包含一次 `0`、`1`、`2`，并保留地面轴顺序。选择 `path_evidence_mode: real_rgb` 使用真实观测帧，或选择 `virtual_camera` 使用合成视角。合成视角支持 `render_up_mode: height_axis` 或 `extrinsic`，并可启用相似图裁剪。启用调试产物时，`render_meta.json` 对观测帧记录 `real_rgb`，对合成视角记录 `cpu_project`。`mllm_provider` 可选 `heuristic` 或 `codex`。

`persistent_kv` 控制重建是否复用 episode KV cache，记录的 `map_scope` 跟随实际执行分支；请移除已退役的 `map_scope` YAML 键。`global_max_frames` 限制保留的地图输出以及非持久化重建的输入窗口。`model_max_frame_num` 控制模型的位置容量；旧版 `max_frames` 值会映射为 `max(1024, max_frames + 16)`。Patch 大小取自所选 checkpoint 的 patch 投影层；可选的 `patch_size` 用于校验该几何配置，且当 checkpoint 包含位置编码时，`image_size` 必须与 patch 网格匹配。

## 适用范围

MRR 适合需要显式空间候选、可视化路径证据和 waypoint 审计的导航实验。地图点质量不足、坐标对齐不可信或候选无法渲染时，应返回 disabled/error 并保留诊断产物，不能悄悄把随机方向当成地图推理结果。

`mrr.lingbot_to_enactive_mode` 使用规范名称 `identity`、`identity_flip_y`、`swap_xy` 或 `swap_xy_negate_y`；后两者在减去地图原点后分别将 `(x, y)` 映射为 `(y, x)` 与 `(y, -x)`。诊断候选探针使用相同的名称。

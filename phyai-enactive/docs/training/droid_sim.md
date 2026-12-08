# DROID 闭环仿真

在 IsaacSim 的 DROID 环境里对 `generator` checkpoint 做闭环 rollout。模型端和仿真端仍是**两个环境**；Enactive 启动器内部运行 canonical policy server 和无模型协议 bridge：

| 进程 | 职责 | 环境 |
|---|---|---|
| **Policy server** | 加载 checkpoint，通过模型 runtime hooks 提供 canonical HTTP `/act` | **Enactive uv** (`--group droid`) |
| **DROID bridge** | OpenPI websocket/msgpack 与 canonical HTTP 的无模型协议转换 | **Enactive uv** (`--group droid`) |
| **Sim client** | IsaacSim DROID 仿真 + `env.step` | **独立 sim-evals `.venv`** (isaaclab + isaacsim) |

仿真端通过 websocket (openpi-client 协议) 连接 bridge，bridge 再请求 canonical HTTP server。仿真端必须独立 venv——`isaaclab[all,isaacsim]==2.2.0`要 torch cu118 + py3.11,与 Enactive 的 torch/CUDA 冲突,**不能装进 Enactive 的 uv**。

## 前置

- **generator checkpoint**:`output/policy-generator-droid`,需含
  `experiment_cfg/metadata.json`(per-modality q99 stats,反归一化用)。
- **sim-evals 环境**:IsaacLab + IsaacSim 装在独立 venv。安装方法(代理、wheel_stub 本地
  index、libGLU 等坑)较多,不在本仓库范围,见团队内部 IsaacLab 安装记录。

## 启动模型 server 与 DROID bridge (Enactive)

```bash
uv run python -m cli eval droid output/policy-generator-droid \
  --port 8000 --cuda 0
```

底层入口 `scripts/entrypoints/eval/eval_droid_server.py` 只负责编排两个通用组件：

- `enactive.runtime.inference.server`：canonical HTTP 模型 server 唯一入口。
- `enactive.runtime.client.openpi --profile droid`：DROID/OpenPI websocket client bridge，不加载模型。

generator 的图像/state 输入、q99 归一化、模型调用和 action 解码都由`enactive/modeling/models/generator/runtime.py` 持有，并通过 `GeneratorModel` 的薄 hooks 暴露给公共 handler：

- **输入**:sim 给的 raw joint/gripper state → q99 normalize(用 metadata stats)。
- **输出**:模型 normalized action → q99 反归一化 + `chunk_anchor` → `absolute_target`（`joint += 当前关节 anchor`）。

启动器对外监听 `ws://0.0.0.0:8000`，内部 HTTP 端口自动分配。

参数:

- `checkpoint`(位置参数,默认 `output/policy-generator-droid`)
- `--port`(默认 8000)、`--embodiment`(默认 `oxe_droid`)、`--cuda`
- `--inference-runtime`：推理计算精度配置；参数 dtype 由 checkpoint 恢复

## 启动 sim client (sim-evals)

另一个终端,用 sim-evals 自己的 `.venv`,连上面的 server:

```bash
cd <sim-evals-root>
CUDA_VISIBLE_DEVICES=<rt-gpu> \
LD_LIBRARY_PATH=<libGLU-dir>:$LD_LIBRARY_PATH \
  .venv/bin/python run_eval.py --episodes 1 --headless --scene 1
```

`run_eval.py` 用 `openpi_client` 的 `WebsocketClientPolicy` 默认连 `localhost:8000`,
逐步 `client.infer(obs) → env.step(action)`,把 rollout 存成`runs/<date>/<time>/episode_<N>.mp4`。`--scene` 选 1/2/3(对应不同抓取指令)。

## 数据流

```
sim obs (raw joint/gripper + 2 相机)
  → DROID bridge: websocket payload → canonical observation
  → canonical HTTP ManipulationPolicyHandler
  → generator runtime: q99 normalize state, 补第 3 相机, resize 176x320
  → GeneratorModel → normalized action_pred (24, 32)
  → generator runtime: q99 反归一化 + chunk_anchor → absolute_target
  → canonical joint action chunk (24, 8) → DROID bridge
  → sim: env.step
```

## GPU 与已知障碍

- **GPU 分配**:server(14B,~25s/chunk)占一张卡(`--cuda 0`);sim 渲染用**另一张**卡,
  且必须是**有 RT 能力的 GPU**(RTX / L40 / A6000 等)。
- **H20 等数据中心计算卡不行**:IsaacSim 开 `enable_cameras` 做 RTX 相机渲染时会
  `VkResult: ERROR_DEVICE_LOST` GPU crash(无相机的 headless app 能起,一开相机就崩)。这是硬件/驱动层,软件配置改不了,需换 RT-capable GPU。

## 无仿真器 smoke

不启动 IsaacSim 时，仍通过同一个 server 和 DROID bridge 做协议/加载 smoke；不要在评测脚本里直接读取
DROID parquet 并调用模型 runtime，那会绕开统一 checkpoint、输入和服务合同。数值 reference/parity 工具只放在`tools/dreamzero/`，不作为生产评测入口。

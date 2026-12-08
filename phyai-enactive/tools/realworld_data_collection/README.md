# Go2 真实世界数据采集

这个目录用于把 Go2 实机遥控轨迹采集成 Enactive 训练用的 LeRobot upload 数据格式。

推荐架构：

- 采集 server 跑在一台固定机器上，提供 web 页面，接收 Go2 上传的 RGB + odom，并在本地落盘数据集。
- Go2 跑上传 client，只负责读取 RealSense RGB 和 Unitree odom，不在 Go2 本地写训练集。

目标格式对齐：

```text
datasets/upload/<dataset>
├── meta/
│   ├── info.json
│   ├── modality.json
│   ├── tasks.jsonl
│   ├── episodes.jsonl
│   ├── episodes_stats.jsonl
│   └── episodes_extras.jsonl
├── data/chunk-000/episode_000000.parquet
└── videos/chunk-000/video.front/episode_000000.mp4
```

每条轨迹是一个 episode。采集频率固定 `10 FPS`。目前保存：

- `video.front`: RGB mp4，默认 `640x480`，H.264 + yuv420p。
- `observation.state`: 7D episode-local 位姿 `[tx, ty, tz, qx, qy, qz, qw]`。
- `action`: 同样写 7D episode-local 绝对位姿，和 upload 里当前 VLN-CE 数据一致。
- `annotation.human.action.task_description`: `[task_index]`，指向 `meta/tasks.jsonl` 里的 instruction。
- `extra.cot` / `extra.cot2`: 先留空。

不保存深度。

注意：用于训练落盘的 `/api/frame` 必须上传 `640x480` RGB，server 会拒绝其它尺寸；网页预览 `/api/preview` 可以降到 `320x240`，只用于观察，不写入数据集。

## 推荐启动方式：Server + Go2 Client

先在 server 机器上启动数据收集服务：

```bash
cd <repo>

.venv/bin/python tools/realworld_data_collection/upload_collection_server.py \
  --output-root outputs/realworld_upload_datasets \
  --dataset-name go2-realworld \
  --host 0.0.0.0 \
  --port 18181
```

数据会保存在 server 机器：

```text
<repo>/outputs/realworld_upload_datasets/go2-realworld
```

浏览器打开 server 页面：

```text
http://<server_ip>:18181/
```

再在 Go2 机器上启动上传 client：

```bash
cd <repo>

python3 tools/realworld_data_collection/go2_upload_client.py \
  --server-url http://<server_ip>:18181 \
  --go2-iface eth0 \
  --client-id go2
```

页面流程：

1. 在 server 页面输入 instruction。
2. 点“开始采集”。
3. Go2 client 看到 server 进入 recording 状态后开始 10FPS 上传 RGB + odom。
4. 手动遥控 Go2 完成轨迹。
5. 在 server 页面点“停止并保存”。
6. server 写入一个新的 `episode_xxxxxx.parquet` 和 `episode_xxxxxx.mp4`。

如果当前条走坏了，点“丢弃当前条”，不会写入数据集。

## 输出示例

按推荐命令的默认输出：

```text
outputs/realworld_upload_datasets/go2-realworld/
├── meta/info.json
├── meta/modality.json
├── meta/tasks.jsonl
├── meta/episodes.jsonl
├── meta/episodes_stats.jsonl
├── meta/episodes_extras.jsonl
├── data/chunk-000/episode_000000.parquet
└── videos/chunk-000/video.front/episode_000000.mp4
```

`meta/info.json` 会声明：

```json
{
  "codebase_version": "v2.1",
  "robot_type": "lerobot",
  "fps": 10,
  "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
  "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
}
```

核心 feature 和训练数据一致：

```text
video.front:       [480, 640, 3], h264, yuv420p, 10 FPS
observation.state: [7], tx ty tz qx qy qz qw
action:            [7], tx ty tz qx qy qz qw
timestamp:         0.0, 0.1, 0.2, ...
frame_index:       0, 1, 2, ...
episode_index:     当前 episode id
task_index:        当前 instruction id
```

## 校验

采完后跑：

```bash
python3 tools/realworld_data_collection/validate_lerobot_dataset.py \
  outputs/realworld_upload_datasets/go2-realworld
```

通过时输出：

```text
OK: outputs/realworld_upload_datasets/go2-realworld
```

这个校验会检查：

- `meta/` 关键文件是否存在。
- `info.json` 是否是 LeRobot v2.1 / 10FPS。
- parquet 是否包含训练需要的列。
- `observation.state` / `action` 是否都是 7D。
- `frame_index` 是否连续。
- mp4 是否在 `videos/chunk-xxx/video.front/` 下。

## 上传式端到端假数据验证

这个验证对应推荐架构：server 和 client 分离，client 通过 HTTP 上传帧，最终数据落在 server 本地。

启动上传 server：

```bash
cd <repo>

.venv/bin/python tools/realworld_data_collection/upload_collection_server.py \
  --output-root /tmp/enactive_upload_server_e2e \
  --dataset-name go2_upload_fake \
  --host 127.0.0.1 \
  --port 18184
```

另一个终端启动 fake Go2 上传 client：

```bash
cd <repo>

.venv/bin/python tools/realworld_data_collection/fake_upload_client.py \
  --url http://127.0.0.1:18184 \
  --episodes 2 \
  --duration-s 3.2 \
  --instruction-prefix 'Upload server fake validation'
```

生成的数据在：

```text
/tmp/enactive_upload_server_e2e/go2_upload_fake/
```

该假数据链路的验收标准：

- fake client 通过 `/api/start`、`/api/frame`、`/api/stop` 上传并保存 2 条 episode。
- 每条 episode 32 帧。
- `validate_lerobot_dataset.py` 输出 `OK`。
- `tools/data/compute_norm_stats.py` 可以读入。
- `tools/data/plot_pose_dataconfig_trajectories.py` 可以生成 h16 overview。
- `tools/data/plot_first_action_vs_canonical_trajectory.py` 可以生成 first-action/canonical 图，实际标签包含 `FORWARD` 和 `STOP`。

## 端到端假数据验证

下面是旧的 Go2 本地采集 server 验证方式：采集 server 和数据都在同一台机器。现在推荐优先使用上面的“上传式端到端假数据验证”。

没有 Go2 / RealSense 时，可以用 fake backend 验证“前端/API -> 本地采集 server -> 数据集落盘 -> 训练数据工具读入”这一整条链路。

启动 fake 采集 server：

```bash
cd <repo>

.venv/bin/python tools/realworld_data_collection/collect_go2_lerobot.py \
  --backend fake \
  --output-root /tmp/enactive_collect_e2e_fast \
  --dataset-name go2_fake_upload \
  --host 127.0.0.1 \
  --port 18183
```

另一个终端模拟 web/API client 连续采 3 条 episode：

```bash
cd <repo>

.venv/bin/python tools/realworld_data_collection/fake_collect_client.py \
  --url http://127.0.0.1:18183 \
  --episodes 3 \
  --duration-s 4.0 \
  --instruction-prefix 'Fast fake Go2 upload validation'
```

生成的数据在：

```text
/tmp/enactive_collect_e2e_fast/go2_fake_upload/
```

再跑格式校验：

```bash
.venv/bin/python tools/realworld_data_collection/validate_lerobot_dataset.py \
  /tmp/enactive_collect_e2e_fast/go2_fake_upload
```

应输出：

```text
OK: /tmp/enactive_collect_e2e_fast/go2_fake_upload
```

用现有 `tools/data` 训练数据工具继续检查：

```bash
cat >/tmp/enactive_collect_e2e_fast/go2_fake_upload_config.yaml <<'YAML'
action_horizon: 16
datasets:
- adapter: habitat_discrete_pose
  path: /tmp/enactive_collect_e2e_fast/go2_fake_upload
YAML

enactive data warmup-trajectory-stats \
  /tmp/enactive_collect_e2e_fast/go2_fake_upload_config.yaml \
  --max-steps 0

.venv/bin/python tools/data/plot_pose_dataconfig_trajectories.py \
  --config /tmp/enactive_collect_e2e_fast/go2_fake_upload_config.yaml \
  --output-dir /tmp/enactive_collect_e2e_fast/plots \
  --probe 50 \
  --columns 1

.venv/bin/python tools/data/plot_first_action_vs_canonical_trajectory.py \
  --config /tmp/enactive_collect_e2e_fast/go2_fake_upload_config.yaml \
  --output-dir /tmp/enactive_collect_e2e_fast/first_action_vs_canonical \
  --samples-per-dataset 256 \
  --max-examples-per-label 3 \
  --max-rows 10
```

这会产生：

```text
/tmp/enactive_collect_e2e_fast/plots/go2_fake_upload_config__h16__overview.png
/tmp/enactive_collect_e2e_fast/first_action_vs_canonical/synthetic_boundary_cases.png
/tmp/enactive_collect_e2e_fast/first_action_vs_canonical/actual_training_examples.png
/tmp/enactive_collect_e2e_fast/first_action_vs_canonical/summary.json
```

该本地采集链路的验收标准：

- 3 条 episode，每条 41 帧。
- `meta/info.json`: `codebase_version=v2.1`，`fps=10`。
- `video.front`: `640x480`，`h264`，`yuv420p`，`10/1 FPS`。
- parquet 列和 upload 数据合同一致。
- fake 轨迹的相邻帧离散动作能被现有工具识别为 `FORWARD`，末尾窗口能识别为 `STOP`。

## 坐标约定

每条 episode 开始时，把 Go2 当前 odom 位姿作为原点。

后续每一帧保存的 `tx, ty, yaw` 是 episode-local：

- `tx`: 相对起点的前向位移，米。
- `ty`: 相对起点的左向位移，米。
- `tz`: 当前固定写 `0.0`。
- `qz, qw`: 由相对 yaw 转成 z-axis quaternion。
- `qx, qy`: 固定为 `0.0`。

这和当前 Go2 推理端使用的模型坐标系一致：`+x` forward，`+y` left，`+yaw` left turn。

## 和训练数据一致的地方

与 `datasets/upload/<dataset>` 的训练数据约定保持一致：

- `meta/info.json` 是 `codebase_version=v2.1`，`fps=10`。
- 每个 episode 一个 parquet。
- 每个 episode 一个 `videos/chunk-xxx/video.front/episode_xxxxxx.mp4`。
- parquet 列为：

```text
annotation.human.action.task_description
observation.state
action
frame_index
timestamp
index
episode_index
task_index
extra.cot
extra.cot2
```

本工具按这个列集合写。

另一个容易误解的点：真实 upload parquet 里 `action` 和 `observation.state` 是同一个 7D 绝对位姿，而不是下一帧位姿。我用拷下来的样例 parquet 对照过，`action[t] == observation.state[t]`。所以本工具也按这个格式写；离散动作和 h16 轨迹目标由训练侧从连续 `observation.state[t] -> observation.state[t+1...]` 派生。

## 注意

这个工具只采数据，不控制机器人运动。你需要用手柄或其他方式遥控 Go2。

启动时会连接：

- RealSense color stream。
- Unitree `rt/sportmodestate` odom topic。

如果 odom 不通，检查：

```bash
--go2-iface eth0
```

是否和有线网卡一致。

# 任务回放页面使用指南（通用版）

回放页面直接读取原生实验录制目录，提供任务列表、逐调用输入图像与输出、提示词、关联事件、环境成功判定及多视角同步视频回放。服务只读，不导入机器人、仿真器或模型，也不需要 GPU。

## 启动与访问

在项目根目录运行：

```bash
python web/replay.py --root <RECORDINGS_ROOT> --port 3038
```

如需从远端服务器通过 SSH 端口转发到本机浏览器访问：

```bash
ssh -N -L 127.0.0.1:3038:127.0.0.1:3038 <REMOTE_HOST>
```

然后在浏览器打开 <http://127.0.0.1:3038>。

## 目录组织与结果统计

- 评测批次可组织为 `<RECORDINGS_ROOT>/<model>/<batch>/`，包含 `evaluation.json`（计划 episode 清单）及各次运行的 `.json` 结果与对应录制目录。
- 任务指令与 episode 标识在运行开始时从 `evaluation.json` 读取，最终结果生成后使用结果中的实际记录；运行中和中断的录制也能显示完整任务信息。
- 成功率严格以环境判据 `task_success.passed` 为准，不采信模型自述的 `done`；对暂未启用物理成功判据的环境（`passed: null`），页面标注为已录制/待验收状态（`recorded`）而不归为异常。SIGTERM 或键盘中断标记为 `interrupted`；进程异常或模型连接不可达（`cannot reach the model:`）归为 `error`。两者均不计入策略失败；批量任务的整体状态由批量运行器维护。

## 视频与控制输入追踪

- **连续环境录像（`--continuous-video`）**：按实际仿真时间戳编码多视角 MP4，播放时间从首帧归零；不同动作块之间按采集间隔保持上一帧，不插值生成画面。SpaceSim 按配置的控制频率输出（当前为 50 fps），模型等待期间仿真静止，不计入视频时长。`calls.jsonl.image_sources` 保留原始采集帧号，`environment.json` 的 `video_time` 给出对应播放时间；采集帧号不等于补帧后的编码帧号。
- **控制输入记录（`controls.jsonl`）**：保存发给仿真器的控制向量、关联 VLM 调用编号及通道元信息（如 LIBERO `OSC_POSE` 7D 相对增量 vs SpaceSim `eef_pose_absolute` 绝对位姿）。
- **离线重建输入回放视频**：

```bash
python tools/build_replay.py <RECORDING_DIR>
```

## 单元测试

```bash
python -m unittest discover -s tests -v
```

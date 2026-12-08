# tools/eval 目录说明

这里预留给评估辅助工具。

正式评估入口不放这里，当前入口是：

- `scripts/entrypoints/eval/eval_trained_data.py`
- `enactive/runtime/inference/server.py`
- `benchmarks/Habitat-Navigation-Benchmark/scripts/eval/eval_main.py`
- `scripts/entrypoints/eval/policy_server_eval.sh`

只有当某个脚本是“辅助分析 eval 输出”或“批量整理 eval 结果”，且不应该作为正式入口时，才放到本目录。

## RTC 预测与关节反馈

`plot_rtc_diagnostics.py` 从统一 Client 的 `client_result.json` 导出完整 chunk 预测衔接图、逐关节反馈位置
和带符号的差分估算速度图。先准备已有 `eval` 依赖组，再通过工具入口运行：

```bash
uv sync --group eval
enactive tool run eval/plot_rtc_diagnostics.py -- \
  --input outputs/deploy/<run> \
  --output outputs/deploy/<run>/rtc_diagnostics
```

`--input` 也可指向单个 `client_result.json`；目录输入会递归查找回合，输出保留相对目录层级。省略
`--output` 时，默认写到输入文件所在目录或输入目录下的 `rtc_diagnostics/`。每回合输出
`prediction_XXXX.png/.pdf` 与 `feedback.png/.pdf`，根 `summary.json` 记录图表路径、有效样本数、缺失数据
和解析错误；缺少可绘制数据时不会伪造曲线。

预测图按相对当前 chunk 的模型步对齐相邻有效请求，叠加原始完整预测和记录的 `rtc_action_prefix`。
请求窗口只是执行计划；`action_execution_status` 只说明 apply 调用状态，worker 最终发布命令可能再经
裁剪、限速和插值，图表不计算真实 tracking error。失败或请求编号不连续时不跨间隔连接预测。

反馈图读取 `rtc_feedback_trace`，通过 `action_dimensions[].feedback_timestamp_key` 选择每维时间戳，
使用独立的相对反馈时间轴。速度为位置差分估算，单位随位置单位为 `rad/s`、`m/s` 等，保留符号；缺失、
重复或倒退时间戳会切断曲线及差分。当前 Cobot 同步执行、RTC 首段和子段均采集反馈，但无运动、执行失败
或旧产物可能缺反馈。旧产物无维度 metadata 时使用 `action_N` 通用标签，并按采样序号展示反馈位置、
省略无法计算的速度；工具不会从动作宽度推断
左右臂、单位或反馈时钟。完整字段合同见 [`docs/closed_loop/simulator.md`](../../docs/closed_loop/simulator.md#rtc-diagnostic-artifacts)。

## 闭环 Episode 浏览器

`serve_debug_artifacts.py` 接受 NavBench task 根目录、Habitat/DAgger 闭环输出目录、
`enactive_server_snapshots/` 或其中一个 artifact group。启动前会把不兼容浏览器的
MP4 原地、原子转换为 H.264，然后提供只读页面：

```bash
enactive tool run eval/serve_debug_artifacts.py -- \
  <artifact-source> --host 127.0.0.1 --port 18081
```

在本地电脑转发并打开：

```bash
ssh -N -L 18081:127.0.0.1:18081 <linux-host>
```

浏览器访问 `http://127.0.0.1:18081`。DAgger 的 `dagger_samples/` 是 replay
JSONL，应使用 `enactive dagger inspect`；浏览器读取的是同级 `canonical/`
episode artifacts。

## 闭环失败时间线

`analyze_closed_loop_failure_timeline.py` 在 CPU 上把 NavBench 的逐步观测、
实际执行 h8、raw explain 中的完整 h16、GT reference path、事件日志和下半图
attention 对齐。它输出 episode/step CSV、自动失败签名、GPU 关键 step manifest
和 Markdown 报告，不加载 checkpoint，也不修改原始评估产物：

```bash
enactive tool run eval/analyze_closed_loop_failure_timeline.py -- \
  --eval-root <navbench-run> \
  --raw-root <exact-replay-raw-root> \
  --output-dir <analysis-output>
```

时间语义固定为：模型看到 observation `t`，输出 h16，client 执行前 h8，
observation `t+1` 是该动作的实际结果。GT reference 是诊断参考路线，持续偏离
标签不应表述为人工确认的唯一错误原因。模型轨迹使用 canonical
`x-forward/y-left`；UE observation/world 使用 `x-forward/y-right`，工具按
decision yaw 的 `AgentForward` 与 `-AgentRight` 将实际位移和 GT lookahead
统一投影回 canonical body frame 后再比较左右方向。

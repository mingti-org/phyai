# DAgger 路由与离线数据导出指南

SpaceMind 在推理运行时内置透明的 Teacher/Student 路由层（`src/runtime/router.py`），可在不侵入规划器与执行器主逻辑的前提下，按失败/停滞信号触发教师模型接管，并将完整路由元数据落盘，供后续 SFT / DAgger 训练直接导出。

## 1. DAgger 路由配置

示例配置见 `configs/dagger/student27b_teacher_flash.yaml`：

```yaml
mode: dagger_on_failure   # single | dagger_on_failure | dagger_probabilistic | shadow_label
student:
  model_id: Qwen3.8-27B
  urls:
    planner: http://127.0.0.1:18082/v1
    executor: http://127.0.0.1:18082/v1
teacher:
  model_id: Qwen3.8-Flash-Next-FP8
  urls:
    planner: http://127.0.0.1:18081/v1
    executor: http://127.0.0.1:18081/v1
intervention:
  roles: [planner, executor]
  on_invalid_json: true
  on_gate_refusal_streak: 2
  on_stall_cycles: 2
  on_monitor_stop: true
  probability: 0.0
```

在 `evals/run_mission.py` 中通过 `--dagger-config` 启用：

```bash
python evals/run_mission.py \
  --env libero --suite libero_10 --task 0 \
  --dagger-config configs/dagger/student27b_teacher_flash.yaml \
  --record-dir evals/runs/dagger-demo/task0
```

### 实时接管信号来源（`Mission.dagger_state()`）

- `on_invalid_json`：Student 输出无法解析为合法 JSON 时，当前调用立即回退 Teacher 重答；
- `gate_refusal_streak`：`Proposer` 连续被安全/几何 Gate 拒绝达到阈值时触发 Teacher；
- `stall_cycles`：`ExecutorLoop` 连续无有效运动停滞周期达到阈值时触发 Teacher；
- `monitor_stop`：`SceneMonitor` 发出 `stop` 告警后持久化至下一次 `replan()` 消费，确保重规划直接由 Teacher 接管。

## 2. 录制文件 `calls.jsonl` 路由字段

每次模型调用在写入 `calls.jsonl` 前即附带结构化 `routing` 字段：

```json
{
  "n": 2,
  "role": "executor",
  "ok": true,
  "routing": {
    "mode": "dagger_on_failure",
    "actor": "teacher",
    "intervened": true,
    "intervention_reason": "student_invalid_json",
    "call_id": 2
  }
}
```

- `routing.call_id` 与该行 `n` 严格一致；
- `QwenClient` 支持实例级 `recorder` 注入，避免多并发/测试间互相污染。

## 3. 导出训练数据（纯 Python，零训练框架依赖）

`training/data/export_messages.py` 仅使用 Python 标准库，将录制目录转换为框架无关的 OpenAI Multimodal Messages JSONL（可直接喂给 LLaMA-Factory / VERL / ms-swift 等框架）：

```bash
# 仅导出成功的 Teacher 接管样本（用于 DAgger SFT）
python -m training.data.export_messages \
  evals/runs/dagger-demo/task0 \
  evals/runs/dagger-demo/teacher_sft.jsonl \
  --roles planner executor \
  --actors teacher \
  --only-intervened
```

常用过滤参数：
- `--roles`：按角色过滤（如 `planner`、`executor`、`monitor`、`memory`）；
- `--actors`：按执行者过滤（`student` / `teacher`）；
- `--only-intervened`：仅保留触发接管的样本；
- `--include-errors`：默认只导出 `ok=true` 样本，加此参数可保留失败样本用于诊断或负样本构造。

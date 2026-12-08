# Enactive-Tiny

Enactive-Tiny 是确定性的 CPU 安装与接口 smoke family，不是用于真实训练、精度比较或部署的模型。它验证 Model/Data/Runtime 配置解析、init checkpoint 导出、`save_pretrained`/加载、标准 `forward()` 和统一 `get_action()` 合同能够在没有 GPU 与外部权重的环境中闭环运行。

## 定位与边界

Tiny 可以证明打包和公共 API 没有断裂，但不能证明真实 VLM、MoT attention、图像数据管线、GPU kernel 或导航/操作效果正确。真实能力必须使用对应 family 的 GPU smoke、golden 或 canary。

模型实现位于 `enactive/modeling/models/tiny/`，fixture 位于 `enactive/evaluation/diagnostics/fixtures/smoke/`；二者随 wheel 发布，不依赖 `tools/`、外部 checkpoint 或网络。

## 核心结构与数据流

- `understander` 是无参数的 `NullUnderstander`，不加载 VLM、processor 或视觉 backbone。
- `generator` 是 `TinyWaypointGenerator`，只有一个可训练标量 `gain`。
- generator 计算 `goal - state`，再沿 Horizon 线性插值得到 waypoint chunk。
- `forward()` 对预测与目标动作计算 MSE；`get_action()` 返回统一的 `action_pred`。
- init exporter 从 Data 合同接收 Horizon 并写入 checkpoint；Model YAML 不拥有 `action_horizon`。

## 配置与预设

| Model config | 结构与用途 |
|---|---|
| `enactive_tiny__smoke.yaml` | 唯一 Tiny 配置：选择 `model_type: tiny`、四维动作和仓库内 smoke checkpoint fixture；与 `smoke-tiny` Data/Runtime preset 组合，用于安装诊断和 CPU CI。 |

`smoke-tiny` 是兼容 alias，解析到 canonical Model preset `tiny-smoke`。

## 训练、推理与校验

标准安装检查使用：

```bash
enactive config validate --model smoke-tiny --data smoke-tiny --runtime smoke-tiny --strict-paths
enactive doctor smoke run --workspace /tmp/enactive-smoke
```

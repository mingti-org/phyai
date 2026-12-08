# 动作头

连续动作 Head 位于 generator 输出端；`understander` 使用 VLM 词表 head 预测动作 Token 后解码。`layerwise` 的两个生成核心还可以接入公共的辅助离散动作分类器。辅助分类器增加监督和诊断，不替代 canonical continuous action chunk。

## 当前 Head

| 名称 | Scope | 兼容模型 | 作用 |
|---|---|---|---|
| `continuous` | model | `layerwise`、`conditioned`、`generator`；`tiny` 用于 smoke | 使用模型家族原生 continuous action head |
| `autoregressive_tokens` | model | `understander` | VLM 预测动作 code，由动作分词器还原连续动作 |
| `discrete_classifier` | model | `layerwise` 的 `action_flow` / `video_action_flow` | 从 understander/generator feature 预测四类 Habitat next action |
| `rlt_actor_critic` | model | 带 `model.rlt` 的 `layerwise/action_flow` | 在 Stage 2 完整 Model 的 `model.rlt_head` 声明（Stage 1 预设不含该字段）；离线与在线 episode Stage 2 在冻结特征上预测动作块与各 Q 值 |

`continuous` 是 family 原生输出路径的 catalog 表示，不是共享的同一个 `nn.Module`。`discrete_classifier` 才是 `enactive/modeling/components/action_heads/` 中的公共可选模块。

## RLT Actor-Critic {#rlt-actor-critic}

Stage 1（`pi05-rlt` / `pi05-rlt-eager`）仅声明底座与 `model.rlt` 表征分支；Stage 2（`pi05-rlt-actor-critic` / `pi05-rlt-actor-critic-eager`）复用同一底座和 `model.rlt`，并增加同级 `model.rlt_head` 保存 Actor/Critic 的组件类型、版本及网络结构。Actor 可设隐藏层、输出激活和归一化标准差；Critic 可设隐藏层、Q 头数与输入投影。[Model 字段示例](../../configuration/yaml-models.md#rlt-head)

`enactive model components --kind action_head` 可发现其实现。若旧 Stage 1 checkpoint 曾记录 `rlt_head` 声明，Stage 1 仍不为其分配参数；现行 Stage 1 预设已移除该声明。离线 Runtime 选择 `rlt_head` 后，已有组件工厂把声明与输入维度、物理坐标绑定并构建网络。产物记录完整 Stage 2 Model，但权重仅属于这个头；`load_actor_critic_component` 重载的是组件，不能直接从图像提供 `/act` 服务；在线 episode 作业可通过 `training.component_init_dir` 校验并热启动这组 Actor 和 Critic 权重。[拟合与重载合同](../../training/rlt.md#offline-stage2-actor-critic)

在线 episode 作业通过 `model.config` 选择与离线拟合相同的完整 Stage 2 Model，经同一组件工厂构建头，再适配 RLinf 前向与更新接口。环境只提供输入与物理动作合同，算法不能覆盖网络结构。ManiSkill 的原生批量配方保留其匹配参考实现的构建与分组协议。[在线配置与迁移](../../training/rlt.md#episode-action-config)

## 离散分类器

![模型选择的隐藏特征进入线性分类器，分别产生辅助交叉熵损失与诊断输出。](../../assets/images/architecture/action-head-flow.png)

*离散分类器是辅助分支：它增加监督与诊断，不替代模型家族的连续动作输出。*

在 Model YAML 里设置 `model.discrete_action_classifier_enabled: true` 安装四分类头，在 Runtime YAML 里用`runtime.discrete_action_classifier_loss_weight` 选择辅助 CE 权重。训练把解析后的配置保存到 checkpoint 的`discrete_action_classifier`。`action_flow` 与 `video_action_flow` 使用同一套装配。训练和离线评估在构建数据管线时请求标签，支持该标签的适配器从原始相邻姿态生成 `discrete_action_target`。只有 batch 提供标签时才计算辅助 CE。全为 `ignore_index` 时 loss 为可求导的零。

CLI：

```bash
enactive model components --kind action_head --model-type layerwise
enactive model compose <layerwise-model> --action-head discrete-classifier
```

## 执行边界

离散分类器输出不是 simulator transport。在线 server 仍返回 canonical continuous action chunk；Habitat client 在本地完成轨迹重建和原生 `0/1/2/3` 执行。不得把分类 logits 直接当作 policy server 的第二套 action 协议。

## Owner

| 路径 | 职责 |
|---|---|
| `enactive/modeling/components/discrete_action_head.py` | config normalization、classifier、loss 和 prediction |
| `enactive/modeling/models/common/enactive_base.py` | capability gate、模块挂载和统一 config |
| `enactive/modeling/models/layerwise/action_flow/runtime.py` | action-flow feature 选择与输出接线 |
| `enactive/modeling/models/layerwise/video_action_flow/runtime.py` | video-action-flow feature 选择与输出接线 |
| `enactive/training/sft/model_wiring.py` | 训练配置投影到 checkpoint-local config，并安装公共分类器 |

评估不能只看 overall accuracy；同时检查 balanced accuracy、majority baseline、per-class precision/recall 和 confusion matrix，详见[训练诊断](../../training/diagnostics.md)。

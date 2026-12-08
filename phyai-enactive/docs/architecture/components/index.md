# 通用能力与组件

Enactive 把“框架角色”“模型家族”和“可组合能力”分开。`understander / generator` 是 Base 定义的顶层 stream；模型家族拥有主 forward、generator shape 和 checkpoint ABI；VLM backend、memory、state routing、辅助 head 与 tokenizer 才在 capability 允许的范围内接入。组合结果仍是普通的 `scripts/configs/models/*.yaml` 和 `scripts/configs/runtime/*.yaml`，不会产生第二套模型 DSL。

!!! note "ComponentSpec 不等于热插拔模块"
    Catalog 同时报告模型、family-owned generator 和可组合能力，目的是统一发现与解释。Generator 只能随 family 选择；VLM backend 和 memory 等条目才是 model capability 约束下的组合项。

## 主链

![ComponentSpec Catalog 经兼容性检查进入 Model 与 Runtime YAML，再依次进入 Trainer、Checkpoint 和 Inference。](../../assets/images/architecture/component-lifecycle.png)

*组件目录只负责发现和校验；组合结果仍沿统一 YAML、Trainer、Checkpoint 与 Inference 生命周期运行。*

| Owner | 负责什么 |
|---|---|
| `enactive/modeling/components/spec.py` | `ComponentSpec` 的稳定、可序列化合同 |
| `enactive/modeling/components/catalog.py` | 唯一组件发现入口；聚合 runtime registry 和模型 capability |
| `enactive/modeling/models/common/model_catalog.py` | 模型家族及其 `EnactiveStreamCapabilities` |
| `enactive/core/config/composition.py` | 解释现有 model YAML、校验兼容性、输出组合后的原生 YAML |
| `cli/commands/model.py` | `components / explain / compose / create` 用户入口 |

组件枚举不得下载权重或实例化大模型。runtime module 仍由各自组件目录拥有，catalog 只保存 metadata。

## 三种配置 Scope

`ComponentSpec.config_scope` 明确组件由哪一层配置，防止把训练选择写进模型结构。

| Scope | 组件 | 选择位置 | 能否由 `model compose` 改写 |
|---|---|---|---|
| `family` | generator | 模型家族和基础 model YAML | 只能验证当前 family 自己的 generator，不能跨 family 替换 |
| `model` | VLM backend、visual/geometry/cognitive memory、state input、action head | 完整 Model YAML 里的组件声明 | 依槽位支持情况而定；RLT 的延迟训练头在 `model.rlt_head` 声明 |
| `runtime` | action tokenizer | train runtime；训练后写入 checkpoint sidecar | 不可以 |

Generator 决定主要 forward 和 tensor shape，因此不是任意热插拔槽。要更换 action flow matching、conditioned DiT、Wan generator 或 video-action MoT，应选择对应架构组件；只有新 generator 合同无法由现有 family 表达时才新增模型。

## 当前能力目录

| Kind | 实现 | Scope | 兼容模型 |
|---|---|---|---|
| `vlm_backend` | `qwen3_vl`、`qwen3_5` | model | `layerwise`、`conditioned`、`understander` |
| `vlm_backend` | `paligemma`、`paligemma2`、`gemma3` | model | `layerwise`、`conditioned`、`understander` |
| `visual_memory` | `native`、`video_vit` | model | `layerwise` 两个生成核心；`video_action_flow` 的 `video_vit` 要求开启理解流 ViT；`understander` 也支持两种视觉策略 |
| `geometry_memory` | `none`、`vggt_omega`；`mock` 只用于集成测试 | model | 启用时要求 `layerwise` 的具体核心声明 geometry-memory capability；`none` 表示关闭 |
| `cognitive_map` | `none`、`slot_mlp` | model | 启用时要求 `layerwise` 的具体核心声明 cognitive-map capability；`none` 表示关闭 |
| `state_input` | `gen`、`und`、`both` | model | layerwise、conditioned；`understander` 只支持 `und` |
| `action_head` | family continuous head、`autoregressive_tokens`、可选 `discrete_classifier` | model | `autoregressive_tokens` 属于 `understander`；离散辅助头仅 `layerwise` 的两个生成核心 |
| `action_head` | `rlt_actor_critic` | model | 带 `model.rlt` 的 Stage 2 `layerwise/action_flow` 声明 `model.rlt_head`，供离线拟合与在线 episode 共用；不是完整 VLA 的替代品 |
| `action_tokenizer` | `nvidia`、`pi_fast` | runtime | layerwise、conditioned 的 tokenizer-aware prompt 路径及 `understander` 动作预测 |

真实列表以 CLI 输出为准：

```bash
enactive model components
enactive model components --model-type understander
enactive model components --scope model
enactive model components --scope runtime
```

每个条目都会报告 `kind / name / scope / status / compatible_model_modes / requires / provides / config_key / source`。其中 `compatible_model_modes` 只是既有 ComponentSpec metadata key；它描述组件可挂载的模型族，不是用户配置字段，也不参与 checkpoint 身份。[RLT Actor-Critic 头](action_heads.md#rlt-actor-critic) 的 `component_type` 与 `component_version` 在完整 Model 的 `rlt_head` 内；策略身份仍由 `model_type` 与生成核心决定。

## 解释现有模型

```bash
enactive model explain default
enactive model explain scripts/configs/models/enactive_layerwise__qwen3_vl_video_action_omni_2p2.yaml --json
```

该命令读取 model YAML，列出 family、understander stream 使用的 VLM backend、family-owned generator、memory、state input、action head 和 capability，不加载 checkpoint。Action Tokenizer 属于 runtime scope，因此不出现在只读取 model YAML 的 explanation 中；训练后应从 `action_tokenizer_config.json` 恢复。

## 组合 Model Scope

```bash
enactive model compose layerwise-qwen3-vl-action-native-gen \
  --vlm-backend qwen3_vl \
  --visual-memory video-vit \
  --geometry-memory none \
  --cognitive-map slot-mlp \
  --state-input gen \
  --action-head discrete-classifier \
  --set action_dim=32 \
  --output scripts/configs/models/enactive_layerwise__qwen3_vl_action_video_vit_gen_state_slot_mlp_cognitive_map_discrete_action_classifier.yaml
```

组合器先用 `compatible_model_modes` 和 `requires / provides` 拒绝不兼容选择，再修改原生 model YAML。写入 `scripts/configs/models/` 时还会校验 family 有限命名 grammar 及文件名与 YAML 内容的一致性；实验性自由文件名应输出到该标准目录之外。通过校验的文件可以直接交给统一 `config validate / train / eval / online server` 主链。

Runtime scope 使用 train runtime，而不是伪装成 model 字段：

```yaml
runtime:
  fast_tokenizer_type: pi_fast
  fast_bpe_dir: enactive/modeling/components/fast_tokenizer/bpe_assets_vln_h16_v1
```

## 组件边界

| 组件 | 负责 | 不负责 |
|---|---|---|
| [VLM 后端](./vlm.md) | 为支持该槽位的 understander stream 提供 processor、vision tower、decoder adapter 和 context builder | 定义 understander 这个架构角色、generator、action loss、训练数据 |
| [视觉记忆](../visual_memory.md) | VLM 视觉入口和跨帧融合策略 | geometry encoder、动作生成 |
| [几何记忆](../geometry_memory.md) | 历史 RGB 到 geometry tokens 的编码与投影 | visual-memory temporal attention |
| [Cognitive Map](./cognitive_map.md) | 因果历史 slot 到少量 map tokens | SLAM/world state、未来轨迹读取 |
| [状态输入](../state_input.md) | state 在 und/gen stream 的放置合同 | state normalization stats |
| [Action Heads](./action_heads.md) | 模型原生连续动作 head、自回归动作词表 head 与可选辅助离散头 | simulator 原生动作执行 |
| [动作分词器](./action_tokenizer.md) | 连续历史/未来轨迹到 VLM token；统一配置、factory 与 checkpoint 生命周期 | canonical action、normalization、continuous action target、generator horizon |

## 新增组件

只训练某个子图，不意味着要新增独立组件预设或策略 family。以 `rlt_actor_critic` 为例：Stage 2 完整 Model 持有版本化的 `rlt_head` 声明（与 Stage 1 底座和 `model.rlt` 对应），Catalog 供发现，既有组件工厂按绑定输入后的规格构建网络，离线 Runtime 通过共享 Trainer 只拟合该头，在线 episode 作业可复用同一 Model 并可选从离线组件热启动。不需要第二套注册表。

1. 在 `enactive/modeling/components/<kind>/` 实现 config normalization、runtime interface 和 factory/registry。
2. 在唯一 runtime registry 中声明名字；catalog 从该 registry 生成 `ComponentSpec`，不要维护第二张名字表。
3. 声明真实 `config_scope`、兼容 family、`requires / provides`、状态和 source。
4. model scope 组件接入 `compose_model_config()`；runtime scope 组件接入对应 runtime owner，不能写进 model YAML。
5. 增加 catalog 唯一性、factory 对齐、兼容性和轻量 runtime smoke。
6. 更新本章对应页面；只有新 model family 才在 `architecture/models/` 新增模型页。

`status=stable` 表示配置合同和主路径稳定，不等于所有组件组合都已证明任务指标提升。效果结论仍需固定 open-loop/closed-loop canary。

## 组合约束

组件选项不是无条件的笛卡尔积。模型家族、生成核心、VLM 视觉 host 和可选记忆共同决定可用组合；同一份组合校验服务于配置入口、模型构造和 Config Studio。没有实现的计算路径必须明确拒绝，不能保存一个启用字段后静默忽略。配置结构通过也不表示权重、数据、Prompt 或分布式训练合同已经检查。

| 选择 | 必须满足的条件 |
|---|---|
| TTT 生成器记忆 | 两种 layerwise 核心及五种 VLM；generator 使用 `full` attention；`action_flow` 可同时使用 RLT |
| RLT / representation tokens | `action_flow`，包括带 TTT 记忆的配置；其他核心或家族没有对应消费者 |
| latent action / action factorization | `video_action_flow`；不能放到 `action_flow` 或其他家族 |
| 几何或认知记忆 | 所选模型必须声明并实现相应 capability；`conditioned` 和 `generator` 不支持 |
| `joint_causal_replace` 视觉时序模式 | packed 和 sequence 视觉 host 均支持；替换模式占用空间注意力位置，不能同时选择 `before_spatial` |
| 物理视觉观测历史 | 核心和视觉 host 均支持 observation history；使用 `current_only`，采样可按时间或记录 |
| 离散辅助分类头 | 支持该 head 的核心、已安装的分类器和有效离散标签；仅打开 loss 权重不创建分类器 |

输入形状、checkpoint 权重和运行依赖由其 owner 在相应入口继续校验。SFT 训练前应把 Model、Data、Runtime 和所选 Accelerate 一起交给 `enactive config validate`；离线 Stage 2 检查同一完整 Model 与离线 Runtime，不附加 Data 或 Accelerate。静态校验之后可再作训练 dry run。

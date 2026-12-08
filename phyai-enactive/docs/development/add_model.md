# 新增模型

本文说明如何新增一个能被 `scripts/entrypoints/train/train_enactive.sh` / `scripts/entrypoints/train/train_enactive.py` 训练、能通过 model-owned exporter 准备初始化 checkpoint、能保存/加载 checkpoint 的 Enactive 模型。不要只新增一个 PyTorch module；它必须接入 config、registry、init exporter、trainer 和文档。

优先从可运行脚手架开始：

```bash
enactive model create foo
enactive model explain enactive_foo__base
```

脚手架生成 config/model/`ComponentSpec`/YAML/文档，并通过 `MODEL_CLASS` 约定自动发现。

## 目标边界

新增模型只负责模型内部结构：

- 如何初始化 understander（VLM 或等价理解流）。
- 是否有 generator、bridge 或其他生成侧子模块。
- `forward()` 如何计算训练 loss。
- 如何通过唯一公开 `get_action()` 支持推理；是否在内部拆成 condition/action 两步由模型自己决定。
- 模型 checkpoint 如何自动导出。

不要在模型里重新实现数据 builder、DataLoader、metadata、context mix 或 eval 入口。这些应该复用公共 pipeline。

## 目录结构

假设新增架构的 `model_type` 为 `foo`，目录建议：

```text
enactive/modeling/models/
  foo/
    __init__.py
    component_spec.py       # 可枚举 capability 和自动发现元数据
    config.py
    model.py
    init_export.py          # 模型本地 checkpoint 初始化
    generator_config.py     # 如果有独立 Generator
    generator.py            # 如果 generator 不复用已有实现
```

对应配置和文档：

```text
scripts/configs/models/enactive_foo__base.yaml
scripts/configs/runtime/smoke__cpu.yaml   # 复用已有训练策略，按实际目标选择
docs/architecture/models/enactive_foo.md
```

## 加载链路

新增模型必须接入这条链路：

```text
scripts/configs/models/enactive_foo__base.yaml
  -> enactive ckpt export-init ... --output output/policy-init-foo
  -> scripts/entrypoints/train/train_enactive.py --init output/policy-init-foo
  -> load_enactive_model()
  -> resolve_enactive_model_class()
  -> EnactiveFoo.from_pretrained()
  -> VLACoTrainer 调用 model.forward()
```

也就是说，新增模型不是只写 `model.py`。至少要同时完成：

- `enactive/modeling/models/foo/__init__.py`
- `enactive/modeling/models/foo/component_spec.py`
- `enactive/modeling/models/foo/config.py`
- `enactive/modeling/models/foo/model.py`
- `enactive/modeling/models/foo/init_export.py`
- `scripts/configs/models/enactive_foo__base.yaml`

## 写 Config

每个模型应该有自己的 config 类，继承 `EnactiveConfig`：

```python
from enactive.modeling.models.common.enactive_config import EnactiveConfig


class EnactiveFooConfig(EnactiveConfig):
    def __init__(
        self,
        foo_num_queries: int = 32,
        foo_use_cross_attention: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.foo_num_queries = int(foo_num_queries)
        self.foo_use_cross_attention = bool(foo_use_cross_attention)
```

规则：

- 公共模型字段继续放 `EnactiveConfig`，例如 `vlm_config`、`dit_config`、`dtype`、`inject_rel_pose_generator`。
- 子类字段放自己的 config，例如 `foo_num_queries`。
- 不要把 layerwise/conditioned/Foo 的私有字段塞回 `EnactiveConfig`。
- `config.json` 只保存模型结构和推理加载必须知道的字段，不保存数据路径、batch、loss 权重、norm stats。

## 写模型类

模型类必须继承 `EnactiveBase`：

```python
import torch
from transformers import BatchFeature

from enactive.modeling.models.common.enactive_base import EnactiveBase
from enactive.modeling.models.foo.config import EnactiveFooConfig


class EnactiveFoo(EnactiveBase):
    config_class = EnactiveFooConfig

    def __init__(self, config: EnactiveFooConfig):
        super().__init__(config)
        self.config = config

        target_dtype = config.dtype
        if isinstance(target_dtype, str) and target_dtype not in (None, "auto"):
            target_dtype = getattr(torch, target_dtype, torch.float32)
        if target_dtype is None or target_dtype == "auto":
            target_dtype = torch.float32

        self._init_understander(config, target_dtype)

        # 初始化你的 generator / bridge
        # self.generator = ...
        # self.bridge = ...

    def forward(self, input_ids, attention_mask, labels=None, **kwargs):
        ...

    # 仅当模型采用公共 condition/action 推理流程时实现：
    def build_understander_condition(self, input_ids, attention_mask, **kwargs):
        ...

    def generate_policy_action(self, understander_condition, action_input: BatchFeature = None, **kwargs):
        ...
```

训练只要求一个函数：

| 函数 | 何时使用 | 必须返回 |
|------|----------|----------|
| `forward()` | `VLACoTrainer` 训练时调用 | 至少包含 `loss`，并尽量包含可记录的子 loss |

推理实现二选一：

| 方式 | 适用模型 | 实现要求 |
|------|----------|----------|
| 继承公共 `get_action()` | layerwise/conditioned 这类显式复用 condition 的模型 | 实现 `build_understander_condition()` 和 `generate_policy_action()` |
| 覆盖 `get_action()` | generator 或其他内部流程不同的架构 | 直接返回至少包含 `action_pred` 的 dict |

`EnactiveBase` 已经提供：

- `_init_understander()`：统一初始化 HF VLM (`self.understander`) / processor (`self.understander_processor`)，并按 checkpoint 配置恢复已有 LoRA 结构。
- `configure_training(policy)`：layerwise/conditioned stream 的默认冻结、训练期 LoRA 和 gradient checkpointing 实现。
- `set_action_tokenizer()`：接入 FAST/action tokenizer。
- `_inject_history_action_tokens()`：推理时可复用 hist action token 注入。
- `get_action()`：可选的通用 end-to-end 推理骨架。
- `save_pretrained()`：保存可自包含恢复的模型、processor，并清理 norm stats。
- gradient checkpointing enable/disable。

模型还必须显式声明训练输入策略：`training_input_strategy="conditioned_vla"` 复用公共
understander/generator collator，或 `"model_ready"` 让模型的 runtime adapter 接管最终 tensor 合同。
processor、公共 action tokenizer、Conditioned bridge 等需求通过模型类 capability 声明；trainer 不按`model_type` 名字分支。raw sample 到模型 tensor 的转换放在 `enactive/modeling/models/<family>/runtime.py`，由`build_training_feature_adapter()` / `build_training_batch_adapter()` 薄 hook 暴露。

共享装配通过 `configure_action_data()` 设置数据动作合同，通过`configure_action_training()` 应用生成侧训练配置，并用 `validate_training_action_dim()`校验 checkpoint 动作宽度。`resolve_action_dim()` 必须读取本族的权威配置；公共基类只读取`config.action_dim`，嵌套配置由模型族覆盖，不搜索别名或猜测默认宽度。生成器配置镜像由模型族的 `_update_generator_config()` 同步，参数冻结由`_configure_action_modules()` 执行。layerwise 将这些操作分派给已选择的 execution core；
trainer、checkpoint 装配和公共基类不访问 `generator.flow_model` 或 bridge 私有结构。动作核心通过 `set_action_normalization()` 接收统计，通过 `action_normalization_bounds()`提供历史动作 token 所需的范围；没有该归一化能力时返回 `None`。共享参数默认值可经过没有 flow action core 的模型；显式修改 flow 专属选项时，`configure_action_training()` 会拒绝配置，避免无效选项被静默忽略。

`build_training_feature_adapter()` 可接收共享 builder 传入的 `checkpoint_metadata`，以及`sample_contract`、`norm_stats`、`policy_tokenizer_path` 和 prompt collator 选项。数据 owner 只声明真实的物理 `modalities`，例如相机顺序、state/action 维度与动作表示；模型 runtime 根据这些声明校验或构建自己的 `policy_input`，并固化到模型 checkpoint config。不要让 dataset 根据模型家族生成模型输入数学，也不要从数据集名称或文件路径猜输入合同。

模型只有真正实现训练和推理两端的连续动作前缀约束时，才声明`supports_action_prefix_conditioning=True`。训练端必须用逐 action timestep 保持干净前缀并从所有 action
loss mask 中排除；推理端必须在 family runtime 中把 physical prefix 编码到 checkpoint-normalized model
space，并在每个生成/denoise step 钳位。Runtime 正数 `rtc_training_max_delay_steps` 会由公共 validator检查该 capability；不支持的模型保持默认 `False`。

training-free RTC 是另一项能力，模型只有在同一个 `get_action()` 内能把 encoded prefix 当推理期 guidance target时，才声明 `supports_action_prefix_guidance=True`。它不读取 `runtime.rtc_training_max_delay_steps`，不要求 checkpoint学过 prefix，也不能恢复 client/server 旧接口里的 raw `previous_action_chunk` 或 `rtc_action_mask`。Client/Eval 只传
canonical `rtc_action_prefix` 与 `--rtc-strategy` 解析后的策略，handler 负责把 physical prefix 编码到模型空间。

## 前向接口合同（forward contract） {#forward-contract}

`scripts/entrypoints/train/train_enactive.py` 和 `VLACoTrainer` 只约定把 collator 产生的 batch 展开给`model.forward(**batch)`。字段集合由模型与所选 collator 的合同决定，不由 Trainer 写死。layerwise/conditioned当前使用的公共字段示例如下：

```python
def forward(
    self,
    input_ids,
    attention_mask,
    labels=None,
    prompt_input_ids=None,
    prompt_attention_mask=None,
    pixel_values=None,
    image_grid_thw=None,
    video_grid_thw=None,
    pixel_values_videos=None,
    generator_images=None,
    action_input=None,
    und_ar_mask=None,
    generator_prompt_only=False,
    infer_generate=False,
    compute_lm_loss=True,
    **kwargs,
):
    ...
```

新增模型不需要复刻 action-flow 的签名：可以显式声明自己消费的字段，也可以用 `**kwargs` 接收扩展字段。应该在 collator/model 接线测试中保证两端匹配，不要在 Trainer 里增加模型名分支。

输出建议：

```python
return {
    "loss": total_loss,
    "loss_action": action_loss,
    "loss_lm": lm_loss,
    # 可选：loss_vel_smooth / loss_endpoint / loss_heading / loss_yaw_range 等
}
```

所有模型必须返回总 `loss`。任意标量 `loss_*` 会被统一记录；只有 runtime 显式启用
action-loss 加权或 understander 梯度路由时，才额外要求 `loss_action`。模型专属辅助 loss 应先由模型纳入总 `loss`，Trainer 不按模型 family 重组这些项。

如果模型从 `action_input` 自行构造动作监督，即使没有文本 `labels` 也会返回 loss，可声明 `training_label_names = ()`，并让 `forward(return_loss=True, ...)` 使用默认 `True`。共享 Trainer 会据此进入标准验证 loss 路径；调用方显式设置的 `TrainingArguments.label_names`仍优先。文本 CE 的 token count 和充分统计继续由模型自己的标签掩码计算。

如果你的模型完全不支持某个 trainer 功能，比如 `generator_prompt_only` 或 `infer_generate`，应在 `forward()` 内显式忽略或报清楚的错误，不要静默产生错误训练。

## 推理 contract

`EnactiveBase.get_action()` 会先调用：

```python
condition_result = model.build_understander_condition(...)
```

它要求：

```python
{
    "understander_condition": tensor_or_none,
    "raw_text": "...",          # 可选
    "raw_texts": [...],         # 可选
    "matched_text": "...",      # 可选
    "matched_texts": [...],     # 可选
    "und_pad_mask": mask,       # 可选
}
```

随后调用：

```python
outputs = model.generate_policy_action(understander_condition=..., action_input=..., ...)
```

它要求：

```python
{
    "action_pred": actions[..., :4],
    "action_pred_full": actions,
}
```

`get_action()` 是所有模型唯一的公开动作入口。layerwise/conditioned 继承 `EnactiveBase.get_action()`，并在模型内部用 `build_understander_condition()` / `generate_policy_action()` 复用 condition；不需要这种内部拆分的模型直接覆盖同名 `get_action()`。调用方不判断、也不配置模型采用哪种内部流程。

### 闭环模型 runtime

闭环/在线推理通过 canonical HTTP server 调用 checkpoint 选出的模型 family，不注册第二套 policy 类：

- `EnactiveBase` 为声明 `config.policy_input` 的 VLM + continuous joint-action checkpoint 提供默认 runtime：
  checkpoint 声明视角数量/顺序、图像 resize/crop、state/model/action 维度和是否要求 normalization，公共实现统一组装 processor 输入、调用唯一 `get_action()` 并解码物理 action；这条路径不按 family、来源项目或
  benchmark 名称分支。
- 在 `enactive/modeling/models/<family>/runtime.py` 实现 family 专属的外部 observation 组装、模型推理和 action 解码。
- 只有 tokenizer、生成流程、归一化或动作表示无法由上述公共合同表达时才覆盖默认 hooks；不能因为新增一个
  checkpoint 来源就在 family runtime 复制默认实现。
- `model.py` 只暴露 `configure_policy_input_runtime`、`build_policy_inputs`、`infer_policy` 和 `decode_policy_actions` 薄 hooks。
- `enactive/runtime/inference/manipulation/handler.py` 只调用这些能力，不按 family、benchmark 或 simulator 分支。
- 外部 websocket/msgpack 等协议放在 `enactive/runtime/client/` 的无模型 bridge，先转换成 canonical observation。

不要创建 `enactive/runtime/inference/policies/`、模型专属 server 或 inference-side model registry。离线 demo/parity可以直接调用 `models/<family>/runtime.py`，闭环入口必须复用公共 server。

默认 runtime 的 `policy_input.image_resize_hw` 使用 `[height, width]`。`image_resize_mode` 缺省为 `stretch`，直接缩放到目标尺寸；设为 `pad` 时使用 PIL bilinear等比缩放，并居中填充黑边，再应用可选 `image_center_crop_hw`。该值随 `policy_input`保存到 checkpoint，训练物理样本 adapter 和在线输入必须复用`models/common/policy_runtime.py` 的 `prepare_policy_images` 与 `prepare_policy_state`。`state_dim` 声明真实观测宽度，`model_state_dim` 缺省等于它；只有合同显式要求时才补零，不得根据 `valid_action_dim` 推断 state 宽度。

## 注册模型

项目内扩展模型不需要修改 `enactive/modeling/models/common/registry.py`。在包的 `__init__.py` 导出：

```python
from enactive.modeling.models.foo.model import EnactiveFoo

MODEL_CLASS = EnactiveFoo
```

并在 `component_spec.py` 导出 `COMPONENT_SPEC`。`enactive model create foo` 已生成这两个合同，
registry 会按 `enactive.modeling.models.<model_type>` 自动发现，`enactive model components --kind model` 会枚举它。

如果新增的只是 understander、memory、state/action adapter 或 auxiliary head，不应创建新模型 family。先按[通用能力与组件](../architecture/components/index.md)接入现有 capability 和唯一 catalog。

`layerwise/conditioned/generator/understander` 四种内置架构的 target 和 capability 集中在`enactive/modeling/models/common/model_catalog.py`。只有要把新模型升级为内置稳定 family 时才修改该目录；运行时类必须复用目录中的 `EnactiveStreamCapabilities`，避免 CLI 和 forward 的支持矩阵漂移。

检查点保存时，exporter 生成的 config 必须写：

```json
"model_type": "foo"
```

checkpoint 的 `config.json` 与 Model YAML 共用 `model_type`。它既是缺失初始化 checkpoint 时的注册表选择器，也是 checkpoint 的 Hugging Face 标准身份。对[支持的旧身份](../architecture/models/index.md)运行 `enactive ckpt migrate-model-type <checkpoint>`。其他已退役身份需要重新导出 checkpoint。模型脚手架拒绝复用已退役的身份名称。`model_mode` 和 `architectures` 均不参与运行时分派。

新增公开 Model YAML 字段时，在训练解析器的 `ModelArguments` 声明类型、适用范围和帮助文字。
Config Studio 通过同一个 `model_yaml_fields()` 入口发现它，即使没有专门设计控件也会显示。模型的实际初始值从注册的配置类读取。组件独立构造嵌套映射时，在所属配置类的`model_yaml_defaults()` 中复用构造器已有的默认结构。核心选择会改变结构时，由`model_yaml_variants()` 声明选择条件。组件构造和表单由此共用同一份嵌套字段定义。组件构造器显式声明的可选字段可以直接从签名读取。组合时保留顶层选择器和其他 scope 的字段归属，例如 Conditioned 的 Cross-attention DiT 复用 `ConditionedGeneratorConfig` 的组件参数，核心由顶层 `conditioned_action_core` 决定。

`enactive/data/trajectory/studio/static/config-architecture.json` 用于给字段添加中文标签、分组、呈现条件和选项，并用 recipe 及 fragments 绘制结构图。描述中填写失效的字段路径或重新定义模型默认值会导致 schema 合同测试失败。所有模型共用 `config-graph.js`。由注册表驱动的控件应使用 `options_source`，不要将 model、generator、memory、backend 或 adapter 选项列表复制到描述文件中。Studio 会在现有的 schema 路由中解析它们，因此注册新组件即可自动更新可选项，无需修改 JavaScript。完整编辑与保存合同见 [Config Studio](../data/studio.md#config-studio)。

## 写 init exporter

`enactive ckpt export-init` 通过 `prepare_init_export_contract()` 获取模型专属参数，并调用已注册模型的 `export_init_checkpoint()` 写入完整策略。训练命令通过 `--init` 读取该目录。训练加载时如需覆盖
checkpoint config，实现 `prepare_training_load_config(..., action_horizon=...)`，不要在 trainer 添加 family分支。Data YAML 是训练 Horizon 的唯一输入；exporter 必须把收到的 `action_horizon` 写进 checkpoint。已有 checkpoint 与 Data 不一致时，默认实现会拒绝加载；只有能证明 Horizon 不改变参数 shape 的模型才能在该 model-owned hook 中同时 retarget top-level、generator config 和实例化前所需的全部派生字段。新增模型不需要修改 checkpoint 核心函数。

新增文件：

```text
enactive/modeling/models/foo/init_export.py
```

推荐接口：

```python
def build_foo_config_dict(
    *,
    vlm_config,
    vlm_path: str,
    prompt_path: str | None,
    torch_dtype,
    device: str,
) -> dict:
    return {
        "dtype": "bfloat16",
        "model_type": "foo",
        "prompt_path": prompt_path,
        "vlm_config": {...},
        "dit_config": {...},
        "foo_num_queries": 32,
    }


def export_foo_init(
    *,
    vlm_path: str,
    output_dir: str,
    prompt_path: str | None = None,
    torch_dtype=torch.bfloat16,
    device: str | None = None,
    verify: bool = False,
) -> str:
    ...
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    return str(output_dir)
```

参考：

- `enactive/modeling/models/layerwise/action_flow/init_export.py`
- `enactive/modeling/models/conditioned/init_export.py`
- `enactive/modeling/models/layerwise/video_action_flow/init_export.py`
- `enactive/modeling/models/generator/init_export.py`

模型类本身必须 override：

```python
class EnactiveFoo(EnactiveBase):
    @classmethod
    def export_init_checkpoint(cls, **kwargs) -> str:
        from enactive.modeling.models.foo.init_export import export_foo_init

        return export_foo_init(**kwargs)
```

## 接入 ensure

`enactive/core/checkpoint/ensure.py` 已通过唯一 registry 调用模型的 `export_init_checkpoint()`，新增 family 不增加分发分支。模型的 `prepare_init_export_contract()` 负责从已解析的 Model/Data 合同构建导出参数与验证参数；例如
Data 的 Horizon 由此固化为 checkpoint config。已有初始化目录复用统一校验、锁与等待合同。

模型专属构造逻辑放在 `enactive/modeling/models/<family>/init_export.py`。需要先导出子组件时，由同一模型 owner管理该步骤；通用 ensure 不读取训练数据、不处理 loss，也不按模型来源名选择流程。

## 写 model config YAML

新增：

```text
scripts/configs/models/enactive_foo__base.yaml
```

示例：

```yaml
model:
  model_type: foo
  trajectory_representation: step_delta
```

只放模型结构。初始权重由训练命令的 `--init` 指定，组件权重由 checkpoint 导出命令读取。不要放：

- 数据路径。
- `prompt_path`；输入 recipe 由 runtime 选择，最终有效值由训练写入 checkpoint。
- batch size。
- context mix。
- loss 权重。
- optimizer / scheduler。

这些属于 `scripts/configs/runtime/*.yaml` 或 `scripts/configs/data/*.yaml`。

如果新增模型复用 flow matching generator，优先复用 `enactive/modeling/models/common/flow_matching_config.py` 和 `enactive/modeling/models/common/flow_matching_loss.py`。layerwise action-flow 和 conditioned 当前都使用同一套 loss 口径：

```text
x_t = t * noise + (1 - t) * action
v = noise - action
action_hat = x_t - t * v_hat
```

新模型不应再复制一份 yaw weighting、timestep reweight、relative aux abs loss、endpoint/heading/yaw_range loss。

## Trainer 合同

主训练统一使用：

```text
enactive/training/sft/vla_trainer.py  # VLACoTrainer
```

所有模型直接复用 `VLACoTrainer`。batch 不同应新增或组合 collator；loss 不同应由模型在`forward()` 内形成总 `loss`。`model_wiring.py` 只把 runtime 训练字段投影为 `ModelTrainingPolicy`；模型的 `configure_training(policy)` 负责 stream 冻结、结构不变量和 gradient
checkpointing，具体组件负责自己的 LoRA target 与注入。标准 layerwise/conditioned 结构可继承 `EnactiveBase` 默认实现；含永久冻结 encoder/VAE 或不同 adapter 架构的模型应覆盖该方法并 fail-fast 校验不支持的组合。只有不再属于标准监督训练的独立任务（例如 RL runtime）才应建立独立训练循环，不能因为新增一个模型 family 就复制 Trainer。

## 训练入口

使用统一入口：

```bash
MODEL_CONFIG_FILE=scripts/configs/models/enactive_foo__base.yaml \
TRAIN_RUNTIME_CONFIG_FILE=scripts/configs/runtime/vla__summary_context.yaml \
DATASET_CONFIG_FILE=scripts/configs/data/gr00t__ce_r2r_rxr__h32.yaml \
./scripts/entrypoints/train/train_enactive.sh
```

`scripts/entrypoints/train/train_enactive.py` 会：

1. 读取 model config。
2. 训练前由用户显式运行 `ckpt export-init` 准备完整 init checkpoint；对于需要中间组件的模型，model-owned exporter 可以在这一步自动补齐缺失组件。
3. `load_enactive_model()` 从 registry 选择模型类。
4. 构建 VLA data / collator / metadata。
5. 使用 `VLACoTrainer` 训练。

## 新增 VLM Backend { #add-vlm-backend }

如果只是让 layerwise action-flow 支持一个新的 HuggingFace VLM，不要新增一套模型架构。应在 `enactive/modeling/components/vlm/` 下新增 backend adapter，并继续复用 `LayerwiseModel`、`LayerwiseFlowMatchingGenerator` 和统一训练入口。

同一 backend 也应接入 `video_action_flow`、conditioned 与 understander 所需的公共接口，不能按 preset 名称限制组合。视频动作核心通过原生 decoder 层取得 K/V；新增适配需验证原生视觉／位置／mask 的数值一致性、独立 Generator 尺寸、配置到初始化及保存恢复。Conditioned 的结构参数沿 `dit_config`／`bridge_config`／`num_latent_tokens` 进入同一 exporter，导入来源只决定权重初始化，不能代替结构配置。

Gemma3 走这条 backend 路径。DM0.5 的 prefix KV / action suffix 信息传递可以由现有 layerwise action-flow 表达，因此不新增 `dm05` 模型家族或 backend alias：Gemma3 能力注册为 `gemma3`，OpenDM 组合权重只在 `tools/opendm/` 做一次性 namespace 导入，最终 checkpoint 必须是 `model_type=layerwise` + `generator_core=action_flow`、`understander_backend=gemma3`。Gemma3 的普通 VLM text/vision attention 用 `vlm_config.attn_implementation` 的文本配置和 `operators.vision_attention`；action-flow suffix 用 `operators.mot_attention`，decoder/layout、activation 和 runtime precision 继续由各自配置 owner 管理。类似外部来源也只需组合已有 capability，不需要注册来源专属 recipe，也不需要把细节堆进 generator 的 if-else。这条规则适用于所有 `XXX-like`：它们是信息传递哲学，不是模型专属 contract 或来源 selector。若新来源的公共 forward/checkpoint 结构确实独立，应新增正式 family/capability；否则只扩展可复用 owner 和配置组合。

代码边界如下：

| 类 / 模块 | 职责 | 新增 VLM 时是否通常要改 |
|------|------|------|
| `VLMBackend` | VLM 后端主入口：HF class、加载、模型族 config 导出、processor 对齐、创建可选能力 adapter | 新增一个子类 |
| `UnderstanderRuntime` | 挂在 `model.understander_runtime` 上的非参数运行时：processor 对齐、visual-memory adapter、共享 und context 构造及 token 插入后的派生字段刷新 | 通常不改，新增 backend 后由 `VLMBackend` 创建 |
| `LayerAlignedDecoderAdapter` | 层对齐生成器读取 decoder layer 的通用模板，layerwise 是当前消费者之一 | 通常只写一个很薄的子类，声明 path / RoPE 函数 |
| `UnderstanderContextBuilder` | 把 HF 多模态输入转成共享 und `inputs_embeds`、`position_ids`、`und_pad_mask` | 多数 VLM 需要一个子类；单 image-placeholder VLM 优先继承 `ImagePlaceholderUndContextBuilder` |
| `VisualMemoryHost` | 当前 VLM 的 native / video_vit 视觉特征 hook | 需要一个子类；SigLIP/序列型 ViT 优先混入 `SequenceVideoVitMixin` |
| `NativeVisualMemoryAdapter` / `VideoVitVisualMemoryAdapter` | 通用 visual memory 策略 | 不改，除非新增一种通用 visual memory 类型 |

目录边界：

| 目录 / 文件 | 放什么 |
|------|------|
| `enactive/modeling/components/vlm/<backend>.py` | VLM 专有：HF class、processor 对齐、und builder、decoder adapter、vision tower hook |
| `enactive/modeling/components/vlm/names.py` 的 `UNDERSTANDER_BACKEND_SPECS` | backend 名称到 module/class/config marker 的唯一登记表；`base.py` 的 `_BACKEND_REGISTRY` 引用同一映射，layerwise/conditioned 导出、运行时加载和 `auto` 推断都从这里走 |
| `enactive/modeling/components/visual_memory/temporal_vit.py` | 跨 VLM 的 temporal attention primitive，不写具体 VLM forward |
| `enactive/modeling/components/visual_memory/sequence_video_vit.py` | sequence-shaped ViT 复用层，服务 SigLIP/CLIP/PaliGemma 这类 `[B*T, patches, dim]` 视觉塔 |

一个 backend 需要提供：

| 接口 | 作用 |
|------|------|
| `model_cls` / `processor_cls` | 选择 HuggingFace 模型和 processor 类 |
| `create_understander_runtime()` | 创建 `model.understander_runtime`；默认实现会包装 `create_und_context_builder()` |
| `create_und_context_builder()` | 把 input_ids / images / video memory 转成共享 und `inputs_embeds`、`position_ids`、`und_pad_mask`，通常只由 runtime 调用 |
| `create_layer_aligned_decoder_adapter()` | 暴露 decoder layers、RoPE、QKV、MLP、final norm，让 layerwise 的共享 prefix-KV/suffix-reader 主路径消费 backend 能力 |
| `get_layer_aligned_decoder_spec()` | 从 VLM text config 解析 hidden size、层数、head 数，提供中性的逐层形状合同；名称描述 backend API，不代表一个独立模型范式 |
| `prepare_processor_for_visual_memory()` | backend-specific processor 对齐能力；训练/eval/server 从 `model.prepare_understander_processor_for_visual_memory(...)` 进入，不直接调用 backend |
| `visual_memory_trainable_markers()` | backend-specific marker；Trainer 从 `model.understander_runtime.visual_memory_trainable_markers()` 进入 |
| `build_vlm_config_dict()` | 导出 layerwise/conditioned init config 时统一记录 HF model/processor/backend/dtype |
| `build_action_flow_config_dict()` | 现有 backend 方法：构造 `model_type=layerwise`、`generator_core=action_flow` 的配置；不声明新模型类型 |

新增 backend 可以直接 import transformers 中对应模型类；不要把 import fallback 和 processor/model class 选择复制到 layerwise/conditioned 初始化脚本里。新增完成后，只需要在 `names.py` 的 `UNDERSTANDER_BACKEND_SPECS` 增加一条 `module` / `class` / `config_markers`；公开 backend 选择只接受 registry 的正式名称，外部 HF `model_type` 差异通过 `config_markers` 识别，不增加运行时别名；layerwise 和 conditioned 的 auto-export 会复用同一个 backend。

最小 decoder adapter 形态应优先是声明式的：

```python
from transformers.models.foo.modeling_foo import apply_rotary_pos_emb

from enactive.modeling.components.vlm.backend import LayerAlignedDecoderAdapter


class FooDecoderAdapter(LayerAlignedDecoderAdapter):
    name = "foo"
    understander_model_paths = ("model.language_model", "language_model")
    q_norm_path = "self_attn.q_norm"       # 没有就不写
    k_norm_path = "self_attn.k_norm"       # 没有就不写
    attention_output_norm_path = None      # PaliGemma2 这类才需要改
    apply_rotary_pos_emb_fn = staticmethod(apply_rotary_pos_emb)
```

只有当该 VLM 的 q/k/v 不是常规 `layer.self_attn.{q,k,v}_proj`，或者 RoPE / norm 顺序特殊时，才 override `compute_qkv()` 等方法。不要把 Qwen/PaliGemma 里已经由父类覆盖的 decoder 流程复制到新 adapter。

单 image-placeholder VLM 的 und builder 也应该优先复用模板：

```python
from enactive.modeling.components.vlm import ImagePlaceholderUndContextBuilder


class FooUndContextBuilder(ImagePlaceholderUndContextBuilder):
    def embedding_input_ids(self, core_model, input_ids):
        # 仅在 image_token_id 不属于文本 vocab 时需要替换；否则可以不写这个类。
        return input_ids
```

如果该 VLM 的视觉塔输出是 `[B, patches, dim]` 这种 SigLIP/CLIP 序列形态，`video_vit` 也不要复制 PaliGemma 的实现，优先继承 `SequenceVideoVitMixin`，只实现找 vision tower 和投影：

```python
from enactive.modeling.components.visual_memory import SequenceVideoVitMixin, VisualMemoryHost


class FooVisualMemoryHost(SequenceVideoVitMixin, VisualMemoryHost):
    def set_visual_memory_config(self, visual_memory=None):
        self.visual_memory_config = normalize_visual_memory_config(visual_memory)
        self.configure_sequence_temporal_vit(self.visual_memory_config)

    def get_sequence_vision_tower(self, model):
        return model.model.vision_tower

    def project_sequence_vision_features(self, model, current_hidden):
        return model.model.multi_modal_projector(current_hidden)
```

配置层保持简单：

```yaml
model:
  model_type: layerwise
  generator_core: action_flow
  understander_backend: auto        # 通常可省略；不能自动推断时显式写 backend 名
  state_input_mode: gen
  visual_memory: {type: native}     # 或 video_vit
```

`visual_memory.type` 选择 `native` 或 `video_vit` 通用策略。各 backend 决定这两种策略如何落到具体 VLM。

新模型对外只暴露 `get_action(...)`。能复用公共 condition/action 流程时，继承`EnactiveBase.get_action()` 并实现 `build_understander_condition()` / `generate_policy_action()`；模型内部流程不同则直接覆盖同名 `get_action()`。不要为相同动作输出增加第二个 dispatch 方法，也不要让
eval/server 根据模型族分支。像 `supports_action_prefix_conditioning` / `supports_action_prefix_guidance`这样的 capability 只描述同一 `get_action()` 能否接受可选输入，不选择另一条动作路径。

## 最小验证

新增模型后至少跑：

```bash
enactive model explain enactive_foo__base
enactive config validate --model enactive_foo__base

uv run python -m py_compile \
  enactive/modeling/models/foo/config.py \
  enactive/modeling/models/foo/model.py \
  enactive/modeling/models/foo/init_export.py \
  scripts/entrypoints/train/train_enactive.py

uv run python scripts/entrypoints/train/train_enactive.py \
  --model_config_path scripts/configs/models/enactive_foo__base.yaml \
  --train_runtime_config_path scripts/configs/runtime/smoke__cpu.yaml \
  --vla_dataset_config_path scripts/configs/data/gr00t__ce_r2r__h32.yaml \
  --output_dir output/policy_foo_smoke
```

如果没有真实数据，至少验证：

- `export_foo_init()` 能生成 `config.json`、权重和 processor/tokenizer 文件。
- `load_enactive_model(path)` 能返回 `EnactiveFoo`。
- `model.save_pretrained()` 后还能 `from_pretrained()`。
- `model.get_action()` 的输入输出 shape 与 eval 期望一致。
- 若声明 action-prefix capability，覆盖 `D=0` 原路径、随机训练前缀 mask、checkpoint round-trip、归一化编码和
  每个推理 step 的硬钳位；若声明 `supports_action_prefix_guidance`，还要覆盖不带训练前缀 checkpoint 的
  training-free 推理路径。

## 文档

新增模型必须补：

- `docs/architecture/models/enactive_foo.md`：模型结构、attention/forward 路径、初始化来源。
- `docs/architecture/models/index.md`：加入模型索引。
- `docs/quickstart.md` 或模型文档：给最小训练命令。
- `docs/development/code_map.md`：如果新增了脚本或服务入口。

同一 family 页面还必须用 Markdown 表格逐项列出 `scripts/configs/models/enactive_foo__*.yaml` 的完整文件名，并解释每个配置的结构差异、用途和限制。不能只在命令示例中偶然提到文件名。公共文档 CI 会从当前 Model
YAML 集合动态检查 family 页面、模型索引和 MkDocs 导航；新增、删除或重命名配置时必须同步更新该表。

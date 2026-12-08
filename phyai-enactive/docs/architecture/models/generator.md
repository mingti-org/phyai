# Generator

`model_type=generator` 使用 `GeneratorModel` / `GeneratorConfig`，实现位于 `enactive/modeling/models/generator/`。当前 Wan 生成器复用 DreamZero 外部模型的结构与权重合同；14B、上游 5B recipe 和实验性 5B-small 共用同一模型类、训练主链与推理合同。结构差异由现有 `generator_init_config` 字段表达。组件 catalog 标识为 `wan_video_action`，嵌套生成组件类型为 `causal_video_action_generator`；checkpoint 保存来源中立的配置与组件标识。

## 定位与边界

未配置理解流时使用 `NullUnderstander`，组件标识为 `null_understander`。它返回空理解特征，不透传输入。模型配置、初始化导出和 checkpoint 使用同一组件标识。

Wan 动作/状态头使用单一 embodiment 类别。原生配置仅接受实际被消费的字段与 Transformers 序列化元数据；未使用的配置块（如 `qformer_cfg`、`vl_self_attention_cfg`）、已退役的 `max_num_embodiments` / `num_registers` 开关以及拼写错误的选项均会被拒绝。外部来源导入会在构造原生组件前剔除未使用的源字段；原生加载对这些字段不提供别名或静默回退。

`GeneratorModel` 直接拥有 `understander / generator`。其中 generator 是 Enactive 内部的 Wan 生成组件（实现类为 `CausalVideoActionGenerator`），接收统一的 `generator_images / instruction / action_input`，并在 Enactive 依赖栈内运行。数值 parity 的验收面是：相同 normalized input 产生逐 element 对齐的 action prediction；是否通过以对应 checkpoint 的实际报告为准。

当前 Wan generator 的 attention/encoder 实现固定使用 BF16。`GeneratorModel` 会在训练和服务入口校验 `compute_precision`，非 BF16 请求直接失败；不会把 FP32/FP16 名义配置静默 downcast 成 BF16。

Generator 的设备放置由正式训练/推理入口负责；未接入配置或调用链的单独 VRAM/offload wrapper 已删除。分布式训练的 CPU offload 仍属于公共 DeepSpeed/FSDP runtime 配置。

`WAMPolicy` 不属于模型合同，也没有独立实现。历史 preset、数据配置和 prompt 文件中的 `wam` 只是实验命名；checkpoint 和运行时始终以 `model_type=generator` 识别模型 family。

### 外部模型对应关系

只有将完整 **DreamZero-DROID** checkpoint 经离线转换器导入、保留动作/状态专家及其配套输入合同，才能称为 DreamZero-DROID 导入模型。14B Model YAML 可由 `enactive ckpt export-init` 配合 Wan 视频预训练权重准备初始化 checkpoint；该路径中的动作/状态专家随机初始化，所以同一个文件名不代表已经获得 DreamZero-DROID 策略权重。完整模型与组件来源的统一分类见[外部模型对应关系](index.md#external-model-correspondence)。

Wan2.2 的 5B 配置对齐上游训练 recipe，不能由此称为已发布的完整“DreamZero-5B”模型。Wan2.2-TI2V-5B 是其中的视频主干来源；`5B-small` 进一步修改文本与图像编码器，属于 Enactive 实验变体。

### 关键文件与代码边界

| 路径 | 职责 |
|---|---|
| `enactive/modeling/models/generator/config.py` | `GeneratorConfig` 与 family 配置 |
| `enactive/modeling/models/generator/model.py` | `GeneratorModel` 与训练 hook |
| `enactive/modeling/models/generator/init_export.py` | 所有尺寸变体的 init checkpoint 导出 |
| `enactive/modeling/models/generator/composition.py` | 编码器/VAE 接口与视频 patch 数推导、显式冲突检查 |
| `enactive/modeling/models/generator/input_normalizer.py` | raw/reference/Enactive batch normalization |
| `enactive/modeling/models/generator/runtime.py` | 模型加载、在线输入、推理与 action 解码 |
| `enactive/modeling/models/generator/` | generator 与内部 Wan 实现 |
| `scripts/configs/models/enactive_generator__wan2_1_i2v_14b_umt5_xxl_clip_vit_h_14_droid.yaml` | Wan2.1-I2V-14B + UMT5-xxl + CLIP ViT-H/14 结构配置 |
| `scripts/configs/models/enactive_generator__wan2_2_ti2v_5b_umt5_{xxl,large}_clip_vit_{h,l}_14_droid.yaml` | 上游 5B recipe 与实验性 5B-small 结构配置 |
| `scripts/configs/runtime/wam__droid{,_lora}.yaml` | full/LoRA 训练策略 |
| `scripts/configs/prompts/wam_cotrain.py` | embodiment prompt recipe |
| `tools/dreamzero/convert_checkpoint.py` | 可选的开源权重离线转换 |
| `tools/dreamzero/check_dreamzero_droid_parity.py` | 模型数值 parity |
| `tools/dreamzero/check_transform_parity.py` | 输入 normalization parity |

## 核心结构与数据流

```mermaid
flowchart TB
    policy[GeneratorModel] --> understander[Null Understander]
    policy --> generator[CausalVideoActionGenerator]
    generator --> text[UMT5 Text Encoder]
    generator --> image[CLIP Image Encoder]
    generator --> vae[Wan Video VAE]
    generator --> dit[CausalWanModel]
    generator --> scheduler[FlowMatchScheduler]
```

*外部 DreamZero 只作为结构与权重来源；运行时身份始终是 `model_type=generator`，14B/5B 复用同一个模型类。*

- `GeneratorModel` 继承 `EnactiveBase`，复用 gradient checkpointing、`save_pretrained`、action dimension 解析和 state-dict 迁移。
- `GeneratorConfig` 继承 `EnactiveConfig`，补充 `tokenizer_path` 和 `embodiment_tag`。
- `enactive ckpt export-init` 准备初始权重。自定义 UMT5、CLIP 权重分别通过 `--generator-text-encoder-path`、`--generator-image-encoder-path` 指定。训练从完整 checkpoint 加载，预检会核对其中的 Wan 组件和模型尺寸。
- 数据 builder、trainer、canonical server 和 client 不按 14B/5B 分支；切换变体只更换 model config。

### 编码器、注意力与联合前向

在线执行的 `infer_policy()` 与 Enactive 侧的外部模型对照工具都调用 `lazy_joint_video_action()`。该方法保留输入归一化、输出维度校验，以及可选的 `latent_video` 条件，再进入生成组件的同名实现。

图像编码器只构建 CLIP 视觉塔，`clip_arch: vit_h_14|vit_l_14` 分别选取 32/24 层模型的倒数第二层 Token；文本条件始终由独立的 UMT5 编码器产生。图像编码器不再携带 CLIP 文本塔、对比学习温度或文本分词器。视觉权重仍使用 `image_encoder.model.visual.*` 路径。外部 CLIP / DreamZero 权重导入只剔除该编码器的 `textual.*` 和 `log_scale`，其余缺失或多余权重均报错。旧 Enactive 完整 checkpoint 若含 `generator.image_encoder.model.log_scale`，必须先显式离线移除这个无计算用途的标量；分片 checkpoint 还需同步更新索引。运行时不会静默忽略旧权重。

Wan 的 BSHD attention 由 `generator/attention.py` 统一实现。显式 `backend` 优先于 `ATTENTION_BACKEND`，未指定时默认 `FA2`，可选 `torch`、`FA2`、`FA3`、`TE`。FlashAttention kernel 不适用时走 PyTorch SDPA，保留有效长度、局部窗口、缩放和右下对齐的 causal mask；变长 query 的 padding 输出为零。`TE` 需要已安装 Transformer Engine，其不支持的 mask/scale 参数使用同一 SDPA 路径。

### 模型变体与组件规格

| 变体 / CLI Model 主别名 | DiT 骨干 | VAE | 文本编码器 | 图像编码器 | 正式 Model 入口 / YAML |
|---|---|---|---|---|---|
| 14B 官方权重导入 · `dreamzero-droid` | Wan2.1-I2V-14B，dim 5120、40 层、40 heads | WanVideoVAE，z16 | UMT5-xxl | CLIP ViT-H/14 | `generator-wan2-1-i2v-14b-umt5-xxl-clip-vit-h-14-droid`<br>`enactive_generator__wan2_1_i2v_14b_umt5_xxl_clip_vit_h_14_droid.yaml` |
| 上游 5B 训练配方 · `dreamzero-5b-train` | Wan2.2-TI2V-5B，dim 3072、30 层、24 heads | WanVideoVAE38，z48 | UMT5-xxl | CLIP ViT-H/14 | `generator-wan2-2-ti2v-5b-umt5-xxl-clip-vit-h-14-droid`<br>`enactive_generator__wan2_2_ti2v_5b_umt5_xxl_clip_vit_h_14_droid.yaml` |
| 自有 5B-small · `wan-droid-5b-small` | 同上游 5B recipe | 同上游 5B recipe | UMT5-large | CLIP ViT-L/14 | `generator-wan2-2-ti2v-5b-umt5-large-clip-vit-l-14-droid`<br>`enactive_generator__wan2_2_ti2v_5b_umt5_large_clip_vit_l_14_droid.yaml` |

“5B”只表示可训练 DiT 主干的尺寸标签，不表示自包含 checkpoint 的总参数量。

#### 14B 基线

14B 变体使用 Wan2.1-I2V-14B、WanVideoVAE、UMT5-xxl 和 CLIP ViT-H/14。它是 Enactive generator 的原始 14B 路径，完整 DreamZero-DROID 导入后的 checkpoint 可用这条结构与开源 reference 做逐 element parity；Wan 先验初始化不构成该 parity。

#### 上游 5B recipe

5B 配置对齐上游 `wan_flow_matching_action_tf_wan22.yaml`：只替换 DiT 和 VAE，保留 UMT5-xxl 与 ViT-H/14，因此 DiT 的 `text_dim=4096`、`clip_dim=1280`，不需要新的模型类或 runtime。

5B 配置保留 14B 的 UMT5-xxl 与 CLIP ViT-H/14，只把 VAE 从 WanVideoVAE 换成 VAE38，并把 DiT 从 Wan2.1 14B 换成 Wan2.2-TI2V-5B；公共架构仍如上图。

官方 Wan2.2-TI2V-5B DiT 的结构为 `dim=3072`、`ffn_dim=14336`、`num_heads=24`、`num_layers=30`、`patch_size=(1,2,2)`、`in_dim=48`、`out_dim=48`。VAE38 的总压缩率为 `4x16x16`，latent `z_dim=48`。

| 部件 | 参数量 | 训练状态 |
|---|---:|---|
| DiT 骨干（CausalWanModel） | 约 5.6B | 可训练 |
| UMT5-xxl | 约 5.7B | 冻结 |
| CLIP ViT-H/14 视觉塔 | 632,076,800（约 0.632B） | 冻结；本实现不包含 CLIP 文本塔 |
| WanVideoVAE38 | 约 0.3-0.4B | 冻结 |

CLIP 参数数来自当前 `WanImageEncoder(clip_arch="vit_h_14")` 的 meta 构造计数。其余尺寸为主干量级，完整 checkpoint 参数量与磁盘占用应按实际导出产物统计，不能把单个 5B 标签当作整条策略的参数量。

5B 的主要收益是缩小可训练 DiT，从而降低优化器状态与激活显存；冻结编码器仍随自包含 checkpoint 保存。加载官方 DiT 权重时，`img_emb` 与 action/state heads 没有对应权重，保持随机初始化并由训练学习，其余 30 层 transformer 直接加载官方权重。

#### 5B-small（实验性）

5B-small 进一步把文本编码器换成 UMT5-large、图像编码器换成 ViT-L/14。它仍复用同一个 generator 架构，但不属于 reference-faithful 路径：

1. `WanImageEncoder` 通过 `clip_arch=vit_l_14` 选择 ViT-L/14；默认仍为 `vit_h_14`。
2. UMT5-large 的维度、FFN、head 和 layer 数由配置传入，不需要新的文本编码器实现。
3. DiT 的 `text_dim` 从 4096 变成 1024，`clip_dim` 从 1280 变成 1024，由所选编码器推导；导入视频先验时对应投影层重新初始化。
4. 正式初始化需要提供匹配的 UMT5-large 与 ViT-L/14 权重；缺失路径或权重不匹配会报错。显式 `generator_skip_weights: true` 仅供随机初始化的 shape smoke。

## 配置与预设

### 组件配置与自动初始化

`CausalVideoActionGeneratorConfig` 将四个组件作为可配置构造入口：

| 配置入口 | Generator owner |
|---|---|
| `diffusion_model_cfg` | `self.model` |
| `text_encoder_cfg` | `self.text_encoder` |
| `image_encoder_cfg` | `self.image_encoder` |
| `vae_cfg` | `self.vae` |

`enactive/modeling/models/generator/composition.py` 在权重分配前解析四个组件的张量接口。文本编码器的 `dim` 决定 DiT 的 `text_dim`，CLIP 架构决定 `clip_dim`；VAE 的 latent 宽度决定 `out_dim`，并结合 `concat_first_frame_latent` 决定 `in_dim`。启用首帧 latent 拼接时输入宽度为 `2 * z_dim + 4`，关闭时为 `z_dim`。因此可以在同一生成器中组合两种 VAE 与文本、图像编码器，不通过 DiT 的尺寸标签猜测 VAE 或先验来源。

`frame_seqlen` 由目标视频高度、宽度、VAE 空间压缩率和 DiT patch 大小共同推导；目标尺寸只需能被 VAE 空间步长整除。latent 边缘不足一个 patch 时先补齐，预测后裁回完整的原始 latent 尺寸，不丢弃边缘。保留输入原始尺寸时，由 `diffusion_model_cfg.frame_seqlen` 声明每帧的 token 数。指定目标尺寸时请省略该字段。Model YAML 也省略派生的 `in_dim`、`out_dim`、`text_dim`、`clip_dim`、`vae_cfg.z_dim`，以及组件内部重复的 `action_dim` 和 `num_frame_per_block`。导出时将这些值与固定的组件类型标签写入 checkpoint。加载时校验 checkpoint 内的已解析尺寸是否相符。14B 的目标画布为 `352 × 640`，每帧 880 个 token；两个 5B preset 为 `160 × 320`，每帧 50 个 token。

结构真源是 `scripts/configs/models/enactive_generator__*.yaml` 中的 `generator_init_config`。先用 `enactive ckpt export-init` 从本地 Wan 权重 bundle 制作完整策略，再通过 `--init` 启动训练。Horizon 只从所选 Data YAML 传给 exporter，并写进 checkpoint；Model template 不重复声明。该主路径完全位于 `enactive/modeling/models/generator/`，不依赖 `tools/dreamzero/`。

在 Model 根层的 `embodiment_tag` 选择机器人输入合同。导出器将其写入 checkpoint。Generator 的训练计算精度由 `runtime.compute_precision` 选择，目前要求 BF16。导出参数 dtype 由 `--dtype` 选择，并支持 Runtime 参数精度覆盖。Model template 省略 `embodiment_tag` 和 `compute_dtype`，已有 checkpoint 中的值仍可读取。

导出器按 DiT 类型选择默认先验。14B I2V 对应 `Wan-AI/Wan2.1-I2V-14B-480P`，5B TI2V 对应 `Wan-AI/Wan2.2-TI2V-5B`。VAE 先验单独按所选 VAE 解析。切换 VAE 或编码器后，视频先验导入只允许受影响的输入、输出、文本和图像投影整组重新初始化，DiT 主干其余参数必须严格匹配。新投影会随训练策略成为可训练参数并写入 checkpoint；非默认文本、图像编码器必须提供与自身结构匹配的先验，不能把默认编码器权重部分加载到新结构。这项初始化规则只适用于导入组件先验。恢复完整 Enactive checkpoint 时仍严格检查参数，缺失、额外或形状不匹配的权重都会报错，不下载来源权重修补，也不重新初始化缺失层。

初始化会把所选 `action_dim` 传到实际 Wan 动作编码／输出头；`diffusion_model_cfg.max_state_dim` 同时控制状态头与输入归一化的填充宽度，`diffusion_model_cfg.text_len` 同时控制文本截断／填充和 cross-attention cache 长度。已有 checkpoint 的动作维度必须与 Model 配置匹配，训练入口不会用 checkpoint 值静默覆盖请求。模板未知顶层字段会报错；参数存储由 Runtime 的 `parameter_precision` 和 `parameter_precision_overrides.generator` 控制，独立于 BF16 计算。tokenizer 从显式路径或模板路径归档，保存后使用 checkpoint 内相对路径。

需要单独构建 init 时也必须同时给 Model 和 Data，避免工具重新产生第二个 Horizon 真源：

```bash
.venv/bin/python -m enactive.modeling.models.generator.init_export \
  --model-config scripts/configs/models/enactive_generator__wan2_1_i2v_14b_umt5_xxl_clip_vit_h_14_droid.yaml \
  --data-config scripts/configs/data/gr00t__droid__h24.yaml \
  --out-dir output/policy-generator-droid
```

模型与数据保持解耦。三个变体复用 `gr00t__droid__h24.yaml` 和相同的训练样本合同。目标视频分辨率由模型侧 `generator_cfg.config.target_video_height/width` 声明，generator 在进入 VAE 前统一 resize；切换尺寸不修改数据 builder。

开源 14B 权重也可以离线转换：

```bash
DREAMZERO_MODELS=/path/to/models uv run python -u tools/dreamzero/convert_checkpoint.py \
  --model-path ${DREAMZERO_MODELS}/DreamZero-DROID \
  --out-dir output/policy-generator-droid \
  --dtype bfloat16
```

转换后的 checkpoint 包含 `config.json`、分片 safetensors 和 tokenizer 资产。加载只依赖 checkpoint-local 文件，不需要继续设置 `$DREAMZERO_MODELS`：

```python
model = GeneratorModel.from_pretrained("output/policy-generator-droid")
```

### Prompt 体系

Generator 架构的 prompt 与 layerwise action-flow/conditioned 一样，由外部 recipe 文件管理。`scripts/configs/prompts/wam_cotrain.py` 包含：

- `PROMPT_SERIALIZATION="raw_text"`、`SYSTEM_PROMPT=None` 和 `USER_CONTENT_LAYOUT`；
- 六种 embodiment 的 `EMBODIMENT_TEMPLATES`；
- 从公共 formatter context 读取 embodiment 的 `format_user_text(...)`；
- classifier-free guidance 使用的 `NEGATIVE_PROMPT`。

`GeneratorInputNormalizer` 通过公共 `PromptAdapter.render_sample()` 渲染 recipe。embodiment 到 generator ID 的映射属于模型边界；tokenizer 由 `GeneratorConfig.tokenizer_path` 决定，prompt 文件只管理文本。

在线运行时使用公共 checkpoint prompt 解析入口：checkpoint 声明的相对文件名优先从 checkpoint 目录解析，随后查找声明的仓库 recipe。显式路径与 `ENACTIVE_SIM_PROMPT_PATH` 必须指向现有文件，并在模型初始化前验证。

## 训练、推理与校验

### 训练方式

训练通过 `runtime.train_architecture` 选择 `full` 或 `lora`。`GeneratorModel.configure_training()` 将该策略应用到 Generator，按需注入 Wan LoRA，并始终冻结 text encoder、image encoder 和 VAE。初始化导出保存未注入 LoRA 的完整底座。

`runtime.use_gradient_checkpointing` 与 `runtime.gradient_checkpointing_generator` 同时开启才启用 Generator 梯度检查点。Model 模板省略这项训练策略。组件仍可通过 `tune_diffusion_model` 和 `tune_projector` 选择可训练子模块，通过 LoRA 和噪声字段选择适配器结构及扩散行为。

| 模式 | 行为 | 适用场景 |
|---|---|---|
| `full` | 微调整个 DiT，依赖多卡 ZeRO-2 分片优化器状态 | 完整训练 |
| `lora` | 冻结 base DiT，训练 LoRA、action/state heads，以及 `prior_initialized_modules` 记录的适配投影和新增专家 | 单卡或低显存训练 |

LoRA 架构和新初始化模块名单会写入 checkpoint-local config，新增模块通过 `modules_to_save` 训练和保存。resume 必须在加载权重前重建同样的 wrapper，不能静默按 full 模式恢复。

5B recipe 全量训练：

```bash
DREAMZERO_MODELS=/path/to/models bash tools/dreamzero/download_dreamzero_weights.sh
export GENERATOR_MODELS=/path/to/models

uv run python -m cli train --init "$INIT_CHECKPOINT" \
  --model dreamzero-5b-train --data droid-h24 --runtime wam-droid \
  --gpu-profile safe --print-cmd
```

5B recipe 单卡 LoRA：

```bash
uv run python -m cli train --init "$INIT_CHECKPOINT" \
  --model dreamzero-5b-train --data droid-h24 --runtime wam-droid-lora --gpus 1
```

训练 5B-small 时使用 `--model wan-droid-5b-small`，`--init` 指向与精简编码器匹配的 checkpoint。Data 和 Runtime 复用上例的 DROID 配置。无权重 shape smoke 可以临时设置 `generator_skip_weights: true`，不能据此判断正式训练效果。

### 推理

Generator 与其他架构共用 canonical HTTP server；离线 smoke 也通过同一 server/client 合同，不提供绕过 registry、runtime precision 和 wire adapter 的 family 专属加载 API。

公共 handler 只调用模型的 `configure_policy_input_runtime`、`build_policy_inputs`、`infer_policy` 和 `decode_policy_actions` hooks。DROID/OpenPI websocket 由 `enactive.runtime.client.openpi` 做无模型协议转换；`enactive/runtime/inference/` 不维护生成器架构专属 policy wrapper 或注册表。

### 数值与输入对齐验证（Parity）

14B reference 数值 parity：

```bash
DREAMZERO_DISABLE_COMPILE=1 uv run python -u tools/dreamzero/check_dreamzero_droid_parity.py \
  --ref-dir outputs/dreamzero_compare/scratch/reference_nocompile \
  --model-path output/policy-generator-droid \
  --out-dir outputs/dreamzero_compare/scratch/verify \
  --dtype bfloat16 --threshold 1e-3
```

Transform parity：

```bash
uv run python -u tools/dreamzero/check_transform_parity.py \
  --ref-dir outputs/dreamzero_compare/scratch/reference_nocompile \
  --prompt-path scripts/configs/prompts/wam_cotrain.py \
  --tokenizer-path ${DREAMZERO_MODELS}/Wan2.1-I2V-14B-480P/google/umt5-xxl \
  --embodiment oxe_droid
```

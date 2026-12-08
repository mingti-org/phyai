"""
检查 VLA DataLoader + Collator 输出的 batch 质量（padding / label / prompt masking）。
运行: cd <repo> && uv run python tools/debug/check_data_collator_batch.py
"""

import os
import sys
import torch
import logging
from pathlib import Path
from torch.utils.data import DataLoader
from transformers import AutoProcessor

REPO_ROOT = Path(__file__).resolve().parents[2]

# 添加项目路径
sys.path.append(os.getcwd())

try:
    from enactive.training.sft.vla_collator import VLACoTrainDataCollator
    from enactive.data.trajectory.map.dataset import LeRobotSingleDataset
    from enactive.data.trajectory.map.embodiment_tags import EmbodimentTag
    from enactive.data.trajectory.profiles import get_profile_implementation
except ImportError as e:
    print(f"❌ 导入失败: {e}")
    print("请确保在 Enactive 项目根目录下运行此脚本。")
    sys.exit(1)

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("check_data")

# ================= 配置参数 =================
MODEL_PATH = os.environ.get("ENACTIVE_COLLATOR_MODEL_PATH", "")
VLA_DATASET_PATH = os.environ.get("ENACTIVE_COLLATOR_DATASET_PATH", "")
PROMPT_PATH = "scripts/configs/prompts/cot_4img.py"
VLA_DATA_CONFIG_NAME = "enactive_n1"

# 内存/步长配置
UNDERSTANDER_MEMORY_SIZE = 2
MEMORY_SIZE = 8
MEMORY_STEP = 1  # 假设值，请根据实际情况调整
GOAL_STEP = 1    # 假设值
TORCH_DTYPE = torch.bfloat16
# ==========================================================

def check_batch(batch, processor):
    print("\n" + "="*20 + " BATCH CHECK " + "="*20)
    
    if 'input_ids' not in batch:
        print("❌ Batch 中缺少 'input_ids'，Collator 可能未正确执行 VLM 逻辑。")
        return

    input_ids = batch['input_ids']
    labels = batch['labels']
    attention_mask = batch['attention_mask']
    
    batch_size = input_ids.shape[0]
    print(f"📊 Batch Size: {batch_size}")
    print(f"📊 Tensor Shape: {input_ids.shape}")

    tokenizer = processor.tokenizer
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    pad_token_id = tokenizer.pad_token_id

    for i in range(batch_size):
        print(f"\n--- Sample {i} ---")
        ids = input_ids[i]
        lbl = labels[i]
        mask = attention_mask[i]
        
        # 1. 长度检查
        valid_len = mask.sum().item()
        total_len = len(ids)
        print(f"Length: Valid={valid_len} / Total={total_len}")
        
        # 2. Padding 位置检查
        if valid_len < total_len:
            # 检查有效长度之后是否全是 Pad
            padding_part = ids[valid_len:]
            is_pad_correct = torch.all(padding_part == pad_token_id).item()
            if is_pad_correct:
                print("✅ Padding Check: Right Padding Correct (Pads at the end)")
            else:
                print(f"❌ Padding Check: FAILED! Found non-pad tokens in padding area: {padding_part}")
        else:
            print("ℹ️  Padding Check: Full length sample (No padding needed)")

        # 3. Label 结尾检查 (<|im_end|>)
        # 过滤掉 -100 的 Label
        valid_label_ids = lbl[lbl != -100]
        
        if len(valid_label_ids) > 0:
            last_token = valid_label_ids[-1].item()
            decoded_last = tokenizer.decode([last_token])
            
            if last_token == im_end_id:
                print(f"✅ Label End: Ends with <|im_end|> ({last_token})")
            else:
                print(f"❌ Label End: Ends with {last_token} ('{decoded_last}'). Expected <|im_end|> ({im_end_id})")
                
            # 打印最后几个 Label 解码内容
            decoded_label_tail = tokenizer.decode(valid_label_ids[-20:], skip_special_tokens=False)
            print(f"📝 Label Tail (last 20 tokens): ...{decoded_label_tail!r}")
        else:
            print("❌ Label Check: No valid labels found (All -100)!")

        # 4. Prompt Masking 检查
        # 找到 Label 中第一个非 -100 的位置
        if (lbl != -100).any():
            first_valid_idx = (lbl != -100).nonzero(as_tuple=True)[0][0].item()
            print(f"ℹ️  First Valid Label Index: {first_valid_idx}")
            
            # 检查 Input 对应位置的内容
            input_at_start = ids[first_valid_idx:first_valid_idx+5]
            decoded_start = tokenizer.decode(input_at_start)
            print(f"📝 Input at Label Start: {decoded_start!r}")
            
            # 简单验证：Prompt 部分对应的 Label 应该是 -100
            if torch.all(lbl[:first_valid_idx] == -100):
                print(f"✅ Prompt Masking: All {first_valid_idx} tokens before valid label are -100.")
            else:
                print("❌ Prompt Masking: Found valid labels in prompt area!")
        else:
            print("❌ Prompt Masking: Cannot check (No valid labels)")


def main():
    if not MODEL_PATH:
        raise SystemExit("Set ENACTIVE_COLLATOR_MODEL_PATH to the model/checkpoint directory.")
    if not VLA_DATASET_PATH:
        raise SystemExit("Set ENACTIVE_COLLATOR_DATASET_PATH to the LeRobot dataset root.")
    logger.info(f"Loading Processor: {MODEL_PATH}")
    processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
    
    # -------------------------------------------------------------
    # 1. 加载数据配置 (参考你的代码片段)
    # -------------------------------------------------------------
    logger.info("Preparing VLA Config & Dataset...")
    vla_config_cls = get_profile_implementation(VLA_DATA_CONFIG_NAME, provider="canonical_map")
    vla_data_config = vla_config_cls()
    
    total_memory_size = MEMORY_SIZE + UNDERSTANDER_MEMORY_SIZE * 1

    vla_data_config.set_metadata({
        "memory_size": total_memory_size,
        "understander_memory_size": UNDERSTANDER_MEMORY_SIZE,
        "generator_memory_size": MEMORY_SIZE,
        "memory_step": MEMORY_STEP,
        "understander_goal_step": GOAL_STEP,
        "image_size": 224, # 保持和原代码一致，后续训练建议改大
    })

    # -------------------------------------------------------------
    # 2. 创建数据集
    # -------------------------------------------------------------
    vla_dataset = LeRobotSingleDataset(
        dataset_path=VLA_DATASET_PATH,
        modality_configs=vla_data_config.modality_configs,
        embodiment_tag=EmbodimentTag.DRONE,
        video_backend="decord",
        transforms=vla_data_config.transforms,
    )
    metadata = vla_dataset.metadata
    vla_dataset.transforms.set_metadata(metadata)
    logger.info(f"✓ VLA Dataset loaded: {len(vla_dataset)} samples")

    # -------------------------------------------------------------
    # 3. 创建 Collator & DataLoader
    # -------------------------------------------------------------
    vla_collator = VLACoTrainDataCollator(
        processor,
        target_dtype=TORCH_DTYPE,
        use_explicit_coords=True, # 开启 SFT 逻辑
        prompt_path=PROMPT_PATH
    )

    # batch_size=2 以测试 Padding 效果 (如果只有一个样本 Padding 无法体现差异)
    test_batch_size = 2 if len(vla_dataset) >= 2 else 1
    
    vla_dataloader = DataLoader(
        vla_dataset,
        batch_size=test_batch_size, 
        shuffle=True, # Shuffle 一下拿不同的样本
        collate_fn=vla_collator,
        num_workers=0,
    )

    logger.info(f"✓ DataLoader created (Batch Size: {test_batch_size})")

    # -------------------------------------------------------------
    # 4. 获取 Batch 并检查
    # -------------------------------------------------------------
    logger.info("Fetching a batch...")
    try:
        batch = next(iter(vla_dataloader))
        check_batch(batch, processor)
        
    except Exception as e:
        logger.error(f"❌ Error during batch processing: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

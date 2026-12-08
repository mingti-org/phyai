"""
对比原始 Qwen3-VL-2B-Instruct 和 fine-tuned checkpoint 的 image K/V 同质化程度。
运行: cd <repo> && CUDA_VISIBLE_DEVICES=0 uv run python tools/model_interpretability/enactive_diagnose_image_kv_base_model.py \
  --base-model <qwen3-vl-path> --enactive-checkpoint <checkpoint-dir>
"""
import argparse
import os
import sys
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

DEVICE = "cuda:0"
IMAGE_TOKEN_ID = 151655
TARGET_LAYERS = [0, 6, 13, 20, 27]


def pairwise_cos(t):
    t = t.float()
    N = t.shape[0]
    if N <= 1:
        return 1.0
    if N <= 500:
        cm = F.cosine_similarity(t.unsqueeze(0), t.unsqueeze(1), dim=-1)
        return cm[~torch.eye(N, dtype=bool, device=t.device)].mean().item()
    idx = torch.randint(0, N, (500, 2), device=t.device)
    return F.cosine_similarity(t[idx[:, 0]], t[idx[:, 1]], dim=-1).mean().item()


def make_test_images():
    np.random.seed(42)
    img1 = np.random.randint(50, 200, (224, 224, 3), dtype=np.uint8)
    img1[:112, :, 0] = 180
    img2 = np.random.randint(50, 200, (224, 224, 3), dtype=np.uint8)
    img2[:, :112, 2] = 180
    return Image.fromarray(img1), Image.fromarray(img2)


@torch.no_grad()
def analyze_kv(qwen3vl_model, processor, img1, img2, label, device: str):
    """
    给定一个 Qwen3VLForConditionalGeneration 模型，
    跑 forward 获取 hidden_states，然后对每个目标层手动算 K/V 的 image pairwise cos。
    """
    print(f"\n{'=' * 70}")
    print(f"  {label}")
    print(f"{'=' * 70}")

    # model.model = Qwen3VLModel, model.model.language_model = Qwen3VLTextModel
    lm = qwen3vl_model.model.language_model

    messages = [{"role": "user", "content": [
        {"type": "image", "image": img1},
        {"type": "image", "image": img2},
        {"type": "text", "text": "Describe what you see."},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[img1, img2], return_tensors="pt", padding=True)
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

    input_ids = inputs["input_ids"]

    # Forward with hidden states
    out = qwen3vl_model(**inputs, output_hidden_states=True, return_dict=True)
    hs = out.hidden_states  # (n_layers+1,) each [B, seq, hidden]
    print(f"  layers={len(hs)-1}, seq={hs[0].shape[1]}")

    # Find image positions
    img_pos = (input_ids.squeeze(0) == IMAGE_TOKEN_ID).nonzero(as_tuple=True)[0]
    txt_pos = (input_ids.squeeze(0) != IMAGE_TOKEN_ID).nonzero(as_tuple=True)[0]
    print(f"  image_tokens={img_pos.shape[0]}, text_tokens={txt_pos.shape[0]}")

    results = {}
    for li in TARGET_LAYERS:
        if li >= len(lm.layers):
            continue
        layer = lm.layers[li]
        h = hs[li]  # hidden state entering layer li
        h_norm = layer.input_layernorm(h)

        k = layer.self_attn.k_proj(h_norm).squeeze(0)  # [seq, kv_dim]
        v = layer.self_attn.v_proj(h_norm).squeeze(0)

        # Average across kv heads for simplicity
        head_dim = layer.self_attn.head_dim
        num_kv = layer.self_attn.config.num_key_value_heads
        k = k.view(-1, num_kv, head_dim).mean(dim=1)
        v = v.view(-1, num_kv, head_dim).mean(dim=1)

        ki = pairwise_cos(k[img_pos])
        vi = pairwise_cos(v[img_pos])
        kt = pairwise_cos(k[txt_pos[:50]])
        vt = pairwise_cos(v[txt_pos[:50]])

        print(f"  L{li:>2}: K_img={ki:.4f}  V_img={vi:.4f}  K_txt={kt:.4f}  V_txt={vt:.4f}")

        if li == 0:
            k_full = layer.self_attn.k_proj(h_norm).squeeze(0).view(-1, num_kv, head_dim)
            for hh in [0, num_kv//2, num_kv-1]:
                c = pairwise_cos(k_full[img_pos, hh, :])
                print(f"       head {hh}: K_img cos={c:.4f}")

        results[li] = {"K_img": ki, "V_img": vi, "K_txt": kt, "V_txt": vt}

    del out, hs
    return results


@torch.no_grad()
def main():
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True, help="Qwen3-VL base model path")
    parser.add_argument("--full-sft-model", default="", help="Optional full SFT Qwen3-VL model path")
    parser.add_argument("--enactive-checkpoint", default="", help="Optional Enactive checkpoint path")
    parser.add_argument("--device", default=DEVICE)
    args = parser.parse_args()
    device = args.device

    img1, img2 = make_test_images()
    processor = AutoProcessor.from_pretrained(args.base_model)

    # 1. Pretrained base
    print("Loading pretrained Qwen3-VL-2B-Instruct...")
    base = Qwen3VLForConditionalGeneration.from_pretrained(args.base_model, torch_dtype=torch.bfloat16).to(device).eval()
    base_r = analyze_kv(base, processor, img1, img2, "Qwen3-VL-2B-Instruct (pretrained)", device)
    del base
    torch.cuda.empty_cache()

    all_results = [
        ("Pretrained", base_r),
    ]
    if args.full_sft_model:
        print("\nLoading full SFT Qwen3-VL...")
        sft = Qwen3VLForConditionalGeneration.from_pretrained(args.full_sft_model, torch_dtype=torch.bfloat16).to(device).eval()
        sft_r = analyze_kv(sft, processor, img1, img2, "Full SFT Qwen3-VL", device)
        del sft
        torch.cuda.empty_cache()
        all_results.append(("Full SFT", sft_r))

    if args.enactive_checkpoint:
        print("\nLoading layerwise action-flow fine-tuned checkpoint...")
        from enactive.modeling.models.common.registry import load_enactive_model
        enactive = load_enactive_model(args.enactive_checkpoint, torch_dtype=torch.bfloat16)
        enactive.to(device).eval()
        ft_vlm = enactive.understander
        ft_r = analyze_kv(ft_vlm, processor, img1, img2, "layerwise action-flow checkpoint (VLM)", device)
        del enactive
        torch.cuda.empty_cache()
        all_results.append(("layerwise action-flow", ft_r))

    # Comparison table
    for metric in ["K_img", "V_img"]:
        print(f"\n{'=' * 70}")
        print(f"COMPARISON: Image {metric} pairwise cosine (higher = more homogeneous)")
        print(f"{'=' * 70}")
        header = f"  {'Layer':>5} |"
        for name, _ in all_results:
            header += f" {name:>12}"
        print(header)
        print(f"  {'-'*5}-+-" + "-".join(["-"*12]*len(all_results)))
        for li in TARGET_LAYERS:
            row = f"  {li:>5} |"
            for name, r in all_results:
                if li in r:
                    row += f" {r[li][metric]:>12.4f}"
                else:
                    row += f" {'N/A':>12}"
            print(row)

    print("\n  结论:")
    print("  - Pretrained vs Full SFT: VLM-only SFT 是否引入 V 坍缩？")
    print("  - Full SFT vs layerwise action-flow: MoT cross-path attention 的 action_loss 是否额外加剧？")


if __name__ == "__main__":
    main()

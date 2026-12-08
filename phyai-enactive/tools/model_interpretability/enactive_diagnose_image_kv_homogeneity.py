"""
诊断 image token K/V 同质化根因：逐层检查 ViT→DeepStack→understanding cache 链路中 image embedding 多样性。
运行: cd <repo> && CUDA_VISIBLE_DEVICES=1 uv run python tools/model_interpretability/enactive_diagnose_image_kv_homogeneity.py --checkpoint <checkpoint-dir>
"""
import os
import sys
import torch
import torch.nn.functional as F

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

DEVICE = "cuda:0"

# Qwen3-VL special token IDs
IMAGE_TOKEN_ID = 151655
VIDEO_TOKEN_ID = 151656


def vec_stats(t, name):
    """Print variance/norm stats for a [N, D] tensor."""
    t = t.float()
    N = t.shape[0]
    var_per_dim = t.var(dim=0).mean().item()
    mean_norm = t.norm(dim=-1).mean().item()
    if N > 1 and N <= 500:
        cos_mat = F.cosine_similarity(t.unsqueeze(0), t.unsqueeze(1), dim=-1)
        off_diag = cos_mat[~torch.eye(N, dtype=bool, device=t.device)]
        mean_cos = off_diag.mean().item()
        min_cos = off_diag.min().item()
    elif N > 500:
        idx = torch.randint(0, N, (500, 2), device=t.device)
        mean_cos = F.cosine_similarity(t[idx[:, 0]], t[idx[:, 1]], dim=-1).mean().item()
        min_cos = -1
    else:
        mean_cos, min_cos = 1.0, 1.0
    print(f"  {name}: shape={list(t.shape)}, var/dim={var_per_dim:.6f}, "
          f"norm={mean_norm:.3f}, cos={mean_cos:.4f}" +
          (f" (min={min_cos:.4f})" if min_cos != -1 else ""))
    return mean_cos


@torch.no_grad()
def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Enactive checkpoint directory")
    parser.add_argument("--device", default=DEVICE)
    cli_args = parser.parse_args()
    device = cli_args.device

    # ── 1. Load model using enactive_analyze_eval_attention's loader ──
    print("=" * 80)
    print("Loading model...")
    from tools.model_interpretability.enactive_analyze_eval_attention import load_model, load_eval_dataloader

    # Fake args
    class Args:
        checkpoint = cli_args.checkpoint
        device = cli_args.device
        num_samples = 1
        sample_ids = None
        output_dir = os.path.join(PROJECT_ROOT, "outputs/model_analysis/diagnose_image_kv")
        layers = "0,6,13,20,27"
        denoise_steps = "0,3"
        num_inference_steps = 4
        save_plots = False
        dataset_config = "scripts/configs/data/gr00t__ce_r2r_rxr_scalevln__h32.yaml"
        prompt_path = "scripts/configs/prompts/cot_4img.py"
        metadata = ""

    args = Args()
    model, dtype = load_model(args.checkpoint, args.device)
    vla_dataset, collator, processor = load_eval_dataloader(model, args.checkpoint, args)

    # ── 2. Check multiple samples for image duplication ──
    print("\nChecking image duplication across 5 samples...")
    from torch.utils.data import DataLoader, Subset
    import random
    random.seed(42)
    check_indices = random.sample(range(len(vla_dataset)), min(5, len(vla_dataset)))
    for ci, idx in enumerate(check_indices):
        subset = Subset(vla_dataset, [idx])
        loader = DataLoader(subset, batch_size=1, collate_fn=collator, num_workers=0)
        b = next(iter(loader))
        pv_check = b["pixel_values"]
        igt_check = b["image_grid_thw"]
        pv_splits = igt_check.prod(-1).tolist()
        im_chunks = pv_check.split(pv_splits, dim=0)
        if len(im_chunks) >= 2:
            min_l = min(im_chunks[0].shape[0], im_chunks[1].shape[0])
            cos = F.cosine_similarity(im_chunks[0][:min_l].float(), im_chunks[1][:min_l].float(), dim=-1).mean().item()
            l1 = (im_chunks[0][:min_l].float() - im_chunks[1][:min_l].float()).abs().mean().item()
            print(f"  Sample {ci} (idx={idx}): {len(im_chunks)} images, "
                  f"shapes={[c.shape[0] for c in im_chunks]}, "
                  f"img0 vs img1: cos={cos:.4f}, L1={l1:.4f}"
                  f"{' *** IDENTICAL ***' if cos > 0.9999 else ''}")
        else:
            print(f"  Sample {ci} (idx={idx}): only {len(im_chunks)} image")

    # Use first sample for detailed analysis
    print("\nPreparing detailed sample...")
    subset = Subset(vla_dataset, [check_indices[0]])
    loader = DataLoader(subset, batch_size=1, collate_fn=collator, num_workers=0)
    batch = next(iter(loader))

    # Move to device
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            batch[k] = v.to(args.device)

    input_ids = batch["input_ids"]
    pixel_values = batch["pixel_values"]
    image_grid_thw = batch["image_grid_thw"]
    print(f"  input_ids: {input_ids.shape}")
    print(f"  pixel_values: {pixel_values.shape}")
    print(f"  image_grid_thw: {image_grid_thw}")

    # ── 3. Access inner model components ──
    vlm = model.understander
    inner_model = vlm.model  # Qwen3VLForConditionalGeneration (or similar)
    core = inner_model.model  # Qwen3VLModel (has .visual, .get_placeholder_mask)

    # ── STEP 1: Input pixel diversity ──
    print("\n" + "=" * 80)
    print("STEP 1: Input pixel_values diversity")
    pv = pixel_values
    igt = image_grid_thw
    spatial_merge = getattr(core.visual, "spatial_merge_size", 2)
    pv_split_sizes = igt.prod(-1).tolist()  # pixel_values: T*H*W per image
    vit_split_sizes = (igt.prod(-1) // (spatial_merge ** 2)).tolist()  # ViT output: merged
    print(f"  Total patches: {pv.shape[0]}, pv_split: {pv_split_sizes}, vit_split: {vit_split_sizes}")
    imgs = pv.split(pv_split_sizes, dim=0)
    for i, img in enumerate(imgs):
        print(f"  Image {i}: patches={img.shape[0]}, mean={img.float().mean():.4f}, std={img.float().std():.4f}")
    if len(imgs) >= 2:
        min_len = min(imgs[0].shape[0], imgs[1].shape[0])
        cos = F.cosine_similarity(imgs[0][:min_len].float(), imgs[1][:min_len].float(), dim=-1).mean().item()
        l1 = (imgs[0][:min_len].float() - imgs[1][:min_len].float()).abs().mean().item()
        print(f"  Image 0 vs 1: cosine={cos:.4f}, L1={l1:.4f}")

    # ── STEP 2: ViT output ──
    print("\n" + "=" * 80)
    print("STEP 2: ViT output diversity")
    pv_typed = pv.type(core.visual.dtype).to(device)
    vit_raw = core.visual(pv_typed, grid_thw=igt.to(device))
    if isinstance(vit_raw, tuple):
        vit_out = vit_raw[0]
        print(f"  ViT returns tuple of {len(vit_raw)}, using [0]")
    else:
        vit_out = vit_raw
    print(f"  ViT output: {vit_out.shape}")
    vit_splits = vit_out.split(vit_split_sizes, dim=0)
    for i, vs in enumerate(vit_splits):
        vec_stats(vs, f"ViT_image_{i}")
    if len(vit_splits) >= 2:
        min_len = min(vit_splits[0].shape[0], vit_splits[1].shape[0])
        cos = F.cosine_similarity(vit_splits[0][:min_len].float(), vit_splits[1][:min_len].float(), dim=-1).mean().item()
        print(f"  ViT image 0 vs 1 cross-cosine: {cos:.4f}")
    # Also check intra-image cosine
    for i, vs in enumerate(vit_splits):
        intra_cos = vec_stats(vs, f"ViT_image_{i}_intra")
        print(f"    => intra-image pairwise cos for image {i}: {intra_cos:.4f}")

    # ── STEP 3: get_image_features (ViT + merger/projection) ──
    print("\n" + "=" * 80)
    print("STEP 3: get_image_features (post-merger)")
    image_embeds_result = inner_model.get_image_features(pv.to(device), igt.to(device))
    # Returns (list_of_embeds, deepstack_embeds) or just embeds
    if isinstance(image_embeds_result, tuple):
        image_embeds_list, deepstack_embeds = image_embeds_result
    else:
        image_embeds_list = image_embeds_result
        deepstack_embeds = None

    if isinstance(image_embeds_list, (list, tuple)):
        for i, ie in enumerate(image_embeds_list):
            if isinstance(ie, torch.Tensor):
                vec_stats(ie, f"image_embeds[{i}]")
        tensors = [ie for ie in image_embeds_list if isinstance(ie, torch.Tensor)]
        if len(tensors) >= 2:
            min_len = min(tensors[0].shape[0], tensors[1].shape[0])
            cos = F.cosine_similarity(
                tensors[0][:min_len].float(),
                tensors[1][:min_len].float(), dim=-1
            ).mean().item()
            print(f"  image_embeds[0] vs [1] cross-cosine: {cos:.4f}")
    else:
        vec_stats(image_embeds_list, "image_embeds_all")

    # DeepStack
    print(f"\n  DeepStack: {'None' if deepstack_embeds is None else f'{len(deepstack_embeds)} layers'}")
    if deepstack_embeds is not None:
        for li in [0, 6, 13, 20, 27]:
            if li < len(deepstack_embeds):
                vec_stats(deepstack_embeds[li], f"deepstack_layer_{li}")

    # ── STEP 4: inputs_embeds after masked_scatter ──
    print("\n" + "=" * 80)
    print("STEP 4: inputs_embeds after masked_scatter")
    inputs_embeds = inner_model.get_input_embeddings()(input_ids.to(device))
    if isinstance(image_embeds_list, (list, tuple)):
        tensors = [ie for ie in image_embeds_list if isinstance(ie, torch.Tensor)]
        image_embeds_cat = torch.cat(tensors, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
    else:
        image_embeds_cat = image_embeds_list.to(inputs_embeds.device, inputs_embeds.dtype)
    image_mask, _ = core.get_placeholder_mask(
        input_ids.to(device), inputs_embeds=inputs_embeds, image_features=image_embeds_cat
    )
    inputs_embeds_post = inputs_embeds.masked_scatter(image_mask, image_embeds_cat)

    img_positions = image_mask[..., 0].squeeze(0).nonzero(as_tuple=True)[0]
    print(f"  Image positions: {img_positions.shape[0]} tokens [{img_positions[0].item()}..{img_positions[-1].item()}]")

    # Identify image vs video vs text positions from input_ids
    ids_1d = input_ids.squeeze(0)
    vid_positions = (ids_1d == VIDEO_TOKEN_ID).nonzero(as_tuple=True)[0]
    all_visual = torch.cat([img_positions, vid_positions.to(device)])
    text_mask = torch.ones(ids_1d.shape[0], dtype=bool, device=device)
    text_mask[all_visual] = False
    text_positions = text_mask.nonzero(as_tuple=True)[0]

    all_embeds = inputs_embeds_post.squeeze(0)
    vec_stats(all_embeds[img_positions], "image_in_embeds")
    if vid_positions.numel() > 0:
        vec_stats(all_embeds[vid_positions.to(device)], "video_in_embeds")
    vec_stats(all_embeds[text_positions[:30]], "text_first30_in_embeds")

    # ── STEP 5: Understanding cache K/V ──
    print("\n" + "=" * 80)
    print("STEP 5: Understanding cache K/V diversity")

    from enactive.modeling.components.vlm.qwen3_vl import Qwen3VLUndContextBuilder
    builder = Qwen3VLUndContextBuilder(inner_model)  # inner_model = vlm.model (Qwen3VL)
    und_ctx = builder.build(
        input_ids=input_ids.to(device),
        pixel_values=pixel_values.to(device),
        image_grid_thw=image_grid_thw.to(device),
    )

    flow_model = model.generator.flow_model
    # _encode_prefix takes the whole BatchFeature + optional und_ar_mask
    cache, _, _ = flow_model._encode_prefix(
        und_ctx,
        und_ar_mask=batch.get("und_ar_mask"),
    )

    vis_mask = und_ctx.get("visual_pos_masks")
    if vis_mask is not None:
        vis_pos = vis_mask.squeeze(0).nonzero(as_tuple=True)[0]
    else:
        vis_pos = img_positions
    non_vis = (~vis_mask.squeeze(0) if vis_mask is not None
               else text_mask)
    txt_pos = non_vis.nonzero(as_tuple=True)[0]

    print(f"  Visual positions: {vis_pos.shape[0]}, Text positions: {txt_pos.shape[0]}")

    for layer_idx in [0, 6, 13, 20, 27]:
        if layer_idx >= len(cache):
            continue
        k, v = cache[layer_idx]  # [B, heads, seq, head_dim]
        k = k.squeeze(0)
        v = v.squeeze(0)
        # Average across heads
        k_avg = k.mean(dim=0)  # [seq, head_dim]
        v_avg = v.mean(dim=0)

        print(f"\n  Layer {layer_idx}:")
        vec_stats(k_avg[vis_pos], "K_visual")
        vec_stats(v_avg[vis_pos], "V_visual")
        vec_stats(k_avg[txt_pos[:50]], "K_text50")
        vec_stats(v_avg[txt_pos[:50]], "V_text50")

        # Check per-head diversity for image K
        print("    Per-head K_visual cos (sample 4 heads):")
        num_heads = k.shape[0]
        for h in [0, num_heads // 4, num_heads // 2, num_heads - 1]:
            kh = k[h][vis_pos]
            if kh.shape[0] > 1:
                cm = F.cosine_similarity(kh.float().unsqueeze(0), kh.float().unsqueeze(1), dim=-1)
                od = cm[~torch.eye(kh.shape[0], dtype=bool, device=kh.device)]
                print(f"      head {h}: mean_cos={od.mean().item():.4f}, min={od.min().item():.4f}")

    # ── Summary ──
    print("\n" + "=" * 80)
    print("DIAGNOSIS SUMMARY")
    print("=" * 80)
    print("""
Check where diversity drops:
1. ViT output intra-image cos > 0.95 → ViT not extracting spatial diversity
2. ViT diverse but post-merger homogeneous → Merger/projection collapsing
3. Post-merger diverse but K in cache homogeneous → 28-layer understanding self-attn converging
4. DeepStack is None → no per-layer visual refresh, self-attn free to homogenize
5. DeepStack exists but ineffective → residual too weak vs converged hidden states
""")


if __name__ == "__main__":
    main()

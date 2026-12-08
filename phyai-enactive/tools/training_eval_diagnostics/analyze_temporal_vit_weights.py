#!/usr/bin/env python3
"""Temporal ViT sub-layer weight diagnosis.

Loads the safetensors of a video_vit checkpoint and answers three concrete
questions about the P1 + P2 + sub-sample hypothesis without running inference:

    1. Did ``temporal_pose_proj`` actually move away from zero init? If
       weight L2 norm is still ~0 at training step >> 0, the pose path was
       never activated by gradient descent (zero-init cold-start hypothesis).

    2. Did ``temporal_attn`` diverge from spatial ``attn``? Both start
       identical (deepcopy). If they remain ~identical after thousands of
       steps the temporal path never learned anything different from
       spatial — meaning the same-patch geometric mismatch was never patched.

    3. Did ``temporal_norm1`` similarly diverge from spatial ``norm1``?
       The norm is the cheapest to retrain, so flat divergence here is a
       strong signal that the whole temporal sub-layer is stuck.

For each discovered temporal layer we report:

    * pose_proj.weight: L2 norm, max |w|, std (zero-init = 0/0/0)
    * pose_proj.bias  : L2 norm, max |b| (zero-init = 0/0)
    * temporal_attn vs attn: cosine similarity per qkv/proj weight matrix
    * temporal_norm1 vs norm1: cosine similarity

The script discovers temporal layers from checkpoint keys, so it works across
Qwen3-VL variants with different ViT depths. Output is a raw JSON audit file
written to the requested output directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from safetensors import safe_open  # noqa: E402
from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--ckpt",
        required=True,
        help="Path to a video_vit checkpoint with temporal_attn/norm1/pose_proj keys.",
    )
    p.add_argument(
        "--output_dir",
        default=str(PROJECT_ROOT / "outputs/model_analysis/temporal_vit_weight_audit"),
        help="Where to write the raw JSON audit.",
    )
    return p.parse_args()


def load_index(ckpt_dir: Path) -> Tuple[Dict[str, str], Path]:
    idx_path = ckpt_dir / "model.safetensors.index.json"
    with open(idx_path) as f:
        idx = json.load(f)
    return idx["weight_map"], ckpt_dir


def load_tensor(weight_map: Dict[str, str], ckpt_dir: Path, key: str) -> np.ndarray:
    shard = ckpt_dir / weight_map[key]
    with safe_open(shard, framework="pt") as f:
        return f.get_tensor(key).float().numpy()


def discover_temporal_layers(weight_map: Dict[str, str]) -> Dict[int, Dict[str, str]]:
    """Find every ViT block index that has a temporal_* key.

    Returns a dict: layer_idx -> {component_name: full_key}.
    Component names: 'attn.qkv', 'attn.proj', 'norm1' (spatial side) and
    'temporal_attn.qkv', 'temporal_attn.proj', 'temporal_norm1', 'temporal_pose_proj.weight', etc.
    """
    layers: Dict[int, Dict[str, str]] = {}
    # Qwen3-VL ViT keys typically start with ``model.visual.blocks.{i}.``
    # Be tolerant: scan for any path containing ``visual.blocks.<N>.`` and
    # group temporal/spatial siblings together.
    import re

    block_re = re.compile(r"\.visual\.blocks\.(\d+)\.([\w.]+)$")
    for full_key in weight_map:
        m = block_re.search(full_key)
        if not m:
            continue
        layer_idx = int(m.group(1))
        component = m.group(2)
        layers.setdefault(layer_idx, {})[component] = full_key
    return layers


def has_temporal_keys(layer_keys: Dict[str, str]) -> bool:
    return any(k.startswith("temporal_") for k in layer_keys)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1).astype(np.float64)
    b = b.reshape(-1).astype(np.float64)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def l2(a: np.ndarray) -> float:
    return float(np.linalg.norm(a.reshape(-1)))


def relative_diff(spatial: np.ndarray, temporal: np.ndarray) -> Tuple[float, float, float]:
    """Return (cosine, ||temporal-spatial||/||spatial||, max|delta|)."""
    cos = cosine(spatial, temporal)
    diff = temporal - spatial
    rel = float(np.linalg.norm(diff) / (np.linalg.norm(spatial) + 1e-12))
    max_d = float(np.abs(diff).max())
    return cos, rel, max_d


def main():
    args = parse_args()
    ckpt_dir = Path(args.ckpt)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"==> Checkpoint: {ckpt_dir}")
    validate_loadable_policy_checkpoint(ckpt_dir)
    if not (ckpt_dir / "model.safetensors.index.json").exists():
        print("!! No safetensors index — checkpoint may be partial (e.g. deepspeed ckpt).")
        return

    weight_map, ckpt_dir = load_index(ckpt_dir)
    layers = discover_temporal_layers(weight_map)
    temporal_layers = sorted(idx for idx, kv in layers.items() if has_temporal_keys(kv))
    if not temporal_layers:
        print("!! No layer has temporal_* weights. Checkpoint may predate Run27 P2 changes.")
        return
    print(f"==> Found temporal sub-layers at layer indices: {temporal_layers}")

    # ----------- Hypothesis 1: temporal_pose_proj zero-init cold-start? -----------
    print("\n## Hypothesis 1: pose_proj zero-init cold-start")
    print("(if weight L2 norm ~0 the gradient never escaped zero-init)")
    print(f"{'layer':<8} {'w_l2':>10} {'w_max|w|':>12} {'w_std':>10} {'b_l2':>10} {'b_max|b|':>12}")
    pose_records: List[dict] = []
    for li in temporal_layers:
        kv = layers[li]
        w_key = kv.get("temporal_pose_proj.weight")
        b_key = kv.get("temporal_pose_proj.bias")
        if w_key is None:
            print(f"{li:<8d}  (no temporal_pose_proj)")
            continue
        w = load_tensor(weight_map, ckpt_dir, w_key)
        b = load_tensor(weight_map, ckpt_dir, b_key) if b_key else None
        rec = {
            "layer": li,
            "shape": list(w.shape),
            "weight_l2": l2(w),
            "weight_max_abs": float(np.abs(w).max()),
            "weight_std": float(w.std()),
            "bias_l2": l2(b) if b is not None else None,
            "bias_max_abs": float(np.abs(b).max()) if b is not None else None,
        }
        print(
            f"{li:<8d} {rec['weight_l2']:>10.6f} {rec['weight_max_abs']:>12.6f} "
            f"{rec['weight_std']:>10.6f} "
            f"{(rec['bias_l2'] or 0.0):>10.6f} {(rec['bias_max_abs'] or 0.0):>12.6f}"
        )
        pose_records.append(rec)

    # ----------- Hypothesis 2: temporal_attn vs spatial attn divergence -----------
    print("\n## Hypothesis 2: temporal_attn divergence from spatial attn (deepcopy at init)")
    print("(if cosine ~1 and rel diff ~0 the two paths never separated)")
    print(f"{'layer':<8} {'submodule':<12} {'cosine':>10} {'||delta||/||spatial||':>22} {'max|delta|':>12}")
    attn_records: List[dict] = []
    for li in temporal_layers:
        kv = layers[li]
        for sub in ("attn.qkv", "attn.proj"):
            sk = kv.get(f"{sub}.weight")
            tk = kv.get(f"temporal_{sub}.weight")
            if sk is None or tk is None:
                continue
            sw = load_tensor(weight_map, ckpt_dir, sk)
            tw = load_tensor(weight_map, ckpt_dir, tk)
            cos, rel, max_d = relative_diff(sw, tw)
            print(f"{li:<8d} {sub:<12} {cos:>10.6f} {rel:>22.6e} {max_d:>12.6e}")
            attn_records.append(
                {"layer": li, "submodule": sub, "cosine": cos, "rel_diff": rel, "max_diff": max_d}
            )

    # ----------- Hypothesis 3: temporal_norm1 vs spatial norm1 divergence -----------
    print("\n## Hypothesis 3: temporal_norm1 divergence from spatial norm1")
    print(f"{'layer':<8} {'norm comp':<12} {'cosine':>10} {'||delta||/||spatial||':>22} {'max|delta|':>12}")
    norm_records: List[dict] = []
    for li in temporal_layers:
        kv = layers[li]
        for comp in ("weight", "bias"):
            sk = kv.get(f"norm1.{comp}")
            tk = kv.get(f"temporal_norm1.{comp}")
            if sk is None or tk is None:
                continue
            sw = load_tensor(weight_map, ckpt_dir, sk)
            tw = load_tensor(weight_map, ckpt_dir, tk)
            cos, rel, max_d = relative_diff(sw, tw)
            print(f"{li:<8d} norm1.{comp:<6} {cos:>10.6f} {rel:>22.6e} {max_d:>12.6e}")
            norm_records.append(
                {"layer": li, "component": comp, "cosine": cos, "rel_diff": rel, "max_diff": max_d}
            )

    # ---- Aggregate ----
    print("\n## Aggregate")
    if pose_records:
        avg_pose_l2 = np.mean([r["weight_l2"] for r in pose_records])
        avg_pose_max = np.mean([r["weight_max_abs"] for r in pose_records])
        max_pose_max = max(r["weight_max_abs"] for r in pose_records)
        print(f"pose_proj.weight  avg L2 across temporal layers: {avg_pose_l2:.6f}")
        print(f"pose_proj.weight  avg max|w|: {avg_pose_max:.6f}")
        print(f"pose_proj.weight  max max|w| (any layer): {max_pose_max:.6f}")
        # Reference scale: a typical Linear w/ kaiming init has weight std ~sqrt(1/fan_in).
        # For Linear(4 -> 1280) std ≈ 0.5; weights at zero-init having post-training L2 << 0.01
        # means gradient barely moved them.
    if attn_records:
        cos_min = min(r["cosine"] for r in attn_records)
        cos_max = max(r["cosine"] for r in attn_records)
        rel_max = max(r["rel_diff"] for r in attn_records)
        print(f"\ntemporal_attn cosine vs spatial: min={cos_min:.6f} max={cos_max:.6f}")
        print(f"temporal_attn rel diff: max={rel_max:.6e}")
    if norm_records:
        ncos_min = min(r["cosine"] for r in norm_records)
        ncos_max = max(r["cosine"] for r in norm_records)
        nrel_max = max(r["rel_diff"] for r in norm_records)
        print(f"\ntemporal_norm1 cosine vs spatial: min={ncos_min:.6f} max={ncos_max:.6f}")
        print(f"temporal_norm1 rel diff: max={nrel_max:.6e}")

    # Persist raw data
    out_json = out_dir / "weight_audit.json"
    out_json.write_text(
        json.dumps(
            {
                "ckpt": str(ckpt_dir),
                "temporal_layers": temporal_layers,
                "pose_proj": pose_records,
                "temporal_attn_vs_spatial": attn_records,
                "temporal_norm_vs_spatial": norm_records,
            },
            indent=2,
        )
    )
    print(f"\n[saved] {out_json}")


if __name__ == "__main__":
    main()

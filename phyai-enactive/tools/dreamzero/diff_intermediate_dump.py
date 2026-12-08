"""Diff intermediates produced by ``tools/dreamzero/dump_layer_intermediates.py``.

Walks both dump dirs in lockstep and reports per-tensor max-abs / mean-abs /
cosine, sorted so the first divergent stage is easy to spot.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ref-dir", required=True)
    p.add_argument("--enactive-dir", required=True)
    p.add_argument("--threshold", type=float, default=1e-3)
    return p.parse_args()


def _safe_load(path: Path) -> dict:
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def _diff_arr(a: np.ndarray, b: np.ndarray) -> dict:
    if a.shape != b.shape:
        return {"shape_mismatch": [list(a.shape), list(b.shape)]}
    diff = a.astype(np.float64) - b.astype(np.float64)
    flat_a = a.flatten().astype(np.float64)
    flat_b = b.flatten().astype(np.float64)
    cos = float(
        (flat_a @ flat_b) / (np.linalg.norm(flat_a) * np.linalg.norm(flat_b) + 1e-12)
    )
    return {
        "shape": list(a.shape),
        "max_abs": float(np.max(np.abs(diff))),
        "mean_abs": float(np.mean(np.abs(diff))),
        "L2": float(np.linalg.norm(diff)),
        "cos": cos,
    }


def _print_row(label: str, key: str, stats: dict, threshold: float) -> None:
    if "shape_mismatch" in stats:
        print(f"  {label}/{key}: SHAPE MISMATCH {stats['shape_mismatch']}")
        return
    marker = "✓" if stats["max_abs"] < threshold else "✗"
    print(
        f"  {label}/{key}: shape={tuple(stats['shape'])}  "
        f"max-abs={stats['max_abs']:.3e}  mean-abs={stats['mean_abs']:.3e}  cos={stats['cos']:.6f}  {marker}"
    )


def diff_pair(ref_path: Path, enactive_path: Path, threshold: float, label: str) -> tuple[int, int]:
    ref = _safe_load(ref_path)
    enactive = _safe_load(enactive_path)
    if not ref or not enactive:
        return 0, 0
    keys = sorted(set(ref) & set(enactive))
    pass_count = 0
    fail_count = 0
    for k in keys:
        a, b = ref[k], enactive[k]
        if a.dtype in (np.int32, np.int64) or "shape" in k or "step_idx" in k or "timestep" in k:
            # Metadata fields; just check equality.
            if not np.array_equal(a, b):
                print(f"  {label}/{k}: METADATA MISMATCH ref={a} enactive={b}")
                fail_count += 1
            continue
        stats = _diff_arr(a, b)
        _print_row(label, k, stats, threshold)
        if "shape_mismatch" not in stats and stats["max_abs"] < threshold:
            pass_count += 1
        else:
            fail_count += 1
    return pass_count, fail_count


def main() -> int:
    args = parse_args()
    ref_root = Path(args.ref_dir)
    enactive_root = Path(args.enactive_dir)
    threshold = args.threshold

    print(f"=== diff intermediates (threshold {threshold:.0e}) ===")
    print(f"ref : {ref_root}")
    print(f"enactive: {enactive_root}")

    ref_manifest = json.loads((ref_root / "manifest.json").read_text(encoding="utf-8"))
    enactive_manifest = json.loads((enactive_root / "manifest.json").read_text(encoding="utf-8"))
    print(f"\n  ref manifest : {ref_manifest}")
    print(f"  enactive manifest: {enactive_manifest}\n")

    total_pass = 0
    total_fail = 0

    # Final action
    print("=== final ===")
    ref_action = np.load(ref_root / "final_normalized_action.npy")
    enactive_action = np.load(enactive_root / "final_normalized_action.npy")
    s = _diff_arr(ref_action, enactive_action)
    _print_row("final", "normalized_action", s, threshold)

    # Encode prompt
    print("\n=== encode_prompt ===")
    n = min(ref_manifest["encode_prompt_count"], enactive_manifest["encode_prompt_count"])
    for i in range(n):
        p, f = diff_pair(
            ref_root / f"encode_prompt_{i:02d}.npz",
            enactive_root / f"encode_prompt_{i:02d}.npz",
            threshold,
            f"encode_prompt[{i}]",
        )
        total_pass += p
        total_fail += f

    # Encode image
    print("\n=== encode_image ===")
    p, f = diff_pair(
        ref_root / "encode_image.npz",
        enactive_root / "encode_image.npz",
        threshold,
        "encode_image",
    )
    total_pass += p
    total_fail += f

    # Generate noise
    print("\n=== generate_noise ===")
    n = min(ref_manifest["generate_noise_count"], enactive_manifest["generate_noise_count"])
    for i in range(n):
        p, f = diff_pair(
            ref_root / f"generate_noise_{i:02d}.npz",
            enactive_root / f"generate_noise_{i:02d}.npz",
            threshold,
            f"generate_noise[{i}]",
        )
        total_pass += p
        total_fail += f

    # Scheduler step
    print("\n=== scheduler_step ===")
    n = min(ref_manifest["scheduler_step_count"], enactive_manifest["scheduler_step_count"])
    for i in range(n):
        p, f = diff_pair(
            ref_root / f"scheduler_step_{i:02d}.npz",
            enactive_root / f"scheduler_step_{i:02d}.npz",
            threshold,
            f"scheduler_step[{i}]",
        )
        total_pass += p
        total_fail += f

    print(f"\n=== summary ===  pass={total_pass}  fail={total_fail}")
    return 0 if total_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

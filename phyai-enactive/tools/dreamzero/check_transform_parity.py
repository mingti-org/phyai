"""Verify enactive-native DreamZero input normalization vs reference normalized_input.

Takes the **raw** observation dump (``inputs.npz`` + ``inputs_text.json``)
produced by ``tools/dreamzero/run_reference_inference.py`` and runs the
enactive-native ``GeneratorInputNormalizer`` on it. Then compares every key in the
enactive output against the reference ``normalized_input.npz`` element-wise.

Success criterion: all tensor keys match exactly (threshold=0 by default).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verify DreamZero input normalization parity with reference")
    p.add_argument("--ref-dir", required=True, help="directory with inputs.npz + normalized_input.npz")
    p.add_argument("--prompt-path", required=True, help="path to wam_cotrain.py prompt module")
    p.add_argument("--tokenizer-path", default="google/umt5-xxl")
    p.add_argument("--embodiment", default="oxe_droid")
    p.add_argument("--threshold", type=float, default=0.0, help="max-abs tolerance (0 = exact)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    ref_dir = Path(args.ref_dir)

    # Load raw inputs (what the reference received before transform).
    raw_np = dict(np.load(ref_dir / "inputs.npz", allow_pickle=False))
    text_path = ref_dir / "inputs_text.json"
    raw_text: dict[str, str] = {}
    if text_path.exists():
        raw_text = json.loads(text_path.read_text(encoding="utf-8"))

    raw_obs: dict[str, object] = {}
    raw_obs.update(raw_np)
    raw_obs.update(raw_text)

    print(f"[transform-parity] raw obs keys: {sorted(raw_obs.keys())}", flush=True)

    # Load reference normalized output.
    ref = dict(np.load(ref_dir / "normalized_input.npz", allow_pickle=False))
    print(f"[transform-parity] ref normalized keys: {sorted(ref.keys())}", flush=True)

    # Run enactive-native input normalization.
    from enactive.modeling.models.generator.input_normalizer import GeneratorInputNormalizer

    normalizer = GeneratorInputNormalizer(
        prompt_path=args.prompt_path,
        tokenizer_path=args.tokenizer_path,
        embodiment=args.embodiment,
    )
    enactive_out = normalizer.normalize_raw_obs(raw_obs, as_torch=False)
    print(f"[transform-parity] enactive output keys: {sorted(enactive_out.keys())}", flush=True)

    # Compare key by key.
    all_passed = True
    for key in sorted(ref.keys()):
        ref_val = ref[key]
        enactive_val = enactive_out.get(key)
        if enactive_val is None:
            print(f"  {key}: MISSING in enactive output", flush=True)
            all_passed = False
            continue
        enactive_arr = np.asarray(enactive_val)
        if ref_val.shape != enactive_arr.shape:
            print(f"  {key}: SHAPE MISMATCH ref={ref_val.shape} enactive={enactive_arr.shape}", flush=True)
            all_passed = False
            continue
        if ref_val.dtype != enactive_arr.dtype:
            # Try casting enactive to ref dtype for comparison
            try:
                enactive_arr = enactive_arr.astype(ref_val.dtype)
            except (TypeError, ValueError):
                print(f"  {key}: DTYPE MISMATCH ref={ref_val.dtype} enactive={enactive_arr.dtype}", flush=True)
                all_passed = False
                continue

        if np.issubdtype(ref_val.dtype, np.floating):
            diff = np.abs(ref_val.astype(np.float64) - enactive_arr.astype(np.float64))
            max_abs = float(diff.max())
            ok = max_abs <= args.threshold
        else:
            ok = np.array_equal(ref_val, enactive_arr)
            max_abs = 0.0 if ok else -1.0

        status = "OK" if ok else "DIFF"
        detail = f"max-abs={max_abs:.6e}" if np.issubdtype(ref_val.dtype, np.floating) else ""
        if not ok and not np.issubdtype(ref_val.dtype, np.floating):
            n_diff = int(np.sum(ref_val != enactive_arr))
            detail = f"n_diff={n_diff}/{ref_val.size}"
            # Show first diff
            flat_idx = int(np.argmax(ref_val.flatten() != enactive_arr.flatten()))
            detail += f" first_diff_idx={flat_idx} ref={ref_val.flatten()[flat_idx]} enactive={enactive_arr.flatten()[flat_idx]}"
        print(f"  {key}: {status}  shape={ref_val.shape} dtype={ref_val.dtype} {detail}", flush=True)
        if not ok:
            all_passed = False

    print(flush=True)
    if all_passed:
        print("[transform-parity] PASS ✓ — all keys match", flush=True)
        return 0
    else:
        print("[transform-parity] FAIL ✗ — see mismatches above", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())

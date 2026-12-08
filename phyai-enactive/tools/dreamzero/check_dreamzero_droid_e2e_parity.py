"""End-to-end parity: enactive-native DreamZero runtime vs reference.

This test verifies the full enactive-native inference path:
  raw obs -> GeneratorModel.input_normalizer -> lazy_joint_video_action -> action_pred

Compared against the reference ``normalized_action.npy`` produced by
``tools/dreamzero/run_reference_inference.py`` (which goes through the
reference GrootSimPolicy transform pipeline).

NOTE: The raw obs (``inputs.npz``) from the reference run are **pre-upstream**
(no q99 normalization, no VideoCrop/VideoResize). The reference transform
pipeline applies these upstream steps before DreamTransform. To isolate the
model parity, this tool feeds the reference ``normalized_input.npz``
(post-all-transforms) through the model rather than re-running transforms
from raw obs. For transform-level parity, use ``check_transform_parity.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="End-to-end DreamZero model runtime parity")
    p.add_argument("--ref-dir", required=True, help="reference run output dir")
    p.add_argument("--model-path", required=True, help="enactive-native DreamZero checkpoint dir")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--dtype", default="bfloat16", choices=("float32", "bfloat16", "float16"))
    p.add_argument("--threshold", type=float, default=1e-3)
    return p.parse_args()


def _resolve_dtype(name: str) -> torch.dtype:
    return {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[name]


def main() -> int:
    args = parse_args()
    ref_dir = Path(args.ref_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch._dynamo.config.recompile_limit = 800
    os.environ.setdefault("GENERATOR_MODELS", os.environ.get("DREAMZERO_MODELS", str(Path(args.model_path).parent)))
    os.environ.setdefault("GENERATOR_DISABLE_COMPILE", os.environ.get("DREAMZERO_DISABLE_COMPILE", "0"))

    ref_action = np.load(ref_dir / "normalized_action.npy")
    ref_inputs = dict(np.load(ref_dir / "normalized_input.npz", allow_pickle=False))
    print(f"[e2e-parity] ref action shape: {ref_action.shape}", flush=True)

    from enactive.modeling.models.generator import GeneratorModel

    print("[e2e-parity] loading model...", flush=True)
    model = GeneratorModel.from_pretrained(args.model_path)
    model.to(device="cuda", dtype=_resolve_dtype(args.dtype))
    if hasattr(model, "post_initialize"):
        model.post_initialize()
    print("[e2e-parity] model loaded", flush=True)

    head_dtype = next(model.generator.parameters()).dtype
    device = torch.device("cuda")
    model_input: dict[str, object] = {}
    for k, v in ref_inputs.items():
        t = torch.from_numpy(v).to(device)
        if torch.is_floating_point(t):
            t = t.to(dtype=head_dtype)
        model_input[k] = t

    print("[e2e-parity] running inference...", flush=True)
    with torch.inference_mode():
        out = model.lazy_joint_video_action(model_input)
    enactive_action = out["action_pred"].detach().to(dtype=torch.float32).cpu().numpy()

    diff = enactive_action - ref_action
    max_abs = float(np.max(np.abs(diff)))
    cos = float(
        (enactive_action.flatten() @ ref_action.flatten())
        / (np.linalg.norm(enactive_action) * np.linalg.norm(ref_action) + 1e-12)
    )
    passed = max_abs < args.threshold

    print(f"\n[e2e-parity] max-abs diff : {max_abs:.6e}  (threshold {args.threshold:.0e})", flush=True)
    print(f"[e2e-parity] cosine sim   : {cos:.6f}", flush=True)
    print(f"[e2e-parity] verdict      : {'PASS ✓' if passed else 'FAIL ✗'}", flush=True)

    np.save(out_dir / "enactive_action.npy", enactive_action)
    report = {
        "model_path": args.model_path,
        "max_abs_diff": max_abs,
        "cosine_sim": cos,
        "passed": passed,
    }
    (out_dir / "e2e_parity_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

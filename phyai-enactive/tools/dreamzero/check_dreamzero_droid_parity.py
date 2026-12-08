"""Parity test: enactive-native DreamZero vs open-source GrootSimPolicy.

Acceptance criterion: ``max(abs(enactive_action - ref_action)) < 1e-3`` on the same
synthetic DROID observation, comparing the policy-head ``normalized_action``
tensor (i.e. the value handed to GrootSimPolicy's transform/unapply stage).

We compare normalized actions (not the final unapply'd actions) for two reasons:

1. enactive-native does not use GrootSimPolicy's transform/unapply layers at
   runtime. Bit-wise equivalence on the model output isolates the WAN
   execution path itself.
2. Any unapply discrepancy would mask model-level numerical drift; comparing
   pre-unapply is the cleaner parity surface.

Run after ``tools/dreamzero/run_reference_inference.py`` produces
``$REF_DIR/normalized_input.npz`` and ``$REF_DIR/normalized_action.npy``.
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
    p = argparse.ArgumentParser(description="Compare enactive-native vs open-source dreamzero outputs")
    p.add_argument("--ref-dir", required=True, help="output dir from run_reference_inference.py")
    p.add_argument("--model-path", required=True, help="DreamZero checkpoint directory (e.g. output/policy-generator-droid)")
    p.add_argument("--out-dir", required=True, help="where to write enactive-native action + parity report")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16", choices=("float32", "bfloat16", "float16"))
    p.add_argument("--threshold", type=float, default=1e-3, help="acceptance max-abs threshold")
    return p.parse_args()


def _resolve_dtype(name: str) -> torch.dtype:
    return {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[name]


def main() -> int:
    args = parse_args()
    os.environ.setdefault("GENERATOR_MODELS", os.environ.get("DREAMZERO_MODELS", str(Path(args.model_path).parent)))
    os.environ.setdefault("GENERATOR_DISABLE_COMPILE", os.environ.get("DREAMZERO_DISABLE_COMPILE", "0"))

    # Match the reference run's dynamo config so torch.compile doesn't bail out
    # on the autoregressive scheduler step (default limit is 8, too low).
    torch._dynamo.config.recompile_limit = 800

    ref_dir = Path(args.ref_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[parity] ref_dir   : {ref_dir}", flush=True)
    print(f"[parity] model_path: {args.model_path}", flush=True)
    print(f"[parity] out_dir   : {out_dir}", flush=True)

    # Load reference normalized_input + normalized_action.
    ref_action = np.load(ref_dir / "normalized_action.npy")  # (B, H, action_dim) e.g. (1, 24, 32)
    ref_inputs_np = dict(np.load(ref_dir / "normalized_input.npz", allow_pickle=False))
    ref_inputs_text = {}
    text_path = ref_dir / "normalized_input_text.json"
    if text_path.exists():
        ref_inputs_text = json.loads(text_path.read_text(encoding="utf-8"))

    print(f"[parity] ref normalized_action shape: {ref_action.shape}, dtype: {ref_action.dtype}", flush=True)
    print(f"[parity] ref normalized_input keys ({len(ref_inputs_np) + len(ref_inputs_text)}):", flush=True)
    for k, v in sorted(ref_inputs_np.items()):
        print(f"    {k}: shape={v.shape}, dtype={v.dtype}", flush=True)
    for k, v in sorted(ref_inputs_text.items()):
        print(f"    {k}: <text> len={len(v)}", flush=True)

    # Load enactive-native model.
    from enactive.modeling.models.generator import GeneratorModel
    print("[parity] loading enactive-native GeneratorModel...", flush=True)
    model = GeneratorModel.from_pretrained(args.model_path)
    model.to(device=args.device, dtype=_resolve_dtype(args.dtype))
    if hasattr(model, "post_initialize"):
        model.post_initialize()
    print("[parity] enactive-native model loaded", flush=True)

    # Project numpy to torch tensors with the right device/dtype, mirroring what
    # GeneratorModel.prepare_input casts via tree.map_structure (only
    # float tensors go to generator dtype; ints/bools keep original dtype).
    device = torch.device(args.device)
    head_dtype = next(model.generator.parameters()).dtype
    norm_input: dict[str, object] = {}
    for k, v in ref_inputs_np.items():
        t = torch.from_numpy(v).to(device)
        if torch.is_floating_point(t):
            t = t.to(dtype=head_dtype)
        norm_input[k] = t
    norm_input.update(ref_inputs_text)

    # Call the policy-head API intercepted by the reference run.
    print("[parity] running enactive-native lazy_joint_video_action...", flush=True)
    with torch.inference_mode():
        out = model.lazy_joint_video_action(norm_input)
    enactive_action = out["action_pred"].detach().to(dtype=torch.float32).cpu().numpy()
    print(f"[parity] enactive-native action shape: {enactive_action.shape}, dtype: {enactive_action.dtype}", flush=True)

    # Compare.
    if enactive_action.shape != ref_action.shape:
        print(f"[parity] SHAPE MISMATCH: enactive {enactive_action.shape} vs ref {ref_action.shape}", flush=True)
        return 2

    diff = enactive_action - ref_action
    max_abs = float(np.max(np.abs(diff)))
    mean_abs = float(np.mean(np.abs(diff)))
    l2 = float(np.linalg.norm(diff))
    cos = float(
        (enactive_action.flatten() @ ref_action.flatten())
        / (np.linalg.norm(enactive_action) * np.linalg.norm(ref_action) + 1e-12)
    )

    print(flush=True)
    print("[parity] ===== RESULT =====", flush=True)
    print(f"[parity] max-abs diff : {max_abs:.6e}  (threshold {args.threshold:.0e})", flush=True)
    print(f"[parity] mean-abs diff: {mean_abs:.6e}", flush=True)
    print(f"[parity] L2 diff      : {l2:.6e}", flush=True)
    print(f"[parity] cosine sim   : {cos:.6f}", flush=True)
    passed = max_abs < args.threshold
    print(f"[parity] verdict      : {'PASS ✓' if passed else 'FAIL ✗'}", flush=True)

    np.save(out_dir / "enactive_normalized_action.npy", enactive_action)
    report = {
        "ref_dir": str(ref_dir),
        "model_path": args.model_path,
        "dtype": args.dtype,
        "shape": list(enactive_action.shape),
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "l2_diff": l2,
        "cosine_sim": cos,
        "threshold": args.threshold,
        "passed": passed,
    }
    (out_dir / "parity_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[parity] report → {out_dir / 'parity_report.json'}", flush=True)

    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

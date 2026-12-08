"""Convert an open-source DreamZero checkpoint to a self-contained format.

Usage:
    DREAMZERO_MODELS=/path/to/models uv run python -u tools/dreamzero/convert_checkpoint.py \
        --model-path ${DREAMZERO_MODELS}/DreamZero-DROID \
        --out-dir output/policy-generator-droid \
        --dtype bfloat16

Produces a self-contained DreamZero checkpoint directory:

    output/policy-generator-droid/
    ├── config.json              # model_type=generator
    ├── model.safetensors.index.json
    ├── model-00001-of-NNNNN.safetensors  # sharded weights (ALL params)
    ├── ...
    ├── tokenizer.json           # UMT5 tokenizer
    ├── tokenizer_config.json
    ├── special_tokens_map.json
    └── spiece.model

After conversion, loading does NOT need ``$DREAMZERO_MODELS`` or multiple dirs:

    model = GeneratorModel.from_pretrained("output/policy-generator-droid")

The loaded model is bit-wise identical to loading the original open-source
checkpoint (same parity: max-abs = 0 when both use --dtype bfloat16
--DREAMZERO_DISABLE_COMPILE=1).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import torch

from enactive.core.checkpoint.export import begin_policy_export, write_policy_export_contract
from enactive.core.checkpoint.schema import (
    assert_brand_neutral_checkpoint_payload,
    finalize_policy_checkpoint,
)
from enactive.modeling.models.generator.checkpoint_validation import validate_checkpoint_weights
from tools.dreamzero.checkpoint_import import load_dreamzero_checkpoint


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert DreamZero-DROID to a self-contained checkpoint")
    p.add_argument("--model-path", required=True, help="open-source DreamZero-DROID checkpoint dir")
    p.add_argument("--out-dir", required=True, help="output checkpoint directory")
    p.add_argument("--dtype", default="bfloat16", choices=("float32", "bfloat16", "float16"))
    p.add_argument("--max-shard-size", default="5GB", help="safetensors shard size (HF format)")
    p.add_argument("--tokenizer-path", default=None,
                   help="UMT5 tokenizer dir (auto-detected from $DREAMZERO_MODELS if omitted)")
    return p.parse_args()


def _resolve_dtype(name: str) -> torch.dtype:
    return {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[name]


def main() -> int:
    args = parse_args()
    ckpt_dir = args.model_path
    out_dir = Path(args.out_dir)
    dtype = _resolve_dtype(args.dtype)

    os.environ.setdefault("DREAMZERO_MODELS", str(Path(ckpt_dir).parent))
    torch._dynamo.config.recompile_limit = 800

    print(f"[convert] model_path: {ckpt_dir}", flush=True)
    print(f"[convert] out_dir   : {out_dir}", flush=True)
    print(f"[convert] dtype     : {args.dtype}", flush=True)

    # 1. Load the open-source checkpoint (requires Wan2.1 bundle on this machine).
    print("[convert] Loading open-source DreamZero model...", flush=True)
    model = load_dreamzero_checkpoint(ckpt_dir)
    model.to(dtype=dtype)
    model.eval()
    print(f"[convert] Model loaded. Total params: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    # 2. Save as a self-contained checkpoint (sharded safetensors + config.json).
    begin_policy_export(out_dir)
    print(f"[convert] Saving checkpoint to {out_dir}...", flush=True)
    assert_brand_neutral_checkpoint_payload(
        model.config.to_dict(),
        artifact_name="config.json",
    )
    model.save_pretrained(str(out_dir), max_shard_size=args.max_shard_size)

    # 3. Copy UMT5 tokenizer files so the checkpoint is self-contained.
    tokenizer_path = args.tokenizer_path
    if tokenizer_path is None:
        models_root = os.environ.get("DREAMZERO_MODELS", "")
        candidate = os.path.join(models_root, "Wan2.1-I2V-14B-480P", "google", "umt5-xxl")
        if os.path.isdir(candidate):
            tokenizer_path = candidate
    if tokenizer_path and os.path.isdir(tokenizer_path):
        tok_files = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "spiece.model"]
        copied = 0
        for fname in tok_files:
            src = os.path.join(tokenizer_path, fname)
            if os.path.exists(src):
                shutil.copy2(src, str(out_dir / fname))
                copied += 1
        print(f"[convert] Copied {copied} tokenizer files from {tokenizer_path}", flush=True)
    else:
        print("[convert] Warning: UMT5 tokenizer dir not found; tokenizer files not bundled.", flush=True)
    write_policy_export_contract(
        out_dir,
        artifact_stage="converted_policy",
        action_horizon=(
            None
            if model.config.action_horizon is None
            else int(model.config.action_horizon)
        ),
    )
    finalize_policy_checkpoint(out_dir, purpose="load")

    # 4. Verify every serialized tensor without constructing a second 14B
    # model. This catches missing, unexpected, shape/dtype, and value errors.
    print("[convert] Verifying every checkpoint tensor...", flush=True)
    validation = validate_checkpoint_weights(model, out_dir)
    print(
        f"[convert] Validated {validation['tensor_count']} tensors "
        f"across {validation['shard_count']} shards",
        flush=True,
    )

    print(f"[convert] Done. Checkpoint at: {out_dir}", flush=True)
    print("[convert] Load with:", flush=True)
    print(f"    model = GeneratorModel.from_pretrained('{out_dir}')", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

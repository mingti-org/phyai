#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_actions(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        contract = str(data["contract"].item())
        if contract != "enactive.openpi.pi05.action-output.v1":
            raise ValueError(f"Unsupported action output contract in {path}: {contract}")
        actions = data["actions"].astype(np.float32)
    if not np.isfinite(actions).all():
        raise ValueError(f"Non-finite actions in {path}")
    return actions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare final actions produced by isolated OpenPI and Enactive runners.")
    parser.add_argument("--openpi-output", required=True)
    parser.add_argument("--enactive-output", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--rtol", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    openpi_output = Path(args.openpi_output).expanduser().resolve()
    enactive_output = Path(args.enactive_output).expanduser().resolve()
    output_json = Path(args.output_json).expanduser().resolve()
    expected = _load_actions(openpi_output)
    actual = _load_actions(enactive_output)
    if actual.shape != expected.shape:
        raise ValueError(f"Action shape mismatch: openpi={expected.shape}, enactive={actual.shape}")

    abs_diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    denominator = np.maximum(np.abs(expected.astype(np.float64)), np.finfo(np.float32).tiny)
    exact = bool(np.array_equal(actual, expected))
    passed = bool(np.allclose(actual, expected, atol=args.atol, rtol=args.rtol))
    report = {
        "contract": "enactive.openpi.pi05.final-action-parity.v1",
        "passed": passed,
        "exact": exact,
        "shape": list(actual.shape),
        "atol": args.atol,
        "rtol": args.rtol,
        "max_abs_diff": float(abs_diff.max(initial=0.0)),
        "mean_abs_diff": float(abs_diff.mean()) if abs_diff.size else 0.0,
        "max_rel_diff": float((abs_diff / denominator).max(initial=0.0)),
        "openpi_output": str(openpi_output),
        "openpi_output_sha256": _file_sha256(openpi_output),
        "enactive_output": str(enactive_output),
        "enactive_output_sha256": _file_sha256(enactive_output),
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

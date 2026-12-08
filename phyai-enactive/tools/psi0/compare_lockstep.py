from __future__ import annotations

import argparse
import json
from pathlib import Path

from safetensors import safe_open
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare official and Enactive train steps.")
    parser.add_argument("--reference-dir", required=True)
    parser.add_argument("--enactive-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--rtol", type=float, default=0.0)
    return parser.parse_args()


def _close(left: float, right: float, *, atol: float, rtol: float) -> bool:
    return abs(left - right) <= atol + rtol * abs(right)


def _max_abs(left: torch.Tensor, right: torch.Tensor) -> float:
    maximum = 0.0
    left = left.reshape(-1)
    right = right.reshape(-1)
    for start in range(0, left.numel(), 1_048_576):
        stop = min(left.numel(), start + 1_048_576)
        maximum = max(
            maximum,
            float(left[start:stop].float().sub(right[start:stop].float()).abs().max().item()),
        )
    return maximum


def _compare_snapshot(left_path: Path, right_path: Path, *, atol: float, rtol: float) -> dict:
    records = []
    with safe_open(left_path, framework="pt", device="cpu") as left_handle:
        with safe_open(right_path, framework="pt", device="cpu") as right_handle:
            left_keys = set(left_handle.keys())
            right_keys = set(right_handle.keys())
            for key in sorted(left_keys & right_keys):
                left = left_handle.get_tensor(key)
                right = right_handle.get_tensor(key)
                shape_equal = tuple(left.shape) == tuple(right.shape)
                dtype_equal = left.dtype == right.dtype
                max_abs = _max_abs(left, right) if shape_equal else None
                records.append(
                    {
                        "key": key,
                        "shape_equal": shape_equal,
                        "dtype_equal": dtype_equal,
                        "max_abs": max_abs,
                        "allclose": shape_equal
                        and dtype_equal
                        and bool(torch.allclose(left, right, atol=atol, rtol=rtol)),
                    }
                )
    return {
        "missing": sorted(right_keys - left_keys),
        "unexpected": sorted(left_keys - right_keys),
        "tensors": records,
        "ok": (
            left_keys == right_keys
            and all(item["shape_equal"] and item["dtype_equal"] and item["allclose"] for item in records)
        ),
    }


def main() -> int:
    args = parse_args()
    reference_dir = Path(args.reference_dir).expanduser().resolve()
    enactive_dir = Path(args.enactive_dir).expanduser().resolve()
    reference = json.loads((reference_dir / "report.json").read_text(encoding="utf-8"))
    enactive = json.loads((enactive_dir / "report.json").read_text(encoding="utf-8"))
    step_records = []
    for left, right in zip(reference["steps"], enactive["steps"], strict=True):
        scalar_diffs = {}
        ok = left["step"] == right["step"]
        for field in ("loss", "grad_norm", "learning_rate"):
            delta = abs(float(left[field]) - float(right[field]))
            scalar_diffs[field] = delta
            ok &= _close(float(left[field]), float(right[field]), atol=args.atol, rtol=args.rtol)
        for group in ("gradient_probes", "parameter_probes"):
            for key in left[group]:
                for field in ("sum", "l2", "max_abs"):
                    ok &= _close(
                        float(left[group][key][field]),
                        float(right[group][key][field]),
                        atol=args.atol,
                        rtol=args.rtol,
                    )
        step_records.append({"step": left["step"], "scalar_abs_diff": scalar_diffs, "ok": bool(ok)})

    snapshots = []
    reference_snapshots = {path.name: path for path in reference_dir.glob("step-*.safetensors")}
    enactive_snapshots = {path.name: path for path in enactive_dir.glob("step-*.safetensors")}
    for extra_name in sorted(enactive_snapshots.keys() - reference_snapshots.keys()):
        snapshots.append({"step_file": extra_name, "ok": False, "unexpected": True})
    for left_path in sorted(reference_snapshots.values()):
        right_path = enactive_dir / left_path.name
        if not right_path.is_file():
            snapshots.append({"step_file": left_path.name, "ok": False, "missing": True})
            continue
        result = _compare_snapshot(left_path, right_path, atol=args.atol, rtol=args.rtol)
        result["step_file"] = left_path.name
        snapshots.append(result)
    report = {
        "schema": "psi0_conditioned_train_lockstep",
        "version": 1,
        "atol": args.atol,
        "rtol": args.rtol,
        "steps": step_records,
        "snapshots": snapshots,
        "ok": all(item["ok"] for item in step_records) and all(item["ok"] for item in snapshots),
    }
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"ok": report["ok"], "report": str(output)}, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

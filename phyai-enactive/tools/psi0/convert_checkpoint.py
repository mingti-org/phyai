from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from enactive.modeling.models.conditioned.assembly import (
    CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT,
    CONDITIONED_CONDITION_PROJECTOR_IDENTITY,
    CONDITIONED_CONDITION_SOURCE_UNDERSTANDER_HIDDEN_STATES,
)
from enactive.modeling.models.conditioned.init_export import export_conditioned_init
from tools.psi0.checkpoint import verify_converted_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert official Psi0 VLM/action weights into an conditioned policy."
    )
    parser.add_argument("--vlm-checkpoint", required=True)
    parser.add_argument("--action-checkpoint")
    parser.add_argument(
        "--run-dir",
        help="Official complete task run containing run_config.json and checkpoints/ckpt_<step>.",
    )
    parser.add_argument("--checkpoint-step", default="latest")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--prompt-path",
        default="scripts/configs/prompts/images_then_instruction.py",
    )
    parser.add_argument("--action-dim", type=int, default=36)
    parser.add_argument("--action-horizon", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--source-revision")
    parser.add_argument("--report")
    parser.add_argument("--skip-value-verification", action="store_true")
    return parser.parse_args()


def _official_checkpoint(run_dir: Path, step: str) -> Path:
    checkpoints = run_dir / "checkpoints"
    if step == "latest":
        candidates = []
        for path in checkpoints.glob("ckpt_*/model.safetensors"):
            try:
                candidates.append((int(path.parent.name.removeprefix("ckpt_")), path))
            except ValueError:
                continue
        if not candidates:
            raise FileNotFoundError(f"No checkpoints/ckpt_*/model.safetensors under {run_dir}")
        return max(candidates)[1]
    path = checkpoints / f"ckpt_{step}" / "model.safetensors"
    if not path.is_file():
        raise FileNotFoundError(f"Official task checkpoint does not exist: {path}")
    return path


def _load_run_contract(run_dir: Path) -> tuple[dict, dict, dict, int, int, int]:
    path = run_dir / "run_config.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    model = payload["model"]
    transforms = payload["data"]["transform"]
    field = transforms["field"]
    image = transforms["model"]
    action_dim = int(model["action_dim"])
    action_horizon = int(model["action_chunk_size"])
    state_dim = int(field.get("pad_state_dim") or len(field["state_min"]))
    valid_action_dim = int(field.get("pad_action_dim") or len(field["action_min"]))
    if len(field["action_min"]) != valid_action_dim or len(field["action_max"]) != valid_action_dim:
        raise ValueError("Official task action bounds do not match pad_action_dim")
    if len(field["state_min"]) != state_dim or len(field["state_max"]) != state_dim:
        raise ValueError("Official task state bounds do not match pad_state_dim")
    if action_dim != valid_action_dim:
        raise ValueError(
            f"Official task model/action normalization width mismatch: {action_dim} != {valid_action_dim}"
        )

    normalization = {
        "state": {
            "q01": field["state_min"],
            "q99": field["state_max"],
            "valid_dim": state_dim,
            "normalization_type": "bounds",
            "clip": True,
        },
        "action": {
            "q01": field["action_min"],
            "q99": field["action_max"],
            "valid_dim": valid_action_dim,
            "normalization_type": "bounds",
            "clip": True,
        },
    }
    resize = image.get("resize", {}).get("size")
    center_crop = image.get("center_crop", {}).get("size")
    image_view_count = int(model.get("n_cams", 1))
    policy_input = {
        "image_view_count": image_view_count,
        "image_view_order": ["base"] if image_view_count == 1 else None,
        "image_resize_hw": resize,
        "image_center_crop_hw": center_crop,
        "state_dim": state_dim,
        "model_state_dim": int(model.get("odim", state_dim)),
        "valid_action_dim": valid_action_dim,
        "normalization_required": True,
    }
    metadata = {
        "policy_input": {
            "observation_horizon": int(model.get("observation_horizon", 1)),
            "action_execution_horizon": int(model.get("action_exec_horizon", action_horizon)),
        }
    }
    return (
        policy_input,
        normalization,
        metadata,
        action_dim,
        action_horizon,
        max(
            0,
            int(model.get("max_delay", 0)) - 1,
        )
        if model.get("rtc", False)
        else 0,
    )


def _extract_action_header(source: Path, output: Path) -> None:
    tensors = {}
    with safe_open(source, framework="pt", device="cpu") as handle:
        for key in handle.keys():
            if key.startswith("action_header."):
                tensors[key.removeprefix("action_header.")] = handle.get_tensor(key)
    if not tensors:
        raise ValueError(f"Official task checkpoint has no action_header tensors: {source}")
    save_file(tensors, output)


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    run_dir = Path(args.run_dir).expanduser().resolve() if args.run_dir else None
    if run_dir is None and not args.action_checkpoint:
        raise ValueError("--action-checkpoint is required when --run-dir is not provided")
    if run_dir is not None and args.action_checkpoint:
        raise ValueError("--run-dir and --action-checkpoint are mutually exclusive")

    combined_checkpoint = None
    policy_input = normalization = metadata = None
    action_dim = int(args.action_dim)
    action_horizon = int(args.action_horizon)
    rtc_training_max_delay_steps = 0
    with tempfile.TemporaryDirectory(
        prefix="joint-attention-import-",
        dir=output_dir.parent,
    ) as temp_dir:
        if run_dir is not None:
            combined_checkpoint = _official_checkpoint(run_dir, str(args.checkpoint_step))
            (
                policy_input,
                normalization,
                metadata,
                action_dim,
                action_horizon,
                rtc_training_max_delay_steps,
            ) = _load_run_contract(run_dir)
            action_checkpoint = Path(temp_dir) / "action_header.safetensors"
            _extract_action_header(combined_checkpoint, action_checkpoint)
        else:
            action_checkpoint = Path(args.action_checkpoint).expanduser().resolve()

        export_conditioned_init(
            vlm_path=args.vlm_checkpoint,
            generator_path=str(action_checkpoint),
            conditioned_action_core=CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT,
            conditioned_condition_source=CONDITIONED_CONDITION_SOURCE_UNDERSTANDER_HIDDEN_STATES,
            conditioned_condition_projector=CONDITIONED_CONDITION_PROJECTOR_IDENTITY,
            output_dir=str(output_dir),
            prompt_path=args.prompt_path,
            torch_dtype=torch.float32,
            understander_torch_dtype=torch.bfloat16,
            generator_torch_dtype=torch.float32,
            device=args.device,
            understander_backend="qwen3_vl",
            action_dim=action_dim,
            valid_action_dim=action_dim,
            action_horizon=action_horizon,
            rtc_training_max_delay_steps=rtc_training_max_delay_steps,
            policy_input=policy_input,
            metadata_payload=metadata,
            normalization_payload=normalization,
            online_policy_contract="manipulation",
            verify=False,
        )
    report = verify_converted_checkpoint(
        vlm_checkpoint=(None if combined_checkpoint is not None else args.vlm_checkpoint),
        action_checkpoint=(None if combined_checkpoint is not None else args.action_checkpoint),
        combined_checkpoint=combined_checkpoint,
        enactive_checkpoint=output_dir,
        verify_values=not args.skip_value_verification,
    )
    report["source"] = {
        "repository": "physical-superintelligence-lab/Psi0",
        "revision": args.source_revision,
        "vlm_checkpoint": str(Path(args.vlm_checkpoint).expanduser().resolve()),
        "action_checkpoint": (
            str(Path(args.action_checkpoint).expanduser().resolve())
            if args.action_checkpoint
            else None
        ),
        "run_dir": str(run_dir) if run_dir is not None else None,
        "checkpoint_step": str(args.checkpoint_step) if run_dir is not None else None,
    }
    report_path = (
        Path(args.report).expanduser().resolve()
        if args.report
        else output_dir.parent / f"{output_dir.name}.psi0_tensor_mapping.json"
    )
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"ok": report["ok"], "report": str(report_path)}, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

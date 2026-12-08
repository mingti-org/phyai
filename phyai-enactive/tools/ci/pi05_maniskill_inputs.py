"""Compare shared Enactive ManiSkill inputs against a completed original data dump."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from enactive.core.common.quantiles import normalize_quantiles
from enactive.data.vla import build_vla_data
from enactive.modeling.models.layerwise.action_flow.runtime import (
    OPENPI_IMAGE_KEYS,
    Pi05TrainingFeatureAdapter,
    augment_openpi_pi05_images,
)

ROWS = [16740, 9160, 21961, 18765, 4115, 11060, 2658, 15866]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def exact(left, right, *, field, records):
    left, right = array(left), array(right)
    if left.shape != right.shape or left.dtype != right.dtype or not np.array_equal(left, right):
        error = (
            float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64))))
            if left.shape == right.shape and left.size
            else None
        )
        raise AssertionError(
            f"{field}: shape/dtype/values differ: {left.shape}/{left.dtype} vs {right.shape}/{right.dtype}; max_abs={error}"
        )
    if np.issubdtype(left.dtype, np.floating) and not np.isfinite(left).all():
        raise AssertionError(f"{field}: nonfinite tensor")
    records.append(
        {
            "field": field,
            "shape": list(left.shape),
            "dtype": str(left.dtype),
            "sha256": hashlib.sha256(left.tobytes()).hexdigest(),
            "exact": True,
        }
    )


def admit_reference(root, expected_sha256):
    path = root / "reference-inputs.json"
    if sha256(path) != expected_sha256:
        raise ValueError("Original reference receipt SHA differs")
    receipt = json.loads(path.read_text())
    if not (
        receipt.get("passed")
        and receipt.get("clean")
        and not receipt.get("enactive_modules")
        and receipt.get("all_staged_transforms_equal_actual_dataset")
        and receipt.get("sampler_batch_exact_actual_loader")
    ):
        raise ValueError("Original reference has not passed actual data admission")
    if receipt["groups"]["sampler_microbatch8"] != ROWS:
        raise ValueError("Original fixed row panel differs")
    payload = root / "reference-inputs.pt"
    if sha256(payload) != receipt["payload_sha256"]:
        raise ValueError("Original data payload SHA differs")
    return receipt, torch.load(payload, map_location="cpu", weights_only=False)


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        reference, payload = admit_reference(args.reference, args.reference_sha256)
        if sha256(args.tokenizer) != args.tokenizer_sha256:
            raise ValueError("Tokenizer SHA differs")
        if sha256(args.data / "norm_stats.json") != reference["normalization_sha256"]:
            raise ValueError("Normalization source differs from the original data dump")
        cfg = {
            "action_horizon": 10,
            "trajectory_representation": "step_delta",
            "seed": 0,
            "shuffle": True,
            "distributed_sampler_seed": 0,
            "datasets": [
                {
                    "adapter": "maniskill_joint_action",
                    "path": str(args.data),
                    "normalization_arithmetic": "float64",
                    "supervise_repeated_action_tail": True,
                    "require_all_episodes": True,
                }
            ],
        }
        built = build_vla_data(
            config_path="explicit-matched-maniskill-inputs",
            config_data=cfg,
            data_args=SimpleNamespace(visual_memory_config=None),
            training_args=SimpleNamespace(seed=0, dataloader_drop_last=True),
            traj_repr="step_delta",
            resolved_inject_rel_pose_generator=False,
            world_size=1,
            rank=0,
            is_main_process=False,
        )
        dataset = built.train_dataset
        if len(dataset) != 28681 or len(dataset._episodes) != 400:
            raise ValueError("Expected all 400 official episodes and 28681 rows")
        adapter = Pi05TrainingFeatureAdapter(
            tokenizer_path=args.tokenizer,
            norm_stats=built.norm_stats,
            image_token_id=257152,
            image_seq_len=256,
            image_size=224,
            max_token_len=200,
            prompt_path="scripts/configs/prompts/openpi_pi05_state_instruction.py",
            state_input_mode="und",
            understander_state_prompt_dims=9,
        )
        records, features, groups = [], {}, {}
        for row, specimen in payload["specimens"].items():
            row = int(row)
            raw = dataset[row]
            native_raw, native_data = specimen["raw"], specimen["data_transformed"]
            for key in ("episode_index", "frame_index", "task_index"):
                if raw["sample_meta"][key] != specimen["source_id"][key]:
                    raise AssertionError(f"{row}: source {key} differs")
            for key in ("state", "actions"):
                exact(raw[key], native_raw[key], field=f"{row}/physical/{key}", records=records)
            for view, native_view in zip(("base", "left_wrist"), OPENPI_IMAGE_KEYS):
                exact(
                    raw["rgb_views"][view],
                    native_data["image"][native_view],
                    field=f"{row}/physical/{view}",
                    records=records,
                )
            for field, stats_key in (("state", "state"), ("actions", "action")):
                exact(
                    normalize_quantiles(raw[field], built.norm_stats[stats_key]),
                    specimen["normalized"][field],
                    field=f"{row}/normalized/{field}",
                    records=records,
                )
            feature = adapter(raw)
            model = specimen["model_transformed"]
            exact(
                feature["actions"],
                array(model["actions"]).astype(np.float32),
                field=f"{row}/model/actions",
                records=records,
            )
            exact(
                feature["state"], array(model["state"]).astype(np.float32), field=f"{row}/model/state", records=records
            )
            exact(feature["input_ids"][768:], model["tokenized_prompt"], field=f"{row}/tokens", records=records)
            exact(
                feature["attention_mask"][768:],
                model["tokenized_prompt_mask"],
                field=f"{row}/text_mask",
                records=records,
            )
            native_attention = np.concatenate(
                (
                    np.repeat(np.asarray([model["image_mask"][key] for key in OPENPI_IMAGE_KEYS], dtype=bool), 256),
                    array(model["tokenized_prompt_mask"]),
                )
            )
            exact(feature["attention_mask"], native_attention, field=f"{row}/full_attention_mask", records=records)
            exact(
                feature["position_ids"],
                np.cumsum(native_attention.astype(np.int64)) - 1,
                field=f"{row}/position_ids",
                records=records,
            )
            exact(
                feature["input_ids"][:768],
                np.full(768, 257152, dtype=np.int64),
                field=f"{row}/image_placeholder_ids",
                records=records,
            )
            expected_mask = np.zeros((10, 32), dtype=bool)
            expected_mask[:, :8] = True
            exact(feature["action_mask"], expected_mask, field=f"{row}/supervision_mask", records=records)
            padding = raw["sample_meta"]["action_is_pad"]
            if "actions_is_pad" not in native_raw:
                raise ValueError("Native LeRobot dump lacks actual actions_is_pad evidence")
            exact(padding, native_raw["actions_is_pad"], field=f"{row}/physical_tail_mask", records=records)
            features[row] = feature
        for name, native in payload["groups"].items():
            rows = native["rows"]
            pixels = torch.from_numpy(np.stack([features[row]["pixel_values"] for row in rows]))
            before = native["before_preprocess"]
            for index, key in enumerate(OPENPI_IMAGE_KEYS):
                image = before["images"][key]
                if image.shape[-1] == 3:
                    image = image.permute(0, 3, 1, 2)
                exact(pixels[:, index], image, field=f"{name}/before/{key}", records=records)
                actual_mask = np.stack(
                    [features[row]["attention_mask"][index * 256 : (index + 1) * 256] for row in rows]
                )
                expected = np.repeat(array(before["image_masks"][key])[:, None], 256, axis=1)
                exact(actual_mask, expected, field=f"{name}/image_mask/{key}", records=records)
            rng = torch.get_rng_state().clone()
            augmented = augment_openpi_pi05_images(pixels, mode="fixed_crop").reshape(len(rows), 3, 3, 224, 224)
            if not torch.equal(rng, torch.get_rng_state()):
                raise AssertionError("Fixed-crop preprocessing consumed RNG")
            for index, key in enumerate(OPENPI_IMAGE_KEYS):
                image = native["after_preprocess"]["images"][key]
                if image.shape[-1] == 3:
                    image = image.permute(0, 3, 1, 2)
                exact(augmented[:, index], image, field=f"{name}/after/{key}", records=records)
            groups[name] = {
                "rows": rows,
                "pixels_before": pixels,
                "pixels_after": augmented,
                "features": [features[row] for row in rows],
            }
        torch.save({"groups": groups, "features": features}, args.output / "enactive-inputs.pt")
        report = {
            "passed": True,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "reference_receipt_sha256": args.reference_sha256,
            "reference_payload_sha256": reference["payload_sha256"],
            "tokenizer_sha256": args.tokenizer_sha256,
            "dataset_rows": len(dataset),
            "dataset_episodes": len(dataset._episodes),
            "rows": sorted(features),
            "all_checks_exact": records,
            "fixed_crop_consumes_rng": False,
            "model_forward_executed": False,
            "normalization_metadata": built.norm_stats,
            "checkpoint_metadata": built.checkpoint_metadata,
            "payload_sha256": sha256(args.output / "enactive-inputs.pt"),
            "tool_sha256": sha256(__file__),
            "owner_sources_sha256": {
                str(Path(inspect.getfile(owner)).resolve()): sha256(inspect.getfile(owner))
                for owner in (
                    type(dataset),
                    type(dataset).__bases__[0],
                    normalize_quantiles,
                    Pi05TrainingFeatureAdapter,
                    augment_openpi_pi05_images,
                )
            },
        }
        (args.output / "REPORT.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except Exception as exc:
        (args.output / "FAILED.json").write_text(
            json.dumps({"type": type(exc).__name__, "message": str(exc)}, indent=2) + "\n"
        )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-sha256", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--tokenizer-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

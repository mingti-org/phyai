#!/usr/bin/env python3
"""Run authoritative OpenPI JAX train_step calls in a streamed lockstep probe."""

from __future__ import annotations

import argparse
import dataclasses
import functools
import gc
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np

from tools.openpi.lockstep_io import (
    acknowledgement_path,
    append_jsonl,
    atomic_json,
    compact_fixture_samples,
    publish_fixture,
    wait_for_path,
    write_compact_fixture_evidence,
)
from tools.openpi.run_official_jax_pi05_train_step import (
    IMAGE_KEYS,
    IMAGE_SEQ_LEN,
    IMAGE_TOKEN_ID,
    PARAMETER_SPECS,
    _flatten_state,
    _git,
    _load_official_train,
    _mapped_host,
    _select,
    _sha256,
)


def _adam_moments(opt_state):
    """Find Optax's ScaleByAdamState without depending on its tuple nesting."""
    if hasattr(opt_state, "mu") and hasattr(opt_state, "nu"):
        return opt_state.mu, opt_state.nu
    if isinstance(opt_state, dict):
        children = opt_state.values()
    elif isinstance(opt_state, (tuple, list)):
        children = opt_state
    else:
        children = ()
    matches = []
    for child in children:
        try:
            matches.append(_adam_moments(child))
        except LookupError:
            pass
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise RuntimeError("Official Optax state contains multiple Adam moment states")
    raise LookupError("Official Optax Adam moment state was not found")


@dataclasses.dataclass(frozen=True)
class _OrbaxMetadataCompatibilityWeightLoader:
    """Keep Orbax API compatibility outside the untouched OpenPI source tree."""

    params_path: str
    official: Any

    def load(self, params):
        import orbax.checkpoint as ocp

        original_metadata = ocp.PyTreeCheckpointer.metadata

        def compatible_metadata(checkpointer, *args, **kwargs):
            metadata = original_metadata(checkpointer, *args, **kwargs)
            return metadata.item_metadata if hasattr(metadata, "item_metadata") else metadata

        ocp.PyTreeCheckpointer.metadata = compatible_metadata
        try:
            return self.official._weight_loaders.CheckpointWeightLoader(self.params_path).load(params)
        finally:
            ocp.PyTreeCheckpointer.metadata = original_metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openpi-root", required=True)
    parser.add_argument("--train-py", required=True)
    parser.add_argument("--source-revision", help="Revision recorded when openpi-root is a clean git archive")
    parser.add_argument("--base-params", required=True)
    parser.add_argument("--assets-dir", required=True)
    parser.add_argument("--exchange-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--fsdp-devices", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--milestones", type=int, nargs="+", default=(1, 10, 100))
    parser.add_argument("--peer-timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--deferred-peer", action="store_true")
    return parser.parse_args()


def _fixture_arrays(augmented_observation, actions, noise, flow_time) -> dict[str, np.ndarray]:
    pixels = np.stack(
        [np.asarray(augmented_observation.images[key], dtype=np.float32) for key in IMAGE_KEYS],
        axis=1,
    ).transpose(0, 1, 4, 2, 3)
    image_masks = np.stack(
        [np.asarray(augmented_observation.image_masks[key], dtype=np.bool_) for key in IMAGE_KEYS],
        axis=1,
    )
    prompt_ids = np.asarray(augmented_observation.tokenized_prompt, dtype=np.int64)
    prompt_mask = np.asarray(augmented_observation.tokenized_prompt_mask, dtype=np.bool_)
    image_ids = np.full((prompt_ids.shape[0], len(IMAGE_KEYS) * IMAGE_SEQ_LEN), IMAGE_TOKEN_ID, dtype=np.int64)
    image_attention = np.repeat(image_masks, IMAGE_SEQ_LEN, axis=1)
    attention_mask = np.concatenate((image_attention, prompt_mask), axis=1)
    action_mask = np.zeros(np.asarray(actions).shape, dtype=np.bool_)
    action_mask[..., :7] = True
    return {
        "input_ids": np.concatenate((image_ids, prompt_ids), axis=1),
        "attention_mask": attention_mask,
        "position_ids": np.cumsum(attention_mask.astype(np.int64), axis=1) - 1,
        "pixel_values": np.ascontiguousarray(pixels, dtype=np.float32),
        "state": np.asarray(augmented_observation.state, dtype=np.float32),
        "actions": np.asarray(actions, dtype=np.float32),
        "action_mask": action_mask,
        "noise": np.asarray(noise, dtype=np.float32),
        "time": np.asarray(flow_time, dtype=np.float32),
    }


def main() -> None:
    args = parse_args()
    if args.num_steps < 1:
        raise ValueError("num_steps must be positive")
    milestones = sorted(set(int(value) for value in args.milestones))
    if not milestones or milestones[0] < 1 or milestones[-1] > args.num_steps:
        raise ValueError(f"milestones must be within [1, {args.num_steps}]: {milestones}")

    openpi_root = Path(args.openpi_root).expanduser().resolve()
    train_py = Path(args.train_py).expanduser().resolve()
    base_params = Path(args.base_params).expanduser().resolve()
    assets_dir = Path(args.assets_dir).expanduser().resolve()
    exchange_dir = Path(args.exchange_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    exchange_dir.mkdir(parents=True, exist_ok=True)
    failure_path = exchange_dir / "official_failure.json"

    try:
        official = _load_official_train(train_py)
        import flax.traverse_util as traverse_util
        import jax

        config = official._config.get_config("pi05_libero")
        data_assets = dataclasses.replace(config.data.assets, assets_dir=str(assets_dir))
        config = dataclasses.replace(
            config,
            data=dataclasses.replace(config.data, assets=data_assets),
            weight_loader=_OrbaxMetadataCompatibilityWeightLoader(str(base_params), official),
            batch_size=int(args.batch_size),
            fsdp_devices=int(args.fsdp_devices),
            num_workers=int(args.num_workers),
            wandb_enabled=False,
        )
        if config.batch_size < 1 or config.batch_size % config.fsdp_devices:
            raise ValueError(
                "pi05_libero diagnostic batch must be positive and divisible by the FSDP mesh: "
                f"batch={config.batch_size}, fsdp_devices={config.fsdp_devices}"
            )
        if config.ema_decay != 0.999:
            raise ValueError(f"Unexpected pi05_libero EMA contract: {config.ema_decay}")

        jax.config.update("jax_compilation_cache_dir", str(Path("~/.cache/jax").expanduser()))
        rng = jax.random.key(config.seed)
        train_rng, init_rng = jax.random.split(rng)
        mesh = official.sharding.make_mesh(config.fsdp_devices)
        data_sharding = jax.sharding.NamedSharding(
            mesh,
            jax.sharding.PartitionSpec(official.sharding.DATA_AXIS),
        )
        replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
        data_loader = official._data_loader.create_data_loader(config, sharding=data_sharding, shuffle=True)
        data_iter = iter(data_loader)
        batch = next(data_iter)
        state, state_sharding = official.init_train_state(config, init_rng, mesh, resume=False)
        jax.block_until_ready(state)

        ptrain_step = jax.jit(
            functools.partial(official.train_step, config),
            in_shardings=(replicated, state_sharding, data_sharding),
            out_shardings=(state_sharding, replicated),
            donate_argnums=(1,),
        )
        metrics_path = output_dir / "metrics.jsonl"
        fixture_manifests: list[dict[str, Any]] = []
        fixture_samples: dict[str, np.ndarray] = {}
        started = time.monotonic()
        for update_step in range(1, args.num_steps + 1):
            if int(state.step) != update_step - 1:
                raise RuntimeError(f"Official state step mismatch before update {update_step}: {int(state.step)}")
            selected = update_step in milestones
            old_host = None
            old_mu_host = None
            if selected:
                old_host = _mapped_host(tuple(jax.device_get(_select(_flatten_state(state.params, traverse_util)))))
                old_mu, _ = _adam_moments(state.opt_state)
                old_mu_host = _mapped_host(tuple(jax.device_get(_select(_flatten_state(old_mu, traverse_util)))))

            step_rng = jax.random.fold_in(train_rng, state.step)
            preprocess_rng, noise_rng, time_rng = jax.random.split(step_rng, 3)
            augmented = official._model.preprocess_observation(preprocess_rng, batch[0], train=True)
            noise = jax.random.normal(noise_rng, batch[1].shape)
            flow_time = jax.random.beta(time_rng, 1.5, 1, batch[1].shape[:-2]) * 0.999 + 0.001
            augmented_host, actions_host, noise_host, time_host = jax.device_get(
                (augmented, batch[1], noise, flow_time)
            )
            fixture_arrays = _fixture_arrays(augmented_host, actions_host, noise_host, time_host)
            del augmented, augmented_host, actions_host, noise, noise_host, flow_time, time_host

            with official.sharding.set_mesh(mesh):
                state, info = ptrain_step(train_rng, state, batch)
            jax.block_until_ready((state, info))
            info_host = jax.device_get(info)
            fixture_path, fixture_manifest = publish_fixture(
                exchange_dir,
                update_step=update_step,
                arrays=fixture_arrays,
            )
            fixture_manifests.append(fixture_manifest)
            fixture_samples.update(
                compact_fixture_samples(fixture_arrays, update_step=update_step)
            )
            del fixture_arrays
            record = {
                "update_step": update_step,
                "state_step": int(state.step),
                "loss": float(info_host["loss"]),
                "grad_norm": float(info_host["grad_norm"]),
                "param_norm": float(info_host["param_norm"]),
                "fixture_sha256": {
                    name: value["sha256"] for name, value in fixture_manifest["arrays"].items()
                },
                "elapsed_seconds": time.monotonic() - started,
            }
            append_jsonl(metrics_path, record)

            if selected:
                assert old_host is not None and old_mu_host is not None
                new_host = _mapped_host(tuple(jax.device_get(_select(_flatten_state(state.params, traverse_util)))))
                ema_host = _mapped_host(tuple(jax.device_get(_select(_flatten_state(state.ema_params, traverse_util)))))
                new_mu, _ = _adam_moments(state.opt_state)
                new_mu_host = _mapped_host(tuple(jax.device_get(_select(_flatten_state(new_mu, traverse_util)))))
                clip_scale = np.float32(max(record["grad_norm"] / float(config.optimizer.clip_gradient_norm), 1.0))
                b1 = np.float32(config.optimizer.b1)
                one_minus_b1 = np.float32(1.0 - config.optimizer.b1)
                grad_host = tuple(
                    np.asarray(((new_mu_value - b1 * old_mu_value) / one_minus_b1) * clip_scale, dtype=np.float32)
                    for old_mu_value, new_mu_value in zip(old_mu_host, new_mu_host, strict=True)
                )
                update_host = tuple(
                    np.asarray(new - old, dtype=np.float32)
                    for old, new in zip(old_host, new_host, strict=True)
                )
                arrays: dict[str, np.ndarray] = {
                    "contract": np.asarray("enactive.openpi.pi05.official-lockstep-step.v1"),
                    "update_step": np.asarray(update_step, dtype=np.int64),
                    "loss": np.asarray(record["loss"], dtype=np.float64),
                    "grad_norm": np.asarray(record["grad_norm"], dtype=np.float64),
                    "param_norm": np.asarray(record["param_norm"], dtype=np.float64),
                }
                for index, (old, new, ema, grad, update) in enumerate(
                    zip(old_host, new_host, ema_host, grad_host, update_host, strict=True)
                ):
                    arrays[f"param_before_{index}"] = old
                    arrays[f"param_after_{index}"] = new
                    arrays[f"grad_{index}"] = grad
                    arrays[f"optimizer_update_{index}"] = update
                    arrays[f"ema_{index}"] = ema
                np.savez_compressed(output_dir / f"step-{update_step:06d}.npz", **arrays)

            if not args.deferred_peer:
                wait_for_path(
                    acknowledgement_path(exchange_dir, update_step),
                    timeout_seconds=args.peer_timeout_seconds,
                    peer_failure_path=exchange_dir / "enactive_failure.json",
                )
                shutil.rmtree(fixture_path)
            batch = next(data_iter)
            gc.collect()

        source_revision = args.source_revision or (_git(openpi_root, "rev-parse", "HEAD") if (openpi_root / ".git").exists() else "non-git-source")
        source_status = "" if (args.source_revision or not (openpi_root / ".git").exists()) else _git(openpi_root, "status", "--short")
        compact_evidence = write_compact_fixture_evidence(
            output_dir,
            manifests=fixture_manifests,
            samples=fixture_samples,
        )
        metadata = {
            "contract": "enactive.openpi.pi05.official-lockstep.v1",
            "authoritative_calls": {
                "data_loader": "openpi.training.data_loader.create_data_loader",
                "init_train_state": f"{train_py}:init_train_state",
                "train_step": f"{train_py}:train_step",
            },
            "openpi_root": str(openpi_root),
            "openpi_git_head": source_revision,
            "openpi_git_status": source_status,
            "train_py": str(train_py),
            "train_py_sha256": _sha256(train_py),
            "num_steps": args.num_steps,
            "milestones": milestones,
            "batch_size": config.batch_size,
            "official_global_batch_contract": config.batch_size == 256,
            "seed": config.seed,
            "fsdp_devices": config.fsdp_devices,
            "peer_execution": "deferred" if args.deferred_peer else "per-step-ack",
            "parameters": [
                {"index": index, "name": name, "jax_path": jax_path}
                for index, (name, jax_path, _) in enumerate(PARAMETER_SPECS)
            ],
            "mapped_gradient_source": "recovered from direct train_step Adam first-moment transition",
            "mapped_optimizer_update_source": "direct train_step parameter delta after Optax apply_updates",
            "weight_loader_adapter": "xNav Orbax metadata API compatibility; official source files untouched",
            "compact_fixture_evidence": {
                "contract": compact_evidence["contract"],
                "manifest": "fixture_contracts.json",
                "archive": compact_evidence["archive"],
            },
        }
        atomic_json(output_dir / "complete.json", metadata)
        atomic_json(exchange_dir / "official_complete.json", metadata)
        print(f"official_lockstep_complete={output_dir}")
    except Exception as exc:
        atomic_json(failure_path, {"type": type(exc).__name__, "error": str(exc)})
        raise


if __name__ == "__main__":
    main()

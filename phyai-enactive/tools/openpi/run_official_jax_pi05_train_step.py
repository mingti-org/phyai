#!/usr/bin/env python3
"""Capture one authoritative OpenPI JAX pi0.5 train step for parity."""

from __future__ import annotations

import argparse
import dataclasses
import functools
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
from typing import Any

import numpy as np


IMAGE_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
IMAGE_TOKEN_ID = 257152
IMAGE_SEQ_LEN = 256
PARAMETER_SPECS = (
    (
        "action_in_proj.weight",
        "action_in_proj/kernel",
        lambda value: value.T,
    ),
    (
        "action_out_proj.weight",
        "action_out_proj/kernel",
        lambda value: value.T,
    ),
    (
        "time_mlp_in.weight",
        "time_mlp_in/kernel",
        lambda value: value.T,
    ),
    (
        "gemma_expert.layers.0.q_proj.weight",
        "PaliGemma/llm/layers/attn/q_einsum_1/w",
        lambda value: value[0].transpose(0, 2, 1).reshape(value.shape[1] * value.shape[3], value.shape[2]),
    ),
    (
        "paligemma.layers.0.q_proj.weight",
        "PaliGemma/llm/layers/attn/q_einsum/w",
        lambda value: value[0].transpose(0, 2, 1).reshape(value.shape[1] * value.shape[3], value.shape[2]),
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--openpi-root", default="../reference/openpi")
    parser.add_argument("--train-py", default=None)
    parser.add_argument("--base-params", required=True)
    parser.add_argument("--assets-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--fsdp-devices", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


def _load_official_train(train_py: Path):
    spec = importlib.util.spec_from_file_location("_authoritative_openpi_train", train_py)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import official train module: {train_py}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    loaded_source = Path(module.__file__ or "").resolve()
    if loaded_source != train_py:
        raise RuntimeError(f"Official train module source mismatch: expected={train_py}, loaded={loaded_source}")
    if not callable(module.init_train_state) or not callable(module.train_step):
        raise TypeError(f"Official train module is missing callable training functions: {train_py}")
    return module


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args],
        text=True,
        stderr=subprocess.STDOUT,
    ).strip()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _flatten_state(state, traverse_util) -> dict[str, Any]:
    return traverse_util.flatten_dict(state.to_pure_dict(), sep="/")


def _select(flat: dict[str, Any]) -> tuple[Any, ...]:
    missing = [path for _, path, _ in PARAMETER_SPECS if path not in flat]
    if missing:
        raise KeyError(f"Official JAX state is missing mapped paths: {missing}")
    return tuple(flat[path] for _, path, _ in PARAMETER_SPECS)


def _mapped_host(values: tuple[Any, ...]) -> tuple[np.ndarray, ...]:
    mapped = []
    for value, (_, _, transform) in zip(values, PARAMETER_SPECS, strict=True):
        mapped.append(np.asarray(transform(np.asarray(value)), dtype=np.float32))
    return tuple(mapped)


def _host_observation_fixture(raw_observation, augmented_observation, actions, noise, flow_time) -> dict[str, np.ndarray]:
    raw_pixels = np.stack([np.asarray(raw_observation.images[key]) for key in IMAGE_KEYS], axis=1)
    augmented_pixels = np.stack([np.asarray(augmented_observation.images[key]) for key in IMAGE_KEYS], axis=1)
    raw_pixels = raw_pixels.transpose(0, 1, 4, 2, 3).astype(np.float32, copy=False)
    augmented_pixels = augmented_pixels.transpose(0, 1, 4, 2, 3).astype(np.float32, copy=False)

    image_masks = np.stack(
        [np.asarray(augmented_observation.image_masks[key], dtype=np.bool_) for key in IMAGE_KEYS],
        axis=1,
    )
    prompt_ids = np.asarray(augmented_observation.tokenized_prompt, dtype=np.int64)
    prompt_mask = np.asarray(augmented_observation.tokenized_prompt_mask, dtype=np.bool_)
    image_ids = np.full((prompt_ids.shape[0], len(IMAGE_KEYS) * IMAGE_SEQ_LEN), IMAGE_TOKEN_ID, dtype=np.int64)
    image_attention = np.repeat(image_masks, IMAGE_SEQ_LEN, axis=1)
    attention_mask = np.concatenate((image_attention, prompt_mask), axis=1)
    input_ids = np.concatenate((image_ids, prompt_ids), axis=1)
    position_ids = np.cumsum(attention_mask.astype(np.int64), axis=1) - 1
    action_mask = np.zeros(np.asarray(actions).shape, dtype=np.bool_)
    action_mask[..., :7] = True

    return {
        "contract": np.asarray("enactive.openpi.pi05.official-jax-fixture.v2"),
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "raw_pixel_values": raw_pixels,
        "pixel_values": augmented_pixels,
        "image_masks": image_masks,
        "state": np.asarray(augmented_observation.state, dtype=np.float32),
        "actions": np.asarray(actions, dtype=np.float32),
        "action_mask": action_mask,
        "noise": np.asarray(noise, dtype=np.float32),
        "time": np.asarray(flow_time, dtype=np.float32),
    }


def main() -> None:
    args = parse_args()
    openpi_root = Path(args.openpi_root).expanduser().resolve()
    train_py = (
        Path(args.train_py).expanduser().resolve()
        if args.train_py is not None
        else openpi_root / "scripts" / "train.py"
    )
    base_params = Path(args.base_params).expanduser().resolve()
    assets_dir = Path(args.assets_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    official = _load_official_train(train_py)
    import flax.traverse_util as traverse_util
    from flax import nnx
    import jax
    import jax.numpy as jnp
    import optax
    from openpi.models import pi0 as official_pi0

    config = official._config.get_config("pi05_libero")
    data_assets = dataclasses.replace(config.data.assets, assets_dir=str(assets_dir))
    config = dataclasses.replace(
        config,
        data=dataclasses.replace(config.data, assets=data_assets),
        weight_loader=official._weight_loaders.CheckpointWeightLoader(str(base_params)),
        batch_size=int(args.batch_size),
        fsdp_devices=int(args.fsdp_devices),
        num_workers=int(args.num_workers),
        wandb_enabled=False,
    )
    if config.batch_size != 256 or config.ema_decay != 0.999:
        raise ValueError(f"Unexpected pi05_libero contract: batch={config.batch_size}, ema={config.ema_decay}")

    jax.config.update("jax_compilation_cache_dir", str(Path("~/.cache/jax").expanduser()))
    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)
    mesh = official.sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(
        mesh,
        jax.sharding.PartitionSpec(official.sharding.DATA_AXIS),
    )
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    data_loader = official._data_loader.create_data_loader(config, sharding=data_sharding, shuffle=True)
    batch = next(iter(data_loader))
    state, state_sharding = official.init_train_state(config, init_rng, mesh, resume=False)
    jax.block_until_ready(state)

    def gradient_probe(rng_key, train_state, train_batch):
        model = nnx.merge(train_state.model_def, train_state.params)
        model.train()

        def loss_fn(current_model, loss_rng, observation, target_actions):
            return jnp.mean(current_model.compute_loss(loss_rng, observation, target_actions, train=True))

        step_rng = jax.random.fold_in(rng_key, train_state.step)
        observation, target_actions = train_batch
        diff_state = nnx.DiffState(0, config.trainable_filter)
        loss, grads = nnx.value_and_grad(loss_fn, argnums=diff_state)(
            model,
            step_rng,
            observation,
            target_actions,
        )
        params = train_state.params.filter(config.trainable_filter)
        updates, new_opt_state = train_state.tx.update(grads, train_state.opt_state, params)
        new_params = optax.apply_updates(params, updates)
        nnx.update(model, new_params)
        new_params = nnx.state(model)
        new_state = dataclasses.replace(
            train_state,
            step=train_state.step + 1,
            params=new_params,
            opt_state=new_opt_state,
        )
        if train_state.ema_decay is not None:
            new_state = dataclasses.replace(
                new_state,
                ema_params=jax.tree.map(
                    lambda old, new: train_state.ema_decay * old + (1 - train_state.ema_decay) * new,
                    train_state.ema_params,
                    new_params,
                ),
            )
        return new_state, {
            "loss": loss,
            "grad_norm": optax.global_norm(grads),
            "grads": _select(_flatten_state(grads, traverse_util)),
            "optax_updates": _select(_flatten_state(updates, traverse_util)),
        }

    def forward_diagnostics(train_state, observation, target_actions, noise, flow_time):
        model = nnx.merge(train_state.model_def, train_state.params)
        model.train()
        vision_tokens, vision_details = model.PaliGemma.img(
            observation.images[IMAGE_KEYS[0]],
            train=False,
        )
        time_expanded = flow_time[..., None, None]
        noisy_actions = time_expanded * noise + (1 - time_expanded) * target_actions
        target_velocity = noise - target_actions
        prefix_tokens, prefix_mask, prefix_ar_mask = model.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(
            observation,
            noisy_actions,
            flow_time,
        )
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attention_mask = official_pi0.make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        (prefix_out, suffix_out), _ = model.PaliGemma.llm(
            [prefix_tokens, suffix_tokens],
            mask=attention_mask,
            positions=positions,
            adarms_cond=[None, adarms_cond],
        )
        pred_velocity = model.action_out_proj(suffix_out[:, -model.action_horizon :])
        diagnostics = {
            "loss_terms": jnp.mean(jnp.square(pred_velocity - target_velocity), axis=-1),
            "prefix_tokens_0": prefix_tokens[0],
            "suffix_tokens_0": suffix_tokens[0],
            "adarms_cond_0": adarms_cond[0],
            "prefix_out_0": prefix_out[0],
            "suffix_out_0": suffix_out[0],
            "pred_velocity_0": pred_velocity[0],
            "target_velocity_0": target_velocity[0],
            "vision_embeddings_0": vision_details["with_posemb"][0],
            "vision_post_norm_0": vision_details["encoded"][0],
            "vision_projected_0": vision_tokens[0],
            "vision_layer_00_attention_0": vision_details["encoder"]["block00"]["sa"][0],
            "vision_layer_00_post_attention_0": vision_details["encoder"]["block00"]["+sa"][0],
            "vision_layer_00_mlp_0": vision_details["encoder"]["block00"]["mlp"][0],
        }
        for layer_index in range(27):
            diagnostics[f"vision_layer_{layer_index:02d}_0"] = vision_details["encoder"][
                f"block{layer_index:02d}"
            ]["+mlp"][0]
        return diagnostics

    ptrain_step = jax.jit(
        functools.partial(official.train_step, config),
        in_shardings=(replicated_sharding, state_sharding, data_sharding),
        out_shardings=(state_sharding, replicated_sharding),
        donate_argnums=(1,),
    )

    old_values = _select(_flatten_state(state.params, traverse_util))
    old_host = _mapped_host(tuple(jax.device_get(old_values)))
    del old_values
    raw_observation, actions = jax.device_get(batch)
    step_rng = jax.random.fold_in(train_rng, state.step)
    preprocess_rng, noise_rng, time_rng = jax.random.split(step_rng, 3)
    augmented_observation = official._model.preprocess_observation(
        preprocess_rng,
        batch[0],
        train=True,
    )
    noise = jax.random.normal(noise_rng, batch[1].shape)
    flow_time = jax.random.beta(time_rng, 1.5, 1, batch[1].shape[:-2]) * 0.999 + 0.001
    augmented_host, noise_host, time_host = jax.device_get((augmented_observation, noise, flow_time))

    fixture = _host_observation_fixture(
        raw_observation,
        augmented_host,
        actions,
        noise_host,
        time_host,
    )
    fixture_path = output_dir / "official_jax_fixture.npz"
    np.savez_compressed(fixture_path, **fixture)
    del augmented_observation, noise, flow_time

    with official.sharding.set_mesh(mesh):
        new_state, info = ptrain_step(train_rng, state, batch)
    jax.block_until_ready((new_state, info))

    new_values = _select(_flatten_state(new_state.params, traverse_util))
    ema_values = _select(_flatten_state(new_state.ema_params, traverse_util))
    new_host = _mapped_host(tuple(jax.device_get(new_values)))
    ema_host = _mapped_host(tuple(jax.device_get(ema_values)))
    info_host = jax.device_get(info)
    step_host = int(new_state.step)
    del state, new_state, new_values, ema_values
    gc.collect()

    probe_state, probe_state_sharding = official.init_train_state(config, init_rng, mesh, resume=False)
    jax.block_until_ready(probe_state)
    probe_old_values = _select(_flatten_state(probe_state.params, traverse_util))
    probe_old_host = _mapped_host(tuple(jax.device_get(probe_old_values)))
    del probe_old_values
    for index, (direct_old, instrumented_old) in enumerate(zip(old_host, probe_old_host, strict=True)):
        if not np.array_equal(direct_old, instrumented_old):
            raise AssertionError(f"Reinitialized official parameter differs at mapped index {index}")
    diagnostic_observation = jax.device_put(
        jax.tree.map(lambda value: value[:1], augmented_host),
        replicated_sharding,
    )
    diagnostic_actions = jax.device_put(np.asarray(actions[:1]), replicated_sharding)
    diagnostic_noise = jax.device_put(np.asarray(noise_host[:1]), replicated_sharding)
    diagnostic_time = jax.device_put(np.asarray(time_host[:1]), replicated_sharding)
    pforward_diagnostics = jax.jit(
        forward_diagnostics,
        in_shardings=(
            probe_state_sharding,
            replicated_sharding,
            replicated_sharding,
            replicated_sharding,
            replicated_sharding,
        ),
        out_shardings=replicated_sharding,
    )
    with official.sharding.set_mesh(mesh):
        diagnostic_values = pforward_diagnostics(
            probe_state,
            diagnostic_observation,
            diagnostic_actions,
            diagnostic_noise,
            diagnostic_time,
        )
    jax.block_until_ready(diagnostic_values)
    diagnostic_host = jax.device_get(diagnostic_values)
    pgradient_probe = jax.jit(
        gradient_probe,
        in_shardings=(replicated_sharding, probe_state_sharding, data_sharding),
        out_shardings=(probe_state_sharding, replicated_sharding),
        donate_argnums=(1,),
    )
    with official.sharding.set_mesh(mesh):
        probe_new_state, probe = pgradient_probe(train_rng, probe_state, batch)
    jax.block_until_ready((probe_new_state, probe))

    probe_host = jax.device_get(probe)
    loss_internal_abs = abs(float(probe_host["loss"]) - float(info_host["loss"]))
    grad_norm_internal_abs = abs(float(probe_host["grad_norm"]) - float(info_host["grad_norm"]))
    if loss_internal_abs > 1e-6:
        raise AssertionError(f"Instrumented loss differs from train_step: probe={probe_host['loss']}, info={info_host['loss']}")
    if grad_norm_internal_abs > 1e-5:
        raise AssertionError(
            "Instrumented grad norm differs from train_step: "
            f"probe={probe_host['grad_norm']}, info={info_host['grad_norm']}"
        )
    probe_new_values = _select(_flatten_state(probe_new_state.params, traverse_util))
    probe_ema_values = _select(_flatten_state(probe_new_state.ema_params, traverse_util))
    probe_new_host = _mapped_host(tuple(jax.device_get(probe_new_values)))
    probe_ema_host = _mapped_host(tuple(jax.device_get(probe_ema_values)))
    selected_internal_consistency = []
    for index, (direct_new, instrumented_new, direct_ema, instrumented_ema) in enumerate(
        zip(new_host, probe_new_host, ema_host, probe_ema_host, strict=True)
    ):
        param_after_max_abs = float(np.max(np.abs(direct_new - instrumented_new), initial=0.0))
        ema_max_abs = float(np.max(np.abs(direct_ema - instrumented_ema), initial=0.0))
        if param_after_max_abs > 1e-7:
            raise AssertionError(f"Instrumented update differs from official train_step at mapped index {index}")
        if ema_max_abs > 1e-7:
            raise AssertionError(f"Instrumented EMA differs from official train_step at mapped index {index}")
        selected_internal_consistency.append(
            {
                "index": index,
                "param_after_max_abs": param_after_max_abs,
                "ema_max_abs": ema_max_abs,
            }
        )
    grad_host = _mapped_host(tuple(probe_host["grads"]))
    optax_update_host = _mapped_host(tuple(probe_host["optax_updates"]))

    arrays: dict[str, np.ndarray] = {
        "contract": np.asarray("enactive.openpi.pi05.official-jax-output.v2"),
        "loss": np.asarray(float(info_host["loss"]), dtype=np.float64),
        "grad_norm": np.asarray(float(info_host["grad_norm"]), dtype=np.float64),
        "probe_loss": np.asarray(float(probe_host["loss"]), dtype=np.float64),
        "probe_grad_norm": np.asarray(float(probe_host["grad_norm"]), dtype=np.float64),
        "param_norm": np.asarray(float(info_host["param_norm"]), dtype=np.float64),
        "step": np.asarray(step_host, dtype=np.int64),
        "ema_decay": np.asarray(float(config.ema_decay), dtype=np.float64),
    }
    for name, value in diagnostic_host.items():
        arrays[f"diagnostic_{name}"] = np.asarray(value, dtype=np.float32)
    parameter_metadata = []
    for index, ((name, jax_path, _), old, new, ema, grad, optax_update) in enumerate(
        zip(PARAMETER_SPECS, old_host, new_host, ema_host, grad_host, optax_update_host, strict=True)
    ):
        arrays[f"param_before_{index}"] = old
        arrays[f"param_after_{index}"] = new
        arrays[f"grad_{index}"] = grad
        arrays[f"optax_update_{index}"] = optax_update
        arrays[f"param_delta_{index}"] = new - old
        arrays[f"ema_{index}"] = ema
        parameter_metadata.append({"index": index, "name": name, "jax_path": jax_path, "shape": list(old.shape)})

    output_path = output_dir / "official_jax_step.npz"
    np.savez_compressed(output_path, **arrays)
    metadata = {
        "contract": "enactive.openpi.pi05.official-jax-metadata.v2",
        "authoritative_calls": {
            "data_loader": "openpi.training.data_loader.create_data_loader",
            "init_train_state": f"{train_py}:init_train_state",
            "train_step": f"{train_py}:train_step",
        },
        "openpi_root": str(openpi_root),
        "openpi_git_head": _git(openpi_root, "rev-parse", "HEAD"),
        "openpi_git_status": _git(openpi_root, "status", "--short"),
        "train_py": str(train_py),
        "train_py_sha256": _sha256(train_py),
        "base_params": str(base_params),
        "assets_dir": str(assets_dir),
        "jax_devices": [str(device) for device in jax.devices()],
        "batch_size": config.batch_size,
        "seed": config.seed,
        "fsdp_devices": config.fsdp_devices,
        "fixture": str(fixture_path),
        "output": str(output_path),
        "internal_consistency": {
            "loss_abs": loss_internal_abs,
            "grad_norm_abs": grad_norm_internal_abs,
            "selected_parameters": selected_internal_consistency,
        },
        "parameters": parameter_metadata,
    }
    (output_dir / "official_jax_step.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(f"official_jax_loss={float(info_host['loss']):.12g}")
    print(f"official_jax_grad_norm={float(info_host['grad_norm']):.12g}")
    print(f"fixture={fixture_path}")
    print(f"output={output_path}")


if __name__ == "__main__":
    main()

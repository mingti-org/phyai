#!/usr/bin/env python3
"""Run official Flax SigLIP block 0 from converted Enactive weights."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


LAYER_PREFIX = "understander.model.vision_tower.vision_model.encoder.layers.0"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--official-params", required=True)
    parser.add_argument("--official-output", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--fsdp-devices", type=int, default=4)
    return parser.parse_args()


def _load_layer(checkpoint: Path) -> dict[str, np.ndarray]:
    import json

    from safetensors import safe_open

    index = json.loads((checkpoint / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = index["weight_map"]
    keys = [key for key in weight_map if key.startswith(f"{LAYER_PREFIX}.")]
    by_shard: dict[str, list[str]] = {}
    for key in keys:
        by_shard.setdefault(weight_map[key], []).append(key)
    tensors = {}
    for shard, shard_keys in by_shard.items():
        with safe_open(checkpoint / shard, framework="np") as handle:
            tensors.update({key: handle.get_tensor(key) for key in shard_keys})
    return tensors


def _flax_parameters(weights: dict[str, np.ndarray]) -> dict:
    def value(suffix: str) -> np.ndarray:
        return np.asarray(weights[f"{LAYER_PREFIX}.{suffix}"], dtype=np.float32)

    def dense(prefix: str) -> dict[str, np.ndarray]:
        return {
            "kernel": value(f"{prefix}.weight").T,
            "bias": value(f"{prefix}.bias"),
        }

    def attention_dense(prefix: str) -> dict[str, np.ndarray]:
        kernel = value(f"self_attn.{prefix}_proj.weight").T.reshape(1152, 16, 72)
        bias = value(f"self_attn.{prefix}_proj.bias").reshape(16, 72)
        return {"kernel": kernel, "bias": bias}

    out_kernel = value("self_attn.out_proj.weight").T.reshape(16, 72, 1152)
    return {
        "LayerNorm_0": {
            "scale": value("layer_norm1.weight"),
            "bias": value("layer_norm1.bias"),
        },
        "MultiHeadDotProductAttention_0": {
            "query": attention_dense("q"),
            "key": attention_dense("k"),
            "value": attention_dense("v"),
            "out": {
                "kernel": out_kernel,
                "bias": value("self_attn.out_proj.bias"),
            },
        },
        "LayerNorm_1": {
            "scale": value("layer_norm2.weight"),
            "bias": value("layer_norm2.bias"),
        },
        "MlpBlock_0": {
            "Dense_0": dense("mlp.fc1"),
            "Dense_1": dense("mlp.fc2"),
        },
    }


def _official_flax_parameters(params_path: Path) -> tuple[dict, dict]:
    from flax import traverse_util
    from flax.nnx import traversals
    from openpi.models import model

    restored = model.restore_params(params_path, restore_type=np.ndarray)
    flat = traversals.flatten_mapping(restored["PaliGemma"], sep="/")
    suffix = "/value" if "img/embedding/kernel/value" in flat else ""

    def value(path: str) -> np.ndarray:
        return np.asarray(flat[f"img/Transformer/encoderblock/{path}{suffix}"][0], dtype=np.float32)

    block_parameters = {
        "LayerNorm_0": {
            "scale": value("LayerNorm_0/scale"),
            "bias": value("LayerNorm_0/bias"),
        },
        "MultiHeadDotProductAttention_0": {
            name: {
                "kernel": value(f"MultiHeadDotProductAttention_0/{name}/kernel"),
                "bias": value(f"MultiHeadDotProductAttention_0/{name}/bias"),
            }
            for name in ("query", "key", "value", "out")
        },
        "LayerNorm_1": {
            "scale": value("LayerNorm_1/scale"),
            "bias": value("LayerNorm_1/bias"),
        },
        "MlpBlock_0": {
            "Dense_0": {
                "kernel": value("MlpBlock_0/Dense_0/kernel"),
                "bias": value("MlpBlock_0/Dense_0/bias"),
            },
            "Dense_1": {
                "kernel": value("MlpBlock_0/Dense_1/kernel"),
                "bias": value("MlpBlock_0/Dense_1/bias"),
            },
        },
    }
    encoder_flat = {}
    prefix = "img/Transformer/"
    for name, parameter in flat.items():
        if not name.startswith(prefix):
            continue
        relative_name = name.removeprefix(prefix)
        if suffix and relative_name.endswith(suffix):
            relative_name = relative_name.removesuffix(suffix)
        encoder_flat[relative_name] = np.asarray(parameter)
    return block_parameters, traverse_util.unflatten_dict(encoder_flat, sep="/")


def main() -> None:
    args = parse_args()

    from flax import traverse_util
    import jax
    import jax.numpy as jnp
    from openpi.models import siglip
    from openpi.training import sharding

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    official_params_path = Path(args.official_params).expanduser().resolve()
    official_output = Path(args.official_output).expanduser().resolve()
    weights = _load_layer(checkpoint)
    enactive_parameters = _flax_parameters(weights)
    parameters, encoder_parameters = _official_flax_parameters(official_params_path)
    with np.load(official_output, allow_pickle=False) as official:
        inputs = np.asarray(official["diagnostic_vision_embeddings_0"], dtype=np.float32)[None]
        expected = {
            "attention": np.asarray(official["diagnostic_vision_layer_00_attention_0"]),
            "post_attention": np.asarray(official["diagnostic_vision_layer_00_post_attention_0"]),
            "mlp": np.asarray(official["diagnostic_vision_layer_00_mlp_0"]),
            "output": np.asarray(official["diagnostic_vision_layer_00_0"]),
        }

    block = siglip.Encoder1DBlock(
        mlp_dim=4304,
        num_heads=16,
        dropout=0.0,
        dtype_mm="bfloat16",
    )
    (output, details), mutable = jax.jit(
        lambda x: block.apply(
            {"params": parameters},
            x.astype(jnp.bfloat16),
            deterministic=True,
            capture_intermediates=True,
            mutable=["intermediates"],
        )
    )(jnp.asarray(inputs))
    output, details, mutable = jax.device_get((output, details, mutable))

    mesh = sharding.make_mesh(int(args.fsdp_devices))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    encoder_shape = jax.tree.map(
        lambda value: jax.ShapeDtypeStruct(value.shape, value.dtype),
        encoder_parameters,
    )
    encoder_sharding = sharding.fsdp_sharding(encoder_shape, mesh)
    encoder_parameters = jax.device_put(encoder_parameters, encoder_sharding)
    encoder = siglip.Encoder(
        depth=27,
        mlp_dim=4304,
        num_heads=16,
        dropout=0.0,
        scan=True,
        dtype_mm="bfloat16",
    )
    scanned_forward = jax.jit(
        lambda params, x: encoder.apply(
            {"params": params},
            x.astype(jnp.bfloat16),
            deterministic=True,
        ),
        in_shardings=(encoder_sharding, replicated),
        out_shardings=replicated,
    )
    with sharding.set_mesh(mesh):
        scanned_output, scanned_details = scanned_forward(
            encoder_parameters,
            jax.device_put(jnp.asarray(inputs), replicated),
        )
    scanned_output, scanned_details = jax.device_get((scanned_output, scanned_details))

    arrays: dict[str, np.ndarray] = {
        "contract": np.asarray("enactive.openpi.pi05.flax-siglip-block-probe.v1"),
        "input": inputs[0],
        "attention": np.asarray(details["sa"][0], dtype=np.float32),
        "post_attention": np.asarray(details["+sa"][0], dtype=np.float32),
        "mlp": np.asarray(details["mlp"][0], dtype=np.float32),
        "output": np.asarray(output[0], dtype=np.float32),
        "scanned_attention": np.asarray(scanned_details["block00"]["sa"][0], dtype=np.float32),
        "scanned_post_attention": np.asarray(scanned_details["block00"]["+sa"][0], dtype=np.float32),
        "scanned_mlp": np.asarray(scanned_details["block00"]["mlp"][0], dtype=np.float32),
        "scanned_output": np.asarray(scanned_details["block00"]["+mlp"][0], dtype=np.float32),
        "scanned_encoded": np.asarray(scanned_output[0], dtype=np.float32),
    }
    flat_official_parameters = traverse_util.flatten_dict(parameters, sep="/")
    flat_enactive_parameters = traverse_util.flatten_dict(enactive_parameters, sep="/")
    for name, official_value in flat_official_parameters.items():
        enactive_value = flat_enactive_parameters[name]
        difference = enactive_value.astype(np.float64) - official_value.astype(np.float64)
        arrays[f"parameter_difference/{name}"] = difference.astype(np.float32)
        print(
            f"parameter/{name}: max_abs={np.abs(difference).max():.12g} "
            f"different={np.count_nonzero(difference)}"
        )
    flat_intermediates = traverse_util.flatten_dict(mutable["intermediates"], sep="/")
    for name, captured in flat_intermediates.items():
        values = captured if isinstance(captured, tuple) else (captured,)
        for index, value in enumerate(values):
            arrays[f"intermediate/{name}/{index}"] = np.asarray(value[0], dtype=np.float32)

    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **arrays)
    for name in ("attention", "post_attention", "mlp", "output"):
        difference = arrays[name].astype(np.float64) - expected[name].astype(np.float64)
        denominator = np.linalg.norm(expected[name].reshape(-1).astype(np.float64))
        print(
            f"{name}: max_abs={np.abs(difference).max():.12g} "
            f"relative_l2={np.linalg.norm(difference.reshape(-1)) / denominator:.12g}"
        )
        scanned_difference = arrays[f"scanned_{name}"].astype(np.float64) - expected[name].astype(np.float64)
        print(
            f"scanned_{name}: max_abs={np.abs(scanned_difference).max():.12g} "
            f"relative_l2={np.linalg.norm(scanned_difference.reshape(-1)) / denominator:.12g}"
        )
    print("intermediates=" + ",".join(sorted(flat_intermediates)))
    print(f"output={output_path}")


if __name__ == "__main__":
    main()

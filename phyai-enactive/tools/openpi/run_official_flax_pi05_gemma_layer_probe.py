#!/usr/bin/env python3
"""Unroll official OpenPI Flax Pi0.5 Gemma blocks and capture every stage."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-params", required=True)
    parser.add_argument("--enactive-input", required=True)
    parser.add_argument("--official-output", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--fsdp-devices", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import jax
    import jax.numpy as jnp
    from openpi.models import gemma, lora, model
    from openpi.training import sharding

    input_path = Path(args.enactive_input).expanduser().resolve()
    with np.load(input_path, allow_pickle=False) as source:
        prefix = np.asarray(source["initial_und"], dtype=np.float32)[None]
        suffix = np.asarray(source["initial_gen"], dtype=np.float32)[None]
        attention_mask = np.asarray(source["attention_mask"], dtype=np.bool_)[None, None]
        und_len = int(source["und_len"])
    with np.load(Path(args.official_output).expanduser().resolve(), allow_pickle=False) as official:
        adarms_cond = np.asarray(official["diagnostic_adarms_cond_0"], dtype=np.float32)[None]
        expected_prefix = np.asarray(official["diagnostic_prefix_out_0"], dtype=np.float32)
        expected_suffix = np.asarray(official["diagnostic_suffix_out_0"], dtype=np.float32)

    input_mask = np.any(attention_mask[:, 0], axis=-1)
    positions = np.cumsum(input_mask.astype(np.int32), axis=1) - 1
    restored = model.restore_params(
        Path(args.official_params).expanduser().resolve(), restore_type=np.ndarray
    )
    llm_params = restored["PaliGemma"]["llm"]
    layers_host = llm_params["layers"]
    final_und_host = llm_params["final_norm"]
    final_gen_host = llm_params["final_norm_1"]
    del restored, llm_params
    gc.collect()

    mesh = sharding.make_mesh(int(args.fsdp_devices))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    def put_fsdp(tree):
        shapes = jax.tree.map(lambda value: jax.ShapeDtypeStruct(value.shape, value.dtype), tree)
        shardings = sharding.fsdp_sharding(shapes, mesh)
        return jax.device_put(tree, shardings)

    layers = put_fsdp(layers_host)
    final_und_params = put_fsdp(final_und_host)
    final_gen_params = put_fsdp(final_gen_host)
    del layers_host, final_und_host, final_gen_host
    gc.collect()

    configs = (gemma.get_config("gemma_2b"), gemma.get_config("gemma_300m"))
    und_norm = gemma.RMSNorm()
    gen_norm = gemma.RMSNorm()
    attention = gemma.Attention(configs=configs)
    und_mlp = lora.FeedForward(features=configs[0].width, hidden_dim=configs[0].mlp_dim)
    gen_mlp = lora.FeedForward(features=configs[1].width, hidden_dim=configs[1].mlp_dim)

    def layer_forward(params, und_hidden, gen_hidden, current_positions, current_mask, condition):
        pre_attn_und, und_gate = und_norm.apply(
            {"params": params["pre_attention_norm"]}, und_hidden, None
        )
        pre_attn_gen, gen_gate = gen_norm.apply(
            {"params": params["pre_attention_norm_1"]}, gen_hidden, condition
        )
        (attn_und, attn_gen), _ = attention.apply(
            {"params": params["attn"]},
            [pre_attn_und, pre_attn_gen],
            current_positions,
            current_mask,
            None,
        )
        post_attn_und = gemma._gated_residual(und_hidden, attn_und, und_gate)
        post_attn_gen = gemma._gated_residual(gen_hidden, attn_gen, gen_gate)
        pre_ffn_und, und_ffn_gate = und_norm.apply(
            {"params": params["pre_ffw_norm"]}, post_attn_und, None
        )
        pre_ffn_gen, gen_ffn_gate = gen_norm.apply(
            {"params": params["pre_ffw_norm_1"]}, post_attn_gen, condition
        )
        mlp_und = und_mlp.apply({"params": params["mlp"]}, pre_ffn_und)
        mlp_gen = gen_mlp.apply({"params": params["mlp_1"]}, pre_ffn_gen)
        block_und = gemma._gated_residual(post_attn_und, mlp_und, und_ffn_gate)
        block_gen = gemma._gated_residual(post_attn_gen, mlp_gen, gen_ffn_gate)
        return (
            block_und,
            block_gen,
            pre_attn_und,
            pre_attn_gen,
            attn_und,
            attn_gen,
            post_attn_und,
            post_attn_gen,
            pre_ffn_und,
            pre_ffn_gen,
            mlp_und,
            mlp_gen,
        )

    compiled_layer = jax.jit(layer_forward)
    und_hidden = jax.device_put(jnp.asarray(prefix, dtype=jnp.bfloat16), replicated)
    gen_hidden = jax.device_put(jnp.asarray(suffix, dtype=jnp.bfloat16), replicated)
    device_positions = jax.device_put(jnp.asarray(positions), replicated)
    device_mask = jax.device_put(jnp.asarray(attention_mask), replicated)
    condition = jax.device_put(jnp.asarray(adarms_cond), replicated)
    arrays: dict[str, np.ndarray] = {
        "contract": np.asarray("enactive.openpi.pi05.official-flax-gemma-layer-probe.v1"),
        "und_len": np.asarray(und_len, dtype=np.int64),
    }
    stage_names = (
        "block_und",
        "block_gen",
        "pre_attn_und",
        "pre_attn_gen",
        "attn_und",
        "attn_gen",
        "post_attn_und",
        "post_attn_gen",
        "pre_ffn_und",
        "pre_ffn_gen",
        "mlp_und",
        "mlp_gen",
    )
    with sharding.set_mesh(mesh):
        for index in range(18):
            layer_params = jax.tree.map(
                lambda value, _index=index: value[_index],
                layers,
            )
            outputs = compiled_layer(
                layer_params,
                und_hidden,
                gen_hidden,
                device_positions,
                device_mask,
                condition,
            )
            jax.block_until_ready(outputs)
            host = jax.device_get(outputs)
            for name, value in zip(stage_names, host, strict=True):
                arrays[f"layer_{index:02d}_{name}"] = np.asarray(value[0], dtype=np.float32)
            und_hidden, gen_hidden = outputs[:2]

    def final_und(params, hidden):
        return und_norm.apply({"params": params}, hidden, None)[0]

    def final_gen(params, hidden, current_condition):
        return gen_norm.apply({"params": params}, hidden, current_condition)[0]

    final_prefix = jax.jit(final_und)(final_und_params, und_hidden)
    final_suffix = jax.jit(final_gen)(final_gen_params, gen_hidden, condition)
    final_prefix, final_suffix = jax.device_get((final_prefix, final_suffix))
    arrays["final_prefix"] = np.asarray(final_prefix[0], dtype=np.float32)
    arrays["final_suffix"] = np.asarray(final_suffix[0], dtype=np.float32)
    arrays["expected_prefix"] = expected_prefix
    arrays["expected_suffix"] = expected_suffix

    for name, expected, actual in (
        ("prefix", expected_prefix, arrays["final_prefix"]),
        ("suffix", expected_suffix, arrays["final_suffix"]),
    ):
        difference = actual.astype(np.float64) - expected.astype(np.float64)
        relative_l2 = np.linalg.norm(difference.reshape(-1)) / np.linalg.norm(expected.reshape(-1))
        print(
            f"{name}: max_abs={np.max(np.abs(difference)):.12g} "
            f"relative_l2={relative_l2:.12g}"
        )

    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **arrays)
    print(f"output={output_path}")


if __name__ == "__main__":
    main()

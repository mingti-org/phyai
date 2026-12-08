#!/usr/bin/env python3
"""Evaluate the official OpenPI JAX attention formula on captured Pi0.5 layers."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import jax
    import jax.numpy as jnp

    input_path = Path(args.input).expanduser().resolve()
    with np.load(input_path, allow_pickle=False) as source:
        contract = str(source["contract"].item())
        if contract != "enactive.openpi.pi05.gemma-layer-probe.v1":
            raise ValueError(f"Unexpected input contract: {contract}")
        queries = np.stack([source[f"layer_{index:02d}_query"] for index in range(18)])
        keys = np.stack([source[f"layer_{index:02d}_key"] for index in range(18)])
        values = np.stack([source[f"layer_{index:02d}_value"] for index in range(18)])
        mask = np.asarray(source["attention_mask"], dtype=np.bool_)
        query_scale = float(source["query_scale"])
        groups = int(source["num_key_value_groups"])

    if len(jax.devices()) != 4:
        raise RuntimeError(f"Expected exactly four visible JAX devices, got {jax.devices()}")

    def official_attention(query, key, value, attention_mask):
        dtype = query.dtype
        scaled_query = query * query_scale
        batch, sequence, query_heads, head_dim = scaled_query.shape
        key_value_heads = key.shape[2]
        grouped_query = scaled_query.reshape(batch, sequence, key_value_heads, groups, head_dim)
        logits = jnp.einsum(
            "btkgh,bskh->bkgts",
            grouped_query,
            key,
            preferred_element_type=jnp.float32,
        )
        masked_logits = jnp.where(attention_mask[:, None, None, :, :], logits, -2.3819763e38)
        probabilities = jax.nn.softmax(masked_logits, axis=-1).astype(dtype)
        encoded = jnp.einsum("bkgts,bskh->btkgh", probabilities, value)
        return encoded.reshape(batch, sequence, query_heads, head_dim)

    def forward_backward(query, key, value, attention_mask, cotangent):
        def forward(q, k, v):
            return official_attention(q, k, v, attention_mask)

        output, pullback = jax.vjp(forward, query, key, value)
        query_grad, key_grad, value_grad = pullback(cotangent)
        return output, query_grad, key_grad, value_grad

    parallel_probe = jax.pmap(forward_backward, axis_name="layer_device")
    padded_layers = 20
    pad = padded_layers - queries.shape[0]
    queries = np.pad(queries, ((0, pad), (0, 0), (0, 0), (0, 0)))
    keys = np.pad(keys, ((0, pad), (0, 0), (0, 0), (0, 0)))
    values = np.pad(values, ((0, pad), (0, 0), (0, 0), (0, 0)))
    mask_batch = np.broadcast_to(mask, (padded_layers, *mask.shape)).copy()
    cotangent = np.sin(np.arange(np.prod(queries.shape[1:]), dtype=np.float32) * 0.001).reshape(
        queries.shape[1:]
    )
    cotangents = np.broadcast_to(cotangent, queries.shape).copy()

    outputs = []
    query_grads = []
    key_grads = []
    value_grads = []
    for start in range(0, padded_layers, 4):
        result = parallel_probe(
            jnp.asarray(queries[start : start + 4], dtype=jnp.bfloat16)[:, None],
            jnp.asarray(keys[start : start + 4], dtype=jnp.bfloat16)[:, None],
            jnp.asarray(values[start : start + 4], dtype=jnp.bfloat16)[:, None],
            jnp.asarray(mask_batch[start : start + 4])[:, None],
            jnp.asarray(cotangents[start : start + 4], dtype=jnp.bfloat16)[:, None],
        )
        host = jax.device_get(result)
        outputs.append(np.asarray(host[0][:, 0], dtype=np.float32))
        query_grads.append(np.asarray(host[1][:, 0], dtype=np.float32))
        key_grads.append(np.asarray(host[2][:, 0], dtype=np.float32))
        value_grads.append(np.asarray(host[3][:, 0], dtype=np.float32))

    arrays = {
        "contract": np.asarray("enactive.openpi.pi05.official-jax-attention-layer-probe.v1"),
        "source": np.asarray(str(input_path)),
        "cotangent": cotangent,
        "output": np.concatenate(outputs, axis=0)[:18],
        "query_grad": np.concatenate(query_grads, axis=0)[:18],
        "key_grad": np.concatenate(key_grads, axis=0)[:18],
        "value_grad": np.concatenate(value_grads, axis=0)[:18],
    }
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **arrays)
    print(f"devices={jax.devices()}")
    print(f"output={output_path}")


if __name__ == "__main__":
    main()

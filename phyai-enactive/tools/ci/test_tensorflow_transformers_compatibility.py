"""The optional TensorFlow stack must coexist with the shared Torch runtime."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("first", ["tensorflow", "transformers"])
def test_tensorflow_keras_and_transformers_work_without_backend_overrides(tmp_path: Path, first: str) -> None:
    if importlib.util.find_spec("tensorflow") is None:
        pytest.skip("The optional ManiSkill TensorFlow dependencies are not installed")

    environment = os.environ.copy()
    for name in ("USE_TF", "USE_TORCH", "FORCE_TF_AVAILABLE", "TF_USE_LEGACY_KERAS", "KERAS_BACKEND"):
        environment.pop(name, None)
    environment.update(
        CUDA_VISIBLE_DEVICES="",
        JAX_PLATFORMS="cpu",
        TF_NUM_INTEROP_THREADS="1",
        TF_NUM_INTRAOP_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    code = f"""
import importlib
importlib.import_module({first!r})
if {first!r} == 'transformers':
    from transformers import Trainer, TFBertModel
import tensorflow as tf
import keras
import tf_keras
import torch
from transformers import BertConfig, TFBertModel, Trainer
from transformers.utils import is_tf_available, is_torch_available

assert is_tf_available() and is_torch_available()
assert int(keras.__version__.split('.')[0]) == 3
assert tf_keras.__version__.split('.')[:2] == tf.__version__.split('.')[:2]
assert Trainer.__name__ == 'Trainer'

# Exercise the native Keras 3 path and the compatibility API used by Transformers.
for layers in (keras.layers, tf_keras.layers):
    layer = layers.Dense(2)
    with tf.GradientTape() as tape:
        loss = tf.reduce_sum(layer(tf.ones([1, 3])))
    assert all(value is not None for value in tape.gradient(loss, layer.trainable_variables))

model = TFBertModel(BertConfig(vocab_size=16, hidden_size=8, num_hidden_layers=1,
                              num_attention_heads=2, intermediate_size=16))
with tf.GradientTape() as tape:
    hidden = model(tf.constant([[1, 2]]), training=True).last_hidden_state
    loss = tf.reduce_sum(hidden ** 2)
assert tuple(hidden.shape) == (1, 2, 8)
assert any(value is not None for value in tape.gradient(loss, model.trainable_variables))
assert torch.tensor([2.]).square().item() == 4.

# OpenPI/checkpoint imports may add JAX to this same environment.
if importlib.util.find_spec('jax') is not None:
    import jax.numpy as jnp
    assert float(jnp.array([2.]).sum()) == 2.
print('TensorFlow/Keras3/tf-keras/Transformers/Torch compatibility PASS')
"""
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=environment,
        text=True,
        capture_output=True,
        timeout=600,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr

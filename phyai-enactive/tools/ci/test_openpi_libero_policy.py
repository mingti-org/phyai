from __future__ import annotations

import json
import inspect
import multiprocessing
from pathlib import Path
import socket
import time
from types import SimpleNamespace
import urllib.error
import urllib.request

import json_numpy
import numpy as np
import pytest
import torch
import websockets.sync.client

from cli.commands import openpi
from enactive.core.checkpoint.openpi_orbax import (
    latest_official_orbax_checkpoint,
    validate_official_orbax_checkpoint,
    validate_official_policy_checkpoint,
)
from enactive.core.checkpoint.policy_normalization import (
    PolicyNormalizer,
    load_policy_normalization_stats,
    resolve_policy_normalization_path,
)
from enactive.runtime.client.openpi import (
    HttpPolicyClient,
    OpenPIWebsocketBridge,
    libero_openpi_to_canonical,
    pack_openpi,
    unpack_openpi,
)
from enactive.core.common.quantiles import normalize_quantiles, unnormalize_quantiles
from enactive.core.common.executables import resolve_executable
from enactive.data.trajectory import libero as libero_data
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.modeling.models.layerwise.action_flow.model import ActionFlowCore
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.modeling.ops.arithmetic_spec import PIXEL_NORM_FP32_DIVIDE_EAGER, PIXEL_NORM_TENSOR_RESCALE_EAGER
from enactive.modeling.models.layerwise.action_flow.runtime import (
    OPENPI_MODEL_STATE_DIM as MODEL_STATE_DIM,
    build_pi05_policy_inputs,
    configure_pi05_policy_input_runtime,
    infer_action_flow_policy,
    infer_stateless_policy_batch,
    resolve_pi05_tokenizer_path,
)
from enactive.core.prompt.config import load_prompt_adapter
from enactive.runtime.inference.common import (
    InferencePrecision,
    InferenceRuntime,
    load_inference_runtime,
)
from enactive.runtime.inference.manipulation import handler as manipulation_handler
from enactive.runtime.simulator.base import SimulatorObservation
from enactive.runtime.simulator.canonical import CanonicalAdapter
from scripts.entrypoints.eval import openpi_libero_paired_eval, wait_for_openpi_libero_eval
from scripts.entrypoints.eval.openpi_libero_suite import (
    _libero_gpu_environment,
    _parse_suite_log,
    _suite_result_complete,
)


class _Tokenizer:
    def encode(self, text: str, add_bos: bool = False) -> list[int]:
        values = [len(text) + 10]
        return [2, *values] if add_bos else values


@pytest.mark.parametrize("pixel_selection", [PIXEL_NORM_TENSOR_RESCALE_EAGER, PIXEL_NORM_FP32_DIVIDE_EAGER])
@pytest.mark.parametrize("right_camera", ["absent", "dense", "mixed"])
def test_pi05_stateless_batch_preserves_single_input_contract(monkeypatch, pixel_selection, right_camera):
    from enactive.modeling.models.layerwise.action_flow import runtime

    class TestPolicy(LayerwiseModel):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.anchor = torch.nn.Parameter(torch.zeros(()))
            self.config = SimpleNamespace(operator=lambda name: pixel_selection)
            self._execution = ActionFlowCore()
            self.stream_capabilities = SimpleNamespace(supports_stateful_policy=False)
            self.understander = SimpleNamespace(config=SimpleNamespace(
                vision_config=SimpleNamespace(image_size=8, patch_size=4)
            ))
            self._pi05_policy_normalizer = SimpleNamespace(normalize_state=lambda state: state)
            self._pi05_policy_tokenizer = _Tokenizer()
            self._pi05_policy_max_token_len = 12
            self._pi05_policy_image_token_id = 100
            self._pi05_policy_image_seq_len = 4

        def infer_policy(self, inputs):
            self.last_inputs = inputs
            return {"action_pred_full": inputs["initial_noise"] + inputs["action_input"]["state"][:, None]}

        def decode_policy_actions(self, output, *, proprio_state):
            return output["action_pred_full"][0, :, :len(proprio_state)].cpu().numpy()

    model = TestPolicy()
    images = np.arange(2 * 11 * 9 * 3, dtype=np.int64).astype(np.uint8).reshape(2, 11, 9, 3)
    views = {"base": images, "left_wrist": torch.from_numpy(images.copy()).permute(0, 3, 1, 2)}
    if right_camera == "dense":
        views["right_wrist"] = np.zeros_like(images)
    elif right_camera == "mixed":
        views["right_wrist"] = [None, images[1]]
    instructions = ["Align gripper", "Lift"]
    states = np.asarray([[0.1, -0.4], [0.6, 0.3]], dtype=np.float32)
    noise = torch.ones(2, 3, 32)
    baseline = [
        model.build_policy_inputs(
            instruction=instruction,
            rgb_views={name: frames[index] for name, frames in views.items()},
            proprio_state=states[index],
            device=torch.device("cpu"),
        )
        for index, instruction in enumerate(instructions)
    ]
    batch_shapes = []
    original = runtime.to_image_batch_tensor

    def record_batch(images, *, device):
        batch_shapes.append(tuple(images.shape))
        return original(images, device=device)

    monkeypatch.setattr(runtime, "to_image_batch_tensor", record_batch)
    result = infer_stateless_policy_batch(
        model, instructions=instructions, rgb_views=views, proprio_state=states, initial_noise=noise
    )
    assert len(batch_shapes) == {"absent": 2, "dense": 3, "mixed": 2}[right_camera]
    for key in ("input_ids", "attention_mask", "position_ids", "pixel_values"):
        torch.testing.assert_close(model.last_inputs[key], torch.cat([row[key] for row in baseline]), rtol=0, atol=0)
    torch.testing.assert_close(result["proprio"], torch.from_numpy(states), rtol=0, atol=0)
    torch.testing.assert_close(result["actions"], noise[..., :2] + torch.from_numpy(states)[:, None], rtol=0, atol=0)
    assert model.last_inputs["initial_noise"] is noise

    single_builder = model.build_policy_inputs
    calls = []

    def record_row(**kwargs):
        calls.append(kwargs["instruction"])
        return single_builder(**kwargs)

    monkeypatch.setattr(model, "build_policy_inputs", record_row)
    batch_shapes.clear()
    fallback = infer_stateless_policy_batch(
        model, instructions=instructions, rgb_views=views, proprio_state=states, initial_noise=noise
    )
    assert calls == instructions and not batch_shapes
    torch.testing.assert_close(fallback["actions"], result["actions"], rtol=0, atol=0)


class _Handler:
    metadata = {"policy": "test"}

    def infer(self, observation):
        return {"actions": np.asarray(observation["state"], dtype=np.float32)[None, :]}


def _serve(port: int) -> None:
    OpenPIWebsocketBridge(_Handler().infer, host="127.0.0.1", port=port, metadata=_Handler.metadata).serve_forever()


def _free_port() -> int:
    try:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])
    except PermissionError:
        pytest.skip("loopback sockets are disabled in this execution sandbox")


def _stats(dim: int) -> dict[str, list[float]]:
    return {
        "q01": np.linspace(-2.0, -1.0, dim, dtype=np.float32).tolist(),
        "q99": np.linspace(1.0, 3.0, dim, dtype=np.float32).tolist(),
    }


def test_libero_dataset_backend_does_not_construct_pi_model_inputs() -> None:
    source = (
        Path(__file__).resolve().parents[2]
        / "enactive/data/trajectory/libero.py"
    ).read_text(encoding="utf-8")
    assert "enactive.modeling.models" not in source
    assert "sentencepiece" not in source
    assert "input_ids" not in source
    assert "pixel_values" not in source
    assert "action_mask" not in source


@pytest.mark.parametrize("inspect_sample", [False, True])
@pytest.mark.parametrize("with_feature_shapes", [False, True])
def test_libero_builder_exports_physical_modalities_without_loading_extra_samples(
    monkeypatch, inspect_sample, with_feature_shapes,
) -> None:
    inspected = []

    class Dataset:
        info = {
            "fps": 10,
            "robot_type": "panda",
            "features": {
                "image": {"shape": [128, 256, 3]},
                "wrist_image": {"shape": [192, 224, 3]},
                "state": {"shape": [8]},
                "actions": {"shape": [7]},
            } if with_feature_shapes else {},
        }
        # Feature shapes must own physical widths when statistics carry padding.
        norm_stats = {"state": _stats(8), "actions": _stats(7)}

        def __init__(self, *args, **kwargs):
            if with_feature_shapes:
                self.norm_stats = {
                    key: {name: values + [0.0] * (32 - len(values)) for name, values in stats.items()}
                    for key, stats in self.norm_stats.items()
                }

        def __len__(self):
            return 2

        def __getitem__(self, index):
            inspected.append(index)
            return {"actions": np.zeros((10, 7)), "state": np.zeros(8)}

        def clear_runtime_caches(self):
            pass

    monkeypatch.setattr(libero_data, "OpenPILiberoDataset", Dataset)
    result = libero_data.build_libero_trajectory_data(
        config={"datasets": [{"path": "unused", "sample_fraction": 0.5}]},
        training_args=SimpleNamespace(seed=42),
        action_horizon=10,
        world_size=1,
        rank=0,
        is_main_process=False,
        inspect_sample=inspect_sample,
    )

    metadata = result.checkpoint_metadata["libero"]
    modalities = metadata["modalities"]
    assert list(modalities["video"]) == ["base", "left_wrist"]
    assert modalities["video"]["base"]["source_key"] == "image"
    assert modalities["video"]["left_wrist"]["source_key"] == "wrist_image"
    assert modalities["state"]["state"]["shape"] == [8]
    assert modalities["action"]["actions"]["shape"] == [7]
    assert metadata["statistics"] == {
        "state": {"state": result.norm_stats["state"]},
        "action": {"actions": result.norm_stats["action"]},
    }
    assert inspected == ([0] if inspect_sample else [])
    assert len(result.train_dataset) == 1
    if with_feature_shapes:
        assert modalities["video"]["base"]["resolution"] == [256, 128]
        assert modalities["video"]["left_wrist"]["resolution"] == [224, 192]
    else:
        assert "resolution" not in modalities["video"]["base"]


def test_openpi_quantile_normalization_round_trips_first_seven_dims() -> None:
    stats = _stats(7)
    value = np.asarray([[0.1, -0.4, 0.3, 0.8, -0.2, 0.0, 1.1]], dtype=np.float32)
    normalized = normalize_quantiles(value, stats)
    restored = unnormalize_quantiles(normalized, stats)
    np.testing.assert_allclose(restored, value, rtol=0.0, atol=2e-7)


def test_libero_client_maps_observation_before_canonical_server_parses_it(tmp_path) -> None:
    request = {
        "observation/image": np.full((224, 224, 3), 127, dtype=np.uint8),
        "observation/wrist_image": np.full((224, 224, 3), 63, dtype=np.uint8),
        "observation/state": np.arange(8, dtype=np.float32) / 10.0,
        "prompt": "pick_up_the_mug",
    }

    canonical_request = libero_openpi_to_canonical(request)
    observation = CanonicalAdapter(debug_dir_fallback=tmp_path).parse_request(canonical_request)

    assert observation.task_type == "libero"
    assert set(observation.rgb_views) == {"base", "left_wrist"}
    np.testing.assert_allclose(observation.proprio_state, request["observation/state"])

    normalizer = PolicyNormalizer({"state": _stats(8), "actions": _stats(7)})
    np.testing.assert_allclose(
        normalizer.normalize_state(observation.proprio_state),
        normalize_quantiles(request["observation/state"], _stats(8)),
    )


def test_policy_normalizer_accepts_openpi_trailing_model_width_padding() -> None:
    state = _stats(8)
    actions = _stats(7)
    for stats, padding in ((state, 24), (actions, 25)):
        stats["q01"] = [*stats["q01"], *([0.0] * padding)]
        stats["q99"] = [*stats["q99"], *([0.0] * padding)]
    normalizer = PolicyNormalizer({"state": state, "actions": actions})

    assert normalizer.action_dim == 7
    assert normalizer.normalize_state(np.zeros(8, dtype=np.float32)).shape == (8,)
    assert normalizer.denormalize_actions(np.zeros((10, 32), dtype=np.float32)).shape == (10, 7)


def test_policy_normalizer_accepts_explicit_physical_width_with_constant_joint() -> None:
    state = {
        "q01": [-1.0, 0.0, -1.0, 0.0],
        "q99": [1.0, 0.0, 1.0, 0.0],
        "valid_dim": 3,
    }
    actions = {
        "q01": [-1.0, 0.0, -1.0, 0.0],
        "q99": [1.0, 0.0, 1.0, 0.0],
        "valid_dim": 3,
    }
    normalizer = PolicyNormalizer({"state": state, "actions": actions})

    assert normalizer.action_dim == 3
    assert normalizer.normalize_state(np.zeros(3, dtype=np.float32)).shape == (3,)
    assert normalizer.denormalize_actions(np.zeros((2, 4), dtype=np.float32)).shape == (2, 3)


def test_policy_normalizer_rejects_non_trailing_constant_dimensions() -> None:
    state = _stats(3)
    state["q01"] = [-1.0, 0.0, -1.0]
    state["q99"] = [1.0, 0.0, 1.0]

    with pytest.raises(ValueError, match="trailing model-width padding"):
        PolicyNormalizer({"state": state, "actions": _stats(2)})


@pytest.mark.parametrize("state_method,action_method,message", [
    ("bounds", "bounds", "require quantile normalization"),
    ("quantlie", "quantlie", "normalization_type must be"),
    ("quantile", "bounds", "normalization_type must match"),
])
def test_pi05_policy_rejects_incompatible_checkpoint_normalization(
    tmp_path, state_method, action_method, message,
):
    (tmp_path / "normalization.json").write_text(json.dumps({
        "state": {**_stats(8), "normalization_type": state_method},
        "action": {**_stats(7), "normalization_type": action_method},
    }))
    model = SimpleNamespace(config=SimpleNamespace(generator_core="action_flow"))
    with pytest.raises(ValueError, match=message):
        configure_pi05_policy_input_runtime(
            model, checkpoint=tmp_path,
            manifest={"model_family": "layerwise", "normalization_file": "normalization.json"},
            num_inference_steps=5,
        )


def test_openpi_client_bridge_forwards_through_canonical_http(monkeypatch) -> None:
    captured = {}

    class Response:
        def raise_for_status(self) -> None:
            return None

        @property
        def text(self):
            return json_numpy.dumps(self.json())

        def json(self) -> dict:
            return {
                "stop": False,
                "execution_semantics": "joint_action_v1",
                "action_horizon": 10,
                "valid_action_dim": 7,
                "continuous_action": np.zeros((10, 7), dtype=np.float32).tolist(),
            }

    def fake_post(url, *, data, headers, timeout):
        captured.update(
            {
                "url": url,
                "payload": json_numpy.loads(data),
                "headers": headers,
                "timeout": timeout,
            }
        )
        return Response()

    monkeypatch.setattr("enactive.runtime.client.policy.requests.post", fake_post)
    request = {
        "observation/image": np.zeros((8, 8, 3), dtype=np.uint8),
        "observation/wrist_image": np.ones((8, 8, 3), dtype=np.uint8),
        "observation/state": np.arange(8, dtype=np.float32),
        "prompt": "pick up the mug",
    }

    result = HttpPolicyClient("http://127.0.0.1:9998/act", timeout=12.0).infer(request)

    assert captured["url"] == "http://127.0.0.1:9998/act"
    assert captured["payload"]["observation"]["wire_protocol"] == "enactive_canonical_observation_v1"
    assert captured["payload"]["observation"]["backend"] == "mujoco"
    assert captured["payload"]["observation"]["request_scope"] == "stateless"
    assert captured["payload"]["observation"]["client_session_id"]
    assert captured["payload"]["observation"]["request_id"]
    assert "episode_id" not in captured["payload"]["observation"]
    assert np.asarray(result["actions"]).shape == (10, 7)


def test_pi05_input_builder_emits_official_shapes_and_masks() -> None:
    model = SimpleNamespace(
        config=ActionFlowConfig(),
        _pi05_policy_tokenizer=_Tokenizer(),
        _pi05_policy_image_token_id=257152,
        _pi05_policy_image_seq_len=256,
        _pi05_policy_max_token_len=200,
        _pi05_policy_normalizer=SimpleNamespace(normalize_state=lambda value: np.asarray(value, dtype=np.float32)),
    )
    observation = SimulatorObservation(
        rgb=np.full((224, 224, 3), 127, dtype=np.uint8),
        rgb_views={
            "base": np.full((224, 224, 3), 127, dtype=np.uint8),
            "left_wrist": np.full((224, 224, 3), 63, dtype=np.uint8),
        },
        proprio_state=np.arange(8, dtype=np.float32) / 10.0,
        state_xyzyaw=np.zeros(4, dtype=np.float32),
        instruction="pick_up_the_mug",
    )
    inputs = build_pi05_policy_inputs(
        model,
        instruction=observation.instruction,
        rgb_views=observation.rgb_views,
        proprio_state=observation.proprio_state,
        device=torch.device("cpu"),
    )
    assert inputs["input_ids"].shape == (1, 968)
    assert inputs["attention_mask"].shape == (1, 968)
    assert inputs["position_ids"].shape == (1, 968)
    assert inputs["pixel_values"].shape == (3, 3, 224, 224)
    assert inputs["action_input"]["state"].shape == (1, MODEL_STATE_DIM)
    assert inputs["attention_mask"][0, :256].all()
    assert inputs["attention_mask"][0, 256:512].all()
    assert not inputs["attention_mask"][0, 512:768].any()
    assert torch.all(inputs["pixel_values"][2] == -1.0)


def test_pi05_input_builder_emits_checkpoint_owned_valid_action_mask() -> None:
    model = SimpleNamespace(
        config=ActionFlowConfig(),
        _pi05_policy_tokenizer=_Tokenizer(),
        _pi05_policy_image_token_id=257152,
        _pi05_policy_image_seq_len=256,
        _pi05_policy_max_token_len=200,
        _pi05_policy_normalizer=SimpleNamespace(
            action_dim=7,
            normalize_state=lambda value: np.asarray(value, dtype=np.float32),
        ),
        generator=SimpleNamespace(
            flow_model=SimpleNamespace(
                config=SimpleNamespace(
                    action_dim=32,
                    action_horizon=10,
                    flow_matching_padding_mode="valid_only",
                )
            )
        ),
    )

    inputs = build_pi05_policy_inputs(
        model,
        instruction="pick_up_the_mug",
        rgb_views={
            "base": np.zeros((224, 224, 3), dtype=np.uint8),
            "left_wrist": np.zeros((224, 224, 3), dtype=np.uint8),
        },
        proprio_state=np.zeros(7, dtype=np.float32),
        device=torch.device("cpu"),
    )

    action_mask = inputs["action_input"]["action_mask"]
    assert action_mask.shape == (1, 10, 32)
    assert action_mask[..., :7].all()
    assert not action_mask[..., 7:].any()


def test_pi05_policy_inputs_use_processor_prompt_contract_when_available() -> None:
    class RaisingTokenizer:
        def encode(self, *_args, **_kwargs):
            raise AssertionError("processor prompt contract should own policy tokenization")

    class RecordingProcessor:
        def __init__(self):
            self.calls = []

        def enactive_build_prompt_inputs(self, *, texts, batch_images, padding):
            self.calls.append(
                {
                    "texts": list(texts),
                    "image_count": len(batch_images[0]),
                    "padding": padding,
                    "third_image_max": int(np.asarray(batch_images[0][2]).max()),
                }
            )
            pixel_values = torch.stack(
                [
                    torch.from_numpy(np.asarray(image)).permute(2, 0, 1).float() / 127.5 - 1.0
                    for image in batch_images[0]
                ],
                dim=0,
            )
            return {
                "input_ids": torch.tensor([[11, 12, 13, 108]], dtype=torch.long),
                "attention_mask": torch.ones((1, 4), dtype=torch.long),
                "pixel_values": pixel_values,
            }

    prompt_adapter = load_prompt_adapter("scripts/configs/prompts/openpi_pi05_subtask_context_3view.py")
    model = SimpleNamespace(
        config=ActionFlowConfig(),
        _pi05_policy_tokenizer=RaisingTokenizer(),
        _pi05_policy_image_token_id=257152,
        _pi05_policy_image_seq_len=4,
        _pi05_policy_max_token_len=32,
        _pi05_policy_normalizer=SimpleNamespace(
            normalize_state=lambda value: np.asarray(value, dtype=np.float32)
        ),
        _pi05_policy_prompt_adapter=prompt_adapter,
        _pi05_policy_prompt_runtime=prompt_adapter.resolve_runtime("none=1.0"),
        understander_processor=RecordingProcessor(),
    )

    inputs = build_pi05_policy_inputs(
        model,
        instruction="fold_the_cloth",
        rgb_views={
            "base": np.full((8, 8, 3), 127, dtype=np.uint8),
            "left_wrist": np.full((8, 8, 3), 63, dtype=np.uint8),
        },
        proprio_state=np.zeros(14, dtype=np.float32),
        device=torch.device("cpu"),
    )

    assert model.understander_processor.calls == [
        {
            "texts": ["fold the cloth\n"],
            "image_count": 3,
            "padding": True,
            "third_image_max": 0,
        }
    ]
    assert inputs["input_ids"].tolist() == [[11, 12, 13, 108]]
    assert inputs["attention_mask"].tolist() == [[1, 1, 1, 1]]
    assert inputs["position_ids"].tolist() == [[0, 1, 2, 3]]
    assert inputs["pixel_values"].shape == (3, 3, 224, 224)
    assert torch.all(inputs["pixel_values"][2] == -1.0)


def test_pi05_subtask_policy_input_and_inference_use_cot_fut_gen() -> None:
    recorded_texts = []

    class RecordingTokenizer(_Tokenizer):
        def encode(self, text: str, add_bos: bool = False) -> list[int]:
            recorded_texts.append(text)
            return super().encode(text, add_bos=add_bos)

    prompt_adapter = load_prompt_adapter(
        "scripts/configs/prompts/openpi_pi05_subtask_context_3view.py"
    )
    prompt_runtime = prompt_adapter.resolve_runtime(None)
    calls = {}
    model = SimpleNamespace(
        config=ActionFlowConfig(),
        _pi05_policy_tokenizer=RecordingTokenizer(),
        _pi05_policy_image_token_id=257152,
        _pi05_policy_image_seq_len=4,
        _pi05_policy_max_token_len=32,
        _pi05_policy_normalizer=SimpleNamespace(
            normalize_state=lambda value: np.asarray(value, dtype=np.float32)
        ),
        _pi05_policy_prompt_adapter=prompt_adapter,
        _pi05_policy_prompt_runtime=prompt_runtime,
        _pi05_policy_num_inference_steps=10,
        _pi05_policy_action_dim=32,
        understander_processor=None,
    )

    def get_action(**kwargs):
        calls.update(kwargs)
        return {"action_pred_full": torch.zeros(1, 10, 32)}

    model.get_action = get_action
    inputs = build_pi05_policy_inputs(
        model,
        instruction="place_red_cube",
        rgb_views={
            "base": np.zeros((8, 8, 3), dtype=np.uint8),
            "left_wrist": np.zeros((8, 8, 3), dtype=np.uint8),
            "right_wrist": np.zeros((8, 8, 3), dtype=np.uint8),
        },
        proprio_state=np.zeros(14, dtype=np.float32),
        device=torch.device("cpu"),
    )
    infer_action_flow_policy(model, inputs)

    assert recorded_texts[0] == "Task: place red cube\nSubtask: "
    assert calls["infer_generate"] is True
    assert calls["generator_prompt_only"] is False


@pytest.mark.parametrize("reference_frame", ["robot", "master"])
def test_composed_handler_loads_checkpoint_dtype_and_uses_configured_compute(
    monkeypatch,
    tmp_path,
    reference_frame,
) -> None:
    loaded = {}

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_embedding = torch.nn.Conv2d(3, 2, kernel_size=1)

        def get_stream_capabilities(self):
            from enactive.modeling.models.common.stream_capabilities import EnactiveStreamCapabilities
            return EnactiveStreamCapabilities()

        def configure_policy_input_runtime(self, **_kwargs):
            return {
                "action_reference_frame": reference_frame,
                "model_action_horizon": 10,
                "model_action_dim": 32,
                "policy_action_horizon": 10,
                "policy_action_dim": 7,
            }

        def build_policy_inputs(self, *, device, **_kwargs):
            return {
                "input_ids": torch.zeros((1, 4), dtype=torch.long, device=device),
                "pixel_values": torch.zeros((1, 3, 2, 2), device=device),
            }

        @property
        def policy_inference_kwargs(self):
            return {"num_inference_steps": 10, "action_dim": 32}

        def get_action(self, *, pixel_values, **_kwargs):
            assert torch.is_autocast_enabled("cpu")
            assert self.patch_embedding.weight.dtype == torch.float32
            with torch.autocast(device_type="cpu", enabled=False):
                self.patch_embedding(pixel_values.float())
            return {"action_pred_full": torch.zeros(1, 10, 32)}

        def infer_policy(self, inputs):
            return self.get_action(**inputs)

        def decode_policy_actions(self, _output, *, proprio_state):
            assert np.asarray(proprio_state).shape == (8,)
            return np.zeros((10, 7), dtype=np.float32)

    def fake_load_model(_checkpoint, *, torch_dtype):
        loaded["torch_dtype"] = torch_dtype
        return FakeModel()

    monkeypatch.setattr(
        manipulation_handler,
        "validate_loadable_policy_checkpoint",
        lambda _path: {"model_family": "layerwise"},
    )
    monkeypatch.setattr(manipulation_handler, "load_enactive_model", fake_load_model)
    monkeypatch.setattr("enactive.core.checkpoint.loading.read_checkpoint_runtime", lambda _path: {})
    runtime = InferenceRuntime(
        precision=InferencePrecision(compute_precision="bf16"),
    )
    handler = manipulation_handler.ManipulationPolicyHandler(
        tmp_path,
        runtime=runtime,
        device="cpu",
    )
    result = handler.infer(
        {
            "observation": {
                "rgb": np.zeros((2, 2, 3), dtype=np.uint8),
                "rgb_views": {
                    "base": np.zeros((2, 2, 3), dtype=np.uint8),
                    "left_wrist": np.zeros((2, 2, 3), dtype=np.uint8),
                },
                "proprio_state": np.zeros(8, dtype=np.float32),
                "state_xyzyaw": np.zeros(4, dtype=np.float32),
                "instruction": "pick up the mug",
                "request_scope": "stateless", "client_session_id": "test", "request_id": "one",
                "client_capabilities": {
                    "action_transports": ["chunk"],
                    "execution_semantics": ["joint_action_v1"],
                },
            }
        }
    )

    assert handler.metadata["request_scopes"] == ["episode", "stateless"]
    assert loaded["torch_dtype"] == "auto"
    assert np.asarray(result["continuous_action"]).shape == (10, 7)
    assert result["action_reference_frame"] == reference_frame
    assert result["execution_semantics"] == "joint_action_v1"
    assert result["chunk_execute_horizon"] == 5
    assert handler.metadata["compute_precision"] == "bf16"


def test_inference_precision_loads_yaml_and_applies_explicit_overrides(tmp_path) -> None:
    runtime = tmp_path / "inference.yaml"
    runtime.write_text(
        "inference:\n  compute_precision: bf16\n",
        encoding="utf-8",
    )

    configured = load_inference_runtime(runtime).precision
    overridden = load_inference_runtime(runtime, compute_precision="fp32").precision

    assert configured.as_dict() == {"compute_precision": "bf16"}
    assert overridden.as_dict() == {"compute_precision": "fp32"}


def test_inference_runtime_rejects_client_and_simulator_ownership(tmp_path) -> None:
    runtime_path = tmp_path / "inference.yaml"
    runtime_path.write_text(
        "inference:\n"
        "  simulator: mujoco\n"
        "  benchmark: libero\n"
        "  transport: openpi_websocket\n"
        "  compute_precision: bf16\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="cannot select client/simulator/model contracts"):
        load_inference_runtime(runtime_path)

    runtime_path.write_text(
        "inference:\n  compute_precision: bf16\n",
        encoding="utf-8",
    )
    assert load_inference_runtime(runtime_path).as_dict() == {"compute_precision": "bf16"}


def test_inference_runtime_compile_mode_is_opt_in_and_validated(tmp_path) -> None:
    runtime_path = tmp_path / "compile.yaml"
    runtime_path.write_text(
        "inference:\n  compute_precision: bf16\n  compile_mode: reduce-overhead\n",
        encoding="utf-8",
    )
    runtime = load_inference_runtime(runtime_path)
    assert runtime.compile_mode == "reduce-overhead"
    assert runtime.as_dict() == {
        "compute_precision": "bf16",
        "compile_mode": "reduce-overhead",
    }

    runtime_path.write_text(
        "inference:\n  compute_precision: bf16\n  compile_mode: unsafe\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="compile_mode"):
        load_inference_runtime(runtime_path)


def test_pi_policy_input_setup_does_not_override_checkpoint_parameter_precision() -> None:
    parameters = inspect.signature(configure_pi05_policy_input_runtime).parameters
    assert "model_storage_dtype" not in parameters
    assert "prompt_path" in parameters


@pytest.mark.parametrize("history_count", [None, 6])
@pytest.mark.parametrize("prompt_source", ["bundled", "checkpoint"])
def test_pi_policy_input_setup_resolves_bundled_prompt_recipe(
    tmp_path, monkeypatch, history_count, prompt_source,
) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    expected_prompt = (
        Path(__file__).resolve().parents[2]
        / "scripts/configs/prompts/openpi_pi05_subtask_context_3view.py"
    ).resolve()
    prompt_name = expected_prompt.name
    if prompt_source == "checkpoint":
        prompt_name = "checkpoint_recipe.py"
        local_prompt = checkpoint / prompt_name
        local_prompt.write_text(expected_prompt.read_text(), encoding="utf-8")
        expected_prompt = local_prompt
    monkeypatch.chdir(tmp_path)
    (checkpoint / "config.json").write_text(
        json.dumps({"model_type": "layerwise", "generator_core": "action_flow", "prompt_path": prompt_name}),
        encoding="utf-8",
    )
    (checkpoint / "policy_tokenizer.model").write_bytes(b"fake-tokenizer")

    class FakeSentencePiece:
        def __init__(self, **_kwargs):
            pass

    monkeypatch.setattr(
        "enactive.modeling.models.layerwise.action_flow.runtime.sentencepiece.SentencePieceProcessor",
        FakeSentencePiece,
    )
    monkeypatch.setattr("enactive.modeling.models.layerwise.action_flow.runtime._pi05_image_seq_len", lambda _model: 256)

    model = SimpleNamespace(
        config=ActionFlowConfig(
            prompt_path=prompt_name,
            inference_context_mix="none=1.0",
            visual_memory=({"type": "video_vit", "history": {
                "num_frames": history_count, "views": ["base", "left_wrist"],
                "sampling": {"mode": "timestamp"},
            }} if history_count else None),
        ),
        understander=SimpleNamespace(config=SimpleNamespace(image_token_id=257152)),
        generator=SimpleNamespace(
            flow_model=SimpleNamespace(
                config=SimpleNamespace(action_dim=32, action_horizon=50),
            ),
        ),
        action_prefix_training_max_delay_steps=0,
    )
    monkeypatch.setattr(
        "enactive.modeling.models.layerwise.action_flow.runtime.PolicyNormalizer.from_checkpoint",
        lambda *_args, **_kwargs: SimpleNamespace(action_dim=14, method="quantile"),
    )
    monkeypatch.setattr(
        "enactive.modeling.models.layerwise.action_flow.runtime.load_joint_position_action_contract",
        lambda *_args, **_kwargs: None,
    )
    processor = SimpleNamespace()
    prepare_calls = []

    def prepare_processor(processor_arg, *, visual_memory, num_frames, logger=None):
        prepare_calls.append(
            {
                "processor": processor_arg,
                "visual_memory": visual_memory,
                "num_frames": num_frames,
                "logger": logger,
            }
        )

    runtime_model = SimpleNamespace(
        **vars(model),
        understander_processor=processor,
        prepare_understander_processor_for_visual_memory=prepare_processor,
    )
    metadata = configure_pi05_policy_input_runtime(
        runtime_model,
        checkpoint=checkpoint,
        manifest={
            "model_family": "layerwise",
            "runtime": {"policy_tokenizer_file": "policy_tokenizer.model"},
        },
        num_inference_steps=10,
    )

    assert Path(runtime_model._pi05_policy_prompt_adapter.prompt_module.__file__).resolve() == expected_prompt
    assert metadata["policy_action_horizon"] == 50
    assert metadata["policy_action_dim"] == 14
    assert prepare_calls == [
        {
            "processor": processor,
            "visual_memory": model.config.visual_memory,
            "num_frames": history_count or 3,
            "logger": None,
        }
    ]
    assert "visual_memory_history" not in metadata
    if history_count:
        assert metadata["visual_memory"]["history"]["num_frames"] == history_count
        assert len(metadata["policy_image_views"]) == 3


def test_openpi_msgpack_protocol_round_trips_numpy_without_pickle() -> None:
    payload = {
        "image": np.arange(24, dtype=np.uint8).reshape(2, 4, 3),
        "state": np.asarray([1.5, -2.0], dtype=np.float32),
    }
    restored = unpack_openpi(pack_openpi(payload))
    np.testing.assert_array_equal(restored["image"], payload["image"])
    np.testing.assert_array_equal(restored["state"], payload["state"])


def test_openpi_websocket_server_accepts_the_official_wire_protocol() -> None:
    port = _free_port()
    process = multiprocessing.Process(target=_serve, args=(port,), daemon=True)
    process.start()
    try:
        deadline = time.monotonic() + 10.0
        while True:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=1.0):
                    break
            except urllib.error.URLError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)
        with websockets.sync.client.connect(f"ws://127.0.0.1:{port}", compression=None, max_size=None) as client:
            assert unpack_openpi(client.recv()) == {"policy": "test"}
            client.send(pack_openpi({"state": np.asarray([0.25, -0.5], dtype=np.float32)}))
            response = unpack_openpi(client.recv())
        np.testing.assert_array_equal(response["actions"], np.asarray([[0.25, -0.5]], dtype=np.float32))
        assert response["server_timing"]["infer_ms"] >= 0.0
    finally:
        process.terminate()
        process.join(timeout=5.0)


def test_openpi_libero_cli_calls_stable_eval_entrypoint(monkeypatch, tmp_path) -> None:
    captured = {}

    def _capture(args, command, **kwargs):
        captured["command"] = [str(value) for value in command]
        captured["kwargs"] = kwargs
        return 0

    monkeypatch.setattr(openpi, "run_process", _capture)
    args = SimpleNamespace(
        repo=tmp_path,
        checkpoint="output/run",
        openpi_root="../reference/openpi",
        libero_python=".libero-eval-venv/bin/python",
        output="outputs/eval/run",
        num_trials_per_task=50,
        seed=7,
        policy_seed=0,
        replan_steps=5,
        port=8011,
        gpu=0,
        inference_runtime="/tmp/custom-inference.yaml",
        compute_precision=None,
        num_inference_steps=10,
        suites=None,
        allow_unfinished_checkpoint=False,
        dry_run=False,
    )
    assert openpi.libero_eval(args) == 0
    assert captured["command"][1].endswith("scripts/entrypoints/eval/openpi_libero_suite.py")
    assert "--checkpoint" in captured["command"]
    assert "--inference-runtime" in captured["command"]
    assert "--dtype" not in captured["command"]
    assert "--tokenizer-model" not in captured["command"]
    assert "--norm-stats" not in captured["command"]
    assert captured["kwargs"]["cwd"] == tmp_path


def test_openpi_paired_cli_forwards_explicit_gpu_list(monkeypatch, tmp_path) -> None:
    captured = {}

    def _capture(args, command, **kwargs):
        captured["command"] = [str(value) for value in command]
        return 0

    monkeypatch.setattr(openpi, "run_process", _capture)
    args = SimpleNamespace(
        repo=tmp_path,
        enactive_checkpoint="output/enactive",
        official_checkpoint="output/official",
        openpi_root="../reference/openpi",
        openpi_python=".openpi-official-venv/bin/python",
        libero_python=".libero-eval-venv/bin/python",
        output="outputs/eval/paired",
        gpu=7,
        gpus=[0, 1, 2, 3],
        port=8011,
        inference_runtime="/tmp/custom-inference.yaml",
        compute_precision=None,
        average_tolerance_pp=2.0,
        suite_tolerance_pp=4.0,
        force=False,
        dry_run=False,
    )
    assert openpi.libero_paired_eval(args) == 0
    command = captured["command"]
    assert command[command.index("--gpus") + 1 : command.index("--gpus") + 5] == ["0", "1", "2", "3"]
    assert "--gpu" not in command


def test_official_runner_log_parser_keeps_episode_level_pairing(tmp_path) -> None:
    log = tmp_path / "runner.log"
    log.write_text(
        "Task: pick up the mug\n"
        "Starting episode 1...\n"
        "Success: True\n"
        "Starting episode 2...\n"
        "Success: False\n"
        "Total success rate: 0.5\nTotal episodes: 2\n",
        encoding="utf-8",
    )
    rate, episodes, records = _parse_suite_log(log, suite="libero_spatial")
    assert rate == 0.5
    assert episodes == 2
    assert [record["success"] for record in records] == [True, False]
    assert [record["episode_id"] for record in records] == [
        "libero_spatial:task-00:trial-00",
        "libero_spatial:task-00:trial-01",
    ]


def test_libero_suite_completion_requires_one_video_per_task() -> None:
    suite = "libero_spatial"
    result = {
        "returncode": 0,
        "success_rate": 1.0,
        "episodes": 20,
        "episode_records": [
            {
                "episode_id": f"{suite}:task-{task_index:02d}:trial-{trial_index:02d}",
            }
            for task_index in range(10)
            for trial_index in range(2)
        ],
        "video_count": 10,
    }
    assert _suite_result_complete(result, suite=suite, num_trials_per_task=2)
    result["video_count"] = 9
    assert not _suite_result_complete(result, suite=suite, num_trials_per_task=2)


def test_libero_eval_waiter_forwards_explicit_inference_runtime(tmp_path) -> None:
    runtime = tmp_path / "runtime.yaml"
    args = SimpleNamespace(
        openpi_root=tmp_path / "openpi",
        openpi_python=tmp_path / "openpi-python",
        libero_python=tmp_path / "libero-python",
        port=8011,
        gpu=0,
    )
    command = wait_for_openpi_libero_eval._paired_eval_command(
        repo=tmp_path,
        args=args,
        training_output=tmp_path / "training",
        official_checkpoint=tmp_path / "official",
        eval_output=tmp_path / "eval",
        inference_runtime=runtime,
    )
    runtime_index = command.index("--inference-runtime")
    assert command[runtime_index + 1] == str(runtime)


def test_subprocess_executable_resolution_preserves_virtualenv_symlink(tmp_path) -> None:
    target = tmp_path / "python-base"
    target.write_text("", encoding="utf-8")
    executable = tmp_path / "venv" / "bin" / "python"
    executable.parent.mkdir(parents=True)
    executable.symlink_to(target)

    resolved = resolve_executable(tmp_path, "venv/bin/python")

    assert resolved == executable
    assert resolved.resolve() == target


def test_libero_and_pi05_assets_are_resolved_by_their_owners(tmp_path) -> None:
    tokenizer = tmp_path / "policy_tokenizer.model"
    normalization = tmp_path / "normalization.json"
    tokenizer.write_bytes(b"tokenizer")
    normalization.write_text(
        json.dumps({"state": _stats(8), "action": _stats(7)}),
        encoding="utf-8",
    )
    manifest = {
        "normalization_file": "normalization.json",
        "runtime": {"policy_tokenizer_file": "policy_tokenizer.model"},
    }
    assert resolve_pi05_tokenizer_path(tmp_path, manifest) == tokenizer
    assert resolve_policy_normalization_path(tmp_path, manifest) == normalization
    assert load_policy_normalization_stats(normalization) == {
        "state": _stats(8),
        "actions": _stats(7),
    }

    manifest["runtime"] = {}
    with pytest.raises(ValueError, match="policy tokenizer"):
        resolve_pi05_tokenizer_path(tmp_path, manifest)


def test_official_eval_waiter_requires_committed_orbax_params(tmp_path) -> None:
    checkpoint = tmp_path / "29999"
    params = checkpoint / "params"
    params.mkdir(parents=True)
    (params / "_METADATA").write_text("metadata", encoding="utf-8")
    (params / "_sharding").write_text("sharding", encoding="utf-8")
    (params / "manifest.ocdbt").write_text("manifest", encoding="utf-8")
    metadata = {
        "item_handlers": {"params": "orbax.params"},
        "init_timestamp_nsecs": 10,
        "commit_timestamp_nsecs": 11,
    }
    (checkpoint / "_CHECKPOINT_METADATA").write_text(json.dumps(metadata), encoding="utf-8")

    assert validate_official_orbax_checkpoint(checkpoint) == metadata
    assert latest_official_orbax_checkpoint(tmp_path) == checkpoint
    (params / "manifest.ocdbt").unlink()
    with pytest.raises(FileNotFoundError, match="not committed"):
        validate_official_orbax_checkpoint(checkpoint)
    assert latest_official_orbax_checkpoint(tmp_path) is None


def test_official_policy_validator_accepts_complete_published_gcs_layout(tmp_path) -> None:
    checkpoint = tmp_path / "pi05_libero"
    files = {
        "params/_METADATA": b"metadata",
        "params/_sharding": b"sharding",
        "params/manifest.ocdbt": b"manifest",
        "params/d/chunk": b"weights",
    }
    items = []
    for relative, payload in files.items():
        path = checkpoint / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        items.append(
            {
                "name": f"checkpoints/pi05_libero/{relative}",
                "size": len(payload),
            }
        )
    manifest = {
        "object_root": "checkpoints/pi05_libero/",
        "num_objects": len(items),
        "items": items,
    }
    (checkpoint / "_gcs_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    result = validate_official_policy_checkpoint(checkpoint)
    assert result == {"layout": "published_policy", "metadata": manifest}
    aria2_control = checkpoint / "params/d/chunk.aria2"
    aria2_control.write_bytes(b"in progress")
    with pytest.raises(FileNotFoundError, match="incomplete"):
        validate_official_policy_checkpoint(checkpoint)
    aria2_control.unlink()
    (checkpoint / "params/d/chunk").write_bytes(b"truncated")
    with pytest.raises(FileNotFoundError, match="incomplete"):
        validate_official_policy_checkpoint(checkpoint)


def test_paired_comparison_uses_same_episode_outcomes_and_explicit_tolerances() -> None:
    def summary(offset: float, outcomes: list[bool], backend: str) -> dict:
        return {
            "checkpoint": backend,
            "settings": {
                "suites": list(openpi_libero_paired_eval.SUITES),
                "num_trials_per_task": 50,
                "environment_seed": 7,
                "replan_steps": 5,
            },
            "suites": {
                suite: {
                    "success_rate": openpi_libero_paired_eval.PUBLISHED_REFERENCE[suite] + offset,
                    "episode_records": [
                        {
                            "episode_id": f"{suite}:task-{index // 50:02d}:trial-{index % 50:02d}",
                            "task_index": index // 50,
                            "trial_index": index % 50,
                            "task": f"task {index // 50}",
                            "success": success,
                        }
                        for index, success in enumerate(outcomes)
                    ],
                    "runtime_seconds": 100.0,
                }
                for suite in openpi_libero_paired_eval.SUITES
            },
        }

    official_outcomes = [True] * 490 + [False] * 10
    enactive_outcomes = [True] * 480 + [False] * 20
    args = SimpleNamespace(
        average_tolerance_pp=2.0,
        suite_tolerance_pp=4.0,
        official_published_tolerance_pp=3.0,
    )
    comparison = openpi_libero_paired_eval._compare(
        summary(0.0, official_outcomes, "official"),
        summary(-0.02, enactive_outcomes, "enactive"),
        args,
    )
    assert comparison["aligned"] is True
    assert comparison["evaluation_order"] == ["enactive", "openpi-reference"]
    assert comparison["enactive_minus_official_average_pp"] == pytest.approx(-2.0)
    spatial = comparison["suites"]["libero_spatial"]
    assert spatial["paired_outcomes"]["official_only"] == 10
    assert spatial["paired_outcomes"]["enactive_only"] == 0


def test_paired_eval_runs_enactive_before_openpi_reference() -> None:
    assert openpi_libero_paired_eval.EVAL_STAGE_ORDER == ("enactive", "openpi-reference")


def test_paired_eval_partitions_suites_across_only_explicit_gpus(tmp_path) -> None:
    assignments = openpi_libero_paired_eval._partition_suites(
        openpi_libero_paired_eval._resolve_gpus(7, [0, 1, 2, 3])
    )
    assert assignments == (
        (0, ("libero_spatial",)),
        (1, ("libero_object",)),
        (2, ("libero_goal",)),
        (3, ("libero_10",)),
    )
    workers = openpi_libero_paired_eval._build_stage_workers(
        runner_python="python",
        suite_script=tmp_path / "suite.py",
        backend="enactive",
        checkpoint=tmp_path / "checkpoint",
        output=tmp_path / "output",
        common=["--inference-runtime", "runtime.yaml"],
        assignments=assignments,
        base_port=8011,
    )
    assert [worker.port for worker in workers] == [8011, 8012, 8013, 8014]
    assert [worker.gpu for worker in workers] == [0, 1, 2, 3]
    assert len({worker.summary_path.parent for worker in workers}) == 4
    for worker in workers:
        command = list(worker.command)
        assert command[command.index("--gpu") + 1] == str(worker.gpu)
        assert command[command.index("--suites") + 1] == worker.suites[0]
        assert not {"4", "5", "6", "7"}.intersection(
            {command[index + 1] for index, value in enumerate(command[:-1]) if value == "--gpu"}
        )

    with pytest.raises(ValueError, match="unique"):
        openpi_libero_paired_eval._resolve_gpus(0, [0, 0])


def test_libero_render_device_matches_the_worker_gpu() -> None:
    assert _libero_gpu_environment(3) == {
        "CUDA_VISIBLE_DEVICES": "3",
        "MUJOCO_EGL_DEVICE_ID": "3",
    }


def test_paired_eval_merges_parallel_workers_into_the_standard_summary(tmp_path) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    assignments = openpi_libero_paired_eval._partition_suites((0, 1, 2, 3))
    workers = openpi_libero_paired_eval._build_stage_workers(
        runner_python="python",
        suite_script=tmp_path / "suite.py",
        backend="enactive",
        checkpoint=checkpoint,
        output=tmp_path / "output",
        common=[],
        assignments=assignments,
        base_port=8011,
    )
    for worker in workers:
        worker.summary_path.parent.mkdir(parents=True)
        suite = worker.suites[0]
        worker.summary_path.write_text(
            json.dumps(
                {
                    "schema": "enactive.openpi.libero-eval.v2",
                    "server_backend": "enactive",
                    "checkpoint": str(checkpoint),
                    "openpi_root": "/reference/openpi",
                    "official_runner": "/reference/openpi/examples/libero/main.py",
                    "suites": {suite: {"success_rate": 0.9}},
                    "settings": {
                        "suites": [suite],
                        "num_trials_per_task": 50,
                        "environment_seed": 7,
                    },
                    "complete": True,
                }
            ),
            encoding="utf-8",
        )
    output_path = tmp_path / "output" / "summary.json"
    merged = openpi_libero_paired_eval._merge_worker_summaries(
        workers,
        output_path,
        expected_checkpoint=checkpoint,
        expected_backend="enactive",
    )
    assert list(merged["suites"]) == list(openpi_libero_paired_eval.SUITES)
    assert merged["settings"]["suites"] == list(openpi_libero_paired_eval.SUITES)
    assert merged["execution"]["mode"] == "suite_parallel"
    assert merged["average_success_rate"] == pytest.approx(0.9)
    assert json.loads(output_path.read_text(encoding="utf-8")) == merged


def test_paired_comparison_joins_records_by_episode_id_not_list_position() -> None:
    outcomes = [index % 3 == 0 for index in range(500)]

    def summary(backend: str, reverse: bool) -> dict:
        suites = {}
        for suite in openpi_libero_paired_eval.SUITES:
            records = [
                {
                    "episode_id": f"{suite}:task-{index // 50:02d}:trial-{index % 50:02d}",
                    "task_index": index // 50,
                    "trial_index": index % 50,
                    "task": f"task {index // 50}",
                    "success": success,
                }
                for index, success in enumerate(outcomes)
            ]
            suites[suite] = {
                "success_rate": sum(outcomes) / len(outcomes),
                "episode_records": list(reversed(records)) if reverse else records,
                "runtime_seconds": 1.0,
            }
        return {
            "checkpoint": backend,
            "settings": {
                "suites": list(openpi_libero_paired_eval.SUITES),
                "num_trials_per_task": 50,
                "environment_seed": 7,
                "replan_steps": 5,
            },
            "suites": suites,
        }

    args = SimpleNamespace(
        average_tolerance_pp=0.0,
        suite_tolerance_pp=0.0,
        official_published_tolerance_pp=100.0,
    )
    comparison = openpi_libero_paired_eval._compare(
        summary("official", False),
        summary("enactive", True),
        args,
    )
    assert comparison["suites"]["libero_spatial"]["paired_outcomes"]["both_success"] == sum(outcomes)
    assert comparison["suites"]["libero_spatial"]["paired_outcomes"]["official_only"] == 0

    invalid = summary("enactive", False)
    invalid["suites"]["libero_spatial"]["episode_records"][0]["episode_id"] = "wrong"
    with pytest.raises(ValueError, match="does not match its task/trial fields"):
        openpi_libero_paired_eval._compare(summary("official", False), invalid, args)

    mismatched_settings = summary("enactive", False)
    mismatched_settings["settings"]["environment_seed"] = 99
    with pytest.raises(ValueError, match="identical settings"):
        openpi_libero_paired_eval._compare(
            summary("official", False),
            mismatched_settings,
            args,
        )


def test_paired_eval_cache_is_bound_to_checkpoint_and_backend(tmp_path) -> None:
    checkpoint = tmp_path / "policy-a"
    checkpoint.mkdir()
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "schema": "enactive.openpi.libero-eval.v2",
                "complete": True,
                "server_backend": "enactive",
                "checkpoint": str(checkpoint),
            }
        ),
        encoding="utf-8",
    )
    assert openpi_libero_paired_eval._stage_summary_is_current(
        summary_path,
        expected_checkpoint=checkpoint,
        expected_backend="enactive",
        force=False,
    ) is True

    assert openpi_libero_paired_eval._stage_summary_is_current(
        summary_path,
        expected_checkpoint=tmp_path / "policy-b",
        expected_backend="enactive",
        force=False,
    ) is False

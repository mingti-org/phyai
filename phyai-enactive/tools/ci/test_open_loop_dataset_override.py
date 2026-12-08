from __future__ import annotations

import json
from types import SimpleNamespace
import logging

import numpy as np
import pytest
import torch

import yaml

from enactive.evaluation.open_loop.dataset_resolution import load_eval_dataset_config
from enactive.evaluation.open_loop.runtime import patch_eval_config_with_checkpoint_normalization
from enactive.runtime.inference.common.precision import InferencePrecision, InferenceRuntime


def _physical_admission_case(tmp_path, monkeypatch, *, representation="absolute_target", frame="robot", swap=None):
    from enactive.evaluation.open_loop import physical
    from enactive.evaluation.open_loop.action_space import resolve_checkpoint_open_loop_action_space
    from tools.ci.test_joint_position_7d import _build, _stationary_fixture
    from tools.ci.test_policy_loader_contract import _write_policy

    source, positions = _stationary_fixture(tmp_path / "source")
    ordered, permuted = tuple(range(7)), (1, 0, 2, 3, 4, 5, 6)
    data, _ = _stationary_fixture(tmp_path / "evaluation", state_order=permuted if swap else ordered,
                                  action_order=permuted if swap == "both" else ordered)
    for config in (source, data):
        config["trajectory_representation"] = representation
        config["datasets"][0]["action_reference_frame"] = frame
        if representation == "chunk_anchor":
            config["datasets"][0]["delta_action_mask"] = [True] * 6 + [False]
        if frame == "master":
            config["joint_action_coordinates"] = {
                "lower": [-2.] * 7, "upper": [2.] * 7, "delta_mask": [False] * 7,
                "source_to_robot_scale": [2.] * 7, "source_to_robot_offset": [.1] * 7,
            }
    built = _build(source)
    metadata = built.checkpoint_metadata
    built.train_dataset.clear_runtime_caches()
    checkpoint = tmp_path / "checkpoint"
    _write_policy(checkpoint, config={"visual_memory": {"type": "native"}, "trajectory_representation": representation,
                                      "action_horizon": 4, "valid_action_dim": 7, "online_policy_contract": "manipulation"})
    output = tmp_path / "metrics"
    monkeypatch.setenv("EVAL_OUTPUT_DIR", str(output))
    settings = SimpleNamespace(metadata_config_path=tmp_path / "data.yaml", model_path=checkpoint,
                               eval_dataset_path="", eval_data_config="", dataset_backend="auto", repo_root=tmp_path,
                               save_plots=frame == "master", sample_indices=[0], num_test_samples=1, device="cpu", num_inference_steps=1)
    args = SimpleNamespace(seed=42, action_chunking="sync", rtc_strategy="auto", action_execute_horizon=None, rtc_max_prefix_steps=None)
    runtime = {"policy_action_dim": 7, "policy_action_horizon": 4, "model_action_representation": representation,
               "model_action_reference_frame": frame, "action_reference_frame": frame, "decoded_action_representation": "absolute_target",
               "joint_delta_mask": source["datasets"][0].get("delta_action_mask", [False] * 7)}
    calls = []

    class Policy:
        def build_policy_inputs(self, **kwargs):
            return kwargs

        def infer_policy(self, inputs):
            calls.append("infer")
            return np.tile(positions, (4, 1))

        def decode_policy_actions(self, output, **kwargs):
            return output

    def load_policy(*args, **kwargs):
        calls.append("load")
        return Policy(), InferenceRuntime(InferencePrecision("fp32")), torch.device("cpu"), runtime

    monkeypatch.setattr(physical, "_load_policy_runtime", load_policy)

    def score():
        settings.metadata_config_path.write_text(yaml.safe_dump(data))
        (checkpoint / "vla_metadata.json").write_text(json.dumps(metadata))
        space = resolve_checkpoint_open_loop_action_space(checkpoint, checkpoint, fallback_action_dim=7)
        physical.run_joint_position_open_loop(args, settings, space, logger=logging.getLogger(__name__))
        return json.loads((output / "open_loop_metrics.json").read_text())

    return score, data, metadata["joint_position"], runtime, calls, positions


@pytest.mark.parametrize("representation,frame,legacy", [("chunk_anchor", "robot", False), ("absolute_target", "master", False),
                                                       ("absolute_target", "robot", True)])
def test_physical_scoring_uses_admitted_coordinates(tmp_path, monkeypatch, representation, frame, legacy):
    score, _, metadata, _, calls, positions = _physical_admission_case(tmp_path, monkeypatch, representation=representation, frame=frame)
    if legacy:
        del metadata["modalities"]["action"]["joint_position"]["dimension_names"]
    report = score()
    assert calls == ["load", "infer"]
    assert report["action_space"]["reference_frame"] == frame
    assert report["action_space"]["dimension_names"][0] == "joint_1_rad"
    assert report["action_space"]["units"] == ["rad"] * 6 + ["normalized"]
    if frame == "master":
        assert report["kinematic_animation"]["generated_count"] == 0
        assert (tmp_path / "metrics" / report["samples"][0]["visualization"]).is_file()
    assert report["summary"]["mean_mae"] == 0.
    sample = report["samples"][0]
    expected = np.tile(positions, (3 - sample["sample_meta"]["frame_index"], 1))
    np.testing.assert_array_equal(sample["target"], expected)
    if representation == "chunk_anchor":
        expected[:, :6] = 0
    np.testing.assert_array_equal(sample["target_model_space"], expected)


@pytest.mark.parametrize("change,error", [("state", "state axis 0 names"), ("both", "action axis 0 names"),
                                      ("frame", "reference_frame"), ("robot", "robot_type"), ("units", "units"),
                                      ("gripper", "gripper_convention"), ("representation", "trajectory_representation"),
                                      ("calibration", "calibration"), ("axes", "dimension_names")])
def test_physical_scoring_rejects_mismatched_data_before_policy_load(tmp_path, monkeypatch, change, error):
    score, data, metadata, _, calls, _ = _physical_admission_case(
        tmp_path, monkeypatch, frame="master" if change == "calibration" else "robot", swap=change if change in {"state", "both"} else None,
    )
    action = metadata["modalities"]["action"]["joint_position"]
    if change == "frame":
        data["datasets"][0]["action_reference_frame"] = "master"
    elif change == "robot":
        metadata["robot_type"] = "different_fixture_arm"
    elif change == "representation":
        data["trajectory_representation"] = "chunk_anchor"
    elif change in {"units", "gripper"}:
        header = tmp_path / "evaluation/meta/info.json"
        info = json.loads(header.read_text())
        recorded = info["features"]["action"]
        if change == "units":
            action["dimension_names"][0] = recorded["names"][0] = "shoulder"
            action["units"] = ["rad"] * 6 + ["normalized"]
            recorded["units"] = ["m", *action["units"][1:]]
        else:
            action["gripper_convention"], recorded["gripper_convention"] = "positive_opens", "positive_closes"
        header.write_text(json.dumps(info))
    elif change == "calibration":
        data["joint_action_coordinates"]["source_to_robot_offset"][0] += .5
    elif change == "axes":
        action["dimension_names"] = ["truncated"]
    with pytest.raises(ValueError, match=error):
        score()
    assert calls == []
    assert not (tmp_path / "metrics/open_loop_metrics.json").exists()


@pytest.mark.parametrize("field,wrong", [("decoded_action_representation", "chunk_anchor"), ("action_reference_frame", "master"),
                                        ("model_action_reference_frame", "master"), ("joint_delta_mask", [True] * 7)])
def test_physical_runtime_must_decode_to_the_metric_frame(tmp_path, monkeypatch, field, wrong):
    score, _, _, runtime, calls, _ = _physical_admission_case(tmp_path, monkeypatch)
    runtime[field] = wrong
    with pytest.raises(ValueError, match=field):
        score()
    assert calls == ["load"]
    assert not (tmp_path / "metrics/open_loop_metrics.json").exists()


@pytest.mark.parametrize("worker", ["single", "batch"])
def test_open_loop_stops_when_config_registration_fails(monkeypatch, worker):
    from enactive.evaluation.open_loop.batch import load_batch_worker_model
    from enactive.evaluation.open_loop.single.runtime import _single_load_model
    from enactive.modeling.models.common import registry

    def invalid_registration():
        raise ValueError("invalid registered model config")

    monkeypatch.setattr(registry, "register_enactive_auto_configs", invalid_registration)
    with pytest.raises(ValueError, match="invalid registered model config"):
        if worker == "single":
            _single_load_model(SimpleNamespace())
        else:
            load_batch_worker_model({}, "cpu", logging.getLogger(__name__),
                                    torch_dtype=torch.float32, action_dim=4)


@pytest.mark.parametrize("sidecars", ["parent", "local", "both"])
@pytest.mark.parametrize("symlink", [False, True])
def test_open_loop_normalization_belongs_to_checkpoint(tmp_path, sidecars, symlink):
    checkpoint = tmp_path / "checkpoint-1"
    checkpoint.mkdir()
    local = checkpoint / "normalization.json"
    if sidecars in {"parent", "both"}:
        (tmp_path / "normalization.json").write_text("{}")
    if sidecars in {"local", "both"}:
        local.write_text("{}")
    if symlink:
        alias = tmp_path / "selected-checkpoint"
        alias.symlink_to(checkpoint, target_is_directory=True)
        checkpoint = alias
    raw = {"datasets": [{"path": "dataset", "adapter": "habitat_discrete_pose"}]}
    patched, stats_path = patch_eval_config_with_checkpoint_normalization(raw, checkpoint)
    if sidecars == "parent":
        assert stats_path is None
        assert patched == raw
    else:
        assert stats_path == str(checkpoint / "normalization.json")
        assert patched["premerged_norm_stats_path"] == stats_path
    assert "premerged_norm_stats_path" not in raw


@pytest.mark.parametrize("worker", ["single", "batch"])
@pytest.mark.parametrize("history_count", [None, 6])
def test_open_loop_requires_checkpoint_time_axis_without_prompt_fallback(tmp_path, monkeypatch, worker, history_count):
    from pathlib import Path
    from transformers import AutoProcessor

    from enactive.evaluation.open_loop.batch import load_batch_worker_model
    from enactive.evaluation.open_loop.single.runtime import _single_load_model
    from enactive.modeling.models.common import registry
    from tools.ci.test_policy_loader_contract import _write_policy

    memory = {"type": "native"} if history_count is None else {"type": "video_vit", "history": {
        "num_frames": history_count, "views": ["front"], "sampling": {"mode": "latest"},
    }}
    checkpoint = tmp_path / "policy"
    _write_policy(
        checkpoint,
        config={"visual_memory": memory, "state_input_mode": "gen"},
        runtime_sidecar={"state_input_mode": "und"},
    )
    (tmp_path / "action_tokenizer_config.json").write_text("not a tokenizer", encoding="utf-8")
    stats = {"min": [-1.0] * 4, "max": [1.0] * 4, "q01": [-1.0] * 4, "q99": [1.0] * 4}
    metadata = checkpoint / "vla_metadata.json"
    metadata.write_text(json.dumps({"drone": {"statistics": {
        "state": {"drone": stats}, "action": {"delta_pose": stats},
    }}}), encoding="utf-8")
    config_path = tmp_path / "data.yaml"
    config_path.write_text(yaml.safe_dump({"action_horizon": 4, "datasets": [
        {"adapter": "habitat_discrete_pose", "path": str(tmp_path / "source")},
    ]}), encoding="utf-8")

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(visual_memory=memory, state_input_mode="gen", dit_config={})

        def set_visual_memory_config(self, value):
            self.config.visual_memory = value

        def prepare_understander_processor_for_visual_memory(self, processor, *, visual_memory, num_frames, logger):
            self.temporal_count = num_frames

    model = Model()
    monkeypatch.setattr(registry, "load_enactive_model", lambda *_args, **_kwargs: model)
    monkeypatch.setattr(AutoProcessor, "from_pretrained", lambda *_args, **_kwargs: SimpleNamespace())
    prompt = str(Path(__file__).resolve().parents[2] / "scripts/configs/prompts/cot_10img.py")
    settings = dict(
        repo_root=str(tmp_path), model_path=str(checkpoint), metadata_path=str(metadata),
        metadata_config_path=str(config_path), prompt_path=prompt, context_mix_override="none=1.0",
        inject_rel_pose_generator_override=None, device="cpu", torch_dtype=torch.float32,
        understander_memory_size=10, action_dim=4, keep_gt_goal_texts=False,
        vla_primary_dataset_path=None, num_inference_steps=4, eval_output_base=str(tmp_path / "eval"),
        output_is_exact=True, eval_dataset_path="", normalization_path=None, normalization_task=None,
    )
    if history_count is None:
        with pytest.raises(ValueError, match="explicit model.visual_memory.history"):
            if worker == "single":
                runtime, _ = _single_load_model(SimpleNamespace(**settings))
            else:
                runtime = load_batch_worker_model(settings, "cpu", logging.getLogger(__name__),
                                                 torch_dtype=torch.float32, action_dim=4)
        return
    if worker == "single":
        runtime, _ = _single_load_model(SimpleNamespace(**settings))
    else:
        runtime = load_batch_worker_model(settings, "cpu", logging.getLogger(__name__),
                                         torch_dtype=torch.float32, action_dim=4)
    assert model.temporal_count == (history_count or 10)
    assert runtime.resolved_understander_memory_size == (history_count or 10)
    assert runtime.state_input_mode == model.config.state_input_mode == "und"


@pytest.mark.parametrize("configured_mode", [None, "reduce-overhead"])
def test_physical_open_loop_uses_checkpoint_history_and_keeps_current_camera_slots(tmp_path, monkeypatch, configured_mode):
    from enactive.evaluation.open_loop import physical
    from enactive.evaluation.open_loop.action_space import OpenLoopActionSpace
    from enactive.training.sft.args import ModelArguments
    from enactive.training.sft.train_builder import _resolve_training_data_config
    from tools.ci.test_joint_position_trajectory import _config, _write_v3_fixture
    from tools.ci.test_policy_loader_contract import _write_policy

    root = tmp_path / "observations"
    _write_v3_fixture(root)
    memory = {"type": "video_vit", "history": {
        "num_frames": 4, "interval_seconds": 0.1, "sampling": {"mode": "timestamp"},
        "views": "all",
    }}
    checkpoint = tmp_path / "checkpoint"
    _write_policy(checkpoint, config={"visual_memory": memory})
    data_config = _config(root)
    config_path = tmp_path / "data.yaml"
    config_path.write_text(yaml.safe_dump(data_config), encoding="utf-8")
    data_args = SimpleNamespace(understander_memory_size=3)
    _resolve_training_data_config(
        data_args, SimpleNamespace(raw_config=data_config), ModelArguments(visual_memory=json.dumps(memory)),
    )
    # The existing 3-view prompt describes current-camera slots. Temporal T=4
    # must not become a fourth image placeholder or replace this camera count.
    assert data_args.understander_memory_size == 3
    st = SimpleNamespace(
        model_path=str(checkpoint), metadata_config_path=str(config_path), repo_root=str(tmp_path),
        eval_dataset_path="", eval_data_config="",
        dataset_backend="auto", num_test_samples=1, sample_indices=None, save_plots=False,
        vla_primary_dataset_path=str(root), num_inference_steps=4,
    )
    build = physical._build_physical_dataset(st, seed=42, trajectory_representation="chunk_anchor", logger=logging.getLogger(__name__))
    index = next(index for index in range(len(build.train_dataset))
                 if build.train_dataset[index]["sample_meta"]["frame_index"] == 2)
    sample = build.train_dataset[index]
    assert len(sample["rgb_views"]) == 3
    assert tuple(sample["visual_memory_frames"]) == ("base", "left_wrist", "right_wrist")
    assert all(len(frames) == 4 for frames in sample["visual_memory_frames"].values())
    assert "visual_memory_states" not in sample
    np.testing.assert_allclose(sample["visual_memory_frame_gaps"], [-2, -2, -1, 0])

    applied_modes = []

    class HistoryPolicy(torch.nn.Module):
        def configure_inference_runtime(self, *, compile_mode, training):
            assert not training and not self.training
            applied_modes.append(compile_mode)

        def set_visual_memory_config(self, config):
            assert config["history"]["num_frames"] == 4

        def configure_policy_input_runtime(self, **kwargs):
            return {"policy_action_dim": 14, "policy_action_horizon": 10}

        def build_policy_inputs(self, *, instruction, rgb_views, proprio_state, device,
                                visual_memory_frames, visual_memory_frame_gaps):
            assert len(rgb_views) == 3
            assert all(len(frames) == 4 for frames in visual_memory_frames.values())
            np.testing.assert_allclose(visual_memory_frame_gaps, [-2, -2, -1, 0])
            return {"current_state": proprio_state}

        def infer_policy(self, inputs):
            return np.tile(inputs["current_state"], (10, 1))

        def decode_policy_actions(self, output, *, proprio_state):
            return output

    from enactive.modeling.models.common import registry

    monkeypatch.setattr(registry, "load_enactive_model", lambda *_args, **_kwargs: HistoryPolicy())
    runtime_path = None
    if configured_mode is not None:
        runtime_path = tmp_path / "deployment.yaml"
        runtime_path.write_text(yaml.safe_dump({"inference": {"compute_precision": "fp32", "compile_mode": configured_mode}}))
    st.device = "cpu"
    st.sample_indices = [index]
    cfg = SimpleNamespace(inference_runtime=runtime_path, seed=42, action_chunking="sync", rtc_strategy=None, action_execute_horizon=None,
                          rtc_max_prefix_steps=None, eval_output_base=str(tmp_path / "eval"))
    output = physical.run_joint_position_open_loop(
        cfg, st, OpenLoopActionSpace(
            kind="joint_position", action_dim=14, representation="chunk_anchor", dimension_names=(),
            delta_mask=build.train_dataset.action_contract.delta_mask,
        ),
        logger=logging.getLogger(__name__),
    )
    report = json.loads((output / "open_loop_metrics.json").read_text(encoding="utf-8"))
    assert report["runtime"]["compute_precision"] == ("fp32" if configured_mode else "bf16")
    assert applied_modes == [configured_mode or "none"]
    assert report["runtime"]["compile_mode"] == applied_modes[0]
    np.testing.assert_array_equal(report["samples"][0]["prediction"][0], sample["state"])


def _physical_rtc_case(tmp_path, monkeypatch, *, sources=1, sample_fraction=1.0):
    from enactive.evaluation.open_loop import physical
    from enactive.evaluation.open_loop.action_space import OpenLoopActionSpace
    from tools.ci.test_joint_position_trajectory import _config, _write_v3_fixture
    from tools.ci.test_policy_loader_contract import _write_policy

    entries = []
    for source in range(sources):
        root = tmp_path / f"source-{source}"
        _write_v3_fixture(root)
        entry = _config(root)["datasets"][0]
        entry["sample_fraction"] = sample_fraction
        entries.append(entry)
    data_config = _config(tmp_path / "source-0")
    data_config.update(action_horizon=4, datasets=entries)
    config_path = tmp_path / "data.yaml"
    config_path.write_text(yaml.safe_dump(data_config), encoding="utf-8")
    checkpoint = tmp_path / "checkpoint"
    _write_policy(checkpoint, config={"visual_memory": {"type": "native"}})
    st = SimpleNamespace(
        model_path=str(checkpoint), metadata_config_path=str(config_path), repo_root=str(tmp_path),
        eval_dataset_path="", eval_data_config="",
        dataset_backend="auto", num_test_samples=100, sample_indices=None, save_plots=False,
        vla_primary_dataset_path=str(tmp_path / "source-0"), num_inference_steps=1,
    )
    build = physical._build_physical_dataset(
        st, seed=42, trajectory_representation="chunk_anchor", logger=logging.getLogger(__name__),
    )
    calls = []
    predictions = []

    class Policy:
        def build_policy_inputs(self, **kwargs):
            return {}

        def encode_policy_action_prefix(self, prefix, **kwargs):
            return prefix.copy()

        def infer_policy(self, inputs):
            calls.append(dict(inputs))
            prediction = np.arange(56, dtype=np.float32).reshape(4, 14) + 1000 * len(calls)
            predictions.append(prediction)
            return prediction

        def decode_policy_actions(self, output, **kwargs):
            return output

    monkeypatch.setattr(physical, "_load_policy_runtime", lambda *_args, **_kwargs: (
        Policy(), InferenceRuntime(InferencePrecision("fp32")),
        torch.device("cpu"), {"policy_action_dim": 14, "policy_action_horizon": 4,
                              "rtc_training_max_delay_steps": 1},
    ))
    cfg = SimpleNamespace(seed=42, action_chunking="rtc", rtc_strategy="trained-prefix",
                          action_execute_horizon=2, rtc_max_prefix_steps=None,
                          eval_output_base=str(tmp_path / "eval"))
    space = OpenLoopActionSpace(
        kind="joint_position", action_dim=14, representation="chunk_anchor", dimension_names=(),
        delta_mask=build.train_dataset.action_contract.delta_mask,
    )
    return cfg, st, build, space, calls, predictions


def _sample_position(sample):
    meta = sample["sample_meta"]
    return meta["mixture_component_index"], meta["episode_index"], meta["frame_index"]


@pytest.mark.parametrize("sources", [1, 2])
def test_physical_rtc_follows_real_episode_order_through_mixture(tmp_path, monkeypatch, sources):
    from enactive.evaluation.open_loop import physical

    cfg, st, build, space, calls, predictions = _physical_rtc_case(tmp_path, monkeypatch, sources=sources)
    expected = [(source, episode, frame) for source in range(sources)
                for episode, frame in [(0, 0), (0, 2), (1, 0)]]
    # The production fixture really permutes samples; sequential mixture offsets
    # cannot stand in for a source's chronological frame positions.
    old_indices = range(0, len(build.train_dataset), cfg.action_execute_horizon)
    assert [_sample_position(build.train_dataset[index]) for index in old_indices] != expected
    output = physical.run_joint_position_open_loop(cfg, st, space, logger=logging.getLogger(__name__))
    report = json.loads((output / "open_loop_metrics.json").read_text())
    assert [_sample_position(row) for row in report["samples"]] == expected
    assert [row["rtc_prefix_length"] for row in report["samples"]] == [0, 1, 0] * sources
    for index, call in enumerate(calls):
        if index % 3 == 1:
            np.testing.assert_array_equal(call["action_prefix"], predictions[index - 1][2:3])
            assert not np.array_equal(call["action_prefix"], report["samples"][index]["target"][:1])
        else:
            assert "action_prefix" not in call
    selected = json.loads((output / "eval_indices.json").read_text())["indices"]
    assert [_sample_position(build.train_dataset[index]) for index in selected] == expected


def test_physical_rtc_explicit_cross_source_frames_do_not_reuse_prefix(tmp_path, monkeypatch):
    from enactive.evaluation.open_loop import physical

    cfg, st, build, space, calls, _ = _physical_rtc_case(tmp_path, monkeypatch, sources=2)
    positions = {_sample_position(build.train_dataset[index]): index for index in range(len(build.train_dataset))}
    expected = [(0, 0, 0), (1, 0, 2), (1, 1, 0)]
    st.sample_indices = [positions[position] for position in expected]
    output = physical.run_joint_position_open_loop(cfg, st, space, logger=logging.getLogger(__name__))
    report = json.loads((output / "open_loop_metrics.json").read_text())
    assert [_sample_position(row) for row in report["samples"]] == expected
    assert [row["rtc_prefix_length"] for row in report["samples"]] == [0, 0, 0]
    assert all("action_prefix" not in call for call in calls)
    assert json.loads((output / "eval_indices.json").read_text())["indices"] == st.sample_indices


def test_physical_rtc_fraction_uses_only_selected_source_members(tmp_path, monkeypatch):
    from enactive.evaluation.open_loop import physical

    cfg, st, build, space, calls, _ = _physical_rtc_case(
        tmp_path, monkeypatch, sources=2, sample_fraction=0.6,
    )
    selected = {_sample_position(build.train_dataset[index]) for index in range(len(build.train_dataset))}
    assert len(selected) == 6 < 10
    expected = []
    for position in sorted(selected):
        if not expected or position[:2] != expected[-1][:2] or position[2] >= expected[-1][2] + 2:
            expected.append(position)
    output = physical.run_joint_position_open_loop(cfg, st, space, logger=logging.getLogger(__name__))
    report = json.loads((output / "open_loop_metrics.json").read_text())
    positions = [_sample_position(row) for row in report["samples"]]
    assert positions == expected
    assert set(positions) <= selected
    for index, call in enumerate(calls):
        continuous = (index > 0 and positions[index][:2] == positions[index - 1][:2]
                      and positions[index][2] == positions[index - 1][2] + 2)
        assert ("action_prefix" in call) is continuous
    indices = json.loads((output / "eval_indices.json").read_text())["indices"]
    assert len(indices) == len(set(indices))
    assert all(0 <= index < len(build.train_dataset) for index in indices)


@pytest.mark.parametrize("sample_count", [0, -1])
def test_physical_open_loop_rejects_nonpositive_sample_count(tmp_path, monkeypatch, sample_count):
    from enactive.evaluation.open_loop import physical
    from enactive.evaluation.open_loop.action_space import OpenLoopActionSpace

    output = tmp_path / "eval"
    monkeypatch.setenv("EVAL_OUTPUT_DIR", str(output))
    st = SimpleNamespace(sample_indices=None, num_test_samples=sample_count)
    space = OpenLoopActionSpace("joint_position", 14, "chunk_anchor", ())
    with pytest.raises(ValueError, match="--samples must be positive"):
        physical.run_joint_position_open_loop(None, st, space, logger=logging.getLogger(__name__))
    assert not output.exists()


def test_physical_rerun_publishes_only_current_completed_metrics(tmp_path, monkeypatch):
    from enactive.evaluation.open_loop import physical

    cfg, st, _, space, _, _ = _physical_rtc_case(tmp_path, monkeypatch)
    output = tmp_path / "eval"
    monkeypatch.setenv("EVAL_OUTPUT_DIR", str(output))
    logger = logging.getLogger(__name__)
    st.sample_indices = [0]
    assert physical.run_joint_position_open_loop(cfg, st, space, logger=logger) == output
    metrics_path = output / "open_loop_metrics.json"
    detail_path = output / "inference_metrics_detailed.txt"
    assert json.loads(metrics_path.read_text())["samples"][0]["sample_index"] == 0
    assert detail_path.is_file()
    evidence = output / "notes.txt"
    evidence.write_text("preserve")
    stale_batch_shard = output / "partial_0.json"
    stale_batch_shard.write_text('{"completed_run_id": "prior-navigation-run"}', encoding="utf-8")
    legacy_joint_plot = output / "sample_000000_skeleton.gif"
    legacy_joint_plot.touch()

    st.sample_indices = [1]

    def fail_after_index_publication(*args, **kwargs):
        raise RuntimeError("fixture interrupted the selected run")

    with monkeypatch.context() as attempt:
        attempt.setattr(physical, "compute_joint_position_metrics", fail_after_index_publication)
        with pytest.raises(RuntimeError, match="fixture interrupted"):
            physical.run_joint_position_open_loop(cfg, st, space, logger=logger)
    assert json.loads((output / "eval_indices.json").read_text())["indices"] == [1]
    assert not metrics_path.exists()
    assert not detail_path.exists()
    assert not stale_batch_shard.exists()
    assert not legacy_joint_plot.exists()

    physical.run_joint_position_open_loop(cfg, st, space, logger=logger)
    assert json.loads(metrics_path.read_text())["samples"][0]["sample_index"] == 1
    assert detail_path.is_file()
    assert evidence.read_text() == "preserve"


def _load_override(config_path, *, backend: str, data_config: str):
    return load_eval_dataset_config(
        config_path,
        dataset_path="datasets/DataEngine/astarM7_n/vln",
        dataset_config=data_config,
        dataset_backend=backend,
        repo_root=str(config_path.parent),
    )


def test_mixed_checkpoint_override_selects_sharded_profile(tmp_path):
    config_path = tmp_path / "data_config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "trajectory_representation": "step_delta",
                "action_horizon": 16,
                "valid_action_dim": 4,
                "traj_align_length_m": -1,
                "datasets": [
                    {

                        "path": "datasets/curated/elite200h_enactive",


                        "adapter": "enactive_ce",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    result = _load_override(config_path, backend="trajectory_dataset", data_config="habitat_discrete_pose")

    assert result is not None
    entry = result["datasets"][0]
    assert entry["adapter"] == "habitat_discrete_pose"
    assert "config" not in entry

    checkpoint_dir = tmp_path / "checkpoint-1"
    checkpoint_dir.mkdir()
    checkpoint_stats = checkpoint_dir / "normalization.json"
    checkpoint_stats.write_text("{}", encoding="utf-8")
    (checkpoint_stats.parent / "checkpoint_manifest.json").write_text(json.dumps({"model_family": "conditioned", "runtime": {"online_policy_contract": "navigation"}}))
    patched, stats_path = patch_eval_config_with_checkpoint_normalization(result, checkpoint_dir)
    assert stats_path == str(checkpoint_stats)
    assert patched["premerged_norm_stats_path"] == str(checkpoint_stats)
    assert "norm_stats_path" not in patched["datasets"][0]


def test_mixed_checkpoint_override_selects_map_profile(tmp_path):
    config_path = tmp_path / "data_config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "trajectory_representation": "step_delta",
                "action_horizon": 16,
                "valid_action_dim": 4,
                "traj_align_length_m": -1,
                "datasets": [
                    {

                        "path": "datasets/DataEngine/astar_test7.09/vln",


                        "adapter": "habitat_discrete_pose",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    result = _load_override(config_path, backend="trajectory_dataset", data_config="enactive_ce")

    assert result is not None
    entry = result["datasets"][0]
    assert entry["adapter"] == "enactive_ce"
    assert "dataset_type" not in entry


def test_mixed_checkpoint_auto_backend_recognizes_trajectory_profile(tmp_path):
    config_path = tmp_path / "data_config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "trajectory_representation": "step_delta",
                "action_horizon": 16,
                "valid_action_dim": 4,
                "traj_align_length_m": -1,
                "datasets": [
                    {

                        "path": "datasets/curated/elite200h_enactive",


                        "adapter": "enactive_ce",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    result = _load_override(config_path, backend="auto", data_config="habitat_discrete_pose")

    assert result is not None
    entry = result["datasets"][0]
    assert entry["adapter"] == "habitat_discrete_pose"
    assert "config" not in entry


def test_checkpoint_stats_override_does_not_replace_per_source_stats(tmp_path):
    checkpoint_dir = tmp_path / "checkpoint-1"
    checkpoint_dir.mkdir()
    checkpoint_stats = checkpoint_dir / "normalization.json"
    checkpoint_stats.write_text("{}", encoding="utf-8")
    (checkpoint_stats.parent / "checkpoint_manifest.json").write_text(json.dumps({"model_family": "conditioned", "runtime": {"online_policy_contract": "navigation"}}))
    raw = {
        "datasets": [
            {

                "path": "datasets/one",


                "adapter": "habitat_discrete_pose",
                "norm_stats_path": "datasets/one/meta/source_stats.json",
            },
            {

                "path": "datasets/two",


                "adapter": "point_goal_pose",
            },
        ],
    }

    patched, stats_path = patch_eval_config_with_checkpoint_normalization(raw, checkpoint_dir)

    assert stats_path == str(checkpoint_stats)
    assert patched["premerged_norm_stats_path"] == str(checkpoint_stats)
    assert patched["datasets"][0]["norm_stats_path"] == "datasets/one/meta/source_stats.json"
    assert "norm_stats_path" not in patched["datasets"][1]
    assert "premerged_norm_stats_path" not in raw


def test_checkpoint_stats_override_ignores_map_execution(tmp_path):
    checkpoint_stats = tmp_path / "normalization.json"
    checkpoint_stats.write_text("{}", encoding="utf-8")
    (checkpoint_stats.parent / "checkpoint_manifest.json").write_text(json.dumps({"model_family": "conditioned", "runtime": {"online_policy_contract": "navigation"}}))
    raw = {
        "datasets": [
            {

                "path": "datasets/gr00t",


                "adapter": "enactive_ce",
            }
        ],
    }

    patched, stats_path = patch_eval_config_with_checkpoint_normalization(raw, tmp_path)

    assert stats_path is None
    assert patched == raw
    assert patched is not raw

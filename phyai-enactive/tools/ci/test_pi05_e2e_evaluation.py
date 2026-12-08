"""Regression gates must reject broken inference despite unchanged mean loss."""

from copy import deepcopy
from contextlib import nullcontext
from io import BytesIO
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from tools.ci.pi05_e2e_evaluation import action_metrics, compare_evaluations, evaluate_open_loop, parse_args, policy_server


def _evaluation() -> dict:
    return {
        "settings": {"seed": 7},
        "open_loop": {
            "sample_ids": ["episode-000001:frame-000000"],
            "source_files_sha256": {"episode_000001.parquet": "same-data"},
            "samples": [{"target": [[0.0, 0.0]], "prediction": [[-1.0, 1.0]]}],
            "metrics": {"normalized_mae": 1.0, "normalized_rmse": 1.0},
            "repeat_exact": True,
        },
        "closed_loop": {"episodes": [{
            "episode_id": "libero_spatial:task-00:trial-00", "success": True,
            "action_trace_sha256": "same-actions", "termination_info": {"success": True, "action_steps": 30},
        }]},
    }


def test_e2e_metrics_masking_is_external_and_nonfinite_actions_fail() -> None:
    metrics = action_metrics(np.array([[1.0, 2.0]]), np.zeros((1, 2)), np.array([2.0, 4.0]))
    assert metrics["normalized_mae"] == 1.0
    assert metrics["mae_per_dimension"] == [1.0, 2.0]
    with pytest.raises(ValueError, match="finite"):
        action_metrics(np.array([[np.nan]]), np.zeros((1, 1)), np.ones(1))
    with pytest.raises(ValueError, match="positive"):
        action_metrics(np.ones((1, 1)), np.zeros((1, 1)), np.zeros(1))


def test_e2e_exact_resume_rejects_changed_actions_with_identical_scalar_metrics() -> None:
    baseline = _evaluation()
    assert compare_evaluations(baseline, deepcopy(baseline), max_relative_regression=0.0)["passed"]
    candidate = deepcopy(baseline)
    candidate["open_loop"]["samples"][0]["prediction"] = [[1.0, -1.0]]
    result = compare_evaluations(baseline, candidate, max_relative_regression=0.0)
    assert not result["passed"]
    assert result["checks"]["normalized_mae"]["passed"]
    assert not result["checks"]["restored_policy_actions"]["passed"]


@pytest.mark.parametrize("mutation", ["task", "source", "seed"])
def test_e2e_paired_comparison_requires_identical_inputs(mutation: str) -> None:
    baseline = _evaluation()
    candidate = deepcopy(baseline)
    if mutation == "task":
        candidate["closed_loop"]["episodes"][0]["episode_id"] = "libero_spatial:task-01:trial-00"
    elif mutation == "source":
        candidate["open_loop"]["source_files_sha256"]["episode_000001.parquet"] = "changed-data"
    else:
        candidate["settings"]["seed"] = 8
    with pytest.raises(ValueError, match="differ"):
        compare_evaluations(baseline, candidate, max_relative_regression=0.0)


def test_e2e_closed_loop_failure_or_nondeterministic_inference_cannot_pass() -> None:
    baseline = _evaluation()
    candidate = deepcopy(baseline)
    candidate["closed_loop"]["episodes"][0].update(success=False, action_trace_sha256="different-actions")
    candidate["open_loop"]["repeat_exact"] = False
    result = compare_evaluations(baseline, candidate, max_relative_regression=0.0)
    assert not result["passed"]
    assert not result["checks"]["closed_loop_successes"]["passed"]
    assert not result["checks"]["restored_closed_loop"]["passed"]
    assert not result["checks"]["seeded_open_loop_repeat"]["passed"]


def _write_heldout_dataset(tmp_path, actions, *, states=None, distinct_observations=False):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image
    frames = len(actions)
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "info.json").write_text(json.dumps({
        "codebase_version": "v2.0", "data_path": "data/episode_{episode_index:06d}.parquet", "chunks_size": 1000,
    }))
    (meta / "episodes.jsonl").write_text('\n'.join(json.dumps({"episode_index": index, "length": frames}) for index in [1272, 1273]))
    (meta / "tasks.jsonl").write_text('\n'.join(json.dumps({"task_index": i, "task": task})
                                              for i, task in enumerate(("pick up the bowl", "close the drawer"))))
    stats = {"q01": [-1.0] * 7 + [0.0] * 25, "q99": [1.0] * 7 + [0.0] * 25}
    (meta / "openpi_norm_stats.json").write_text(json.dumps({"norm_stats": {"actions": stats, "state": stats}}))
    images = []
    for frame in range(frames):
        image = BytesIO()
        Image.new("RGB", (4, 4), color=(frame if distinct_observations else 0, 0, 0)).save(image, format="PNG")
        images.append({"bytes": image.getvalue()})
    (tmp_path / "data").mkdir()
    pq.write_table(pa.table({
        "image": images, "wrist_image": images,
        "state": [[0.0] * 8] * frames if states is None else states, "actions": np.asarray(actions).tolist(),
        "task_index": [int(distinct_observations and frame > 0) for frame in range(frames)], "frame_index": list(range(frames)),
    }), tmp_path / "data/episode_001273.parquet")


def _mock_policy(monkeypatch, prediction):
    from enactive.runtime.client.openpi import HttpPolicyClient

    monkeypatch.setattr("tools.ci.pi05_e2e_evaluation.requests.post", lambda *a, **kw: SimpleNamespace(raise_for_status=lambda: None))
    monkeypatch.setattr(HttpPolicyClient, "infer", lambda self, obs: {"actions": prediction.copy()})


def test_e2e_open_loop_loads_partial_real_format_and_scores_only_physical_unpadded_actions(tmp_path, monkeypatch) -> None:
    _write_heldout_dataset(tmp_path, np.zeros((2, 7), dtype=np.float32))
    _mock_policy(monkeypatch, np.ones((10, 7), dtype=np.float32))
    report = evaluate_open_loop(SimpleNamespace(dataset=tmp_path, sample_indices=[1], seed=7), "http://unused",
                                {"policy_action_dim": 7, "policy_action_horizon": 10})
    assert report["sample_ids"] == ["episode-001273:frame-000001"]
    assert report["metrics"]["steps"] == 1
    assert report["metrics"]["mae_per_dimension"] == [1.0] * 7
    assert report["metrics"]["normalized_mae"] == 1.0
    assert report["repeat_exact"]
    assert "selection" not in report
    assert "action_indices" not in report["samples"][0]
    assert "state_response" not in report


@pytest.mark.parametrize("behavior", ["uses_state", "ignores_state", "nondeterministic", "nonfinite", "wrong_shape"])
def test_state_intervention_controls_images_instruction_noise_and_checks_actual_actions(tmp_path, monkeypatch, behavior):
    from enactive.runtime.client.openpi import HttpPolicyClient

    # Adjacent observations can share a state or its discrete state tokens.
    # The intervention uses the fixed selection's endpoints, not adjacent frames.
    _write_heldout_dataset(tmp_path, np.zeros((3, 7)),
                          states=[[0.0] * 8, [0.0] * 8, [0.5] * 8], distinct_observations=True)
    calls, resets = [], []

    def reset(url, **kwargs):
        assert url == "http://unused/reset"
        resets.append(len(calls))
        return SimpleNamespace(raise_for_status=lambda: None)

    def infer(self, payload):
        assert len(resets) == len(calls) + 1  # Every A/B request starts at the same noise seed.
        calls.append(deepcopy(payload))
        value = 0 if behavior == "ignores_state" else payload["observation/state"][0]
        prediction = np.full((10, 7), value, dtype=np.float32)
        if len(calls) == 4 and behavior == "nondeterministic":
            prediction[0, 0] += 0.1  # Baseline A/A remains exact; B/B must also be checked.
        if len(calls) == 2 and behavior == "nonfinite":
            prediction[-1, -1] = np.nan
        if len(calls) == 2 and behavior == "wrong_shape":
            prediction = prediction[:-1]
        return {"actions": prediction}

    monkeypatch.setattr("tools.ci.pi05_e2e_evaluation.requests.post", reset)
    monkeypatch.setattr(HttpPolicyClient, "infer", infer)
    args = SimpleNamespace(dataset=tmp_path, sample_indices=[0, 1, 2], seed=7, require_state_response=True)
    status = {"policy_action_dim": 7, "policy_action_horizon": 10}
    if behavior in {"nonfinite", "wrong_shape"}:
        with pytest.raises(ValueError, match="finite|shape"):
            evaluate_open_loop(args, "http://unused", status)
        return
    report = evaluate_open_loop(args, "http://unused", status)
    probe = report["state_response"]
    assert probe["passed"] is (behavior == "uses_state")
    assert probe["repeat_exact"] is (behavior != "nondeterministic")
    assert probe["action_max_abs_change"] == (0.0 if behavior == "ignores_state" else 0.5)
    assert probe["sample_indices"] == [0, 2]
    assert probe["sample_ids"] == ["episode-001273:frame-000000", "episode-001273:frame-000002"]
    assert probe["states"] == [[0.0] * 8, [0.5] * 8]
    assert probe["noise_seed"] == 7
    assert [payload["observation/state"][0] for payload in calls[:4]] == [0, 0.5, 0, 0.5]
    for payload in calls[:4]:
        assert payload["prompt"] == "pick up the bowl"
        for key in ("observation/image", "observation/wrist_image"):
            np.testing.assert_array_equal(payload[key], calls[0][key])
            assert not np.array_equal(payload[key], calls[4][key])
    assert calls[4]["prompt"] == "close the drawer"
    assert len(calls) == len(resets) == 8
    assert report["repeat_exact"]  # Nondeterministic B must not change the original open-loop metric.
    assert report["metrics"]["steps"] == 6  # Probe predictions do not enter heldout metrics.


@pytest.mark.parametrize("invalid", ["same_state", "nonfinite", "wrong_shape", "one_sample"])
def test_state_intervention_rejects_invalid_or_uncontrolled_state_pair(tmp_path, monkeypatch, invalid):
    states = [[0.0] * 8, [0.5] * 8]
    if invalid == "same_state":
        states[1] = states[0]
    elif invalid == "nonfinite":
        states[1][0] = float("nan")
    elif invalid == "wrong_shape":
        states[1] = states[1][:-1]
    _write_heldout_dataset(tmp_path, np.zeros((2, 7)), states=states)
    _mock_policy(monkeypatch, np.zeros((10, 7)))
    indices = [0] if invalid == "one_sample" else [0, 1]
    with pytest.raises(ValueError, match="State response requires"):
        evaluate_open_loop(SimpleNamespace(dataset=tmp_path, sample_indices=indices, seed=7, require_state_response=True),
                           "http://unused", {"policy_action_dim": 7, "policy_action_horizon": 10})


def test_open_loop_compares_h10_teacher_and_h5_actor_on_identical_real_prefix(tmp_path, monkeypatch):
    targets = np.arange(70, dtype=np.float32).reshape(10, 7) / 100
    _write_heldout_dataset(tmp_path, targets)
    reports = []
    for horizon in (10, 5):
        prediction = targets[:horizon] + 1.0
        prediction[5:] += 1000  # The unused teacher tail must not enter prefix metrics.
        original = prediction.copy()
        _mock_policy(monkeypatch, prediction)
        open_loop = evaluate_open_loop(
            SimpleNamespace(dataset=tmp_path, sample_indices=[0], seed=7, open_loop_horizon=5), "http://unused",
            {"policy_action_dim": 7, "policy_action_horizon": horizon},
        )
        assert open_loop["selection"] == {"mode": "prefix", "horizon": 5, "requires_unpadded_targets": True}
        assert open_loop["samples"][0]["action_indices"] == list(range(5))
        np.testing.assert_array_equal(open_loop["samples"][0]["target"], targets[:5])
        np.testing.assert_array_equal(prediction, original)
        assert open_loop["metrics"]["steps"] == 5
        assert open_loop["metrics"]["normalized_mae"] == pytest.approx(1.0)
        report = _evaluation()
        report["settings"]["open_loop_horizon"] = 5
        report["open_loop"] = open_loop
        reports.append(report)
    assert compare_evaluations(*reports, max_relative_regression=0)["passed"]
    reports[1]["open_loop"]["samples"][0]["action_indices"][-1] = 5
    with pytest.raises(ValueError, match="indices differ"):
        compare_evaluations(*reports, max_relative_regression=0)


@pytest.mark.parametrize("failure", ["short_policy", "short_prediction", "padded_target", "nonfinite_prediction", "zero", "negative", "fractional", "boolean"])
def test_open_loop_prefix_rejects_invalid_arrays_or_horizon_without_padding(tmp_path, monkeypatch, failure):
    targets = np.zeros((4 if failure == "padded_target" else 10, 7), dtype=np.float32)
    _write_heldout_dataset(tmp_path, targets)
    horizon = 4 if failure == "short_policy" else 10
    prediction = np.zeros((4 if failure == "short_prediction" else horizon, 7), dtype=np.float32)
    if failure == "nonfinite_prediction":
        prediction[-1, 0] = np.nan  # Invalid raw output must not hide outside the selected prefix.
    _mock_policy(monkeypatch, prediction)
    selected = {"zero": 0, "negative": -1, "fractional": 2.5, "boolean": True}.get(failure, 5)
    with pytest.raises(ValueError):
        evaluate_open_loop(SimpleNamespace(dataset=tmp_path, sample_indices=[0], seed=7, open_loop_horizon=selected),
                           "http://unused", {"policy_action_dim": 7, "policy_action_horizon": horizon})


def _evaluation_argv(tmp_path):
    return ["pi05-evaluation", "--checkpoint", str(tmp_path / "checkpoint"), "--dataset", str(tmp_path),
            "--libero-root", str(tmp_path / "sdk"), "--libero-python", str(tmp_path / "python"),
            "--output", str(tmp_path / "evaluation"),
            "--sample-indices", "0"]


@pytest.mark.parametrize("value", ["0", "-1", "1.5"])
def test_open_loop_horizon_cli_rejects_nonpositive_or_noninteger_values(tmp_path, monkeypatch, value):
    monkeypatch.setattr(sys, "argv", _evaluation_argv(tmp_path) + ["--open-loop-horizon", value])
    with pytest.raises(SystemExit) as error:
        parse_args()
    assert error.value.code == 2


@pytest.mark.parametrize("horizon", [None, 5])
def test_open_loop_horizon_cli_records_explicit_selection_without_changing_default(tmp_path, monkeypatch, horizon):
    import tools.ci.pi05_e2e_evaluation as evaluation

    _write_heldout_dataset(tmp_path, np.zeros((10, 7), dtype=np.float32))
    _mock_policy(monkeypatch, np.ones((10, 7), dtype=np.float32))
    for kind in ("bddl_files", "init_files"):
        directory = tmp_path / "sdk/libero/libero" / kind / "libero_spatial"
        directory.mkdir(parents=True)
        (directory / "fixed-asset").write_bytes(b"unchanged")
    monkeypatch.setattr(evaluation, "policy_server", lambda args, output: nullcontext(
        ("http://unused", {"policy_action_dim": 7, "policy_action_horizon": 10}),
    ))
    monkeypatch.setattr(evaluation, "evaluate_closed_loop", lambda *args: _evaluation()["closed_loop"])
    argv = _evaluation_argv(tmp_path)
    if horizon is not None:
        runtime = tmp_path / "runtime.yaml"
        runtime.write_text("inference: {compute_precision: fp32}\n")
        argv.extend(["--inference-runtime", str(runtime), "--open-loop-horizon", str(horizon)])
    monkeypatch.setattr(sys, "argv", argv)
    evaluation.main()
    result = json.loads((tmp_path / "evaluation/evaluation.json").read_text())
    assert result["settings"]["inference_runtime"] == {
        "compute_precision": "bf16" if horizon is None else "fp32", "compile_mode": "none",
    }
    assert result["settings"].get("open_loop_horizon") == horizon
    assert result["open_loop"]["metrics"]["steps"] == (10 if horizon is None else horizon)
    if horizon is None:
        assert "open_loop_horizon" not in result["settings"]
    else:
        changed = deepcopy(result)
        changed["settings"]["open_loop_horizon"] = 4
        with pytest.raises(ValueError, match="settings differ"):
            compare_evaluations(result, changed, max_relative_regression=0)
        changed = deepcopy(result)
        changed["open_loop"]["selection"]["horizon"] = 4
        with pytest.raises(ValueError, match="selection differs"):
            compare_evaluations(result, changed, max_relative_regression=0)


@pytest.mark.parametrize("require_state_response", [False, True])
def test_evaluation_cli_only_requires_state_response_when_selected_and_keeps_failure_report(tmp_path, monkeypatch, require_state_response):
    import tools.ci.pi05_e2e_evaluation as evaluation

    _write_heldout_dataset(tmp_path, np.zeros((2, 7)), states=[[0.0] * 8, [0.5] * 8])
    _mock_policy(monkeypatch, np.zeros((10, 7)))
    for kind in ("bddl_files", "init_files"):
        directory = tmp_path / "sdk/libero/libero" / kind / "libero_spatial"
        directory.mkdir(parents=True)
        (directory / "fixed-asset").write_bytes(b"unchanged")
    servers = []

    def server(args, output):
        servers.append(args.checkpoint)
        return nullcontext(("http://unused", {"policy_action_dim": 7, "policy_action_horizon": 10}))

    monkeypatch.setattr(evaluation, "policy_server", server)
    monkeypatch.setattr(evaluation, "evaluate_closed_loop", lambda *args: _evaluation()["closed_loop"])
    argv = _evaluation_argv(tmp_path) + ["1"] + (["--require-state-response"] if require_state_response else [])
    monkeypatch.setattr(sys, "argv", argv)
    if require_state_response:
        with pytest.raises(RuntimeError, match="State-only intervention"):
            evaluation.main()
    else:
        evaluation.main()
    result = json.loads((tmp_path / "evaluation/evaluation.json").read_text())
    assert len(servers) == 1
    assert ("state_response" in result["open_loop"]) is require_state_response
    if require_state_response:
        assert result["open_loop"]["state_response"]["action_max_abs_change"] == 0
        assert not result["open_loop"]["state_response"]["passed"]


def test_e2e_server_uses_canonical_health_route_and_checks_loaded_checkpoint(tmp_path, monkeypatch) -> None:
    from fastapi.testclient import TestClient
    from enactive.runtime.inference.service import create_policy_app

    actual = {"checkpoint": str(tmp_path / "trained"), "policy_action_dim": 7}
    app = create_policy_app(status=lambda: actual, act=lambda request: {})
    client = TestClient(app)
    monkeypatch.setattr("scripts.entrypoints.eval.openpi_libero_suite._wait_for_server", lambda *a, **kw: None)
    monkeypatch.setattr("scripts.entrypoints.eval.openpi_libero_suite._terminate", lambda *a, **kw: None)
    monkeypatch.setattr("tools.ci.pi05_e2e_evaluation.subprocess.Popen", lambda *a, **kw: object())
    monkeypatch.setattr("tools.ci.pi05_e2e_evaluation.requests.get", lambda url, **kw: client.get(url))
    args = SimpleNamespace(checkpoint=tmp_path / "trained", inference_runtime=tmp_path / "runtime.yaml",
                           inference_steps=10, seed=7, server_timeout=10)
    with policy_server(args, tmp_path) as (_url, status):
        assert status["policy_action_dim"] == 7
    actual["checkpoint"] = str(tmp_path / "old-initializer")
    with pytest.raises(ValueError, match="different checkpoint"):
        with policy_server(args, tmp_path):
            pytest.fail("A stale initializer must not count as the trained policy")

"""Finite and scheduled evaluation accept the same native result contract."""

import json
from pathlib import Path

import pytest

from enactive.evaluation.online import hm3d_results, ovon_results


def native_result(item, benchmark):
    return {
        "end_reason": "model_stop", "termination_kind": "model_stop", "wall_time_s": 1,
        "server_episode_end": {"ok": True},
        "termination_info": {
            **item, "schema": f"{benchmark}_episode_result_v1", "native_complete": True,
            "metrics": {"success": 0.0, "spl": 0.0, "soft_spl": 0.0, "distance_to_goal": 1.0},
        },
    }


@pytest.mark.parametrize("benchmark", ["hm3d", "ovon"])
@pytest.mark.parametrize("scheduled", [False, True])
def test_native_merge_scores_the_validated_snapshot(tmp_path, monkeypatch, benchmark, scheduled):
    owner = {"hm3d": hm3d_results, "ovon": ovon_results}[benchmark]
    item = {"dataset_index": 0, "scene_id": "scene", "episode_id": "episode"}
    raw = native_result(item, benchmark)
    (tmp_path / "one").mkdir()
    artifact = tmp_path / "one/client_result.json"
    artifact.write_text(json.dumps(raw))
    (tmp_path / "effective_benchmark_config.json").write_text(json.dumps({"episodes": [item]}))
    read_text = Path.read_text
    artifact_reads = 0

    def read_artifact(path, *args, **kwargs):
        nonlocal artifact_reads
        content = read_text(path, *args, **kwargs)
        if path == artifact:
            artifact_reads += 1
        return content

    monkeypatch.setattr(Path, "read_text", read_artifact)
    if scheduled:
        merge = getattr(owner, f"merge_scheduled_{benchmark}_results")
        state = {"status": "complete", "episodes": {}}
        assert len(merge([artifact], tmp_path, [item], scheduler_state=state)) == 1
    else:
        assert owner.finalize_results(tmp_path, {"episodes": [{"folder": "one"}]}) == 0

    summary = json.loads((tmp_path / "benchmark_summary.json").read_text())
    assert summary["complete"] and summary["completed"] == 1
    assert artifact_reads == 1


@pytest.mark.parametrize("benchmark", ["hm3d", "ovon"])
@pytest.mark.parametrize(
    "fault", ["scene_id", "episode_id", "nonfinite", "end_reason", "nonstring_reason", "failed_ack", "ignored_ack"]
)
def test_native_finite_and_scheduler_reject_the_same_invalid_result(tmp_path, benchmark, fault):
    owner = {"hm3d": hm3d_results, "ovon": ovon_results}[benchmark]
    validate = getattr(owner, f"validate_{benchmark}")
    item = {"dataset_index": 0, "scene_id": "scene", "episode_id": "episode"}
    raw = native_result(item, benchmark)
    if fault in {"scene_id", "episode_id"}:
        raw["termination_info"][fault] = "wrong"
    elif fault == "nonfinite":
        raw["termination_info"]["metrics"]["spl"] = float("nan")
    elif fault == "nonstring_reason":
        raw["termination_kind"] = []
    elif fault == "failed_ack":
        raw["server_episode_end"] = {"status": "failed", "ok": False}
    elif fault == "ignored_ack":
        raw["server_episode_end"] = {"status": "ignored", "ok": True}
    else:
        raw["end_reason"] = "execution_error"
    (tmp_path / "one").mkdir()
    path = tmp_path / "one/client_result.json"
    path.write_text(json.dumps(raw))
    (tmp_path / "effective_benchmark_config.json").write_text(json.dumps({"episodes": [item]}))
    assert owner.finalize_results(tmp_path, {"episodes": [{"folder": "one"}]}) == 1
    with pytest.raises(ValueError):
        validate({"payload": item}, path)
    summary = json.loads((tmp_path / "benchmark_summary.json").read_text())
    assert summary["completed"] == 0
    if benchmark == "hm3d":
        assert summary["missing_dataset_indices"] == [0]
    else:
        assert summary["missing_episodes"] == [item]
    assert len(summary["errors"]) == 1
    assert summary["native_finished_protocol_failed"] == int(fault.endswith("_ack"))
    assert summary["metrics"]["spl"] is None


@pytest.mark.parametrize("benchmark", ["hm3d", "ovon"])
@pytest.mark.parametrize("malformed", [[], None, {"termination_info": []}, {"termination_info": None}])
def test_malformed_json_shapes_are_diagnostics_in_all_result_paths(tmp_path, benchmark, malformed):
    owner = {"hm3d": hm3d_results, "ovon": ovon_results}[benchmark]
    validate = getattr(owner, f"validate_{benchmark}")
    merge = getattr(owner, f"merge_scheduled_{benchmark}_results")
    item = {"dataset_index": 0, "scene_id": "scene", "episode_id": "episode"}
    (tmp_path / "one").mkdir()
    bad = tmp_path / "one/client_result.json"
    bad.write_text(json.dumps(malformed))
    (tmp_path / "effective_benchmark_config.json").write_text(json.dumps({"episodes": [item]}))
    with pytest.raises(ValueError, match="JSON object"):
        validate({"payload": item}, bad)
    assert owner.finalize_results(tmp_path, {"episodes": [{"folder": "one"}]}) == 1
    summary = json.loads((tmp_path / "benchmark_summary.json").read_text())
    assert len(summary["errors"]) == 1 and summary["completed"] == 0

    state = {"status": "complete", "episodes": {"one": {
        "task": {"payload": item}, "status": "completed", "history": [],
        "lease": {"result_path": str(bad)},
    }}}
    assert merge([bad], tmp_path, [item], scheduler_state=state) == []
    summary = json.loads((tmp_path / "benchmark_summary.json").read_text())
    assert not summary["complete"] and len(summary["errors"]) == 1

    good = tmp_path / "recovered.json"
    good.write_text(json.dumps(native_result(item, benchmark)))
    state["episodes"]["one"].update(
        lease={"result_path": str(good)},
        history=[{"lease": {"result_path": str(bad)}, "error": "worker result malformed"}],
    )
    assert len(merge([good], tmp_path, [item], scheduler_state=state)) == 1
    summary = json.loads((tmp_path / "benchmark_summary.json").read_text())
    assert summary["complete"] and len(summary["errors"]) == 1
    assert summary["errors"][0]["recovered"] is True

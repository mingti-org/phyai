"""Regressions for the frozen Stage 1 to Stage 2 handoff."""

import json

import pytest

from tools.ci import rlt_golden, rlt_stage2_alignment
from tools.ci.rlt_upstream_control import sha256


def _write_json(path, value):
    path.write_text(json.dumps(value) + "\n")


def test_handoff_checks_actual_stage1_weights(tmp_path):
    source = tmp_path / "policy"
    target = tmp_path / "stage2-feature"
    source.mkdir()
    target.mkdir()
    for path, size in ((source, 16), (target, 48)):
        _write_json(path / "config.json", {"visual_memory": {"image_batch_size": size}, "dtype": "bfloat16"})
        _write_json(path / "checkpoint_manifest.json", {"global_step": 2000})
        _write_json(path / "normalization.json", {"state": {"mean": [0]}})
        (path / "model.safetensors").write_bytes(b"same trained weights")
    expected = {path.name: sha256(path) for path in target.iterdir()}

    assert rlt_golden._handoff(source, target, expected)["image_batch_size"] == [16, 48]
    (source / "model.safetensors").write_bytes(b"a different Stage 1 run")
    with pytest.raises(ValueError, match="different Stage 1 policy file: model.safetensors"):
        rlt_golden._handoff(source, target, expected)


def _event(index, *, loss):
    name = "forward_critic/after"
    return {
        "index": index,
        "event": name,
        "leaves": {rlt_stage2_alignment.MICROBATCH_LOSSES[name]: {"kind": "float", "value": repr(loss)}},
    }


def test_saved_rlinf_stage2_reports_first_candidate_loss_change(tmp_path):
    reference = [_event(0, loss=0.5), _event(1, loss=0.125), _event(2, loss=0.125)]
    path = tmp_path / "enactive.jsonl"
    expected = [rlt_golden._event((json.dumps(row) + "\n").encode(), path, i) for i, row in enumerate(reference, 1)]
    _write_json(path, reference[0])
    with path.open("a") as stream:
        stream.write(json.dumps(reference[1])[:-8])
    assert rlt_golden._compare_stage2(path, expected, exact=True, prefix=True)["records"] == 1
    with pytest.raises(ValueError, match="Unterminated JSONL record"):
        rlt_golden._compare_stage2(path, expected, exact=True)

    path.write_text("".join(json.dumps(row) + "\n" for row in (reference[0], _event(1, loss=0.25), reference[2])))
    with pytest.raises(ValueError, match=r"first difference at event 2 \(forward_critic/after\): .*loss"):
        rlt_golden._compare_stage2(path, expected, exact=True, prefix=True)


def test_failed_stage1_does_not_check_stage2(tmp_path, monkeypatch):
    monkeypatch.setattr(rlt_golden, "_load_golden", lambda _: ({"stage1": {}}, [], [], {}))
    _write_json(tmp_path / "manifest.json", {})

    def reject_stage1(*args, **kwargs):
        raise ValueError("Stage 1 first difference at step 17, rank 2")

    monkeypatch.setattr(rlt_golden, "_stage1_candidate", reject_stage1)
    monkeypatch.setattr(rlt_stage2_alignment, "_load_attempt", lambda *args: pytest.fail("Stage 2 ran after failure"))
    output = tmp_path / "verification"
    report = rlt_golden.verify_chain({"schema": rlt_golden.SPEC_SCHEMA, "stage1": {}}, output, directory=tmp_path)

    assert report["passed"] is False
    assert "step 17, rank 2" in report["error"]
    assert json.loads((output / "complete.json").read_text()) == report

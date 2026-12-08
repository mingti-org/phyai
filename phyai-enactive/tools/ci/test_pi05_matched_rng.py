"""Fresh/continuing/resumed process RNG through the actual Stage1 boundary."""

from contextlib import nullcontext
import json
import random
import subprocess
import sys

import numpy as np
import pytest
import torch

from tools.ci.pi05_matched_rng import PairedTrainingRNG, paired_rng_config


@pytest.fixture(autouse=True)
def preserve_rng():
    states = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    yield
    random.setstate(states[0])
    np.random.set_state(states[1])
    torch.set_rng_state(states[2])
    if cuda_states is not None:
        torch.cuda.set_rng_state_all(cuda_states)


def draw():
    return (
        torch.randn(1, 10, 32),
        torch.distributions.Beta(torch.tensor(1.5), torch.tensor(1.0)).sample((1,)),
        random.random(),
        np.random.random(),
    )


def assert_draw_equal(left, right):
    torch.testing.assert_close(left[0], right[0], rtol=0, atol=0)
    torch.testing.assert_close(left[1], right[1], rtol=0, atol=0)
    assert left[2:] == right[2:]


def controller(path=None, rank=0):
    return PairedTrainingRNG(initialization_seed=17, training_seed=2026, rank=rank, world_size=2, report_path=path)


def test_actual_model_initialization_and_training_streams_are_separate(tmp_path):
    outputs = []
    models = []
    for extra_draws in [0, 931]:
        c = controller(tmp_path / f"trace-{extra_draws}.jsonl")
        c.before_model_construction()
        model = torch.nn.Linear(4, 4)
        models.append(model)
        torch.randn(extra_draws)
        random.random()
        np.random.random(29)
        c.before_first_training_step()
        outputs.append(draw())
        c.before_first_training_step()
        # It must continue the stream; reseeding on every forward is a bug.
        assert not torch.equal(draw()[0], outputs[-1][0])
    for a, b in zip(models[0].parameters(), models[1].parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert_draw_equal(*outputs)


def test_rank_streams_differ_but_initialization_is_shared():
    results = []
    for rank in [0, 1]:
        c = controller(rank=rank)
        c.before_model_construction()
        initial = torch.randn(8)
        c.before_first_training_step()
        results.append((initial, draw()))
    assert torch.equal(results[0][0], results[1][0])
    assert not torch.equal(results[0][1][0], results[1][1][0])


def test_saved_rng_wins_over_fresh_seed_and_diagnostic_logging(tmp_path):
    c = controller()
    c.before_model_construction()
    c.before_first_training_step()
    draw()
    state = {"cpu": torch.get_rng_state(), "numpy": np.random.get_state(), "random": random.getstate()}
    checkpoint = tmp_path / "rng.pt"
    torch.save(state, checkpoint)
    expected = draw()
    resumed = controller(tmp_path / "resume.jsonl")
    resumed.before_model_construction()
    torch.nn.Linear(7, 13)
    loaded = torch.load(checkpoint, weights_only=False)
    torch.set_rng_state(loaded["cpu"])
    np.random.set_state(loaded["numpy"])
    random.setstate(loaded["random"])
    resumed.after_checkpoint_restore()
    resumed.before_first_training_step()
    assert_draw_equal(expected, draw())
    events = [json.loads(line) for line in (tmp_path / "resume.jsonl").read_text().splitlines()]
    assert [row["phase"] for row in events] == ["model_construction", "checkpoint_restored"]
    assert events[-1]["seed_applied"] is None
    assert events[-1]["before"] == events[-1]["after"]


def test_actual_worker_forward_boundary_and_default_behavior():
    pytest.importorskip("rlinf")
    pytest.importorskip("torchdata")
    pytest.importorskip("ray")
    from tools.ci.pi05_maniskill_stage1 import EnactiveVlaSftWorker

    class SmallPolicy(torch.nn.Module):
        def forward(self, *, forward_type, data):
            return (data + torch.randn_like(data)).square().mean()

    worker = object.__new__(EnactiveVlaSftWorker)
    worker.model = SmallPolicy()
    worker.amp_context = nullcontext()
    data = torch.zeros(3)
    state = torch.get_rng_state()
    expected = torch.randn_like(data).square().mean()
    torch.set_rng_state(state)
    actual, _ = worker.get_train_model_output(data)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    worker._paired_training_rng = controller()
    worker._paired_training_rng.before_model_construction()
    torch.randn(31)
    actual, _ = worker.get_train_model_output(data)
    generator = torch.Generator().manual_seed(2026)
    expected = torch.randn(data.shape, generator=generator).square().mean()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("restore_succeeds", [True, False])
def test_actual_worker_resume_preserves_restored_rng_only_after_success(
    tmp_path,
    monkeypatch,
    restore_succeeds,
):
    pytest.importorskip("rlinf")
    pytest.importorskip("torchdata")
    pytest.importorskip("ray")
    from omegaconf import OmegaConf
    from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker
    from tools.ci.pi05_maniskill_stage1 import EnactiveVlaSftWorker

    class SmallPolicy(torch.nn.Module):
        def forward(self, *, forward_type, data):
            return (data + torch.randn_like(data)).square().mean()

    class WrappedPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.module = SmallPolicy()

        def forward(self, **kwargs):
            return self.module(**kwargs)

    worker = object.__new__(EnactiveVlaSftWorker)
    worker.model = WrappedPolicy()
    worker._rank, worker._world_size = 0, 2
    worker.data_loader = None
    worker.amp_context = nullcontext()
    worker.cfg = OmegaConf.create({"enactive_sft": {}})
    worker._paired_training_rng = controller(tmp_path / "resume-events.jsonl")
    worker._paired_training_rng.before_model_construction()
    contract_path = tmp_path / "enactive-fsdp-wrap.json"
    contract_path.write_text(json.dumps(worker._fsdp_wrap_contract()))
    torch.manual_seed(12345)
    torch.randn(97)
    torch.save(torch.get_rng_state(), tmp_path / "rng.pt")
    data = torch.zeros(11)
    expected_restored = torch.randn_like(data).square().mean()
    torch.manual_seed(98765)

    def restore_parent(self, load_path):
        assert self is worker
        if not restore_succeeds:
            raise RuntimeError("checkpoint restore failed")
        from tools.ci.test_pi05_native_rng_restore import restore_small_rng

        restore_small_rng(torch.load(tmp_path / "rng.pt", weights_only=True))

    monkeypatch.setattr(FSDPVlaSftWorker, "load_checkpoint", restore_parent)
    if restore_succeeds:
        worker.load_checkpoint(str(tmp_path))
        expected = expected_restored
    else:
        with pytest.raises(RuntimeError, match="checkpoint restore failed"):
            worker.load_checkpoint(str(tmp_path))
        # A failed restore must leave the first fresh forward's seeding intact.
        generator = torch.Generator().manual_seed(2026)
        expected = torch.randn(data.shape, generator=generator).square().mean()

    actual, _ = worker.get_train_model_output(data)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    phases = [json.loads(line)["phase"] for line in (tmp_path / "resume-events.jsonl").read_text().splitlines()]
    assert phases == ["model_construction", "checkpoint_restored" if restore_succeeds else "fresh_training"]


@pytest.mark.parametrize(
    "field,value",
    [("initialization_seed", -1), ("training_seed", True), ("training_seed", 1.5), ("training_seed", 1 << 63)],
)
def test_invalid_seed_rejected_before_worker_launch(field, value):
    config = {"initialization_seed": 17, "training_seed": 2026, field: value}
    with pytest.raises(ValueError):
        paired_rng_config(**config)


def test_lifecycle_and_rank_seed_overflow_are_rejected():
    c = controller()
    with pytest.raises(RuntimeError):
        c.before_first_training_step()
    with pytest.raises(RuntimeError):
        c.after_checkpoint_restore()
    c.before_model_construction()
    with pytest.raises(RuntimeError):
        c.before_model_construction()
    with pytest.raises(ValueError):
        PairedTrainingRNG(initialization_seed=0, training_seed=(1 << 63) - 1, rank=1, world_size=2)


def test_original_control_can_import_utility_with_enactive_forbidden():
    code = """
import importlib.abc, sys
class RejectEnactive(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "enactive" or fullname.startswith("enactive."):
            raise AssertionError(fullname)
sys.meta_path.insert(0, RejectEnactive())
from tools.ci.pi05_matched_rng import PairedTrainingRNG
control = PairedTrainingRNG(initialization_seed=17, training_seed=2026, rank=0, world_size=1)
control.before_model_construction()
control.before_first_training_step()
assert not any(name == "enactive" or name.startswith("enactive.") for name in sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires an allocated CUDA device")
def test_cuda_actual_flow_fresh_continuation_and_checkpoint_restore(tmp_path):
    def flow_draw():
        return (
            torch.randn(1, 10, 32, device="cuda"),
            torch.distributions.Beta(torch.tensor(1.5), torch.tensor(1.0)).sample((1,)),
        )

    paired = []
    for extra_draws in [0, 193]:
        c = controller(tmp_path / f"cuda-{extra_draws}.jsonl")
        c.before_model_construction()
        torch.nn.Linear(4, 4, device="cuda")
        torch.randn(extra_draws, device="cuda")
        torch.randn(extra_draws)
        c.before_first_training_step()
        first = flow_draw()
        c.before_first_training_step()
        second = flow_draw()
        assert not torch.equal(first[0], second[0])
        paired.append((first, second))
    for step in [0, 1]:
        for a, b in zip(paired[0][step], paired[1][step], strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    checkpoint = tmp_path / "cuda-rng.pt"
    torch.save({"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}, checkpoint)
    expected = flow_draw()
    restored = controller(tmp_path / "cuda-resume.jsonl")
    restored.before_model_construction()
    torch.nn.Linear(7, 13, device="cuda")
    saved = torch.load(checkpoint, weights_only=True)
    torch.set_rng_state(saved["cpu"])
    torch.cuda.set_rng_state_all(saved["cuda"])
    restored.after_checkpoint_restore()
    restored.before_first_training_step()
    actual = flow_draw()
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    last = json.loads((tmp_path / "cuda-resume.jsonl").read_text().splitlines()[-1])
    assert last["before"] == last["after"]
    assert "cuda_sha256" in last["after"]

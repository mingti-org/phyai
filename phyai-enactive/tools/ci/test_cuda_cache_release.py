from __future__ import annotations

from types import SimpleNamespace

from enactive.training.sft.vla_trainer import VLACoTrainer


def test_cuda_cache_release_only_runs_at_trainer_collective_boundary(monkeypatch) -> None:
    trainer = object.__new__(VLACoTrainer)
    trainer.trainer_runtime_config = SimpleNamespace(empty_cuda_cache_before_log=True)
    trainer.control = SimpleNamespace(
        should_log=True,
        should_save=False,
        should_evaluate=False,
    )
    calls = []
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.empty_cache", lambda: calls.append("empty"))

    assert trainer._maybe_release_cuda_cache_before_log() is True
    assert calls == ["empty"]

    trainer.control.should_log = False
    assert trainer._maybe_release_cuda_cache_before_log() is False
    assert calls == ["empty"]

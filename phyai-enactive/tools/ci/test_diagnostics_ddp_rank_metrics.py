from __future__ import annotations

from types import SimpleNamespace

import torch

from enactive.training.sft.diagnostics import TrainingDiagnostics


def test_ddp_rank_metrics_can_be_disabled_without_disabling_local_diagnostics(
    monkeypatch,
    tmp_path,
) -> None:
    def _unexpected_collect(*args, **kwargs):
        raise AssertionError("cross-rank diagnostic collective must be disabled")

    monkeypatch.setattr(
        "enactive.training.sft.diagnostics.collect_ddp_rank_metrics",
        _unexpected_collect,
    )
    diagnostics = TrainingDiagnostics(
        SimpleNamespace(
            train_diagnostics_enabled=True,
            train_diagnostics_interval=1,
            train_diagnostics_grad_coverage_steps=0,
            train_diagnostics_spike_dump=False,
            train_diagnostics_ddp_rank_metrics_enabled=False,
        ),
        SimpleNamespace(output_dir=str(tmp_path)),
    )

    metrics = diagnostics.collect(
        model=torch.nn.Linear(1, 1),
        batch={},
        output={},
        losses={"total_loss": torch.tensor(1.0)},
        global_step=1,
        sync_gradients=False,
        is_world_process_zero=False,
    )

    assert diagnostics.enabled is True
    assert diagnostics.ddp_rank_metrics_enabled is False
    assert metrics == {}

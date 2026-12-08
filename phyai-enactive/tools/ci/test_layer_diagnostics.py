"""Regression tests for opt-in model-internal training diagnostics."""

from types import SimpleNamespace

import torch

from enactive.training.sft.diagnostics import TrainingDiagnostics


def _config(tmp_path):
    return SimpleNamespace(
        train_diagnostics_enabled=True,
        train_diagnostics_interval=1,
        train_diagnostics_norm_interval=1,
        train_diagnostics_grad_coverage_steps=0,
        train_diagnostics_spike_dump=False,
        train_diagnostics_write_full_metrics=False,
        train_diagnostics_layer_metrics_enabled=True,
        train_diagnostics_layer_metrics_interval=1,
        train_diagnostics_layer_metrics_max_modules=8,
        train_diagnostics_layer_rank_max_dim=16,
        train_diagnostics_layer_rank_max_params=8,
        train_diagnostics_log_mode="full",
        train_diagnostics_output_dir=str(tmp_path),
    )


def test_layer_activation_and_gradient_health_metrics(tmp_path):
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 4),
        torch.nn.LayerNorm(4),
        torch.nn.Linear(4, 2),
    )
    diagnostics = TrainingDiagnostics(_config(tmp_path), SimpleNamespace(output_dir=str(tmp_path)))
    diagnostics.prepare_layer_hooks(model)
    diagnostics.begin_forward_capture()
    x = torch.randn(3, 4)
    output = model(x)
    loss = output.square().mean()
    loss.backward()

    metrics = diagnostics.collect(
        model=model,
        batch={},
        output={},
        losses={"total_loss": loss.detach(), "action_loss": loss.detach(), "lm_loss": torch.zeros(())},
        global_step=1,
        sync_gradients=True,
        is_world_process_zero=True,
        max_grad_norm=1.0,
    )

    assert any(key.startswith("diag/layer/") and key.endswith("_mean") for key in metrics)
    assert "diag/grad_stats/global_zero_frac" in metrics
    assert any(key.startswith("diag/rank/param/") for key in metrics)


def _recording_diagnostics(tmp_path):
    config = _config(tmp_path)
    config.train_diagnostics_write_full_metrics = True
    config.train_diagnostics_max_spike_dumps = 0
    return TrainingDiagnostics(config, SimpleNamespace(output_dir=str(tmp_path)))


def test_post_step_diagnostics_records_grad_norm_and_clip_scale(tmp_path):
    import json

    diagnostics = _recording_diagnostics(tmp_path)
    diagnostics.record_trainer_metrics(
        logs={"grad_norm": torch.tensor(4.0), "learning_rate": 0.001, "loss": 2.0},
        global_step=7, max_grad_norm=1.0, is_world_process_zero=True,
    )
    record = json.loads((tmp_path / "metrics_rank0.jsonl").read_text())
    assert record["global_step"] == 7
    assert record["metrics"]["diag/grad_norm/trainer_global"] == 4.0
    assert record["metrics"]["diag/grad_clip_scale_est/trainer_global"] == 0.25
    assert record["losses"]["loss"] == 2.0


def test_post_step_diagnostics_io_failure_warns_once_and_does_not_interrupt(tmp_path, caplog):
    output = tmp_path / "regular_file"
    output.write_text("unchanged")
    diagnostics = _recording_diagnostics(output)
    for step in (1, 2):
        diagnostics.record_trainer_metrics(
            logs={"grad_norm": 2.0}, global_step=step, max_grad_norm=1.0, is_world_process_zero=True,
        )
    assert output.read_text() == "unchanged"
    assert len(caplog.records) == 1
    assert str(output) in caplog.records[0].getMessage()


def test_post_step_diagnostics_spike_failure_has_same_best_effort_boundary(tmp_path, monkeypatch, caplog):
    diagnostics = _recording_diagnostics(tmp_path)
    diagnostics.spike_dump = True
    diagnostics.clip_dump_threshold = 0.1
    def failed_dump(**kwargs):
        raise OSError("spike disk unavailable")
    monkeypatch.setattr(diagnostics, "_maybe_dump_low_clip_runtime_batch", failed_dump)
    for step in (1, 2):
        diagnostics.record_trainer_metrics(
            logs={"grad_norm": 20.0}, global_step=step, max_grad_norm=1.0, is_world_process_zero=True,
        )
    assert len(caplog.records) == 1
    assert "spike disk unavailable" in caplog.records[0].getMessage()


def test_post_step_diagnostics_skips_nonwriting_rank(tmp_path, caplog):
    diagnostics = _recording_diagnostics(tmp_path)
    diagnostics.record_trainer_metrics(
        logs={"grad_norm": object()}, global_step=1, max_grad_norm=1.0, is_world_process_zero=False,
    )
    assert not list(tmp_path.iterdir())
    assert not caplog.records


class _TwoGroupToy(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.generator = torch.nn.Linear(4, 3, bias=False)
        # Put a 1-param vector into a child module wrapped independently so tiny shard
        # concentrates entirely on rank 1 under FSDP1 FULL_SHARD + use_orig_params=True.
        self.understander = torch.nn.Linear(3, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.understander(self.generator(x))


def _cpu_gloo_sharded_worker(rank: int, world_size: int, init_file: str, out_file: str) -> None:
    from datetime import timedelta
    import json
    import tempfile
    from pathlib import Path
    import torch.distributed as dist

    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=120),
    )
    try:
        # Rank 0 owns generator shard [1, 2]; rank 1 owns understander shard [30] + generator [3, 4].
        # Rank 0 has numel()==0 on understander, reproducing asymmetric FSDP1 tail shards.
        class _FakeFlatParam:
            def __init__(self, params):
                self._params = params

        class _FakeHandle:
            def __init__(self, params, pg):
                self.uses_sharded_strategy = True
                self._use_orig_params = True
                self.process_group = pg
                self.flat_param = _FakeFlatParam(params)

        class _FakeFSDPModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.generator = torch.nn.Linear(2, 1, bias=False)
                self.understander = torch.nn.Linear(1, 1, bias=False)
                if rank == 0:
                    self.generator.weight = torch.nn.Parameter(torch.tensor([[1.0, 2.0]]))
                    self.generator.weight.grad = torch.tensor([[3.0, 4.0]])
                    self.understander.weight = torch.nn.Parameter(torch.empty((0,)))
                    self.understander.weight.grad = torch.empty((0,))
                else:
                    self.generator.weight = torch.nn.Parameter(torch.tensor([[3.0, 4.0]]))
                    self.generator.weight.grad = torch.tensor([[5.0, 12.0]])
                    self.understander.weight = torch.nn.Parameter(torch.tensor([[6.0]]))
                    self.understander.weight.grad = torch.tensor([[8.0]])
                self._handle = _FakeHandle(
                    [self.generator.weight, self.understander.weight],
                    dist.group.WORLD,
                )

        # Patch FullyShardedDataParallel lookup inside diagnostics via subclass check? No,
        # use real torch.nn.parallel.DistributedDataParallel for unsharded check AND test
        # DTensor-like or monkeypatched FullyShardedDataParallel class cleanly.
        import enactive.training.sft.diagnostics as diag_mod

        orig_fsdp_mod = __import__("torch.distributed.fsdp", fromlist=["FullyShardedDataParallel"])
        real_fsdp_cls = orig_fsdp_mod.FullyShardedDataParallel
        orig_fsdp_mod.FullyShardedDataParallel = _FakeFSDPModule
        try:
            model = _FakeFSDPModule()
            with tempfile.TemporaryDirectory() as tmpdir:
                cfg = _config(Path(tmpdir))
                cfg.train_diagnostics_layer_metrics_enabled = False
                diagnostics = TrainingDiagnostics(cfg, SimpleNamespace(output_dir=tmpdir))
                collected = diagnostics.collect(
                    model=model,
                    batch={},
                    output={},
                    losses={"total_loss": torch.tensor(1.0)},
                    global_step=0,
                    sync_gradients=True,
                    is_world_process_zero=(rank == 0),
                    max_grad_norm=1.0,
                )
        finally:
            orig_fsdp_mod.FullyShardedDataParallel = real_fsdp_cls
            _ = diag_mod

        Path(out_file).write_text(json.dumps({"collected": collected}), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def test_dist_sharded_asymmetric_cpu_norm_aggregation(tmp_path):
    import json
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    init_file = tmp_path / "dist_cpu"
    init_file.write_text("")
    out_files = [tmp_path / f"cpu_out_{rank}.json" for rank in range(2)]
    procs = [
        ctx.Process(target=_cpu_gloo_sharded_worker, args=(rank, 2, str(init_file), str(out_files[rank])))
        for rank in range(2)
    ]
    for proc in procs:
        proc.start()
    try:
        for rank, proc in enumerate(procs):
            proc.join(timeout=180)
            assert proc.exitcode == 0, f"CPU diagnostics rank {rank} exit code: {proc.exitcode}"
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)

    rank0 = json.loads(out_files[0].read_text(encoding="utf-8"))
    rank1 = json.loads(out_files[1].read_text(encoding="utf-8"))
    assert rank1["collected"] == {}
    metrics = rank0["collected"]
    # Generator grad sq: 3^2 + 4^2 + 5^2 + 12^2 = 194 -> norm sqrt(194)
    # Understander grad sq (only on rank 1): 8^2 = 64 -> norm 8.0
    # Total grad sq: 194 + 64 = 258 -> norm sqrt(258)
    torch.testing.assert_close(
        torch.tensor(metrics["diag/grad_norm/preclip_global"]),
        torch.tensor(258.0 ** 0.5),
        rtol=1e-5,
        atol=1e-6,
    )
    torch.testing.assert_close(
        torch.tensor(metrics["diag/grad_norm/understander"]),
        torch.tensor(8.0),
        rtol=1e-5,
        atol=1e-6,
    )
    # Param sq: 1+4+9+16 + 36 = 66
    torch.testing.assert_close(
        torch.tensor(metrics["diag/param_norm/global"]),
        torch.tensor(66.0 ** 0.5),
        rtol=1e-5,
        atol=1e-6,
    )


def _dist_norm_worker(rank: int, world_size: int, init_file: str, strategy_name: str, gpu_ids: list[int], out_file: str) -> None:
    import json
    import tempfile
    from pathlib import Path
    import torch.distributed as dist
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy

    dev_id = gpu_ids[rank % len(gpu_ids)]
    torch.cuda.set_device(dev_id)
    device = torch.device("cuda", dev_id)
    backend = "nccl" if len(set(gpu_ids)) == world_size else "gloo"
    dist.init_process_group(
        backend=backend,
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(1234)
        base_model = _TwoGroupToy().to(device=device)
        unsharded = _TwoGroupToy().to(device=device)
        unsharded.load_state_dict(base_model.state_dict())

        strategy = (
            ShardingStrategy.FULL_SHARD if strategy_name == "full_shard" else ShardingStrategy.NO_SHARD
        )
        # Wrap understander separately so its tiny scalar bias shards asymmetrically onto rank 1.
        base_model.understander = FSDP(
            base_model.understander,
            sharding_strategy=strategy,
            use_orig_params=True,
            device_id=device,
        )
        fsdp_model = FSDP(
            base_model,
            sharding_strategy=strategy,
            use_orig_params=True,
            device_id=device,
        )

        # Identical input across ranks produces identical local gradients as unsharded model
        # (FSDP averages across ranks during backward). Multiply understander bias heavily via loss.
        x = torch.tensor([[1.0, -2.0, 0.5, 3.0], [-1.0, 0.25, 2.0, -0.5]], device=device)
        out_fsdp = fsdp_model(x)
        loss_fsdp = (out_fsdp * 50.0 + out_fsdp.square()).sum()
        loss_fsdp.backward()

        out_ref = unsharded(x)
        loss_ref = (out_ref * 50.0 + out_ref.square()).sum()
        loss_ref.backward()

        expected_total_param_norm = float(
            sum(p.detach().float().pow(2).sum().item() for p in unsharded.parameters()) ** 0.5
        )
        expected_total_grad_norm = float(
            sum(p.grad.detach().float().pow(2).sum().item() for p in unsharded.parameters() if p.grad is not None)
            ** 0.5
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _config(Path(tmpdir))
            cfg.train_diagnostics_layer_metrics_enabled = False
            diagnostics = TrainingDiagnostics(cfg, SimpleNamespace(output_dir=tmpdir))
            collected = diagnostics.collect(
                model=fsdp_model,
                batch={},
                output={},
                losses={"total_loss": loss_fsdp.detach()},
                global_step=0,
                sync_gradients=True,
                is_world_process_zero=(rank == 0),
                max_grad_norm=1.0,
            )

        clip_total_norm = float(fsdp_model.clip_grad_norm_(1e9).item())
        payload = {
            "collected": collected,
            "expected_param_norm": expected_total_param_norm,
            "expected_grad_norm": expected_total_grad_norm,
            "clip_total_norm": clip_total_norm,
        }
        Path(out_file).write_text(json.dumps(payload), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def test_fsdp_full_shard_and_no_shard_grad_param_norm_aggregation(tmp_path):
    import json
    import pytest
    import torch.multiprocessing as mp

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for PyTorch FSDP")

    # Select the 2 GPUs with the most free VRAM (or repeat the freest GPU when count == 1).
    free_order = sorted(
        range(torch.cuda.device_count()),
        key=lambda idx: torch.cuda.mem_get_info(idx)[0],
        reverse=True,
    )
    gpu_ids = free_order[:2] if len(free_order) >= 2 else [free_order[0], free_order[0]]

    ctx = mp.get_context("spawn")
    for strategy_name in ("full_shard", "no_shard"):
        init_file = tmp_path / f"dist_{strategy_name}"
        init_file.write_text("")
        out_files = [tmp_path / f"out_{strategy_name}_{rank}.json" for rank in range(2)]
        procs = []
        for rank in range(2):
            proc = ctx.Process(
                target=_dist_norm_worker,
                args=(rank, 2, str(init_file), strategy_name, gpu_ids, str(out_files[rank])),
            )
            proc.start()
            procs.append(proc)
        for proc in procs:
            proc.join(timeout=60)
            assert proc.exitcode == 0, f"{strategy_name} worker failed with {proc.exitcode}"

        rank0 = json.loads(out_files[0].read_text(encoding="utf-8"))
        rank1 = json.loads(out_files[1].read_text(encoding="utf-8"))
        assert rank1["collected"] == {}
        metrics = rank0["collected"]
        torch.testing.assert_close(
            torch.tensor(metrics["diag/grad_norm/preclip_global"]),
            torch.tensor(rank0["expected_grad_norm"]),
            rtol=1e-4,
            atol=1e-5,
        )
        torch.testing.assert_close(
            torch.tensor(metrics["diag/grad_norm/preclip_global"]),
            torch.tensor(rank0["clip_total_norm"]),
            rtol=1e-4,
            atol=1e-5,
        )
        torch.testing.assert_close(
            torch.tensor(metrics["diag/param_norm/global"]),
            torch.tensor(rank0["expected_param_norm"]),
            rtol=1e-4,
            atol=1e-5,
        )

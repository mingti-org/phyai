"""Cross-owner contracts for the reviewed glx and gzq core changes.

These tests intentionally exercise the current masterline owners rather than
importing either development branch.  The branches are provenance for the
requirements; they are not runtime types or compatibility modes.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from enactive.core.common.action_chunking import (
    RTC_STRATEGY_TRAINED_PREFIX,
    RTC_STRATEGY_TRAINING_FREE,
    resolve_action_chunking_mode,
    resolve_rtc_strategy,
    supported_action_chunking_modes,
    supported_rtc_strategies,
)
from enactive.runtime.client.policy import EnactiveServerClient
from enactive.data.common.mixtures import (
    effective_sample_count,
    normalize_sampling_mode,
)
from enactive.data.trajectory.sharded.scheduler import ShardScheduler
from enactive.data.trajectory.sharded.traj_stats import build_trajectory_stats_identity


REPO_ROOT = Path(__file__).resolve().parents[2]
PROMPT_INJECTOR_PATH = REPO_ROOT / "tools/data/inject_lerobot_prompt.py"


def _load_prompt_injector():
    spec = importlib.util.spec_from_file_location("enactive_ci_prompt_injector", PROMPT_INJECTOR_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {PROMPT_INJECTOR_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_lerobot_prompt_fixture(root: Path, *, prompt: str = "old prompt") -> None:
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    pd.DataFrame({"task_index": [0], "task": [prompt]}).to_parquet(
        root / "meta/tasks.parquet",
        index=False,
    )
    pd.DataFrame(
        {
            "episode_index": [0],
            "tasks": [[prompt]],
            "length": [2],
        }
    ).to_parquet(
        root / "meta/episodes/chunk-000/episodes.parquet",
        index=False,
    )
    pd.DataFrame(
        {
            "episode_index": [0, 0],
            "frame_index": [0, 1],
            "task_index": [0, 0],
        }
    ).to_parquet(
        root / "data/chunk-000/episode_000000.parquet",
        index=False,
    )


def _scheduled_pairs(scheduler: ShardScheduler) -> set[tuple[int, int]]:
    return {
        pair
        for shard in scheduler.worker_shards()
        for pair in shard
    }


def test_glx_fraction_selection_is_fixed_across_world_sizes_and_epochs() -> None:
    lengths = np.asarray([7, 4, 9, 3], dtype=np.int64)
    kwargs = {
        "episode_lengths": lengths,
        "shard_size": 4,
        "shuffle": True,
        "seed": 31,
        "pad_across_ranks": False,
        "sample_fraction": 0.5,
    }
    single = ShardScheduler(rank=0, world_size=1, **kwargs)
    expected = _scheduled_pairs(single)
    assert len(expected) == effective_sample_count(int(lengths.sum()), 0.5)

    distributed: set[tuple[int, int]] = set()
    for rank in range(3):
        distributed.update(
            _scheduled_pairs(ShardScheduler(rank=rank, world_size=3, **kwargs))
        )
    assert distributed == expected

    single.set_epoch(4)
    epoch_four = _scheduled_pairs(single)
    assert epoch_four == expected


def test_glx_sampling_contract_does_not_restore_weighted_epoch_mode() -> None:
    with pytest.raises(ValueError, match="sampling.mode must be one of"):
        normalize_sampling_mode({"mode": "weighted"})


def test_glx_trajectory_stats_identity_changes_with_selected_source_subset() -> None:
    base = {
        "path": "datasets/example",
        "adapter": "joint_position",
        "dataset_type": "lerobot_v3",
        "contract_sha256": "contract",
        "raw_count": 100,
        "sample_fraction": 1.0,
        "selection_seed": 31,
        "expected_count": 100,
    }
    full = build_trajectory_stats_identity(
        action_horizon=50,
        trajectory_representation="step_delta",
        source_plans=[base],
    )
    subset = build_trajectory_stats_identity(
        action_horizon=50,
        trajectory_representation="step_delta",
        source_plans=[{**base, "sample_fraction": 0.5, "expected_count": 50}],
    )
    assert full["fingerprint"] != subset["fingerprint"]


@pytest.mark.parametrize("conditioning", [False, True])
@pytest.mark.parametrize("guidance", [False, True])
@pytest.mark.parametrize("trained_delay", [0, 4])
def test_gzq_cobot_rtc_capability_matrix_is_identity_neutral(
    conditioning: bool,
    guidance: bool,
    trained_delay: int,
) -> None:
    strategies = supported_rtc_strategies(
        action_prefix_conditioning=conditioning,
        action_prefix_guidance=guidance,
        trained_delay=trained_delay,
    )
    status = {
        "online_policy_contract": "manipulation",
        "simulator_name": "agx_cobot",
        "action_chunking_modes": supported_action_chunking_modes(
            action_prefix_conditioning=conditioning,
            action_prefix_guidance=guidance,
            trained_delay=trained_delay,
        ),
        "rtc_strategies": strategies,
        "rtc_training_max_delay_steps": trained_delay,
    }
    expected_rtc = bool(strategies)

    for requested in ("sync", "auto", "rtc"):
        client = EnactiveServerClient("http://policy/act", action_chunking=requested)
        client._runtime_status = status
        if requested == "sync":
            assert client.configure_action_chunking_backend(temporal_action_chunks=False) == "sync"
        elif requested == "auto":
            assert client.configure_action_chunking_backend(
                temporal_action_chunks=True
            ) == ("rtc" if expected_rtc else "sync")
        elif expected_rtc:
            assert client.configure_action_chunking_backend(temporal_action_chunks=True) == "rtc"
        else:
            with pytest.raises(ValueError):
                client.configure_action_chunking_backend(temporal_action_chunks=True)

    for requested_strategy, supported in (
        ("trained-prefix", RTC_STRATEGY_TRAINED_PREFIX in strategies),
        ("training-free", RTC_STRATEGY_TRAINING_FREE in strategies),
    ):
        automatic = EnactiveServerClient(
            "http://policy/act",
            action_chunking="auto",
            rtc_strategy=requested_strategy,
        )
        automatic._runtime_status = status
        if supported:
            assert automatic.configure_action_chunking_backend(temporal_action_chunks=True) == "rtc"
        else:
            assert automatic.configure_action_chunking_backend(temporal_action_chunks=True) == "sync"

        explicit = EnactiveServerClient(
            "http://policy/act",
            action_chunking="rtc",
            rtc_strategy=requested_strategy,
        )
        explicit._runtime_status = status
        if supported:
            assert explicit.configure_action_chunking_backend(temporal_action_chunks=True) == "rtc"
        else:
            with pytest.raises(ValueError):
                explicit.configure_action_chunking_backend(temporal_action_chunks=True)

    identities = (
        {"online_policy_contract": "navigation", "simulator_name": "habitat"},
        {"online_policy_contract": "manipulation", "simulator_name": "agx_cobot"},
        {"online_policy_contract": "future", "simulator_name": "future_backend"},
    )
    resolved = resolve_action_chunking_mode("auto", status)
    strategy = resolve_rtc_strategy("auto", status, action_chunking="auto")
    for identity in identities:
        variant = {**status, **identity}
        assert resolve_action_chunking_mode("auto", variant) == resolved
        assert resolve_rtc_strategy("auto", variant, action_chunking="auto") == strategy


def test_gzq_prompt_injection_updates_all_lerobot_metadata_and_keeps_backup(tmp_path: Path) -> None:
    injector = _load_prompt_injector()
    dataset = tmp_path / "coffee"
    _write_lerobot_prompt_fixture(dataset)
    files = injector.discover_files(dataset)

    assert injector.verify(files) == "old prompt"
    injector.inject_prompt(files, "fold the cloth")
    assert injector.verify(files, expected_prompt="fold the cloth") == "fold the cloth"

    backups = sorted((dataset / "meta/prompt_backups").iterdir())
    assert len(backups) == 1
    assert (backups[0] / "tasks.parquet").is_file()
    assert list((backups[0] / "episodes").rglob("*.parquet"))


def test_gzq_prompt_injection_rejects_mixed_frame_task_indices(tmp_path: Path) -> None:
    injector = _load_prompt_injector()
    dataset = tmp_path / "mixed"
    _write_lerobot_prompt_fixture(dataset)
    frame_path = dataset / "data/chunk-000/episode_000000.parquet"
    pd.DataFrame(
        {"episode_index": [0, 0], "frame_index": [0, 1], "task_index": [0, 1]}
    ).to_parquet(frame_path, index=False)

    with pytest.raises(ValueError, match="task_index=0"):
        injector.verify(injector.discover_files(dataset))


def test_current_product_path_contains_no_retired_gzq_rtc_surface() -> None:
    retired = (
        "pi0_use_rtc",
        "previous_action_chunk",
        "rtc_action_mask",
        "ENACTIVE_MANIPULATION_USE_RTC",
        "--enable-rtc",
    )
    roots = (
        REPO_ROOT / "enactive",
        REPO_ROOT / "cli",
        REPO_ROOT / "scripts/configs",
        REPO_ROOT / "scripts/entrypoints",
    )
    offenders: list[str] = []
    for root in roots:
        for path in root.rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if path.suffix not in {".py", ".sh", ".yaml", ".yml"}:
                continue
            text = path.read_text(encoding="utf-8")
            for name in retired:
                if name in text:
                    offenders.append(f"{path.relative_to(REPO_ROOT)}: {name}")
    assert not offenders, "retired RTC names leaked into the product path:\n" + "\n".join(offenders)

"""The real SFT checkpoint must bind the replay positions that Trainer skips."""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from accelerate.state import AcceleratorState
from torch.utils.data import Subset
from transformers import PaliGemmaForConditionalGeneration

from enactive.core.checkpoint.schema import load_checkpoint_manifest, validate_checkpoint_manifest
from enactive.data.common.mixtures import DeterministicFractionDataset, FiniteMixtureDataset, IterableMixtureDataset
from enactive.data.dagger.resume_identity import dagger_replay_sha256
from enactive.modeling.models.layerwise.action_flow.init_export import export_action_flow_init
from enactive.training.sft.args import (
    CoTrainDataArguments,
    EnactiveTrainingArguments,
    ModelArguments,
    TrainingRuntimeArguments,
)
from enactive.training.sft.train_builder import TrainingContext, _dagger_replay_resume_identity, run_enactive_training
from tools.ci.test_dagger_indexed_replay import _dataset, _record, _write
from tools.ci.test_understander_model import _processor, _vlm_config


@pytest.fixture(autouse=True)
def _isolate_cpu_state(monkeypatch, tmp_path):
    AcceleratorState._reset_state(reset_partial_state=True)
    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
    monkeypatch.setenv("ACCELERATE_MIXED_PRECISION", "no")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    try:
        yield
    finally:
        AcceleratorState._reset_state(reset_partial_state=True)


def test_map_subset_identity_preserves_index_order(tmp_path):
    replay = _dataset(_write(tmp_path, [_record(index) for index in range(7)]))
    mixture = FiniteMixtureDataset([(replay, "replay")], seed=17)
    identity = dagger_replay_sha256(Subset(mixture, [1, 2, 4]))
    assert identity is not None
    assert identity == dagger_replay_sha256(Subset(mixture, [1, 2, 4]))
    assert identity != dagger_replay_sha256(Subset(mixture, [2, 1, 4]))


def test_mixed_identity_binds_non_replay_fraction_without_rank_local_counts(tmp_path):
    replay = _dataset(_write(tmp_path, [_record(index) for index in range(7)]))
    base = range(8)
    base_half = DeterministicFractionDataset(base, sample_fraction=0.5, seed=17)

    def mixture(base_source, rank):
        return IterableMixtureDataset(
            [(replay, "replay"), (base_source, "base")],
            seed=17, rank=rank, world_size=2, local_batch_size=2,
        )

    rank_zero, rank_one = mixture(base, 0), mixture(base, 1)
    assert len(rank_zero) != len(rank_one)
    identity = dagger_replay_sha256(rank_zero)
    assert identity is not None
    assert identity == dagger_replay_sha256(rank_one)
    assert identity != dagger_replay_sha256(mixture(base_half, 0))
    assert dagger_replay_sha256(base) is None


@pytest.mark.filterwarnings("ignore:invalid value encountered in divide:RuntimeWarning")
def test_nested_mixed_identity_keeps_a_component_with_no_local_samples(tmp_path, monkeypatch):
    replay = _dataset(_write(tmp_path, [_record(0)]))
    ranks = []
    for rank in range(2):
        trajectory = IterableMixtureDataset([(replay, "replay")], rank=rank, world_size=2)
        assert "map_permutation_algorithm" not in trajectory.sampling_contract()
        ranks.append(IterableMixtureDataset(
            [(trajectory, "trajectory"), (range(6), "base")],
            rank=rank, world_size=2, local_batch_size=2,
        ))

    assert [len(dataset) for dataset in ranks] == [4, 3]
    assert [len(dataset.components) for dataset in ranks] == [2, 1]
    assert [dataset.sampling_contract()["map_permutation_algorithm"] for dataset in ranks] == [
        "global_component_slot_v1", "global_component_slot_v1",
    ]
    identity = dagger_replay_sha256(ranks[0])
    assert identity is not None
    assert identity == dagger_replay_sha256(ranks[1])

    legacy_contract = ranks[0].sampling_contract()
    legacy_contract.pop("map_permutation_algorithm")
    monkeypatch.setattr(ranks[0], "sampling_contract", lambda: legacy_contract)
    assert dagger_replay_sha256(ranks[0]) != identity


def test_sft_saves_v2_and_only_resumes_a_proven_batch_offset(tmp_path):
    prompt = str(Path(__file__).resolve().parents[2] / "scripts/configs/prompts/openpi_pi05_state_instruction.py")
    history = {"type": "native", "history": {"num_frames": 1, "views": ["front"], "sampling": {"mode": "latest"}}}
    source = tmp_path / "vlm"
    processor = _processor()
    processor.save_pretrained(source)
    torch.manual_seed(17)
    PaliGemmaForConditionalGeneration(_vlm_config(len(processor.tokenizer))).save_pretrained(source)
    init = tmp_path / "init"
    export_action_flow_init(
        vlm_path=str(source), output_dir=str(init), prompt_path=prompt,
        understander_backend="paligemma", visual_memory=history, state_input_mode="und",
        action_dim=32, action_horizon=16, generator_hidden_size=16, generator_intermediate_size=32,
        torch_dtype=torch.float32, device="cpu",
    )
    replay_a = _write(tmp_path / "a", [_record(index) for index in range(3)])
    rows_b = [_record(index) for index in range(3, 8)]
    replay_b = _write(tmp_path / "b", rows_b)
    stats = tmp_path / "stats.json"
    stats.write_text(json.dumps({key: {"min": [-1.0] * 4, "max": [1.0] * 4} for key in ("action", "state")}))

    def train(label, replay_paths, *, steps, resume=None, ignore_data_skip=False):
        config = tmp_path / f"{label}.yaml"
        config.write_text(json.dumps({
            "action_horizon": 16, "trajectory_representation": "step_delta",
            "premerged_norm_stats_path": str(stats), "understander_image_resolution": [6, 8],
            "datasets": [{"adapter": "dagger_replay", "path": str(path)} for path in replay_paths],
        }))
        output = tmp_path / label
        run_enactive_training(
            ModelArguments(
                model_type="layerwise", generator_core="action_flow", understander_backend="paligemma",
                action_dim=32, state_input_mode="und", visual_memory=history,
            ),
            CoTrainDataArguments(vla_dataset_config_path=str(config), prompt_path=prompt),
            TrainingRuntimeArguments(
                tune_vlm=False, tune_dit=True, tune_bridge=False, context_mix="none=1.0",
                objectives={"action": 1.0}, image_training_augmentation="none",
                compute_precision="fp32", parameter_precision="fp32", optimizer_precision="fp32",
            ),
            EnactiveTrainingArguments(
                output_dir=str(output), resume_from_checkpoint=str(resume) if resume else None,
                ignore_data_skip=ignore_data_skip,
                use_cpu=True, report_to="none", disable_tqdm=True,
                per_device_train_batch_size=2, max_steps=steps, save_steps=1,
            ),
            TrainingContext(torch.float32, torch.float32, "fp32", 1, 0, True),
            init=str(init) if resume is None else None,
        )
        return output

    prefix = train("prefix", [replay_a, replay_b], steps=1)
    checkpoint = prefix / "checkpoint-1"
    identity = load_checkpoint_manifest(checkpoint / "checkpoint_manifest.json")["dagger_replay_identity"]
    assert identity["version"] == 2
    assert load_checkpoint_manifest(prefix / "checkpoint_manifest.json")["dagger_replay_identity"] == identity

    relocated_b = tmp_path / "moved" / replay_b.name
    shutil.copytree(replay_b.parent, relocated_b.parent)
    reordered_b = _write(tmp_path / "permuted", [rows_b[0], rows_b[2], rows_b[1], *rows_b[3:]])
    assert replay_b.stat().st_size == reordered_b.stat().st_size
    with pytest.raises(ValueError, match="DAgger replay identity mismatch"):
        train("changed", [replay_a, reordered_b], steps=2, resume=checkpoint)
    assert not (tmp_path / "changed" / "checkpoint-2").exists()

    resumed = train("relocated", [replay_a, relocated_b], steps=2, resume=checkpoint)
    manifest = load_checkpoint_manifest(resumed / "checkpoint-2" / "checkpoint_manifest.json")
    assert manifest["dagger_replay_identity"] == identity
    assert manifest["global_step"] == 2

    for legacy_version, reason in ((1, "version 1"), (None, "no identity")):
        legacy = tmp_path / f"legacy-{legacy_version}" / checkpoint.name
        shutil.copytree(checkpoint, legacy)
        path = legacy / "checkpoint_manifest.json"
        payload = json.loads(path.read_text())
        if legacy_version is None:
            payload.pop("dagger_replay_identity")
        else:
            payload["dagger_replay_identity"]["version"] = legacy_version
        path.write_text(json.dumps(payload))
        label = f"rejected-{legacy_version}"
        with pytest.raises(ValueError, match=f"checkpoint has {reason}.*IGNORE_DATA_SKIP=true"):
            train(label, [replay_a, replay_b], steps=2, resume=legacy)
        assert not (tmp_path / label / "checkpoint-2").exists()

        reset = train(f"reset-{legacy_version}", [replay_a, replay_b], steps=2, resume=legacy, ignore_data_skip=True)
        reset_checkpoint = reset / "checkpoint-2"
        reset_manifest = load_checkpoint_manifest(reset_checkpoint / "checkpoint_manifest.json")
        assert reset_manifest["dagger_replay_identity"] == {**identity, "batch_offset_reset": True}
        assert reset_manifest["global_step"] == 2
        follow = f"follow-reset-{legacy_version}"
        with pytest.raises(ValueError, match="previous resume reset the batch offset.*IGNORE_DATA_SKIP=true"):
            train(follow, [replay_a, replay_b], steps=3, resume=reset_checkpoint)
        assert not (tmp_path / follow / "checkpoint-3").exists()


def test_removing_replay_keeps_the_reset_until_starting_a_new_training_run(tmp_path):
    path = tmp_path / "checkpoint_manifest.json"
    payload = {
        "schema": "checkpoint_manifest", "version": 1, "model_family": "tiny",
        "metadata_file": "vla_metadata.json", "runtime": {"artifact_stage": "training"},
    }
    args = SimpleNamespace(resume_from_checkpoint=str(tmp_path), ignore_data_skip=False)
    path.write_text(json.dumps(payload))
    assert _dagger_replay_resume_identity(range(8), args) is None

    payload["dagger_replay_identity"] = {"version": 2, "sha256": "0" * 64}
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="DAgger replay identity mismatch"):
        _dagger_replay_resume_identity(range(8), args)
    args.ignore_data_skip = True
    reset = _dagger_replay_resume_identity(range(8), args)
    assert reset == {"version": 2, "batch_offset_reset": True}
    payload["dagger_replay_identity"] = reset
    path.write_text(json.dumps(payload))

    assert _dagger_replay_resume_identity(range(8), args) == reset
    args.ignore_data_skip = False
    with pytest.raises(ValueError, match="previous resume reset the batch offset"):
        _dagger_replay_resume_identity(range(8), args)
    args.resume_from_checkpoint = None
    assert _dagger_replay_resume_identity(range(8), args) is None


@pytest.mark.parametrize("identity", [
    None,
    {"version": 3, "sha256": "0" * 64},
    {"version": 1, "sha256": "bad"},
    {"version": 1, "sha256": "0" * 64, "batch_offset_reset": True},
    {"version": 2},
    {"version": 2, "sha256": "0" * 64, "batch_offset_reset": 1},
])
def test_checkpoint_manifest_rejects_invalid_replay_identity(identity):
    with pytest.raises(ValueError, match="dagger_replay_identity"):
        validate_checkpoint_manifest({
            "schema": "checkpoint_manifest", "version": 1, "model_family": "tiny",
            "metadata_file": "vla_metadata.json", "runtime": {"artifact_stage": "training"},
            "dagger_replay_identity": identity,
        })

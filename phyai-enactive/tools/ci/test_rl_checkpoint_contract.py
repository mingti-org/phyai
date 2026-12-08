from __future__ import annotations

import json
from pathlib import Path

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
save_safetensors_file = pytest.importorskip("safetensors.torch").save_file

from enactive.core.checkpoint.schema import (  # noqa: E402
    CHECKPOINT_MANIFEST_SCHEMA,
    CHECKPOINT_MANIFEST_VERSION,
    assert_brand_neutral_checkpoint_directory,
)
from enactive.training.rl import checkpoint as checkpoint_module  # noqa: E402
from enactive.training.rl.config import resolve_rl_precision_axes, resolve_rl_visual_memory as _rl_history_resolver  # noqa: E402
from enactive.training.rl.policy_inputs import resolve_policy_inputs  # noqa: E402
from tools.ci.fixtures.checkpoint_config import action_flow_checkpoint_config  # noqa: E402
from tools.ci.fixtures.rl_policy_checkpoint import write_rl_policy_checkpoint  # noqa: E402


def test_rl_history_override_uses_the_checkpoint_resolver(tmp_path: Path) -> None:
    _write_base_checkpoint(tmp_path, artifact_stage="initialization")
    source = {"num_frames": 7, "views": ["front"], "sampling": {"mode": "frame_ebbinghaus", "k": 3.0}}
    _write_json(tmp_path / "config.json", {**action_flow_checkpoint_config(), "visual_memory": {"type": "native", "history": source}})
    diagnostics = {}
    resolved = _rl_history_resolver({"visual_memory_history_override": {"sampling": {"mode": "latest"}}}, str(tmp_path), diagnostics=diagnostics)
    assert resolved["history"]["num_frames"] == 7
    assert resolved["history"]["sampling"] == {"mode": "latest"}
    assert diagnostics["checkpoint_history"]["sampling"]["mode"] == "frame_ebbinghaus"
    assert diagnostics["effective_history"] == resolved["history"]
    assert _rl_history_resolver({}, str(tmp_path))["history"]["sampling"]["mode"] == "frame_ebbinghaus"


@pytest.mark.parametrize("field,value", [
    ("online_history_sampling", {"mode": "latest"}),
    ("history_scheduler_mode", "checkpoint"),
    ("history_scheduler_arc_k", 2.5),
    ("history_scheduler_recent_m", 3.0),
    ("max_history_frames", 10),
])
def test_rl_rejects_retired_parallel_history_controls(field, value) -> None:
    with pytest.raises(ValueError, match="Retired RL history fields"):
        _rl_history_resolver({field: value}, "unread-checkpoint")


def test_rl_history_override_requires_a_mapping() -> None:
    with pytest.raises(ValueError, match="must be a mapping"):
        _rl_history_resolver({"visual_memory_history_override": "latest"}, "unread-checkpoint")


@pytest.mark.parametrize("views,sampling,error", [
    (["rear"], {"mode": "latest"}, "no current image slot"),
    (["front"], {"mode": "timestamp"}, "does not provide the timestamp axis"),
])
def test_rl_history_override_rejects_unavailable_observation_axes(tmp_path, views, sampling, error) -> None:
    _write_base_checkpoint(tmp_path, artifact_stage="initialization")
    _write_json(tmp_path / "config.json", {**action_flow_checkpoint_config(), "visual_memory": {"type": "video_vit"}})
    with pytest.raises(ValueError, match=error):
        _rl_history_resolver({"visual_memory_history_override": {
            "num_frames": 3, "views": views, "sampling": sampling,
        }}, str(tmp_path))


def test_rl_history_override_converts_omegaconf_before_shared_validation(tmp_path) -> None:
    from omegaconf import OmegaConf

    _write_base_checkpoint(tmp_path, artifact_stage="initialization")
    resolved = _rl_history_resolver(OmegaConf.create({"visual_memory_history_override": {
        "num_frames": 3, "views": ["front"], "sampling": {"mode": "latest"},
    }}), str(tmp_path))
    assert resolved["history"]["views"] == ["front"]
    assert resolved["history"]["sampling"] == {"mode": "latest"}


def test_rl_launcher_preserves_the_single_history_override(tmp_path) -> None:
    from enactive.training.rl.launcher import _policy_input_contract

    override = {"num_frames": 3, "views": ["front"], "sampling": {"mode": "latest"}}
    checkpoint = write_rl_policy_checkpoint(tmp_path / "checkpoint")
    model = {"model_path": str(checkpoint), "visual_memory_history_override": override}
    contract = _policy_input_contract(
        model=model, training={}, summary=resolve_policy_inputs(model),
        precision="bf16", run_output_dir="output/rl-test",
    )
    assert contract["visual_memory_history_override"] == override
    assert "max_history_frames" not in contract
    assert "online_history_sampling" not in contract
    assert not any(key.startswith("history_scheduler_") for key in contract)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_base_checkpoint(
    path: Path,
    *,
    normalization: bool = True,
    artifact_stage: str = "initialization",
    runtime_extra: dict | None = None,
) -> None:
    _write_json(
        path / "config.json",
        action_flow_checkpoint_config(),
    )
    _write_json(path / "vla_metadata.json", {"action_horizon": 16})
    manifest = {
        "schema": CHECKPOINT_MANIFEST_SCHEMA,
        "version": CHECKPOINT_MANIFEST_VERSION,
        "model_family": "layerwise",
        "metadata_file": "vla_metadata.json",
        "runtime": {
            "artifact_stage": artifact_stage,
            "num_inference_steps": 4,
            **dict(runtime_extra or {}),
        },
        "global_step": 2,
        "source_checkpoint": "must_not_be_copied",
    }
    if normalization:
        _write_json(path / "normalization.json", {"action": {"mean": [0.0]}})
        manifest["normalization_file"] = "normalization.json"
    _write_json(path / "checkpoint_manifest.json", manifest)
    _write_json(
        path / "action_tokenizer_config.json",
        {"type": "pi_fast", "bpe_asset": "vln_h16_v1"},
    )
    save_safetensors_file(
        {"generator.weight": torch.zeros(1)},
        str(path / "model.safetensors"),
    )


def _write_actor_checkpoint(path: Path) -> Path:
    weights = path / "model_state_dict" / "full_weights.pt"
    weights.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "policy_model.generator.weight": torch.ones(1),
            "value_head.weight": torch.zeros(1),
        },
        weights,
    )
    return path


def test_rl_precision_axes_are_explicit_and_unsupported_splits_fail_fast() -> None:
    with pytest.raises(ValueError, match="model.precision is retired"):
        resolve_rl_precision_axes({"precision": "bf16"})
    assert resolve_rl_precision_axes({"compute_precision": "bf16", "parameter_precision": "bf16"}) == {
        "compute_precision": "bf16",
        "parameter_precision": "bf16",
        "fsdp_reduce_precision": "bf16",
        "optimizer_precision": "bf16",
    }
    assert resolve_rl_precision_axes(
        {
            "compute_precision": "bf16",
            "parameter_precision": "bf16",
            "fsdp_reduce_precision": "fp32",
            "optimizer_precision": "bf16",
        }
    )["fsdp_reduce_precision"] == "fp32"
    with pytest.raises(ValueError, match="compute_precision == model.parameter_precision"):
        resolve_rl_precision_axes({"compute_precision": "bf16", "parameter_precision": "fp32"})
    with pytest.raises(ValueError, match="no independent optimizer/master"):
        resolve_rl_precision_axes(
            {
                "compute_precision": "bf16",
                "parameter_precision": "bf16",
                "optimizer_precision": "fp32",
            }
        )


def test_rl_checkpoint_action_schema_accepts_a_weight_file_path(tmp_path: Path) -> None:
    checkpoint = write_rl_policy_checkpoint(tmp_path / "checkpoint", horizon=12, width=5)

    resolved = resolve_policy_inputs({"model_path": checkpoint / "model.safetensors"})
    assert (resolved["num_action_chunks"], resolved["action_dim"], resolved["valid_action_dim"]) == (12, 32, 5)


class _FakeModel:
    def __init__(self) -> None:
        self.loaded = None
        self.visual_memory = None

    def set_visual_memory_config(self, config) -> None:
        self.visual_memory = config

    def load_state_dict(self, state, *, strict):
        assert strict is True
        self.loaded = state

    def save_pretrained(self, output: str, **kwargs) -> None:
        assert kwargs.get("safe_serialization") is True
        _write_json(
            Path(output) / "config.json",
            {
                **action_flow_checkpoint_config(),
                **({"visual_memory": self.visual_memory} if self.visual_memory is not None else {}),
            },
        )
        save_safetensors_file(
            {"generator.weight": torch.ones(1)},
            str(Path(output) / "model.safetensors"),
        )


class _FakeProcessor:
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()

    def save_pretrained(self, output: str) -> None:
        _write_json(Path(output) / "processor_config.json", {"processor": "neutral"})


def test_global_step_is_inferred_or_checked_against_checkpoint_path(tmp_path: Path) -> None:
    checkpoint = tmp_path / "global_step_41" / "actor"
    assert checkpoint_module.resolve_rl_global_step(checkpoint) == 41
    assert checkpoint_module.resolve_rl_global_step(checkpoint, 41) == 41
    with pytest.raises(ValueError, match="contradicts"):
        checkpoint_module.resolve_rl_global_step(checkpoint, 42)
    with pytest.raises(ValueError, match="explicit global_step"):
        checkpoint_module.resolve_rl_global_step(tmp_path / "actor")


def test_existing_resumable_provenance_must_match_path_and_explicit_step(
    tmp_path: Path,
) -> None:
    actor = _write_actor_checkpoint(tmp_path / "global_step_17" / "actor")
    _write_json(
        actor / "resumable_checkpoint.json",
        {
            "schema": "resumable_rl_checkpoint",
            "version": 1,
            "source_format": "rlinf_actor",
            "global_step": 18,
            "policy_wrapper": "policy_model",
        },
    )

    with pytest.raises(ValueError, match="contradicts"):
        checkpoint_module.resolve_rl_global_step(actor, 17)


def test_branded_wrapper_key_is_rejected_even_when_policy_weights_exist() -> None:
    retired = "".join(("x", "nav"))
    state = {
        "policy_model.generator.weight": torch.ones(1),
        f"value_head.{retired}.weight": torch.ones(1),
    }
    with pytest.raises(ValueError, match="branded checkpoint artifact"):
        checkpoint_module.extract_policy_model_state_dict(state)


def test_policy_export_restores_base_flow_stats_after_filtering_actor_copies() -> None:
    actor_state = {
        "policy_model.generator.weight": torch.ones(1),
        **{
            f"policy_model.{key}": torch.full((4,), 99.0)
            for key in checkpoint_module._IGNORED_AUX_LOSS_TRAINING_KEYS
        },
    }
    model_state = checkpoint_module.extract_policy_model_state_dict(actor_state)
    base_stats = {
        key: torch.arange(4, dtype=torch.float32)
        for key in checkpoint_module._IGNORED_AUX_LOSS_TRAINING_KEYS
    }

    class _BaseModel:
        def state_dict(self):
            return {"generator.weight": torch.zeros(1), **base_stats}

    restored = checkpoint_module._restore_base_flow_stats(_BaseModel(), model_state)

    assert torch.equal(restored["generator.weight"], torch.ones(1))
    for key, expected in base_stats.items():
        assert torch.equal(restored[key], expected)


@pytest.mark.parametrize("normalization", [False, True])
def test_policy_export_rebuilds_local_contract_with_real_rl_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    normalization: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    base = tmp_path / "base"
    _write_base_checkpoint(base, normalization=normalization)
    actor = _write_actor_checkpoint(tmp_path / "global_step_17" / "actor")
    output = tmp_path / "portable_policy"
    model = _FakeModel()
    monkeypatch.setattr(checkpoint_module, "load_enactive_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(checkpoint_module, "AutoProcessor", _FakeProcessor)

    result = checkpoint_module.export_policy_checkpoint(
        base_model=str(base),
        checkpoint=actor,
        output_dir=output,
        global_step=17,
        finalize_source=True,
    )

    assert result == output.resolve()
    assert set(model.loaded) == {"generator.weight"}
    manifest = json.loads((output / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    assert manifest["global_step"] == 17
    assert manifest["runtime"] == {
        "artifact_stage": "reinforcement_learning",
        "num_inference_steps": 4,
    }
    assert (manifest.get("normalization_file") == "normalization.json") is normalization
    assert (output / "normalization.json").is_file() is normalization
    assert "source_checkpoint" not in manifest
    assert manifest["provenance"] == {
        "stage": "reinforcement_learning",
        "source_format": "rlinf_actor",
    }
    export = json.loads((output / "rl_export.json").read_text(encoding="utf-8"))
    assert export["global_step"] == 17
    assert export["policy_inputs_source"] == "unverified_base"
    assert "training overrides cannot be recovered" in caplog.text
    assert not any("path" in key or "base" in key for key in export)
    raw = json.loads((actor / "resumable_checkpoint.json").read_text(encoding="utf-8"))
    assert raw["global_step"] == 17
    assert raw["policy_wrapper"] == "policy_model"
    assert_brand_neutral_checkpoint_directory(actor)
    assert_brand_neutral_checkpoint_directory(output)


def test_policy_export_writes_manifest_last(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = tmp_path / "base"
    _write_base_checkpoint(base)
    actor = _write_actor_checkpoint(tmp_path / "global_step_17" / "actor")
    output = tmp_path / "portable_policy"
    monkeypatch.setattr(checkpoint_module, "load_enactive_model", lambda *args, **kwargs: _FakeModel())
    monkeypatch.setattr(checkpoint_module, "AutoProcessor", _FakeProcessor)
    writes: list[str] = []
    original_write = checkpoint_module._write_json_atomic

    def recording_write(path, payload):
        writes.append(path.name)
        original_write(path, payload)

    monkeypatch.setattr(checkpoint_module, "_write_json_atomic", recording_write)
    checkpoint_module.export_policy_checkpoint(
        base_model=str(base),
        checkpoint=actor,
        output_dir=output,
        global_step=17,
    )

    assert writes[-1] == "checkpoint_manifest.json"


@pytest.mark.parametrize("keep_resolution", [False, True])
def test_policy_export_persists_effective_visual_history_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    keep_resolution: bool,
) -> None:
    base = tmp_path / "base"
    _write_base_checkpoint(base, artifact_stage="initialization")
    source_history = {
        "num_frames": 7,
        "views": ["front"],
        "sampling": {"mode": "frame_ebbinghaus", "k": 3.0},
    }
    _write_json(
        base / "config.json",
        {**action_flow_checkpoint_config(), "visual_memory": {"type": "video_vit", "history": source_history}},
    )
    actor = _write_actor_checkpoint(tmp_path / "global_step_17" / "actor")
    output = tmp_path / "portable_policy"
    model = _FakeModel()
    monkeypatch.setattr(checkpoint_module, "load_enactive_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(checkpoint_module, "AutoProcessor", _FakeProcessor)
    override = {"num_frames": 6, "interval_seconds": 0.25,
                "sampling": {"mode": "latest", "include_start": False}}

    checkpoint_module.export_policy_checkpoint(
        base_model=str(base),
        checkpoint=actor,
        output_dir=output,
        global_step=17,
        finalize_source=True,
        visual_memory_history_override=override,
    )

    exported_config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    export = json.loads((output / "rl_export.json").read_text(encoding="utf-8"))
    actor_provenance = json.loads((actor / "resumable_checkpoint.json").read_text(encoding="utf-8"))
    assert exported_config["visual_memory"]["history"]["num_frames"] == 6
    assert exported_config["visual_memory"]["history"]["interval_seconds"] == 0.25
    assert exported_config["visual_memory"]["history"]["sampling"]["mode"] == "latest"
    assert manifest["runtime"]["visual_memory"] == exported_config["visual_memory"]
    assert actor_provenance["visual_memory"] == exported_config["visual_memory"]
    assert export["visual_memory_history_resolution"]["checkpoint_history"]["num_frames"] == 7
    assert export["visual_memory_history_resolution"]["checkpoint_history"]["sampling"]["mode"] == "frame_ebbinghaus"
    assert export["visual_memory_history_resolution"]["history_override"] == override

    # Re-finalizing an actor without an explicit override must retain the
    # already committed history provenance.
    checkpoint_module.finalize_resumable_rl_checkpoint(actor, global_step=17)
    retained = json.loads((actor / "resumable_checkpoint.json").read_text(encoding="utf-8"))
    assert retained["visual_memory"] == exported_config["visual_memory"]
    if not keep_resolution:
        retained.pop("visual_memory_history_resolution")
        _write_json(actor / "resumable_checkpoint.json", retained)

    # A later manual export recovers the committed training override from the
    # existing actor provenance instead of silently reverting to the base model.
    second_output = tmp_path / "portable_policy_again"
    second_model = _FakeModel()
    monkeypatch.setattr(checkpoint_module, "load_enactive_model", lambda *args, **kwargs: second_model)
    checkpoint_module.export_policy_checkpoint(
        base_model=str(base),
        checkpoint=actor,
        output_dir=second_output,
        global_step=17,
    )
    second_config = json.loads((second_output / "config.json").read_text(encoding="utf-8"))
    assert second_config["visual_memory"] == exported_config["visual_memory"]


def test_policy_export_rejects_retired_history_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = tmp_path / "base"
    _write_base_checkpoint(
        base,
        runtime_extra={
            "understander_memory_size": 7,
            "understander_sampling": {"mode": "frame_ebbinghaus", "k": 3.0},
        },
    )
    actor = _write_actor_checkpoint(tmp_path / "global_step_17" / "actor")
    output = tmp_path / "portable_policy"
    monkeypatch.setattr(checkpoint_module, "load_enactive_model", lambda *args, **kwargs: _FakeModel())
    monkeypatch.setattr(checkpoint_module, "AutoProcessor", _FakeProcessor)

    with pytest.raises(ValueError, match="understander_sampling"):
        checkpoint_module.export_policy_checkpoint(
            base_model=str(base),
            checkpoint=actor,
            output_dir=output,
            global_step=17,
            finalize_source=True,
            visual_memory_history_override={
                "num_frames": 7,
                "views": ["front"],
                "sampling": {"mode": "latest", "include_start": False},
            },
        )
    assert not output.exists()


def test_policy_export_failure_removes_staging_and_never_publishes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = tmp_path / "base"
    _write_base_checkpoint(base)
    actor = _write_actor_checkpoint(tmp_path / "global_step_17" / "actor")
    output = tmp_path / "portable_policy"

    class FailingModel(_FakeModel):
        def save_pretrained(self, output: str, **kwargs) -> None:
            super().save_pretrained(output, **kwargs)
            raise OSError("injected save failure")

    monkeypatch.setattr(checkpoint_module, "load_enactive_model", lambda *args, **kwargs: FailingModel())
    monkeypatch.setattr(checkpoint_module, "AutoProcessor", _FakeProcessor)

    with pytest.raises(OSError, match="injected save failure"):
        checkpoint_module.export_policy_checkpoint(
            base_model=str(base),
            checkpoint=actor,
            output_dir=output,
            global_step=17,
        )

    assert not output.exists()
    assert not list(tmp_path.glob(f".{output.name}.exporting-*"))


def test_policy_export_never_borrows_parent_manifest(tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    _write_base_checkpoint(parent)
    child = parent / "child"
    _write_json(
        child / "config.json",
        action_flow_checkpoint_config(),
    )
    with pytest.raises(FileNotFoundError, match="checkpoint-local manifest"):
        checkpoint_module.export_policy_checkpoint(
            base_model=str(child),
            checkpoint=tmp_path / "global_step_3" / "actor",
            output_dir=tmp_path / "output",
        )

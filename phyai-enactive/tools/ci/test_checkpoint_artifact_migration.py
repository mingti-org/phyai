from __future__ import annotations

import json
import shutil
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from enactive.core.checkpoint.schema import (
    CHECKPOINT_MANIFEST_FILENAME,
    NORMALIZATION_FILENAME,
    forbidden_checkpoint_brand_fragments,
)
from enactive.modeling.models.common.flow_matching_config import FlowmatchingGeneratorConfig
from enactive.modeling.ops.attention_spec import ATTENTION_QK_SOFTMAX_FP32_EAGER
from tools.checkpoint import migrate_artifact_schema as migration
from tools.checkpoint.migrate_artifact_schema import migrate_checkpoint


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _write_minimal_safetensors(path: Path) -> None:
    header = json.dumps(
        {
            "weight": {
                "dtype": "F32",
                "shape": [0],
                "data_offsets": [0, 0],
            }
        },
        separators=(",", ":"),
    ).encode("utf-8")
    header += b" " * (-len(header) % 8)
    path.write_bytes(struct.pack("<Q", len(header)) + header)


def _write_processor_assets(path: Path) -> None:
    path.mkdir(exist_ok=True)
    _write_json(path / "preprocessor_config.json", {"processor_class": "TestProcessor"})
    _write_json(path / "tokenizer_config.json", {"tokenizer_class": "TestTokenizer"})
    (path / "tokenizer.model").write_bytes(b"test-tokenizer")


@pytest.mark.parametrize("selector", ["adapter", "profile", "dataset_type", "config", "gr00t_config"])
def test_data_adapter_migration_preserves_droid_source_contract(selector: str) -> None:
    from enactive.data.adapters import get_dataset_adapter
    from enactive.data.vla import normalize_dataset_config

    source = {selector: "droid", "path": "datasets/droid"}
    payload = {
        "action_horizon": 24,
        "trajectory_representation": "chunk_anchor",
        "datasets": [source],
    }

    migrated = migration._migrate_data_config_contract(payload)
    assert migrated["datasets"] == [{"adapter": "droid", "path": "datasets/droid"}]
    assert source == {selector: "droid", "path": "datasets/droid"}
    assert migration._migrate_data_config_contract(migrated) == migrated
    normalized, _kind = normalize_dataset_config(migrated)
    assert normalized["datasets"][0]["profile"] == "droid"
    assert get_dataset_adapter(normalized["datasets"][0]["adapter"]).action_dim == 8


@pytest.mark.parametrize("adapter", ["droid", "habitat_discrete_pose", "vqa_jsonl"])
def test_data_adapter_migration_preserves_current_selector(adapter: str) -> None:
    payload = {"datasets": [{"adapter": adapter, "path": "datasets/source"}]}

    assert migration._migrate_data_config_contract(payload) == payload


def test_migration_rewrites_retired_pi_selector_into_generic_attention_config() -> None:
    config = {
        "model_type": "pi",
        "pi_operator_contract": "pi_like_bf16_mixed",
        "dit_config": {
            "generator_cfg": {
                "action_projection_compute_dtype": "fp32",
                "time_embedding_calculation_dtype": "fp32",
                "time_input_dtype": "native",
                "time_mlp_compute_dtype": "native",
            }
        },
        "vlm_config": {"attn_implementation": {"vision_config": "auto"}},
    }

    migration._migrate_retired_pi_operator_fields(config)

    assert "pi_operator_contract" not in config
    assert not config["dit_config"]["generator_cfg"]
    assert config["vlm_config"]["attn_implementation"] == {
        "vision_config": "auto",
        "": "eager",
        "text_config": "eager",
    }


@pytest.mark.parametrize("model_type", ["pi", "layer_conditioned", "layerwise"])
def test_migration_rewrites_legacy_pi_training_rtc_fields(tmp_path: Path, model_type: str) -> None:
    source = tmp_path / "legacy-rtc"
    source.mkdir()
    _write_json(
        source / "config.json",
        {
            "model_type": model_type,
            **({"generator_core": "action_flow"} if model_type != "pi" else {}),
            "dit_config": {
                "generator_cfg": {
                    "action_horizon": 50,
                    "pi0_use_training_rtc": True,
                    "rtc_train_max_delay": 5,
                    "rtc_train_delay_sampling": "uniform",
                }
            },
        },
    )

    config = migration._migrate_config(source, model_family=model_type, split_mlp_operators=True)
    generator = config["dit_config"]["generator_cfg"]

    assert config["model_type"] == "layerwise"
    assert config["generator_core"] == "action_flow"
    assert generator["rtc_training_max_delay_steps"] == 5
    restored = FlowmatchingGeneratorConfig.from_dict(generator)
    assert restored.rtc_training_max_delay_steps == 5
    assert not {
        "pi0_use_training_rtc",
        "rtc_train_max_delay",
        "rtc_train_delay_sampling",
    }.intersection(generator)


def test_migration_rejects_non_uniform_legacy_pi_training_rtc(tmp_path: Path) -> None:
    source = tmp_path / "legacy-rtc"
    source.mkdir()
    _write_json(
        source / "config.json",
        {
            "model_type": "pi",
            "dit_config": {
                "generator_cfg": {
                    "pi0_use_training_rtc": True,
                    "rtc_train_max_delay": 5,
                    "rtc_train_delay_sampling": "exponential",
                }
            },
        },
    )

    with pytest.raises(ValueError, match="Only uniform legacy Pi RTC checkpoints"):
        migration._migrate_config(source, model_family="pi")


@pytest.mark.parametrize("model_type", ["conditioned_action", "conditioned"])
def test_migration_removes_retired_uniform_sampling_from_conditioned(tmp_path: Path, model_type: str) -> None:
    source = tmp_path / "conditioned-rtc"
    source.mkdir()
    _write_json(
        source / "config.json",
        {
            "model_type": model_type,
            "dit_config": {
                "generator_cfg": {
                    "rtc_training_max_delay_steps": 7,
                    "rtc_training_delay_sampling": "uniform",
                }
            },
        },
    )

    config = migration._migrate_config(source, model_family=model_type, split_mlp_operators=True)
    generator = config["dit_config"]["generator_cfg"]

    assert config["model_type"] == "conditioned"
    assert generator["rtc_training_max_delay_steps"] == 7
    restored = FlowmatchingGeneratorConfig.from_dict(generator)
    assert restored.rtc_training_max_delay_steps == 7
    assert "rtc_training_delay_sampling" not in generator


@pytest.mark.parametrize("model_type", ["cosmos3", "layer_conditioned", "layerwise"])
def test_artifact_migration_rejects_action_rtc_fields_on_video_core(tmp_path: Path, model_type: str) -> None:
    _write_json(tmp_path / "config.json", {
        "model_type": model_type,
        "generator_core": "video_action_flow",
        "dit_config": {"generator_cfg": {
            "pi0_use_training_rtc": True,
            "rtc_train_max_delay": 5,
            "rtc_train_delay_sampling": "uniform",
        }},
    })
    with pytest.raises(ValueError, match="require generator_core='action_flow'"):
        migration._migrate_config(tmp_path, model_family=model_type)


@pytest.mark.parametrize(
    "model_type,core,expected_type",
    [
        ("cosmos3", None, "layerwise"),
        ("layer_conditioned", "video_action_flow", "layerwise"),
        ("layerwise", "video_action_flow", "layerwise"),
        ("dreamzero", None, "generator"),
        ("generator_owned", None, "generator"),
        ("generator", None, "generator"),
    ],
)
def test_artifact_config_migration_uses_canonical_model_identity(
    tmp_path: Path, model_type: str, core: str | None, expected_type: str,
) -> None:
    from enactive.core.checkpoint.schema import checkpoint_model_family

    payload = {"model_type": model_type}
    if core is not None:
        payload["generator_core"] = core
    if expected_type == "layerwise":
        payload["operators"] = {"mot_attention": ATTENTION_QK_SOFTMAX_FP32_EAGER.to_dict()}
    _write_json(tmp_path / "config.json", payload)
    config = migration._migrate_config(tmp_path, model_family=model_type)
    assert checkpoint_model_family(config) == expected_type
    if expected_type == "layerwise":
        assert config["generator_core"] == "video_action_flow"


@pytest.mark.parametrize(
    ("filename", "field"),
    [
        ("config.json", "model_type"),
        ("config.json", "model_mode"),
        ("config.json", "model_family"),
        (CHECKPOINT_MANIFEST_FILENAME, "model_family"),
    ],
)
def test_migration_cannot_override_removed_source_identity(
    tmp_path: Path, filename: str, field: str,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    output = tmp_path / "converted"
    _write_json(source / "config.json", {"model_type": "conditioned"})
    _write_json(source / filename, {field: "dual"})

    with pytest.raises(ValueError, match=f"unsupported retired {field}"):
        migrate_checkpoint(source, output, model_family="conditioned", external_data_config=None, link_large=False)

    assert not output.exists()
    assert json.loads((source / filename).read_text()) == {field: "dual"}


def test_migration_preserves_current_manifest_runtime(tmp_path: Path) -> None:
    source = tmp_path / "current-policy"
    source.mkdir()
    _write_json(
        source / CHECKPOINT_MANIFEST_FILENAME,
        {
            "schema": "checkpoint_manifest",
            "version": 1,
            "model_family": "pi",
            "global_step": 5000,
            "runtime": {
                "artifact_stage": "training",
                "online_policy_contract": "manipulation",
                "trajectory_representation": "chunk_anchor",
                "valid_action_dim": 14,
                "action_horizon": 50,
                "policy_tokenizer_file": "policy_tokenizer.model",
            },
        },
    )

    runtime, global_step = migration._manifest_runtime(
        source,
        config={},
        action_tokenizer=None,
        normalization_present=True,
    )

    assert global_step == 5000
    assert runtime["online_policy_contract"] == "manipulation"
    assert runtime["trajectory_representation"] == "chunk_anchor"
    assert runtime["valid_action_dim"] == 14
    assert runtime["action_horizon"] == 50
    assert runtime["policy_tokenizer_file"] == "policy_tokenizer.model"


def _write_minimal_source(
    source: Path,
    *,
    retired: str,
    trainer_step: int | None = None,
    data_path: str | None = None,
) -> None:
    source.mkdir()
    _write_json(
        source / "config.json",
        {
            "model_type": retired + "_n1",
            "model_mode": "pi",
            "architectures": [retired.title() + "Pi"],
        },
    )
    if trainer_step is not None:
        _write_json(source / "trainer_state.json", {"global_step": trainer_step})
    if data_path is not None:
        (source / "vla_data_config.yaml").write_text(
            yaml.safe_dump(
                {
                    "backend": retired + "_dataset",
                    "datasets": [{"path": data_path}],
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
    _write_json(source / "vla_metadata.json", {})
    _write_minimal_safetensors(source / "model.safetensors")


def test_migration_requires_assets_for_checkpoint_local_processor(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _write_minimal_source(source, retired="legacy")
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    config["vlm_config"] = {"processor_path": "."}
    _write_json(source / "config.json", config)
    output = tmp_path / "policy"

    with pytest.raises(FileNotFoundError, match="repair the source artifact"):
        migrate_checkpoint(
            source,
            output,
            model_family="pi", split_mlp_operators=True,
            external_data_config=None,
            link_large=False,
        )

    assert not output.exists()


@pytest.mark.parametrize("model_type", ["pi", "layer_conditioned", "layerwise"])
def test_migration_emits_neutral_portable_checkpoint(tmp_path, model_type):
    retired = "".join(("x", "nav"))
    source = tmp_path / "source-policy"
    source.mkdir()
    _write_json(
        source / "config.json",
        {
            "model_type": retired + "_n1",
            **({"generator_core": "action_flow"} if model_type != "pi" else {}),
            "architectures": [retired.title() + "Pi"],
            "prompt_path": "scripts/configs/prompts/cot_4img.py",
            "vlm_config": {"model_path": "/models/qwen", "processor_path": "/models/qwen"},
        },
    )
    _write_json(
        source / "vla_metadata_manifest.json",
        {
            "backend": retired + "_dataset",
            "trajectory_representation": "relative",
            "valid_action_dim": 4,
            "memory_size": 8,
            "understander_memory_size": 10,
            "action_horizon": 16,
            "training_compute_precision": "bf16", "training_model_state_required": True, "training_parameter_precision": "bf16", "reduction_precision": "fp32",
            "parameter_precision": "bf16",
            "optimizer_precision": "fp32",
        },
    )
    _write_json(source / "trainer_state.json", {"global_step": 23000})
    earlier_data_root = rf"C:\research\{retired}\datasets"
    migrated_data_root = r"D:\policy-data\datasets"
    (source / "vla_data_config.yaml").write_text(
        yaml.safe_dump(
            {
                "backend": retired + "_dataset",
                "key_action_horizon": 8,
                "datasets": [
                    {
                        "path": earlier_data_root + r"\episodes",
                        "dataset_type": "HABITAT_POSE_ONLY",
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    _write_json(
        source / (retired + "_norm_stats.json"),
        {
            "DRONE": {
                "action": {"min": [0.0], "max": [1.0], "q01": [0.0], "q99": [1.0]},
                f"__{retired}_norm_stats_contract__": {
                    "schema_version": 1,
                    "sha256": "0" * 64,
                    "spec": {"pipeline_version": retired + "_dataset_post_transform_pipeline_v1"}
                },
            }
        },
    )
    _write_json(
        source / "action_tokenizer_config.json",
        {
            "type": "pi_fast",
            "H_fut": 16,
            "K_hist": 16,
            "bpe_dir": retired + "/components/fast_tokenizer/bpe_assets_vln_h16_v1",
            "prompt_path": "scripts/configs/prompts/cot_4img.py",
            "state_input_mode": "gen",
        },
    )
    _write_json(source / "vla_metadata.json", {"drone": {"statistics": {}}})
    _write_minimal_safetensors(source / "model.safetensors")
    _write_processor_assets(source)

    output = tmp_path / "pi-source-step23000-sdpa"
    external = tmp_path / "recipes" / "pi-source-step23000.yaml"
    result = migrate_checkpoint(
        source,
        output,
        model_family=model_type, split_mlp_operators=True,
        external_data_config=external,
        link_large=False,
        path_map=migration._parse_path_map(
            [f"{earlier_data_root}={migrated_data_root}"]
        ),
    )

    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    assert config["model_type"] == "layerwise"
    assert config["generator_core"] == "action_flow"
    assert "model_mode" not in config
    assert not {
        "architectures",
        "checkpoint_format",
        "checkpoint_version",
        "model_family",
    }.intersection(config)
    assert config["vlm_config"] == {"processor_path": "."}
    assert (output / "preprocessor_config.json").is_file()
    assert (output / "tokenizer_config.json").is_file()
    assert (output / "tokenizer.model").read_bytes() == b"test-tokenizer"

    manifest = json.loads((output / CHECKPOINT_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert manifest["model_family"] == "layerwise"
    assert result["model_family"] == "layerwise"
    assert manifest["runtime"]["artifact_stage"] == "converted_policy"
    assert manifest["runtime"]["key_action_horizon"] == 8
    assert manifest["runtime"]["num_inference_steps"] == 4
    assert manifest["runtime"]["reduce_action_horizon_stats"] is True
    assert manifest["runtime"]["trajectory_representation"] == "step_delta"
    assert manifest["runtime"]["training_compute_precision"] == "bf16"
    assert manifest["runtime"]["parameter_precision"] == "bf16"
    assert manifest["runtime"]["optimizer_precision"] == "fp32"
    assert manifest["global_step"] == 23000

    normalization = json.loads((output / NORMALIZATION_FILENAME).read_text(encoding="utf-8"))
    contract = normalization["DRONE"]["__normalization_contract__"]
    assert contract["spec"]["pipeline_version"] == "post_transform_normalization_v1"
    assert contract["sha256"] == migration._NORM_CONTRACT.stable_sha256(contract["spec"])
    assert migration._NORM_CONTRACT.validate_norm_stats_contract(contract) == (True, "ok")

    action_config = json.loads((output / "action_tokenizer_config.json").read_text(encoding="utf-8"))
    assert action_config["prompt_recipe"] == "cot_4img.py"
    assert action_config["bpe_asset"] == "vln_h16_v1"
    assert "prompt_path" not in action_config
    assert "bpe_dir" not in action_config
    assert not (output / "vla_data_config.yaml").exists()
    assert (output / "model.safetensors").read_bytes() == (
        source / "model.safetensors"
    ).read_bytes()
    external_payload = yaml.safe_load(external.read_text(encoding="utf-8"))
    assert "kind" not in external_payload
    assert "sample_kind" not in external_payload
    assert external_payload["datasets"][0]["adapter"] == "habitat_discrete_pose"
    assert external_payload["datasets"][0]["path"] == migrated_data_root + r"\episodes"
    assert result["weights_linked"] is False
    assert result["global_step"] == 23000

    for path in output.iterdir():
        assert not forbidden_checkpoint_brand_fragments(path.name)
        if path.suffix in {".json", ".txt", ".jinja"}:
            assert not forbidden_checkpoint_brand_fragments(path.read_text(encoding="utf-8"))


def test_explicit_global_step_must_match_trainer_state(tmp_path):
    retired = "".join(("x", "nav"))
    source = tmp_path / "source-policy"
    _write_minimal_source(source, retired=retired, trainer_step=17)
    output = tmp_path / "pi-policy-step42"

    with pytest.raises(ValueError, match="Conflicting checkpoint global_step sources"):
        migrate_checkpoint(
            source,
            output,
            model_family="pi", split_mlp_operators=True,
            external_data_config=None,
            link_large=False,
            global_step=42,
        )

    assert not output.exists()


def test_matching_global_step_sources_are_preserved(tmp_path):
    retired = "".join(("x", "nav"))
    source = tmp_path / "source-policy"
    _write_minimal_source(source, retired=retired, trainer_step=42)
    _write_json(source / "vla_metadata_manifest.json", {"global_step": 42})
    output = tmp_path / "pi-policy-step42"

    result = migrate_checkpoint(
        source,
        output,
        model_family="pi", split_mlp_operators=True,
        external_data_config=None,
        link_large=False,
        global_step=42,
    )

    manifest = json.loads((output / CHECKPOINT_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert manifest["global_step"] == 42
    assert result["global_step"] == 42


def test_manifest_and_trainer_global_steps_cannot_disagree(tmp_path):
    retired = "".join(("x", "nav"))
    source = tmp_path / "source-policy"
    _write_minimal_source(source, retired=retired, trainer_step=41)
    _write_json(source / "vla_metadata_manifest.json", {"global_step": 42})
    output = tmp_path / "pi-policy"

    with pytest.raises(ValueError, match="Conflicting checkpoint global_step sources"):
        migrate_checkpoint(
            source,
            output,
            model_family="pi", split_mlp_operators=True,
            external_data_config=None,
            link_large=False,
        )

    assert not output.exists()


def test_indexed_weights_require_an_exact_complete_shard_set(tmp_path):
    retired = "".join(("x", "nav"))
    source = tmp_path / "source-policy"
    _write_minimal_source(source, retired=retired)
    (source / "model.safetensors").rename(source / "model-00001-of-00002.safetensors")
    _write_json(
        source / "model.safetensors.index.json",
        {
            "weight_map": {
                "first.weight": "model-00001-of-00002.safetensors",
                "missing.weight": "model-00002-of-00002.safetensors",
            }
        },
    )
    output = tmp_path / "pi-policy"

    with pytest.raises(ValueError, match="missing or empty shards"):
        migrate_checkpoint(
            source,
            output,
            model_family="pi", split_mlp_operators=True,
            external_data_config=None,
            link_large=False,
        )

    assert not output.exists()


def test_indexed_weights_reject_stale_unreferenced_shards(tmp_path):
    retired = "".join(("x", "nav"))
    source = tmp_path / "source-policy"
    _write_minimal_source(source, retired=retired)
    (source / "model.safetensors").rename(source / "model-00001-of-00001.safetensors")
    _write_minimal_safetensors(source / "model-stale.safetensors")
    _write_json(
        source / "model.safetensors.index.json",
        {"weight_map": {"weight": "model-00001-of-00001.safetensors"}},
    )
    output = tmp_path / "pi-policy"

    with pytest.raises(ValueError, match="do not exactly match"):
        migrate_checkpoint(
            source,
            output,
            model_family="pi", split_mlp_operators=True,
            external_data_config=None,
            link_large=False,
        )

    assert not output.exists()


def test_indexed_weights_reject_ambiguous_single_file_layout(tmp_path):
    retired = "".join(("x", "nav"))
    source = tmp_path / "source-policy"
    _write_minimal_source(source, retired=retired)
    _write_json(
        source / "model.safetensors.index.json",
        {"weight_map": {"weight": "model.safetensors"}},
    )
    output = tmp_path / "pi-policy"

    with pytest.raises(ValueError, match="ambiguous safetensors weights"):
        migrate_checkpoint(
            source,
            output,
            model_family="pi", split_mlp_operators=True,
            external_data_config=None,
            link_large=False,
        )

    assert not output.exists()


def test_unknown_custom_bpe_asset_fails_without_partial_publication(tmp_path):
    retired = "".join(("x", "nav"))
    source = tmp_path / "source-policy"
    _write_minimal_source(source, retired=retired)
    _write_json(
        source / "action_tokenizer_config.json",
        {
            "type": "pi_fast",
            "bpe_dir": "/srv/assets/custom_navigation_bpe",
        },
    )
    output = tmp_path / "pi-policy"

    with pytest.raises(ValueError, match="unknown custom BPE asset"):
        migrate_checkpoint(
            source,
            output,
            model_family="pi", split_mlp_operators=True,
            external_data_config=None,
            link_large=False,
        )

    assert not output.exists()
    assert not list(output.parent.glob(f".{output.name}.migrating-*"))


def test_unmapped_earlier_product_path_fails_without_partial_publication(tmp_path):
    retired = "".join(("x", "nav"))
    source = tmp_path / "source-policy"
    earlier_data_path = rf"C:\research\{retired}\datasets\episodes"
    _write_minimal_source(source, retired=retired, data_path=earlier_data_path)
    output = tmp_path / "pi-policy"
    external = tmp_path / "recipes" / "pi-policy.yaml"

    with pytest.raises(ValueError, match="--path-map"):
        migrate_checkpoint(
            source,
            output,
            model_family="pi", split_mlp_operators=True,
            external_data_config=external,
            link_large=False,
        )

    assert not output.exists()
    assert not external.exists()
    assert not list(output.parent.glob(f".{output.name}.migrating-*"))
    assert not list(external.parent.glob(f".{external.name}.migrating-*"))


def test_missing_required_metadata_fails_without_partial_publication(tmp_path):
    retired = "".join(("x", "nav"))
    source = tmp_path / "source-policy"
    _write_minimal_source(source, retired=retired)
    (source / "vla_metadata.json").unlink()
    output = tmp_path / "pi-policy"

    with pytest.raises(FileNotFoundError, match="required metadata sidecar"):
        migrate_checkpoint(
            source,
            output,
            model_family="pi", split_mlp_operators=True,
            external_data_config=None,
            link_large=False,
        )

    assert not output.exists()


def test_opaque_pickle_weights_are_not_migrated(tmp_path):
    retired = "".join(("x", "nav"))
    source = tmp_path / "source-policy"
    _write_minimal_source(source, retired=retired)
    (source / "model.safetensors").unlink()
    (source / "pytorch_model.bin").write_bytes(b"opaque-pickle")
    output = tmp_path / "pi-policy"

    with pytest.raises(FileNotFoundError, match="No safetensors inference weights"):
        migrate_checkpoint(
            source,
            output,
            model_family="pi", split_mlp_operators=True,
            external_data_config=None,
            link_large=False,
        )

    assert not output.exists()
    assert not list(output.parent.glob(f".{output.name}.migrating-*"))


def test_checkpoint_publish_failure_rolls_back_external_config(tmp_path, monkeypatch):
    retired = "".join(("x", "nav"))
    source = tmp_path / "source-policy"
    _write_minimal_source(source, retired=retired, data_path=r"D:\policy-data\episodes")
    output = tmp_path / "pi-policy"
    external = tmp_path / "recipes" / "pi-policy.yaml"
    original_publish = migration._publish_no_replace

    def fail_checkpoint_publish(source_path: Path, target_path: Path) -> None:
        if target_path == output:
            raise OSError("injected checkpoint publication failure")
        original_publish(source_path, target_path)

    monkeypatch.setattr(migration, "_publish_no_replace", fail_checkpoint_publish)

    with pytest.raises(OSError, match="injected checkpoint publication failure"):
        migrate_checkpoint(
            source,
            output,
            model_family="pi", split_mlp_operators=True,
            external_data_config=external,
            link_large=False,
        )

    assert not output.exists()
    assert not external.exists()
    assert not list(output.parent.glob(f".{output.name}.migrating-*"))
    assert not list(external.parent.glob(f".{external.name}.migrating-*"))


def test_history_migration_requires_verified_contract_and_publishes_one_owner(tmp_path):
    source = tmp_path / "source"
    _write_minimal_source(source, retired="gr00t")
    (source / "vla_data_config.yaml").write_text(
        yaml.safe_dump({"understander_sampling": {"mode": "arc_eqfar", "k": 3.0}}),
        encoding="utf-8",
    )
    output = tmp_path / "converted-policy"
    options = dict(model_family="pi", split_mlp_operators=True, external_data_config=None, link_large=False)
    with pytest.raises(ValueError, match="verified --visual-history"):
        migrate_checkpoint(source, output, **options)
    assert not output.exists()
    with pytest.raises(ValueError, match="explicit num_frames, views and sampling"):
        migrate_checkpoint(source, output, visual_history={"num_frames": 10}, **options)
    history = {"num_frames": 10, "views": ["front"], "sampling": {"mode": "arc_eqfar", "k": 3.0}}
    report = migrate_checkpoint(source, output, visual_history=history, **options)
    runtime = report["runtime"]
    config = json.loads((output / "config.json").read_text())
    assert "understander_sampling" not in runtime
    assert runtime["visual_memory"] == config["visual_memory"]
    assert runtime["visual_memory"]["history"]["num_frames"] == 10
    assert runtime["visual_memory"]["history"]["sampling"] == history["sampling"]


@pytest.mark.parametrize("contract", ["navigation", "manipulation"])
def test_migration_moves_config_routing_into_the_manifest(tmp_path, contract):
    from enactive.modeling.models.common.registry import checkpoint_online_policy_contract
    from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig

    source = tmp_path / "source"
    _write_minimal_source(source, retired="gr00t")
    config = json.loads((source / "config.json").read_text())
    config["online_policy_contract"] = contract
    _write_json(source / "config.json", config)
    output = tmp_path / "converted"

    migrate_checkpoint(source, output, model_family="pi", split_mlp_operators=True, external_data_config=None, link_large=False)

    converted_config = json.loads((output / "config.json").read_text())
    assert "online_policy_contract" not in converted_config
    assert checkpoint_online_policy_contract(str(output)) == contract
    assert ActionFlowConfig.from_pretrained(output).model_type == "layerwise"
    assert json.loads((source / "config.json").read_text())["online_policy_contract"] == contract


@pytest.mark.parametrize(
    ("declaration", "absolute"),
    [(declaration, absolute) for declaration in ("config", "tokenizer", "legacy_tokenizer") for absolute in (False, True)]
    + [("bundled", False)],
)
def test_migration_preserves_declared_prompt_after_relocation(tmp_path, monkeypatch, declaration, absolute):
    from enactive.core.checkpoint.loading import resolve_prompt_path
    from enactive.core.checkpoint.sidecars import save_checkpoint_prompt
    from enactive.core.prompt.resources import PROMPT_RESOURCE_FILENAME
    from tools.ci.test_checkpoint_prompt_portability import custom_recipe, render_state_prompt

    source = tmp_path / "source"
    _write_minimal_source(source, retired="gr00t")
    base = custom_recipe(source / "recipes", "Migrated task")
    recipe = base.with_name("local_recipe.py")
    recipe.with_name("intermediate.py").write_text(f"from .{base.stem} import *\n")
    recipe.write_text("from .intermediate import *\n")
    original = recipe.read_bytes()
    config_path = source / "config.json"
    config = json.loads(config_path.read_text())
    declared_path = str(recipe) if absolute else "recipes/local_recipe.py"
    if declaration == "config":
        config["prompt_path"] = declared_path
    elif declaration == "bundled":
        config["prompt_path"] = save_checkpoint_prompt(source, SimpleNamespace(prompt_path=str(recipe)))
        shutil.rmtree(recipe.parent)
    else:
        field = "prompt_path" if declaration == "legacy_tokenizer" else "prompt_recipe"
        _write_json(source / "action_tokenizer_config.json", {"type": "bin", field: declared_path})
    _write_json(config_path, config)
    output = tmp_path / "converted"
    monkeypatch.setenv("ENACTIVE_SIM_PROMPT_PATH", str(tmp_path / "wrong-ambient-prompt.py"))

    migrate_checkpoint(source, output, model_family="pi", split_mlp_operators=True, external_data_config=None, link_large=False)

    moved = tmp_path / "moved"
    output.rename(moved)
    shutil.rmtree(source)
    monkeypatch.chdir(tmp_path)
    resolved, owner = resolve_prompt_path(moved, repo_root=tmp_path, env_var=None)
    assert owner == "model.config.prompt_path"
    assert Path(resolved) == moved / "local_recipe.py"
    assert Path(resolved).read_bytes() == original
    assert render_state_prompt(resolved).startswith("Migrated task:")
    manifest = json.loads((moved / CHECKPOINT_MANIFEST_FILENAME).read_text())
    assert manifest["prompt_resource_file"] == PROMPT_RESOURCE_FILENAME
    if declaration in {"tokenizer", "legacy_tokenizer"}:
        tokenizer = json.loads((moved / "action_tokenizer_config.json").read_text())
        assert tokenizer["prompt_recipe"] == recipe.name
        assert "prompt_path" not in tokenizer


@pytest.mark.parametrize("missing_sibling", [False, True])
def test_migration_rejects_missing_declared_prompt_before_publication(tmp_path, missing_sibling):
    source = tmp_path / "source"
    _write_minimal_source(source, retired="gr00t", data_path="datasets/source")
    config = json.loads((source / "config.json").read_text())
    config["prompt_path"] = "unavailable_recipe.py"
    if missing_sibling:
        (source / config["prompt_path"]).write_text("from .unavailable_helper import *\n")
    _write_json(source / "config.json", config)
    original = (source / "config.json").read_bytes()
    output = tmp_path / "converted"
    external = tmp_path / "external.yaml"

    message = "depends on missing sibling" if missing_sibling else "Checkpoint prompt does not exist"
    with pytest.raises(FileNotFoundError, match=message):
        migrate_checkpoint(source, output, model_family="pi", split_mlp_operators=True, external_data_config=external, link_large=False)

    assert not output.exists()
    assert not external.exists()
    assert not list(tmp_path.glob(".*.migrating-*"))
    assert (source / "config.json").read_bytes() == original

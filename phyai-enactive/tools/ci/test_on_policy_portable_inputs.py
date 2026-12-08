import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from enactive.core.prompt.config import load_prompt_module
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.runtime.inference.navigation.normalization import MetadataNormalizer, NavigationNormalizers
from enactive.training.rl import checkpoint
from enactive.training.rl.config import load_rl_config
from enactive.training.rl.launcher import build_rlinf_config
from enactive.training.rl.policy_inputs import resolve_policy_inputs
from tools.ci.fixtures.rl_policy_checkpoint import write_rl_policy_checkpoint
from tools.ci.rlt_test_support import tiny_rlt_config
from tools.ci.test_rl_checkpoint_contract import _FakeProcessor


ROOT = Path(__file__).resolve().parents[2]


class _ProcessorWithTokenizer(_FakeProcessor):
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        return cls(PreTrainedTokenizerFast.from_pretrained(path))

    def save_pretrained(self, path):
        self.tokenizer.save_pretrained(path)


@pytest.fixture
def base(tmp_path, monkeypatch):
    root = write_rl_policy_checkpoint(tmp_path / "base", width=4)
    config = tiny_rlt_config()
    config.rlt = None
    config.apply_action_horizon_override(16)
    config.dit_config["generator_cfg"].update(action_dim=32, max_action_dim=32)
    config.prompt_path = str(root / "nav_prompt.py")
    config.visual_memory = json.loads((root / "config.json").read_text())["visual_memory"]
    model = LayerwiseModel(config)
    with torch.no_grad():
        for name, parameter in model.understander.named_parameters():
            if name.endswith(".q_proj.weight"):
                parameter.fill_(0.3125)
    model.save_pretrained(root)
    monkeypatch.setenv("ENACTIVE_RL_MODEL_PATH", str(root))
    monkeypatch.setenv("ENACTIVE_RL_EXCLUDE_EPISODE_IDS_PATH", "")
    stats = {"state": {"min": [-1] * 4, "max": [1] * 4}, "action": {"q01": [-2] * 4, "q99": [2] * 4}}
    manifest = root / "checkpoint_manifest.json"
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "normalization_file": "normalization.json"}))
    (root / "normalization.json").write_text(json.dumps({"schema": "navigation_normalization_v1", "tasks": {"vln": stats}}))
    return root


@pytest.mark.parametrize("statistics", ["metadata", "companion", "min_max", "task"])
def test_worker_policy_export_survives_moving_raw_actor_and_base(base, statistics, tmp_path, monkeypatch):
    pytest.importorskip("rlinf")
    from rlinf.models import get_model
    from rlinf.scheduler import Worker
    from enactive.training.rl.policies import enactive as policy
    from enactive.training.rl.registration import register_rlinf_components
    from enactive.training.rl.rlinf.actor import EmbodiedFSDPActor, EnactiveOnPolicyActor
    from enactive.training.rl.rlinf.runners import EnactiveEmbodiedRunner

    register_rlinf_components(force=True)
    monkeypatch.setattr(Worker, "torch_platform", None)
    history_tokens = statistics == "companion"
    if history_tokens:
        vocab = {f"token_{index}": index for index in range(32)}
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="token_0")))
        tokenizer.save_pretrained(base)
    processor = _ProcessorWithTokenizer if history_tokens else _FakeProcessor
    monkeypatch.setattr(policy, "AutoProcessor", processor)
    monkeypatch.setattr(checkpoint, "AutoProcessor", processor)
    source = tmp_path / "overrides"
    source.mkdir()
    prompt = source / ("override.py" if statistics == "metadata" else "nav_prompt.py")
    prompt.write_text("from .custom_prompt import *\n")
    (source / "custom_prompt.py").write_bytes((ROOT / "scripts/configs/prompts/images_then_instruction.py").read_bytes())
    if history_tokens:
        with (source / "custom_prompt.py").open("a") as recipe:
            recipe.write('\nUSER_CONTENT_LAYOUT.insert(1, {"type": "hist_tokens", "optional": True})\n')
    (base / "action_tokenizer_config.json").write_text(json.dumps({"type": "nvidia", "num_bins": 8, "prompt_recipe": "nav_prompt.py"}))
    algorithm = "grpo" if statistics == "task" else "ppo"
    job_path = ROOT / f"scripts/configs/rl/habitat_validation_{algorithm}_8habitat_1slot.yaml"
    job = load_rl_config(job_path)
    job["training"]["output_dir"] = str(tmp_path / "run")
    job["model"].update(prompt_path=str(prompt), compute_precision="fp32")
    lora = statistics == "companion"
    if lora:
        job["model"].update(trainable_scope="all", is_lora=True, lora_rank=2, lora_target_modules=["q_proj"])
    if statistics != "task":
        metadata = json.loads((base / "vla_metadata.json").read_text())
        bounds = metadata["drone"]["statistics"]["action"]["delta_pose"]
        bounds["q99"] = [0.75] * 4
        selected = source / "custom_stats.json"
        selected.write_text(json.dumps(metadata))
        job["model"]["metadata_path"] = str(selected)
        if statistics in ("companion", "min_max"):
            (source / "meta").mkdir()
            (source / "meta/normalization.json").write_text(json.dumps({"DRONE": {"action": {**bounds, "q99": [0.9] * 4}}}))
        if statistics == "min_max":
            job["model"]["action_norm_mode"] = "min_max"
    cfg = OmegaConf.create(build_rlinf_config(job, config_path=job_path, rlinf_root=tmp_path, evaluate=False))
    actor = object.__new__(EnactiveOnPolicyActor)
    actor.cfg, actor._rank = cfg, 0
    wrapper = actor.model_provider_func()
    assert isinstance(wrapper, policy.PolicyModelWrapper)
    model = wrapper.policy_model
    if history_tokens:
        assert len(wrapper.rollout_processor.processor.tokenizer) > 32
    if lora:
        base_weights = [param for name, param in model.understander.named_parameters() if name.endswith(".q_proj.base_layer.weight")]
        assert base_weights and all((param == 0.3125).all() for param in base_weights)
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if "lora_B" in name:
                    parameter.fill_(0.625)
        adapters = [name for name, parameter in model.named_parameters() if "lora_B" in name and parameter.requires_grad]
        assert adapters and all("q_proj" in name for name in adapters)
    predictions = torch.full((1, 16, 4), 2.0)
    expected_action = wrapper.rollout_processor.normalizer.denormalize_action_pred(predictions)
    assert expected_action[0, 0, 0].item() == pytest.approx({"metadata": 1.375, "companion": 1.6, "min_max": 1, "task": 4}[statistics])
    source.rename(tmp_path / "discarded_overrides")

    def save_weights(self, path, step):
        weights = Path(path) / "model_state_dict/full_weights.pt"
        weights.parent.mkdir(parents=True)
        torch.save(wrapper.state_dict(), weights)

    monkeypatch.setattr(EmbodiedFSDPActor, "save_checkpoint", save_weights)
    monkeypatch.setattr(actor, "_check_checkpoint_ranks", lambda *_: None)
    actor._cfg = OmegaConf.create({"model": {"add_value_head": False}})
    actor.optimizer = SimpleNamespace(param_groups=[])
    runner = object.__new__(EnactiveEmbodiedRunner)
    runner.cfg, runner.global_step, runner.logger = cfg, 1, logging.getLogger(__name__)
    runner.actor = SimpleNamespace(save_checkpoint=lambda *args: SimpleNamespace(wait=lambda: actor.save_checkpoint(*args)))
    runner._save_checkpoint()
    step = Path(cfg.runner.logger.log_path) / cfg.runner.logger.experiment_name / "checkpoints/global_step_1"
    raw, output = step / "actor", step / "policy_checkpoint"
    digest = json.loads((raw / "resumable_checkpoint.json").read_text())["policy_inputs_sha256"]
    moved = tmp_path / "moved"
    moved.mkdir()
    base = base.rename(moved / "base")
    raw = raw.rename(moved / "actor")
    again = checkpoint.export_policy_checkpoint(base_model=str(base), checkpoint=raw, output_dir=moved / "policy")
    for exported in (output, again):
        provenance = json.loads((exported / "rl_export.json").read_text())
        assert provenance["policy_inputs_source"] == "recorded_actor" and provenance["policy_inputs_sha256"] == digest
        restored = resolve_policy_inputs({"model_path": str(exported)}, navigation_task="vln")
        assert Path(restored["prompt_path"]) == exported / prompt.name
        assert json.loads((exported / "action_tokenizer_config.json").read_text())["prompt_recipe"] == prompt.name
        assert load_prompt_module(restored["prompt_path"]).format_user_text("turn left") == "turn left"
        assert restored["navigation_normalization_task"] == ("vln" if statistics == "task" else None)
        assert restored["action_norm_mode"] == ("min_max" if statistics == "min_max" else "q99")
        if statistics == "task":
            normalizer = NavigationNormalizers(exported).for_task("vln")
        else:
            normalizer = MetadataNormalizer(restored["metadata_path"], dtype=torch.float32)
        torch.testing.assert_close(normalizer.denormalize_action_pred(predictions), expected_action)
        if statistics == "min_max":
            override = resolve_policy_inputs({"model_path": str(exported), "action_norm_mode": "q99"})
            quantile = MetadataNormalizer(override["metadata_path"], action_norm_mode=override["action_norm_mode"])
            assert quantile.denormalize_action_pred(predictions)[0, 0, 0].item() == pytest.approx(1.6)
        model_cfg = OmegaConf.merge(cfg.actor.model, {
            "model_path": str(exported), "prompt_path": restored["prompt_path"],
            "metadata_path": restored["metadata_path"], "navigation_normalization_task": restored["navigation_normalization_task"],
            "action_norm_mode": restored["action_norm_mode"],
        })
        if lora:
            model_cfg.lora_config = {} if exported == output else {"r": 3, "target_modules": ["v_proj"]}
        restored_wrapper = get_model(model_cfg)
        if history_tokens:
            assert _ProcessorWithTokenizer.from_pretrained(exported).tokenizer.get_vocab() == wrapper.rollout_processor.processor.tokenizer.get_vocab()
        torch.testing.assert_close(restored_wrapper.rollout_processor.normalizer.denormalize_action_pred(predictions), expected_action)
        restored_model = restored_wrapper.policy_model
        assert restored_model.state_dict().keys() == model.state_dict().keys()
        for name, value in model.state_dict().items():
            torch.testing.assert_close(restored_model.state_dict()[name], value, atol=0, rtol=0)
    contract = raw / "policy_inputs.json"
    contract.write_text(contract.read_text() + "\n")
    with pytest.raises(ValueError, match="digest"):
        checkpoint.export_policy_checkpoint(base_model=str(base), checkpoint=raw, output_dir=moved / "bad")
    contract.unlink()
    with pytest.raises(FileNotFoundError, match="recorded on-policy inputs"):
        checkpoint.export_policy_checkpoint(base_model=str(base), checkpoint=raw, output_dir=moved / "missing")

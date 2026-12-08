"""Batched RLinf interfaces backed by Enactive's actual feature and RLT models."""

from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.distributions import Normal

from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType

from enactive.training.rl.policies.rlt import RLTActorCritic


def feature_compute_settings(cfg: Any) -> dict[str, Any]:
    """Validate opt-in process compute settings for checkpoint-selective rollout."""
    keys = ("float32_matmul_precision", "mha_fastpath_enabled")
    settings = {key: cfg[key] for key in keys if key in cfg}
    if settings and cfg.get("compute_contract") != "checkpoint_selective_no_autocast":
        raise ValueError("Feature compute settings require checkpoint_selective_no_autocast")
    if "float32_matmul_precision" in settings and settings["float32_matmul_precision"] not in {
        "highest",
        "high",
        "medium",
    }:
        raise ValueError("float32_matmul_precision must be highest, high or medium")
    if "mha_fastpath_enabled" in settings and type(settings["mha_fastpath_enabled"]) is not bool:
        raise ValueError("mha_fastpath_enabled must be a boolean")
    return settings


def identity_actor_config(cfg: Any) -> dict[str, Any]:
    dim = int(cfg.action_dim)
    return {
        "z_dim": int(cfg.z_dim),
        "proprio_dim": int(cfg.proprio_dim),
        "action_dim": dim,
        "chunk_size": int(cfg.num_action_chunks),
        "action_std": [float(cfg.fixed_std)] * dim,
        "action_encoding": {
            "version": "direct_affine_v1",
            "scale": [1.0] * dim,
            "center": [0.0] * dim,
            "source_to_robot_scale": [1.0] * dim,
            "source_to_robot_offset": [0.0] * dim,
        },
    }


def validate_native_actor_config(cfg: Any) -> None:
    """Check the same native actor constraints in preflight and at construction."""
    if cfg.get("precision") != "fp32" or cfg.get("q_head_type") != "default" or not cfg.get("add_q_head"):
        raise ValueError("Batched RLT requires the original fp32 twin default Q heads")
    chunks = cfg.get("num_action_chunks")
    reference_chunks = cfg.get("ref_num_action_chunks", chunks)
    if type(chunks) is not int or chunks <= 0 or type(reference_chunks) is not int or reference_chunks != chunks:
        raise ValueError("Batched RLT requires equal positive num_action_chunks and ref_num_action_chunks")


class BatchedRLTPolicy(RLTActorCritic, BasePolicy):
    """Enactive forward modules with the original fixed-std rollout contract.

    The pinned constructor is used only as a shared parameter initializer.
    No native policy forward or loss is delegated to the temporary initializer.
    This also preserves its initialization RNG consumption and unused logstd
    parameters, so matched optimizers see the same parameter order/shapes.
    """

    def __init__(self, cfg: Any) -> None:
        from rlinf.models.embodiment.mlp_policy.rlt_mlp_policy import RLTMLPPolicy

        validate_native_actor_config(cfg)
        native = RLTMLPPolicy(
            z_dim=cfg.z_dim,
            proprio_dim=cfg.proprio_dim,
            action_dim=cfg.action_dim,
            num_action_chunks=cfg.num_action_chunks,
            ref_num_action_chunks=cfg.get("ref_num_action_chunks", cfg.num_action_chunks),
            add_q_head=True,
            q_head_type="default",
            fixed_std=cfg.fixed_std,
        )
        # Construct the real Enactive modules without extra initialization draws.
        with torch.random.fork_rng(devices=[]):
            super().__init__(identity_actor_config(cfg))
        # The original MLP auto-wrap policy wraps MultiQHead only. Wrapping the
        # nested Enactive actor would change flat-parameter/optimizer grouping.
        self._no_split_modules = []
        self.actor.backbone.load_state_dict(native.backbone.state_dict())
        self.actor.actor_mean.load_state_dict(native.actor_mean.state_dict())
        self.q_head.load_state_dict(native.q_head.state_dict())
        # Native initializes Q, backbone, mean, then its unused logstd layer.
        q_head, actor = self.q_head, self.actor
        del self.q_head, self.actor
        self.q_head, self.actor = q_head, actor
        self.actor_logstd = deepcopy(native.actor_logstd)
        self.fixed_std = float(cfg.fixed_std)
        self.configure_critic_input_normalization("none")

    def _observation(self, obs):
        device = next(self.parameters()).device
        out = {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in obs.items()}
        out["z_rl"] = out["z_rl"].reshape(len(out["z_rl"]), self.actor.z_dim)
        out["proprio"] = out["proprio"].reshape(len(out["z_rl"]), self.actor.proprio_dim)
        out["ref_chunk"] = out["ref_chunk"].reshape(len(out["z_rl"]), -1, self.actor.action_dim)
        return out

    def forward(
        self,
        forward_type: ForwardType = ForwardType.DEFAULT,
        obs: dict[str, Any] | None = None,
        actions: torch.Tensor | None = None,
        apply_reference_dropout: bool = False,
        reference_dropout_prob: float = 0.0,
        deterministic: bool = False,
        **kwargs: Any,
    ) -> Any:
        obs = self._observation(obs)
        if forward_type == ForwardType.SAC_Q:
            return super().forward(forward_type, obs, actions=actions)
        if forward_type not in {ForwardType.DEFAULT, ForwardType.SAC}:
            raise ValueError(f"Unsupported batched RLT forward type: {forward_type}")
        if kwargs.get("bc_prediction_source", "sampled") != "sampled":
            raise ValueError("The native batched contract uses sampled BC")
        if not 0 <= reference_dropout_prob <= 1:
            raise ValueError("Invalid reference dropout probability")
        if apply_reference_dropout and reference_dropout_prob:
            # Match the native < keep_probability predicate with the same draw;
            # the journal actor's >= dropout_probability convention is retained.
            keep = torch.rand((len(obs["ref_chunk"]), 1), device=obs["ref_chunk"].device) < (1 - reference_dropout_prob)
            obs = {**obs, "ref_chunk": obs["ref_chunk"] * keep[:, :, None]}
        action, mean, raw = self.actor(obs, deterministic=deterministic, return_distribution=True)
        flat_mean, flat_raw = mean.flatten(1), raw.flatten(1)
        logprobs = Normal(flat_mean, torch.full_like(flat_mean, self.fixed_std)).log_prob(flat_raw)
        return action.flatten(1), logprobs, None

    def default_forward(self, **kwargs: Any) -> Any:
        return self.forward(ForwardType.SAC, **kwargs)

    @torch.inference_mode()
    def predict_action_batch(
        self,
        env_obs: dict[str, Any],
        mode: str = "train",
        return_obs: bool = True,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        obs = self._observation(env_obs)
        action, logprobs, _ = self.forward(ForwardType.SAC, obs=obs, deterministic=mode == "eval")
        inputs = {"action": action, "model_action": action}
        if return_obs:
            inputs.update(obs)
        return action.reshape(-1, self.actor.chunk_size, self.actor.action_dim), {
            "prev_logprobs": logprobs,
            "prev_values": torch.zeros_like(logprobs[..., :1]),
            "forward_inputs": inputs,
        }


def _feature_load_kwargs(cfg: Any) -> dict[str, Any]:
    """Restore the validated model composition without selecting precision."""
    serialized = cfg.get("model_config")
    if serialized is None:
        return {}
    from omegaconf import OmegaConf
    from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig

    values = OmegaConf.to_container(serialized, resolve=True) if OmegaConf.is_config(serialized) else serialized
    if not isinstance(values, dict):
        raise ValueError("Resolved feature model_config must be a mapping")
    return {"config": ActionFlowConfig.from_dict(values)}


def _load_selective_feature_model(root, manifest, **load_kwargs):
    """Restore checkpoint-owned storage for the explicit matched compute path."""
    from enactive.core.common.dtype import parameter_dtype_for_name
    from enactive.modeling.models.common.registry import load_enactive_model

    runtime = manifest["runtime"]
    model = load_enactive_model(str(root), torch_dtype="auto", **load_kwargs).eval().requires_grad_(False)
    for name, value in model.named_parameters():
        expected = parameter_dtype_for_name(
            name,
            parameter_precision=runtime["parameter_precision"],
            parameter_precision_overrides=runtime.get("parameter_precision_overrides"),
        )
        if value.dtype != expected:
            raise ValueError(f"Checkpoint parameter storage was not preserved: {name}")
    if {value.dtype for value in model.parameters()} != {torch.float32, torch.bfloat16}:
        raise ValueError("Matched native features require checkpoint-owned FP32/BF16 selective storage")
    return model


class BatchedRLTFeatures(nn.Module):
    """Translate native batched observations at the registered model boundary."""

    def __init__(self, cfg: Any) -> None:
        super().__init__()
        from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint
        from enactive.runtime.inference.common.precision import InferencePrecision
        from enactive.modeling.models.common.registry import load_enactive_model

        compute_settings = feature_compute_settings(cfg)
        root = Path(cfg.model_path)
        manifest = validate_loadable_policy_checkpoint(root)
        load_kwargs = _feature_load_kwargs(cfg)
        self.compute_contract = cfg.get("compute_contract")
        if self.compute_contract == "checkpoint_selective_no_autocast":
            if cfg.parameter_precision != "auto" or cfg.compute_precision != "checkpoint":
                raise ValueError(
                    "Checkpoint-selective features require parameter_precision=auto and compute_precision=checkpoint"
                )
            self.model = _load_selective_feature_model(root, manifest, **load_kwargs)
            self.precision = None
        elif self.compute_contract is None:
            dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[cfg.parameter_precision]
            self.model = load_enactive_model(str(root), torch_dtype=dtype, **load_kwargs).eval().requires_grad_(False)
            self.precision = InferencePrecision(cfg.compute_precision)
        else:
            raise ValueError("Unsupported batched feature compute_contract")
        from enactive.training.rl.common.feature_initialization import initialize_frozen_feature_values

        self.initialization_receipt = initialize_frozen_feature_values(
            self.model, cfg.get("initialization"), fresh=True
        )
        self.model.configure_policy_input_runtime(
            checkpoint=root, manifest=manifest, num_inference_steps=int(cfg.num_steps)
        )
        self.z_dim, self.proprio_dim = int(cfg.z_dim), int(cfg.proprio_dim)
        self.chunk_size, self.action_dim = int(cfg.num_action_chunks), int(cfg.action_dim)
        if not callable(getattr(self.model, "extract_rl_observation_batch", None)):
            raise ValueError("Feature checkpoint owner must support actual batched RL observation extraction")
        # These are process-wide, just as the reference feature constructor's
        # matmul setting is. Keep the subsequent small actor on the same compute
        # contract; a temporary extraction-only context would leave it different.
        if "float32_matmul_precision" in compute_settings:
            torch.set_float32_matmul_precision(compute_settings["float32_matmul_precision"])
        if "mha_fastpath_enabled" in compute_settings:
            torch.backends.mha.set_fastpath_enabled(compute_settings["mha_fastpath_enabled"])

    @torch.no_grad()
    def extract_rlt_obs(self, env_obs: dict[str, Any]) -> dict[str, torch.Tensor]:
        states = env_obs["states"]
        count = len(states)
        if states.shape != (count, self.proprio_dim):
            raise ValueError("Native batched state width differs from the feature contract")
        instructions = env_obs["task_descriptions"]
        if isinstance(instructions, str):
            instructions = [instructions] * count
        if len(instructions) != count or env_obs.get("extra_view_images") is not None:
            raise ValueError("Native two-view task batch differs from the feature contract")
        images = {"base": env_obs["main_images"], "left_wrist": env_obs["wrist_images"]}
        if any(len(value) != count for value in images.values()):
            raise ValueError("Native image batch size differs from states")
        device = next(self.model.parameters()).device
        context = (
            torch.autocast(device_type=device.type, enabled=False)
            if self.compute_contract
            else self.precision.autocast(device)
        )
        with context:
            obs = self.model.extract_rl_observation_batch(
                instructions=list(instructions), rgb_views=images, proprio_state=states
            )
        expected = {
            "z_rl": (count, self.z_dim),
            "proprio": (count, self.proprio_dim),
            "ref_chunk": (count, self.chunk_size, self.action_dim),
        }
        for key, shape in expected.items():
            if not isinstance(obs.get(key), torch.Tensor) or tuple(obs[key].shape) != shape:
                raise ValueError(f"Invalid batched feature output: {key}, expected {shape}")
        return {key: obs[key].float() for key in expected}


class BatchedVLAEvalPolicy(nn.Module):
    """Direct SFT VLA evaluation with checkpoint-owned storage and explicit noise."""

    def __init__(self, cfg: Any) -> None:
        super().__init__()
        from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint
        from enactive.core.checkpoint.policy_normalization import PolicyNormalizer

        if cfg.get("compute_contract") != "checkpoint_selective_no_autocast":
            raise ValueError("Matched VLA evaluation requires explicit checkpoint-selective compute")
        if cfg.get("policy") not in {"P0", "P1"}:
            raise ValueError("Direct VLA evaluation supports only P0/P1")
        root = Path(cfg.model_path)
        manifest = validate_loadable_policy_checkpoint(root)
        runtime = manifest["runtime"]
        valid_dim = runtime.get("valid_action_dim")
        if valid_dim is None:
            valid_dim = PolicyNormalizer.from_checkpoint(root, manifest).action_dim
        if runtime.get("action_horizon") != int(cfg.num_action_chunks) or valid_dim != 8:
            raise ValueError("VLA checkpoint must match the native horizon and physical action width")
        self.model = _load_selective_feature_model(root, manifest, **_feature_load_kwargs(cfg))
        if getattr(self.model, "rlt_actor", None) is not None:
            raise ValueError("SFT VLA evaluation rejects checkpoints with an embedded RL actor")
        if cfg.policy == "P1" and getattr(self.model, "rlt_module", None) is None:
            raise ValueError("P1 requires the joint Stage1 representation checkpoint")
        self.model.configure_policy_input_runtime(
            checkpoint=root, manifest=manifest, num_inference_steps=int(cfg.num_steps)
        )
        self.chunk_size, self.action_dim = int(cfg.num_action_chunks), int(cfg.action_dim)

    @torch.inference_mode()
    def predict_action_batch(
        self,
        env_obs: dict[str, Any],
        mode: str = "eval",
        *,
        noise: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        from enactive.modeling.models.layerwise.action_flow.runtime import infer_stateless_policy_batch

        del kwargs
        if mode != "eval":
            raise ValueError("The direct VLA adapter is evaluation-only")
        states = env_obs["states"]
        count = len(states)
        if tuple(states.shape) != (count, 9) or env_obs.get("extra_view_images") is not None:
            raise ValueError("Matched VLA evaluation requires state9 and the native two-camera observation")
        if noise is None or tuple(noise.shape) != (count, self.chunk_size, 32) or noise.dtype != torch.float32:
            raise ValueError("Matched VLA evaluation requires explicit FP32 noise [batch,horizon,32]")
        instructions = env_obs["task_descriptions"]
        if isinstance(instructions, str):
            instructions = [instructions] * count
        device = next(self.model.parameters()).device
        # Native Pi0Eval uses selective parameter storage and explicit owner
        # casts. A blanket AMP scope would change those compute boundaries.
        with torch.autocast(device_type=device.type, enabled=False):
            result = infer_stateless_policy_batch(
                self.model,
                instructions=list(instructions),
                rgb_views={"base": env_obs["main_images"], "left_wrist": env_obs["wrist_images"]},
                proprio_state=states,
                initial_noise=noise.to(device),
            )
        actions = result["actions"]
        if tuple(actions.shape) != (count, self.chunk_size, self.action_dim) or not bool(torch.isfinite(actions).all()):
            raise ValueError("Invalid physical action batch from the VLA checkpoint")
        prediction = result["output"]["action_pred_full"]
        return actions, {
            "prev_logprobs": None,
            "prev_values": None,
            "model_actions": prediction,
            "forward_inputs": {"action": actions.flatten(1), "model_action": prediction.flatten(1)},
        }


def register_batched_vla_eval_model() -> None:
    from rlinf.models import register_model

    register_model("enactive_vla_eval", lambda cfg, _: BatchedVLAEvalPolicy(cfg), force=True)


def register_batched_rlt_models() -> None:
    from rlinf.models import register_model

    register_model("enactive_rlt_actor_critic", lambda cfg, _: BatchedRLTPolicy(cfg), force=True)
    register_model("enactive_rlt_features", lambda cfg, _: BatchedRLTFeatures(cfg), force=True)

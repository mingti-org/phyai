from __future__ import annotations
import logging
import hashlib
import json
import os
import torch
from dataclasses import replace
from fastapi import HTTPException, Request
from pathlib import Path
from typing import Any
from transformers import AutoProcessor
from enactive.modeling.models.common.registry import load_enactive_model
from enactive.core.config.visual_memory import resolve_visual_history_num_frames, validate_visual_history_views
from enactive.core.common.action_chunking import (
    model_supports_action_prefix_conditioning,
    model_supports_action_prefix_guidance,
    supported_action_chunking_modes,
    supported_rtc_strategies,
)
from enactive.core.common.wire_io import policy_payload_digest, wire_safe_action_response
from enactive.runtime.inference.navigation.server_config import NavigationServerConfig
from enactive.runtime.inference.navigation.normalization import (
    MetadataNormalizer,
    NavigationNormalizers,
    uses_task_normalization,
)
from enactive.runtime.inference.navigation.action_execution import (
    validate_dagger_backend,
    validate_low_policy_backend,
)
from enactive.runtime.inference.common.checkpoint import configure_state_input_mode
from enactive.core.checkpoint.loading import find_action_tokenizer_config, safe_load_json
from enactive.core.prompt.context_mix import context_mix_requires_future_tokens, context_mix_uses_only_none
from enactive.runtime.inference.navigation.checkpoint_runtime import resolve_reduce_action_horizon_stats
from enactive.runtime.inference.common.model_modes import resolve_visual_memory_modes
from enactive.runtime.inference.navigation.realworld_explain import (
    RealworldExplainConfig,
)
from enactive.runtime.inference.navigation.stop_gate import StopGateConfig
from enactive.data.dagger.schema import resolve_dagger_config_from_env
from enactive.data.dagger import DaggerCollector
from enactive.runtime.inference.navigation.high_policy import build_high_policy
from enactive.runtime.inference.navigation.history_bounds import restore_history_action_bounds
from enactive.runtime.inference.navigation.debug import ActRequestRecorder, resolve_debug_dir
from enactive.runtime.inference.navigation.high_policy.schedule import (
    resolve_high_policy_history_override,
)
from enactive.runtime.inference.navigation.history_profiles import build_history_profile_catalog
from enactive.runtime.inference.navigation.dagger_wire import (
    DAGGER_CONTEXT_CACHE_KEY,
    DaggerWireError,
    active_dagger_context,
    enforce_dagger_response_boundary,
    validate_dagger_context,
)
from enactive.runtime.inference.common.stateful_policy import (
    commit_stateful_policy_candidate,
    supports_stateful_policy,
    validate_stateful_policy_startup,
)
from enactive.runtime.inference.navigation.session_runtime import (
    SessionRuntimeError,
    SessionRuntimeRegistry,
)
from enactive.core.prompt.config import load_prompt_adapter, load_prompt_module
from enactive.runtime.inference.service import create_policy_app, run_policy_service
from enactive.runtime.inference.common.precision import load_inference_runtime
from enactive.core.common.artifacts import artifact_id_from_mapping, episode_artifact_relative_path
from enactive.core.common.wire_io import get_safe_folder_name
from enactive.runtime.inference.navigation.artifacts import (
    EpisodeArtifactWriter,
    finalize_episode_observation,
    take_episode_artifact_snapshot,
)
from enactive.runtime.protocol import (
    CanonicalAdapter,
    resolve_client_chunk_execute_horizon,
)


from enactive.runtime.inference.navigation.session_state import (
    EpisodeState,
    NavigationSessionRuntime,
)
from enactive.runtime.inference.navigation.replan_control import _NavigationReplanControlMixin




from enactive.runtime.inference.navigation.act_pipeline import (
    finalize_act_response_stage,
    postprocess_actions_stage,
    prepare_act_context_stage,
    run_model_inference_stage,
)


class NavigationPolicyHandler(_NavigationReplanControlMixin):
    """Explicit model/service ownership with identity-scoped episode state."""

    def __init__(self, config, *, session_capacity=1, inference_concurrency=1, expected_dagger_config_sha256=None):
        self.num_history_frames = 8
        self.config = config
        self.high_policy_history_profiles = build_history_profile_catalog(
            (self.config.visual_memory_history_diagnostics.get("checkpoint_history") or {}).get("sampling")
            or {"mode": "frame_ebbinghaus", "k": 3.0}
        )
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_precision = self.config.compute_precision
        if self.config.runtime_path is None and compute_precision is None:
            compute_precision = "bf16" if self.device == "cuda" and torch.cuda.is_bf16_supported() else "fp32"
        self.inference_runtime = load_inference_runtime(
            self.config.runtime_path, compute_precision=compute_precision, compile_mode=self.config.compile_mode,
        )
        self.inference_runtime.precision.validate_device(torch.device(self.device))
        self.dtype = self.inference_runtime.precision.compute_dtype
        self.adapter = CanonicalAdapter(debug_dir_fallback=self.config.debug_dir)
        validate_low_policy_backend(
            action_transport=self.adapter.action_transport,
            supported_action_transports=self.adapter.supported_action_transports,
            supports_oracle_goal=self.adapter.supports_oracle_goal,
            low_policy_mode=self.config.low_policy_mode,
            simulator_name=self.adapter.name,
        )
        self.stop_gate_config = StopGateConfig(
            mode=self.config.stop_mode,
            min_step=self.config.stop_min_step,
            confirm_steps=self.config.stop_confirm_steps,
            max_endpoint_dist_m=self.config.stop_max_endpoint_dist_m,
            fallback_action=self.config.stop_fallback_action,
            action_execute_horizon=self.config.action_execute_horizon,
            progress_stop_gate=self.config.progress_stop_gate,
            progress_force_stop=self.config.progress_force_stop,
            progress_force_max_endpoint_dist_m=self.config.progress_force_max_endpoint_dist_m,
            progress_force_small_movement_steps=self.config.progress_force_small_movement_steps,
            progress_force_stagnation_steps=self.config.progress_force_stagnation_steps,
        )
        self.explain_config = RealworldExplainConfig.from_sim_config(self.config)
        self.visual_history_ablation_modes = {"none", "current_only", "gray", "reverse", "shuffle"}
        if self.config.visual_history_ablation_mode not in self.visual_history_ablation_modes:
            raise ValueError(
                f"Unsupported ENACTIVE_SIM_VISUAL_HISTORY_ABLATION={self.config.visual_history_ablation_mode!r}; expected one of {sorted(self.visual_history_ablation_modes)}"
            )
        self.prompt_module = load_prompt_module(self.config.prompt_path)
        self.prompt_adapter = load_prompt_adapter(self.config.prompt_path)
        self.num_understander_images = resolve_visual_history_num_frames(self.config.visual_memory_config)
        validate_visual_history_views(
            self.config.visual_memory_config,
            current_views=tuple(getattr(self.prompt_module, "CURRENT_VIEW_NAMES", ()) or ("front",)),
            history_views=("front",),
        )
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger("enactive_server")
        self.request_recorder = ActRequestRecorder(self.config.record_requests_dir, logger=self.logger)
        self.logger.info("High-policy history profiles: %s", self.high_policy_history_profiles)
        self.logger.info(
            "Loading model from %s on %s (compute=%s, parameters=checkpoint)...",
            self.config.model_path,
            self.device,
            self.dtype,
        )
        self.logger.info(f"Using prompt config: {self.config.prompt_path} (source={self.config.prompt_source})")
        self.logger.info(
            f"Using hist action horizon: raw_key={self.config.hist_key_action_horizon}, token_resampled={self.config.hist_token_horizon}, canonical_target_m={self.config.canonical_history_target_path_length_m}"
        )
        self.logger.info("Using embodiment_id=%d", self.config.embodiment_id)
        self.logger.info("Using state_input_mode=%s", self.config.state_input_mode)
        self.logger.info("Using action_state_source=%s", self.config.action_state_source)
        self.logger.info("Using num_inference_steps=%d", self.config.num_inference_steps)
        self.logger.info(
            "Using action_noise: mode=%s seed=%d namespace=%s std=%.4f",
            self.config.action_noise_mode,
            self.config.action_noise_seed,
            self.config.action_noise_namespace,
            self.config.action_noise_std,
        )
        self.logger.info("Using visual_memory=%s", self.config.visual_memory_config)
        self.logger.info("Using understander_sampling=%s", self.config.understander_sampling_config)
        self.logger.info(
            "Using understander_image_size=%dx%d",
            self.config.understander_image_width,
            self.config.understander_image_height,
        )
        self.logger.info(
            "Server debug snapshots/artifacts enabled: %s (every_n=%d)",
            self.config.save_server_debug,
            self.config.server_debug_every_n,
        )
        self.logger.info(
            "Realworld explain dump: enabled=%s (ENACTIVE_SIM_EXPLAIN; saves replay/images/activation stats/attention/gradient when enabled)",
            self.explain_config.enabled,
        )
        self.logger.info(
            "Stop gate: mode=%s min_step=%d confirm_steps=%d max_endpoint_dist=%.3f fallback_action=%d",
            self.config.stop_mode,
            self.config.stop_min_step,
            self.config.stop_confirm_steps,
            self.config.stop_max_endpoint_dist_m,
            self.config.stop_fallback_action,
        )
        self.logger.info(
            "Progress stop gate: enabled=%s force=%s force_endpoint<=%.3f small_steps>=%d stagnation>=%d",
            self.config.progress_stop_gate,
            self.config.progress_force_stop,
            self.config.progress_force_max_endpoint_dist_m,
            self.config.progress_force_small_movement_steps,
            self.config.progress_force_stagnation_steps,
        )
        self.model = load_enactive_model(self.config.model_path, torch_dtype="auto")
        self.inference_runtime.precision.validate_model(self.model)
        self.processor = AutoProcessor.from_pretrained(self.config.model_path, fix_mistral_regex=True)
        if hasattr(self.model, "prepare_understander_processor_for_visual_memory"):
            self.model.prepare_understander_processor_for_visual_memory(
                self.processor,
                visual_memory=self.config.visual_memory_config,
                num_frames=self.num_understander_images,
                logger=self.logger,
            )
        configure_state_input_mode(self.model, self.config.state_input_mode)
        if hasattr(self.model, "set_visual_memory_config"):
            self.model.set_visual_memory_config(self.config.visual_memory_config)
        elif hasattr(self.model, "config"):
            self.model.config.visual_memory = self.config.visual_memory_config
        self.model = self.model.to(self.device)
        self.model.eval()
        configure_inference = getattr(self.model, "configure_inference_runtime", None)
        if callable(configure_inference):
            configure_inference(compile_mode=self.inference_runtime.compile_mode, training=False)
        elif self.inference_runtime.compile_mode != "none":
            raise ValueError(
                f"Loaded model does not support inference.compile_mode={self.inference_runtime.compile_mode!r}"
            )
        self.stream_capabilities = (
            self.model.get_stream_capabilities() if hasattr(self.model, "get_stream_capabilities") else None
        )
        self.uses_generator_images = bool(
            self.stream_capabilities.uses_generator_images if self.stream_capabilities is not None else True
        )
        validate_stateful_policy_startup(
            model=self.model,
            capabilities=self.stream_capabilities,
            memory_mode=self.config.policy_memory_mode,
        )
        self.inject_rel_pose_generator = bool(getattr(self.model.config, "inject_rel_pose_generator", False))
        self.prompt_runtime = self.prompt_adapter.resolve_runtime(
            self.config.context_mix, recipe_name=Path(self.config.prompt_path).stem
        )
        self.context_mix_mode = self.prompt_runtime.context_mode
        self.context_sub_mode = self.prompt_runtime.context_sub_mode
        self.generator_prompt_only = self.prompt_runtime.generator_prompt_only
        self.infer_generate = self.prompt_runtime.infer_generate
        self.logger.info(
            "Inference prompt recipe=%s context_mix=%r",
            Path(self.config.prompt_path).stem,
            self.prompt_runtime.context_mix,
        )
        self.logger.info("Inference generator_images=%s", "enabled" if self.uses_generator_images else "disabled")
        self.logger.info(f"Inference inject_rel_pose_generator: {self.inject_rel_pose_generator}")
        self.logger.info("Enactive Model loaded successfully.")
        self.format_summary_context = getattr(self.prompt_module, "format_summary_context", None)
        self.enable_summary = callable(self.format_summary_context) and self.prompt_adapter.allow_summary
        self.initial_visual_modes = resolve_visual_memory_modes(
            getattr(self.model, "config", None), num_understander_frames=self.num_understander_images
        )
        self.prompt_adapter.validate_collator_options(
            include_goal_text_labels=False,
            enable_prompt_only_branch_training=self.prompt_runtime.generator_prompt_only
            and (not context_mix_uses_only_none(self.prompt_runtime.context_mix)),
            context_mix=bool(self.prompt_runtime.context_mix),
            enable_summary=self.enable_summary,
            enable_geometry_memory=self.initial_visual_modes.geometry_memory_enabled,
            enable_cognitive_map=self.initial_visual_modes.cognitive_map_enabled,
        )
        self.gt_progress_spec = (
            safe_load_json(Path(self.config.gt_progress_path)) if self.config.gt_progress_path else None
        )
        if self.enable_summary:
            self.logger.info(
                "Summary enabled in policy server: mode=%s (generated=online carry-forward, empty=no summary, no_completion=filter explicit/implicit completion, gt_like=scripted structured progress)",
                self.config.summary_mode,
            )
            if self.config.summary_mode == "gt_like":
                self.logger.info(
                    "GT-like progress path: %s", self.config.gt_progress_path or "(heuristic instruction split)"
                )
        else:
            self.logger.info("Summary disabled: prompt module has no format_summary_context()")
        self.task_normalizers = None
        self.normalizer = None
        if self.config.normalization_path or uses_task_normalization(self.config.model_path):
            if self.config.action_dim != 4 or self.config.trajectory_representation != "step_delta":
                raise ValueError("Task navigation normalization requires 4D step_delta actions")
            if self.inject_rel_pose_generator:
                raise ValueError("Task navigation normalization does not support inject_rel_pose_generator")
            self.task_normalizers = NavigationNormalizers(
                self.config.model_path,
                normalization_path=self.config.normalization_path,
                normalization_task=self.config.normalization_task,
            )
        else:
            if self.config.normalization_task:
                raise ValueError(
                    "normalization_task requires a checkpoint with task normalization or an explicit normalization_path"
                )
            self.normalizer = MetadataNormalizer(
                self.config.metadata_path,
                device=self.device,
                dtype=torch.float64,
                trajectory_representation=self.config.trajectory_representation,
                reduce_action_horizon_stats=resolve_reduce_action_horizon_stats(self.config.model_path),
            )
        self.collector_config = resolve_dagger_config_from_env(
            default_output_dir=self.config.debug_dir / "_dagger",
            model_path=self.config.model_path,
            prompt_path=self.config.prompt_path,
            trajectory_representation=self.config.trajectory_representation,
            action_norm_mode="q99" if self.task_normalizers else self.normalizer.action_norm_mode,
            action_horizon=self.config.hist_token_horizon,
            valid_action_dim=self.config.action_dim,
            positive_yaw_action=self.adapter.positive_yaw_action,
            nominal_execute_horizon=self.config.action_execute_horizon,
        )
        validate_dagger_backend(
            enabled=self.collector_config.enabled,
            execute_corrections=self.collector_config.execute_corrections,
            supports_oracle_goal=self.adapter.supports_oracle_goal,
            simulator_name=self.adapter.name,
        )
        if self.config.high_policy.scheduler == "segment" and self.collector_config.enabled:
            raise ValueError(
                "segment high-policy scheduling is not supported together with DAgger collection; disable DAgger or use the env_steps/act_calls scheduler"
            )
        self.logger.info(
            "DAgger collection: enabled=%s output=%s", self.collector_config.enabled, self.collector_config.output_dir
        )
        self.tok_cfg_path = find_action_tokenizer_config(self.config.model_path)
        self.context_mix_needs_action_tokenizer = context_mix_requires_future_tokens(self.prompt_runtime.context_mix)
        self.action_tokenizer_available = False
        if self.context_mix_needs_action_tokenizer or (
            self.prompt_adapter.uses_action_tokenizer and self.tok_cfg_path is not None
        ):
            if self.tok_cfg_path is None:
                raise FileNotFoundError(
                    f"context_mix={self.prompt_runtime.context_mix!r} requires action_tokenizer_config.json under {self.config.model_path}."
                )
            from enactive.modeling.components.fast_tokenizer import load_action_tokenizer

            self.action_tok = load_action_tokenizer(str(self.tok_cfg_path))
            num_added = self.action_tok.add_tokens_to_tokenizer(self.processor.tokenizer)
            if num_added > 0:
                self.model.understander.resize_token_embeddings(len(self.processor.tokenizer))
            self.model.set_action_tokenizer(self.action_tok)
            self.logger.info(
                f"✓ action tokenizer loaded for full_cot_hist_act inference: {self.action_tok.tokenizer_type()} (+{num_added} tokens)"
            )
            self.action_tokenizer_available = True
            if self.normalizer is not None:
                restore_history_action_bounds(
                    self.model, self.normalizer, action_dim=self.config.action_dim, logger=self.logger
                )
        elif self.prompt_adapter.uses_action_tokenizer:
            self.logger.info(
                "No action tokenizer config found; running context_mix=%r without optional history action tokens",
                self.prompt_runtime.context_mix,
            )
        self.session_capacity = session_capacity
        self.inference_concurrency = inference_concurrency
        self.expected_dagger_config_sha256 = expected_dagger_config_sha256
        if session_capacity > 1 and self.config.high_policy.mode != "off":
            raise ValueError(
                "multi-session navigation requires a session-safe high-policy provider; disable high policy or use one policy process per session"
            )
        self.session_registry = SessionRuntimeRegistry(
            self._new_navigation_session,
            session_capacity=session_capacity,
            inference_concurrency=inference_concurrency,
            failure_factory=self._session_failure,
            nonfatal_exception=lambda exc: isinstance(exc, HTTPException) and int(exc.status_code) < 500,
        )
        self.artifact_writer = EpisodeArtifactWriter(queue_capacity=max(1, session_capacity))
        if self.config.save_server_debug:
            self.config.debug_dir.mkdir(parents=True, exist_ok=True)
        self.app = create_policy_app(
            status=self.server_status,
            act=self.act,
            episode_end=self.episode_end,
            close=self.close_policy_runtime,
        )

    def _select_history_sampling(self, runtime: NavigationSessionRuntime, sim_obs) -> tuple[dict, dict]:
        """Use the resolved history contract or a checkpoint-trained planner profile."""
        base_config = dict(self.config.understander_sampling_config)
        dense_history = len(list(getattr(sim_obs, "history_samples", []) or [])) > 1
        (high_policy_sampling, high_policy_debug) = (None, {})
        explicit_override = self.config.visual_memory_history_diagnostics.get("history_override") or {}
        if "sampling" not in explicit_override:
            (high_policy_sampling, high_policy_debug) = resolve_high_policy_history_override(
                runtime.episode_state.last_high_policy_output,
                catalog=self.high_policy_history_profiles,
                dense_history=dense_history,
            )
        if high_policy_sampling is not None:
            return (
                high_policy_sampling,
                {
                    **high_policy_debug,
                    "base_config": base_config,
                    "history_resolution": self.config.visual_memory_history_diagnostics,
                    "act_call_index": int(runtime.episode_state.act_call_index),
                    "step_id": None if sim_obs.step_id is None else int(sim_obs.step_id),
                },
            )
        return (
            base_config,
            {
                "enabled": self.config.visual_memory_history_diagnostics.get("history_override") is not None,
                "mode": str(base_config.get("mode", "frame_ebbinghaus")),
                "reason": self.config.visual_memory_history_diagnostics.get("source", "checkpoint"),
                "selected_config": base_config,
                "history_resolution": self.config.visual_memory_history_diagnostics,
            },
        )

    def _runtime_metadata(self) -> dict[str, Any]:
        trained_delay = int(getattr(self.model, "action_prefix_training_max_delay_steps", 0) or 0)
        rtc_prefix_conditioning_enabled = bool(
            self.config.low_policy_mode == "model"
            and (not self.collector_config.enabled)
            and model_supports_action_prefix_conditioning(self.model)
        )
        rtc_prefix_guidance_enabled = bool(
            self.config.low_policy_mode == "model"
            and (not self.collector_config.enabled)
            and model_supports_action_prefix_guidance(self.model)
        )
        return {
            "online_policy_contract": "navigation",
            "stateful_policy_enabled": supports_stateful_policy(self.stream_capabilities),
            "policy_memory_mode": self.config.policy_memory_mode,
            "inference_runtime": self.inference_runtime.as_dict(),
            "simulator_name": self.adapter.name,
            "prompt_path": self.config.prompt_path,
            "prompt_recipe": Path(self.config.prompt_path).stem,
            "num_understander_frames": int(self.num_understander_images),
            "visual_memory": self.config.visual_memory_config,
            "visual_memory_history_resolution": self.config.visual_memory_history_diagnostics,
            "current_view_names": [str(view) for view in getattr(self.prompt_module, "CURRENT_VIEW_NAMES", ()) or ()],
            "high_policy_active": self.config.high_policy.mode != "off",
            "high_policy_mode": self.config.high_policy.mode,
            "high_policy_scheduler": self.config.high_policy.scheduler,
            "rtc_training_max_delay_steps": trained_delay,
            "action_chunking_modes": supported_action_chunking_modes(
                action_prefix_conditioning=rtc_prefix_conditioning_enabled,
                action_prefix_guidance=rtc_prefix_guidance_enabled,
                trained_delay=trained_delay,
            ),
            "rtc_strategies": supported_rtc_strategies(
                action_prefix_conditioning=rtc_prefix_conditioning_enabled,
                action_prefix_guidance=rtc_prefix_guidance_enabled,
                trained_delay=trained_delay,
            ),
        }

    async def server_status(self):
        recovery = {}
        config = self.collector_config
        if config.evtbench_backward_recovery_active:
            normalizer = (
                self.task_normalizers.for_task("tracking")
                if self.task_normalizers is not None
                else self.normalizer
            )
            recovery["evtbench_backward_recovery"] = {
                "normalization": {"action": {
                    "q01": normalizer.action_q01.tolist(),
                    "q99": normalizer.action_q99.tolist(),
                }},
                "decel_zone_m": config.replay_teacher_decel_zone_m,
                "action_horizon": config.action_horizon,
            }
        return {
            "status": "ok",
            **self._runtime_metadata(),
            **recovery,
            **await self.session_registry.metrics(),
            **self.artifact_writer.metrics(),
        }

    def _session_failure(self, category: str, message: str) -> dict[str, Any]:
        return {
            "error": message,
            "runtime_failure": {"category": category, "message": message, "retryable": False},
            "termination_reason": f"runtime_failure:{category}",
        }

    def _reset_runtime_state(self, runtime: NavigationSessionRuntime) -> None:
        runtime.policy_state = None
        runtime.episode_state.reset()
        runtime.reference_cache.clear()
        for value in (runtime.collector, runtime.high_policy_state):
            callback = getattr(value, "reset_episode", None) or getattr(value, "reset", None)
            if callable(callback):
                callback()

    def _local_artifact_event_id(self, runtime: NavigationSessionRuntime, reason: str) -> str:
        value = {
            "identity": runtime.identity,
            "episode_id": runtime.episode_state.last_episode_id,
            "episode_index": runtime.episode_state.episode_index,
            "reason": str(reason),
        }
        digest = hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        return f"artifact-{digest}"

    async def _submit_episode_artifacts(
        self,
        runtime: NavigationSessionRuntime,
        *,
        event_id: str,
        termination_kind: str,
        terminal_payload: dict[str, Any],
        complete: bool,
    ) -> bool:
        snapshot = take_episode_artifact_snapshot(
            identity=runtime.identity,
            event_id=event_id,
            episode_state=runtime.episode_state,
            save_enabled=self.config.save_server_debug,
            termination_kind=termination_kind,
            terminal_payload=terminal_payload,
            complete=complete,
        )
        if snapshot is None:
            return False
        queued = await self.artifact_writer.submit(snapshot)
        if queued:
            self.logger.info(
                "Queued episode artifacts for case=%s event_id=%s termination=%s",
                snapshot.artifact_name,
                event_id,
                termination_kind,
            )
        return queued

    async def _maybe_reset_episode(self, runtime: NavigationSessionRuntime, sim_obs, debug_base_dir: Path) -> None:
        """Initialize session episode state from canonical reset/step boundaries.

        Identity and request ordering are already validated by the registry.
        The adapter handles reset=true, episode-id changes and step-id restarts;
        instruction text never changes the session lifecycle.
        """
        decision = runtime.simulator.detect_reset(
            prev_episode_id=runtime.episode_state.last_episode_id,
            prev_instruction=runtime.episode_state.last_instruction,
            prev_step_id=runtime.episode_state.last_step_id,
            obs=sim_obs,
        )
        if decision.should_reset:
            self.logger.info(
                f"Detected new {runtime.simulator.name} episode ({decision.reason}); resetting online history/summary."
            )
            await self._submit_episode_artifacts(
                runtime,
                event_id=self._local_artifact_event_id(runtime, f"reset:{decision.reason}"),
                termination_kind="aborted",
                terminal_payload={"reason": f"reset:{decision.reason}"},
                complete=False,
            )
            self._reset_runtime_state(runtime)
            runtime.episode_state.episode_index += 1
            runtime.episode_state.last_debug_base_dir = debug_base_dir
        runtime.episode_state.last_step_id = sim_obs.step_id
        runtime.episode_state.last_episode_id = sim_obs.episode_id or runtime.episode_state.last_episode_id
        runtime.episode_state.last_instruction = sim_obs.instruction
        runtime.episode_state.last_instruction_sanitized = (
            get_safe_folder_name(sim_obs.instruction) if sim_obs.instruction else None
        )
        relative = episode_artifact_relative_path(
            task_type=getattr(sim_obs, "task_type", ""),
            split=getattr(sim_obs, "split", ""),
            episode_id=sim_obs.episode_id,
            instruction=sim_obs.instruction,
            backend=runtime.simulator.name,
            artifact_id=artifact_id_from_mapping(getattr(sim_obs, "raw", None)),
        )
        runtime.episode_state.last_artifact_folder = str(relative) if relative is not None else None
        runtime.episode_state.last_debug_base_dir = debug_base_dir

    async def _episode_end_impl(self, runtime: NavigationSessionRuntime, payload: dict[str, Any], *, event_id: str):
        async with runtime.episode_state.lock:
            finalization = finalize_episode_observation(
                payload, episode_state=runtime.episode_state, simulator=runtime.simulator
            )
            if not finalization.accepted:
                self.logger.warning(
                    "Ignoring episode_end for episode=%s: %s (active=%s)",
                    finalization.episode_id,
                    finalization.reason,
                    runtime.episode_state.last_episode_id,
                )
                return {"status": "ignored", "episode_id": finalization.episode_id, "reason": finalization.reason}
            termination = str(
                payload.get("termination_kind", "")
                or payload.get("termination_reason", "")
                or payload.get("reason", "")
                or "client_end"
            )
            artifact_queued = await self._submit_episode_artifacts(
                runtime, event_id=event_id, termination_kind=termination, terminal_payload=payload, complete=True
            )
            self.logger.info(
                "Finalized episode=%s with %d client trajectory points (%s)",
                finalization.episode_id,
                finalization.trajectory_points,
                termination,
            )
            response = {
                "status": "success",
                "episode_id": finalization.episode_id,
                "trajectory_updated": finalization.trajectory_updated,
                "trajectory_points": finalization.trajectory_points,
                "artifact_queued": artifact_queued,
            }
            receipt = runtime.collector.episode_receipt(runtime.episode_state.last_debug_base_dir)
            if receipt is not None:
                response["dagger_receipt"] = receipt
            return response

    async def _act_impl(self, runtime: NavigationSessionRuntime, request: Request):
        self.logger.info("================== New /act Request Received ==================")
        req_data = await request.json()
        debug_base_dir = resolve_debug_dir(req_data, default_debug_dir=self.config.debug_dir)
        async with runtime.episode_state.lock:
            ctx: dict[str, Any] = {
                "self": self,
                "runtime": runtime,
                "request": request,
                "req_data": req_data,
                "debug_base_dir": debug_base_dir,
            }
            early_response = await prepare_act_context_stage(ctx)
            if early_response is not None:
                return early_response
            run_model_inference_stage(ctx)
            early_response = postprocess_actions_stage(ctx)
            if early_response is not None:
                return early_response
            return finalize_act_response_stage(ctx)

    def _validate_request_dagger_context(self, runtime: NavigationSessionRuntime, payload: dict[str, Any]):
        mapping = payload["observation"]
        raw_context = mapping.get("dagger_context")
        prior = active_dagger_context(runtime.reference_cache)
        if raw_context is None:
            if prior is not None:
                raise DaggerWireError("active external DAgger session requires dagger_context on every request")
            return None
        if self._session_identity(mapping) is None:
            raise DaggerWireError("dagger_context requires assignment_id, env_id, and episode_id")
        explicit_reset = mapping.get("reset")
        raw_request_sequence = mapping.get("request_sequence")
        request_reset = (
            CanonicalAdapter._truthy(explicit_reset)
            if explicit_reset is not None
            else self._canonical_request_sequence(raw_request_sequence) == 0
        )
        metrics = mapping.get("metrics")
        if not isinstance(metrics, dict):
            raise DaggerWireError("external DAgger observation.metrics must be an object")
        reset_reference_path_gps = metrics.get("reference_path_gps")
        reset_goal_gps = metrics.get("goal_gps")
        if not request_reset and (reset_reference_path_gps is not None or reset_goal_gps is not None):
            raise DaggerWireError("reference_path_gps and goal_gps are reset-only DAgger metrics")
        return validate_dagger_context(
            raw_context,
            request_reset=request_reset,
            reference_cache=runtime.reference_cache,
            expected_config_sha256=self.expected_dagger_config_sha256,
            reset_reference_path_gps=reset_reference_path_gps,
            reset_goal_gps=reset_goal_gps,
        )

    async def _act_with_runtime(self, runtime: NavigationSessionRuntime, request: Request):
        payload = await request.json()
        request.state.enactive_policy_state_candidate = None
        reference_cache = runtime.reference_cache
        prior_dagger_context = active_dagger_context(reference_cache)
        try:
            dagger_context = self._validate_request_dagger_context(runtime, payload)
        except DaggerWireError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        try:
            response = await self._act_impl(runtime, request)
            if not isinstance(response, dict):
                raise TypeError("navigation policy action must return an object")
            response = {**response, **self._runtime_metadata()}
            response = enforce_dagger_response_boundary(response, context=dagger_context)
            response = wire_safe_action_response(response)
            commit_stateful_policy_candidate(
                runtime,
                request.state.enactive_policy_state_candidate,
                memory_mode=self.config.policy_memory_mode,
            )
            return response
        except Exception:
            token = str(getattr(request.state, "replan_retry_token", "") or "")
            snapshot = getattr(request.state, "replan_retry_snapshot", None)
            if token and isinstance(snapshot, dict):
                async with runtime.episode_state.lock:
                    if (
                        runtime.episode_state.high_policy_replan.is_inflight(token)
                        and runtime.episode_state.high_policy_replan.prepared_for(token) is None
                    ):
                        runtime.episode_state.restore_replan_retry_state(snapshot)
            if prior_dagger_context is None:
                reference_cache.pop(DAGGER_CONTEXT_CACHE_KEY, None)
            else:
                reference_cache[DAGGER_CONTEXT_CACHE_KEY] = prior_dagger_context
            raise
        finally:
            request.state.enactive_policy_state_candidate = None

    def _session_identity(self, mapping: dict[str, Any]) -> tuple[str, str, str] | None:
        identity = tuple(str(mapping.get(key) or "").strip() for key in ("assignment_id", "env_id", "episode_id"))
        return identity if all(identity) else None

    def _canonical_request_sequence(self, value: Any) -> int:
        if isinstance(value, bool):
            raise ValueError("request_sequence must be an integer")
        if isinstance(value, int):
            request_sequence = value
        elif isinstance(value, str) and value.strip().isdigit():
            request_sequence = int(value.strip())
        else:
            raise ValueError("request_sequence must be an integer")
        if request_sequence < 0:
            raise ValueError("request_sequence must be non-negative")
        return request_sequence

    async def act(self, request: Request):
        payload = await request.json()
        if not isinstance(payload, dict):
            raise HTTPException(status_code=422, detail="act payload must be an object")
        mapping = payload.get("observation")
        if not isinstance(mapping, dict):
            raise HTTPException(status_code=422, detail="act payload requires an observation object")
        identity = self._session_identity(mapping)
        if identity is None:
            raise HTTPException(
                status_code=422, detail="canonical request requires assignment_id, env_id, and episode_id"
            )
        try:
            request_sequence = self._canonical_request_sequence(mapping.get("request_sequence"))
            payload_hash = policy_payload_digest(payload)
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=422,
                detail="canonical request requires a non-negative request_sequence and valid JSON values",
            ) from exc
        request_id = str(mapping.get("request_id") or "").strip()
        if not request_id:
            raise HTTPException(status_code=422, detail="canonical request requires request_id")
        reset_value = mapping.get("reset")
        reset = CanonicalAdapter._truthy(reset_value) if reset_value is not None else request_sequence == 0

        try:
            request.state.action_execute_horizon = resolve_client_chunk_execute_horizon(
                mapping, action_horizon=self.config.hist_token_horizon
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        # Resolve immutable request-local statistics before the registry can
        # reinitialize an existing generation for an explicit reset.
        request.state.normalizer = self.normalizer
        if self.task_normalizers is not None:
            try:
                request.state.normalizer = self.task_normalizers.for_task(
                    mapping.get("navigation_task"), device=self.device, dtype=torch.float64
                )
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

        async def mutate(runtime, _payload):
            return await self._act_with_runtime(runtime, request)

        try:
            return await self.session_registry.handle(
                identity=identity,
                request_id=request_id,
                request_sequence=request_sequence,
                reset=reset,
                payload_hash=payload_hash,
                payload=payload,
                mutate=mutate,
            )
        except SessionRuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    async def episode_end(self, request: Request):
        payload = await request.json()
        if not isinstance(payload, dict):
            raise HTTPException(status_code=422, detail="episode_end payload must be an object")
        identity = self._session_identity(payload)
        if identity is None:
            raise HTTPException(
                status_code=422, detail="canonical episode_end requires assignment_id, env_id, and episode_id"
            )
        event_id = str(payload.get("event_id") or "").strip()
        if not event_id:
            raise HTTPException(status_code=422, detail="episode_end requires event_id")

        async def finalize(runtime, event):
            return await self._episode_end_impl(runtime, event, event_id=event_id)

        try:
            return await self.session_registry.end(
                identity=identity, event_id=event_id, payload=payload, finalize=finalize
            )
        except SessionRuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    async def close_policy_runtime(self):
        failures = []
        for resource in (self.session_registry, self.artifact_writer):
            try:
                await resource.close()
            except Exception as exc:
                failures.append(exc)
        if failures:
            raise RuntimeError(
                "navigation runtime close failed: " + "; ".join((str(exc) for exc in failures))
            ) from failures[0]

    def _new_navigation_session(self, identity):
        digest = hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()[:16]
        collector_config = replace(
            self.collector_config, output_dir=self.collector_config.output_dir / "sessions" / digest
        )
        return NavigationSessionRuntime(
            identity=identity,
            handler=self,
            episode_state=EpisodeState(self.config, self.num_understander_images, self.num_history_frames),
            collector=DaggerCollector(collector_config),
            high_policy_state=build_high_policy(self.config.high_policy),
            simulator=CanonicalAdapter(debug_dir_fallback=self.config.debug_dir),
        )


def main():
    config = NavigationServerConfig.from_env(Path(__file__).resolve().parents[4], num_history_frames=8)
    handler = NavigationPolicyHandler(
        config,
        session_capacity=int(os.getenv("ENACTIVE_POLICY_SESSION_CAPACITY", "1")),
        inference_concurrency=int(os.getenv("ENACTIVE_POLICY_INFERENCE_CONCURRENCY", "1")),
        expected_dagger_config_sha256=os.getenv("ENACTIVE_DAGGER_CONFIG_SHA256", "").strip() or None,
    )
    run_policy_service(handler.app, host=config.host, port=config.port)


if __name__ == "__main__":
    main()

"""Manipulation policy runtime behind the canonical HTTP server contract."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
import logging
from pathlib import Path
import threading
import time
from typing import Any

from fastapi import HTTPException, Request
import json_numpy
import numpy as np
import torch

from enactive.core.checkpoint.metadata import load_checkpoint_vla_metadata
from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint
from enactive.core.checkpoint.policy_contract import ONLINE_POLICY_CONTRACT_MANIPULATION
from enactive.runtime.inference.common.openai_responses import (
    ResponsesCancelledError,
    ResponsesRequestError,
    ResponsesTransientError,
)
from enactive.core.common.understander_sampling import sample_history_indices
from enactive.core.common.joint_action import joint_axis_unit
from enactive.core.common.profiling import profiled, span
from enactive.core.common.wire_io import policy_payload_digest, wire_safe_action_response
from enactive.core.config.visual_memory import (
    normalize_visual_memory_config,
    validate_physical_history_config,
    validate_visual_history_views,
)
from enactive.runtime.inference.common.checkpoint import resolve_visual_memory_config
from enactive.runtime.inference.common.stateful_policy import (
    commit_stateful_policy_candidate,
    pop_stateful_policy_candidate,
    prepare_stateful_policy_call,
)
from enactive.runtime.inference.manipulation.server_config import ManipulationServerConfig
from enactive.runtime.inference.manipulation.high_policy import (
    ManipulationHighPolicy,
    ManipulationHighPolicyConfig,
    ManipulationHighPolicyInput,
    build_manipulation_high_policy,
)
from enactive.runtime.inference.common.precision import InferenceRuntime, load_inference_runtime
from enactive.core.common.action_chunking import (
    model_supports_action_prefix_conditioning,
    model_supports_action_prefix_guidance,
    resolve_action_prefix_request,
    supported_action_chunking_modes,
    supported_rtc_strategies,
    validate_rtc_response_horizons,
)
from enactive.runtime.inference.service import create_policy_app, run_policy_service
from enactive.modeling.models.common.registry import load_enactive_model
from enactive.runtime.protocol import (
    CanonicalAdapter,
    JOINT_EXECUTION_SEMANTICS,
    SimulatorActionPlan,
    resolve_client_chunk_execute_horizon,
)


logger = logging.getLogger(__name__)
_RESPONSE_CACHE_LIMIT = 64


class ManipulationSessionConflict(RuntimeError):
    """A second client attempted to reuse the singleton manipulation runtime."""


class ManipulationRequestCancelled(RuntimeError):
    """An in-flight manipulation request was disconnected or superseded."""


@dataclass(frozen=True)
class _ActionRequest:
    chunking: str
    rtc_strategy: str | None
    prefix: np.ndarray | None
    execute_horizon: int


class ManipulationPolicyHandler:
    """Run a manipulation checkpoint through model-owned tensor hooks."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        runtime: InferenceRuntime,
        device: str | torch.device | None = None,
        num_inference_steps: int = 4,
        seed: int = 0,
        debug_dir: str | Path = "./output/enactive_sim_debug",
        visual_memory_history_override: dict[str, Any] | None = None,
        high_policy_config: ManipulationHighPolicyConfig | None = None,
        high_policy: ManipulationHighPolicy | None = None,
    ) -> None:
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        self.runtime = runtime
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.runtime.precision.validate_device(self.device)
        if num_inference_steps <= 0:
            raise ValueError("num_inference_steps must be positive")

        manifest = validate_loadable_policy_checkpoint(self.checkpoint)
        vla_metadata = load_checkpoint_vla_metadata(self.checkpoint, manifest) or {}
        self._joint_policy_modalities = vla_metadata.get("joint_position", {}).get("modalities", {})
        self.simulator = CanonicalAdapter(debug_dir_fallback=Path(debug_dir))
        self.model = load_enactive_model(
            str(self.checkpoint),
            torch_dtype="auto",
        )
        history_diagnostics = {}
        visual_memory = resolve_visual_memory_config(
            self.checkpoint,
            history_override=visual_memory_history_override,
            diagnostics=history_diagnostics,
        )
        loaded_memory = normalize_visual_memory_config(
            getattr(getattr(self.model, "config", None), "visual_memory", None)
        )
        if visual_memory != loaded_memory:
            configure_memory = getattr(self.model, "set_visual_memory_config", None)
            if not callable(configure_memory):
                raise ValueError("Loaded model cannot apply the resolved visual memory contract")
            configure_memory(visual_memory)
        self.runtime.precision.validate_model(self.model)
        self.model.to(self.device)
        self.model.eval()
        configure_inference = getattr(self.model, "configure_inference_runtime", None)
        if not callable(configure_inference):
            if runtime.compile_mode != "none":
                raise ValueError(f"Loaded model does not support inference.compile_mode={runtime.compile_mode!r}")
        else:
            self.inference_compile_metadata = configure_inference(
                compile_mode=runtime.compile_mode,
                training=False,
            )
        configure_policy_inputs = getattr(self.model, "configure_policy_input_runtime", None)
        build_policy_inputs = getattr(self.model, "build_policy_inputs", None)
        infer_policy = getattr(self.model, "infer_policy", None)
        decode_policy_actions = getattr(self.model, "decode_policy_actions", None)
        if not all(
            callable(hook)
            for hook in (
                configure_policy_inputs,
                build_policy_inputs,
                infer_policy,
                decode_policy_actions,
            )
        ):
            raise ValueError(
                f"Model family {manifest.get('model_family')!r} does not provide manipulation policy runtime hooks"
            )
        self.model_runtime_metadata = configure_policy_inputs(
            checkpoint=self.checkpoint,
            manifest=manifest,
            num_inference_steps=num_inference_steps,
        )
        if "visual_memory_history" in self.model_runtime_metadata:
            raise ValueError("Model runtime metadata must expose visual_memory.history, not visual_memory_history")
        reported_memory = self.model_runtime_metadata.get("visual_memory", visual_memory)
        if normalize_visual_memory_config(reported_memory) != visual_memory:
            raise ValueError("Model runtime visual_memory conflicts with the resolved checkpoint contract")
        self.model_runtime_metadata["visual_memory"] = visual_memory
        self.model_runtime_metadata["visual_memory_history_resolution"] = history_diagnostics
        history = visual_memory.get("history")
        self._visual_memory_history_config = history if visual_memory["type"] == "video_vit" else None
        if history is not None:
            validate_visual_history_views(
                visual_memory,
                current_views=self.model_runtime_metadata.get("policy_image_views", ()),
            )
            validate_physical_history_config(visual_memory)
            if (
                self._visual_memory_history_config is not None
                and not self.model.get_stream_capabilities().supports_observation_history
            ):
                raise ValueError("Loaded model does not support physical observation history")
        self._expected_action_shape = (
            int(self.model_runtime_metadata["policy_action_horizon"]),
            int(self.model_runtime_metadata["policy_action_dim"]),
        )
        self._seed = int(seed)
        self.high_policy = high_policy or build_manipulation_high_policy(
            high_policy_config or ManipulationHighPolicyConfig()
        )
        self._request_lock = threading.RLock()
        self._lifecycle_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._closed = False
        self._request_generation = 0
        self._active_cancel_event: threading.Event | None = None
        self._response_cache: OrderedDict[tuple[str, str, str], tuple[str, dict[str, Any]]] = OrderedDict()
        self._active_client_session_id = ""
        self._active_episode_id = ""
        self._active_identity: tuple[str, str, str] | None = None
        self._episode_end_pending = False
        self._next_request_sequence = 0
        self._ended_sessions: dict[tuple[str, str, str], tuple[str, dict[str, Any]]] = {}
        self.reset()
        trained_delay = int(self.model_runtime_metadata.get("rtc_training_max_delay_steps", 0) or 0)
        supports_prefix_conditioning = model_supports_action_prefix_conditioning(self.model)
        supports_prefix_guidance = model_supports_action_prefix_guidance(self.model)
        if self.model_runtime_metadata.get("action_reference_frame", "robot") != "robot":
            supports_prefix_conditioning = supports_prefix_guidance = False
        self.metadata = {
            "checkpoint": str(self.checkpoint),
            "model_family": manifest.get("model_family"),
            "wire_protocol": "enactive_canonical_observation_v1",
            "online_policy_contract": ONLINE_POLICY_CONTRACT_MANIPULATION,
            **runtime.as_dict(),
            **self.model_runtime_metadata,
            "action_chunking_modes": supported_action_chunking_modes(
                action_prefix_conditioning=supports_prefix_conditioning,
                action_prefix_guidance=supports_prefix_guidance,
                trained_delay=trained_delay,
            ),
            "rtc_strategies": supported_rtc_strategies(
                action_prefix_conditioning=supports_prefix_conditioning,
                action_prefix_guidance=supports_prefix_guidance,
                trained_delay=trained_delay,
            ),
            "manipulation_high_policy": self.high_policy.name if self.high_policy is not None else "off",
            "request_scopes": ["episode", "stateless"] if self._supports_stateless_requests() else ["episode"],
        }

    def reset(self, *, manual: bool = False) -> None:
        self._invalidate_active_request(allow_canonical=not manual)
        with self._request_lock:
            self._ensure_open()
            if manual and self._active_identity is not None:
                raise ManipulationSessionConflict(
                    "canonical sessions must reset through an identity-scoped "
                    "/act request with reset=true and request_sequence=0"
                )
            self._reset_locked(release_session=True)

    def close(self) -> None:
        """Cancel and drain active inference before releasing planner resources."""
        with self._close_lock:
            with self._lifecycle_lock:
                if self._closed:
                    return
                self._closed = True
                self._request_generation += 1
                if self._active_cancel_event is not None:
                    self._active_cancel_event.set()
            with self._request_lock:
                try:
                    self._reset_locked(release_session=True)
                finally:
                    if self.high_policy is not None:
                        self.high_policy.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise ManipulationSessionConflict("manipulation policy runtime is closed")

    def _reset_locked(self, *, release_session: bool) -> None:
        self.policy_state = None
        self._pending_policy_state = None
        self._pending_visual_history = None
        self._visual_history = []
        self._visual_history_clock = None
        torch.manual_seed(self._seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self._seed)
        if getattr(self, "high_policy", None) is not None:
            self.high_policy.reset()
        if release_session:
            with self._lifecycle_lock:
                self._clear_session_locked()

    def _clear_session_locked(self) -> None:
        self._control_context = None
        self._active_client_session_id = ""
        self._active_episode_id = ""
        self._active_identity = None
        self._episode_end_pending = False
        self._next_request_sequence = 0
        self._response_cache.clear()

    def _reset_cancelled_episode(self) -> None:
        """Clear cancelled inference unless an End caller owns its finalization."""
        with self._lifecycle_lock:
            if self._episode_end_pending:
                return
            if getattr(self, "_control_context", None) is None:
                self._clear_session_locked()
        self._reset_locked(release_session=False)

    def status(self) -> dict[str, Any]:
        runtime_status = dict(self.metadata)
        runtime_status["human_intervention_context"] = True
        if self.high_policy is not None:
            runtime_status.update(self.high_policy.status())
        if self.high_policy is not None or getattr(self, "_visual_memory_history_config", None):
            with self._lifecycle_lock:
                active_request = self._active_cancel_event is not None
                cancel_pending = bool(active_request and self._active_cancel_event.is_set())
            if cancel_pending:
                runtime_status.update(
                    {
                        "high_policy_event_episode_id": "",
                        "high_policy_events": [],
                        "high_policy_live_output_active": False,
                        "high_policy_live_output": "",
                        "high_policy_live_output_round": None,
                    }
                )
            runtime_status.update(
                {
                    "session_capacity": 1,
                    "active_client_session": bool(self._active_client_session_id),
                    "active_episode_id": self._active_episode_id,
                    "active_request": active_request,
                    "request_cancel_pending": cancel_pending,
                    "request_cache_entries": len(self._response_cache),
                    "next_request_sequence": int(getattr(self, "_next_request_sequence", 0)),
                }
            )
        return runtime_status

    def policy_context(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Fence in-flight predictions and reset memory within one owned episode."""
        fields = ("assignment_id", "env_id", "episode_id", "client_session_id")
        if any(not isinstance(payload.get(key), str) or not payload[key].strip() for key in fields):
            raise ValueError("policy context requires complete episode and client identity")
        assignment, environment, episode, session = (payload[key].strip() for key in fields)
        identity = (assignment, environment, episode)
        epoch, operation = payload.get("control_epoch"), payload.get("operation")
        if type(epoch) is not int or epoch < 0 or operation not in {"invalidate", "reset_for_resume"}:
            raise ValueError("policy context requires a nonnegative integer epoch and a supported operation")
        context = (session, identity, epoch, operation)
        with self._lifecycle_lock:
            self._ensure_open()
            if self._episode_end_pending:
                raise ManipulationSessionConflict("episode identity is closing")
            if identity in self._ended_sessions:
                raise ManipulationSessionConflict("policy episode has ended")
            if (self._active_identity is not None and self._active_identity != identity) or (
                self._active_client_session_id and self._active_client_session_id != session
            ):
                raise ManipulationSessionConflict("policy context belongs to another episode/session")
            previous = getattr(self, "_control_context", None)
            if previous is not None and (
                previous[:2] != context[:2]
                or epoch < previous[2]
                or (epoch == previous[2] and operation != previous[3])
            ):
                raise ManipulationSessionConflict("stale or conflicting policy control epoch")
            if previous != context:
                self._control_context, self._control_ready = context, False
                self._request_generation += 1
                if self._active_cancel_event is not None:
                    self._active_cancel_event.set()
                self._active_identity = identity
                self._active_client_session_id = session
                self._active_episode_id = episode
        if operation == "reset_for_resume":
            with self._request_lock:
                with self._lifecycle_lock:
                    self._ensure_open()
                    if self._control_context != context or self._episode_end_pending:
                        raise ManipulationSessionConflict("policy context reset was superseded")
                    ready = self._control_ready
                if not ready:
                    self._reset_locked(release_session=False)
                    self._next_request_sequence = 0
                    self._response_cache.clear()
                    with self._lifecycle_lock:
                        if self._control_context != context:
                            raise ManipulationSessionConflict("policy context reset was superseded")
                        self._control_ready = True
        return {
            "ok": True,
            **dict(zip(fields, (assignment, environment, episode, session))),
            "control_epoch": epoch,
            "operation": operation,
        }

    def _check_control_context_locked(self, raw: dict[str, Any]) -> None:
        if self._episode_end_pending:
            raise ManipulationSessionConflict("episode identity is closing")
        context = getattr(self, "_control_context", None)
        if context is None:
            if "control_epoch" in raw:
                raise ManipulationSessionConflict("policy context reset required before intervention inference")
            return
        session, identity, epoch, _ = context
        if (
            not self._control_ready
            or raw.get("client_session_id") != session
            or tuple(raw.get(key) for key in ("assignment_id", "env_id", "episode_id")) != identity
            or type(raw.get("control_epoch")) is not int
            or raw["control_epoch"] != epoch
        ):
            raise ManipulationSessionConflict("inactive or stale policy control epoch")

    def _invalidate_active_request(
        self,
        expected: threading.Event | None = None,
        *,
        expected_identity: tuple[str, str, str] | None = None,
        expected_client_session_id: str | None = None,
        allow_canonical: bool = True,
    ) -> bool:
        with self._lifecycle_lock:
            identity = getattr(self, "_active_identity", None)
            if expected_identity is not None:
                if identity != expected_identity:
                    raise ManipulationSessionConflict("episode_end identity is not active")
                if self._active_client_session_id != expected_client_session_id:
                    raise ManipulationSessionConflict("episode_end client_session_id is not active")
                self._episode_end_pending = True
            if not allow_canonical and identity is not None:
                raise ManipulationSessionConflict(
                    "canonical sessions must reset through an identity-scoped "
                    "/act request with reset=true and request_sequence=0"
                )
            active = self._active_cancel_event
            if expected is not None and active is not expected:
                expected.set()
                return False
            self._request_generation += 1
            if active is not None:
                active.set()
                return True
            return False

    def cancel_request(self, cancel_event: threading.Event) -> bool:
        """Cancel one disconnected request without invalidating an unrelated active request."""

        return self._invalidate_active_request(expected=cancel_event)

    def _request_is_current(self, generation: int, cancel_event: threading.Event) -> bool:
        with self._lifecycle_lock:
            return (
                generation == self._request_generation
                and self._active_cancel_event is cancel_event
                and not cancel_event.is_set()
            )

    def _clear_active_request(self, cancel_event: threading.Event) -> None:
        with self._lifecycle_lock:
            if self._active_cancel_event is cancel_event:
                self._active_cancel_event = None

    def _supports_stateless_requests(self) -> bool:
        return (
            self.high_policy is None
            and self.model_runtime_metadata["visual_memory"].get("history") is None
            and not self.model.get_stream_capabilities().supports_stateful_policy
        )

    def _resolve_action_request(self, raw: dict[str, Any]) -> _ActionRequest:
        capabilities = raw.get("client_capabilities")
        if not isinstance(capabilities, dict):
            raise ValueError("observation.client_capabilities must declare the supported action transport and semantics")
        for field, required in (("action_transports", "chunk"), ("execution_semantics", JOINT_EXECUTION_SEMANTICS)):
            values = capabilities.get(field)
            if isinstance(values, str):
                values = [values]
            if (
                not isinstance(values, (list, tuple))
                or not all(isinstance(value, str) for value in values)
                or required not in values
            ):
                raise ValueError(f"client_capabilities.{field} must include {required!r}")
        if "temporal_action_chunks" in capabilities and not isinstance(capabilities["temporal_action_chunks"], bool):
            raise ValueError("client_capabilities.temporal_action_chunks must be a boolean")

        horizon, action_dim = self._expected_action_shape
        execute = resolve_client_chunk_execute_horizon(
            raw, action_horizon=horizon,
            default_execute_horizon=self.model_runtime_metadata.get("default_execute_horizon"),
        )
        if raw.get("rtc_action_prefix") is not None and np.ndim(raw["rtc_action_prefix"]) != 2:
            raise ValueError("rtc_action_prefix must be a [prefix, action_dim] array")
        chunking, strategy, prefix = resolve_action_prefix_request(raw, self.metadata)
        if chunking == "rtc" and self.model_runtime_metadata.get("action_reference_frame", "robot") != "robot":
            raise ValueError("RTC requires robot-frame actions; calibrated master targets support sync execution")
        if prefix is not None:
            if prefix.shape[1] != action_dim:
                raise ValueError(f"rtc_action_prefix must have action_dim={action_dim}, got {prefix.shape[1]}")
            validate_rtc_response_horizons(prefix_length=len(prefix), execute_horizon=execute, action_horizon=horizon)
        return _ActionRequest(chunking, strategy, prefix, execute)

    def _validate_stateless_request(self, raw: dict[str, Any], action_chunking: str) -> None:
        if not self._supports_stateless_requests():
            raise ValueError(
                "stateless requests require a policy without High Policy, visual history, or stateful memory"
            )
        if self._active_identity is not None:
            raise ManipulationSessionConflict("stateless requests cannot interrupt an active episode")
        if any(
            key in raw
            for key in (
                "assignment_id",
                "env_id",
                "episode_id",
                "request_sequence",
                "reset",
                "control_event",
                "last_primitive_result",
                "history_samples",
            )
        ):
            raise ValueError("stateless requests cannot carry episode identity, lifecycle, or history fields")
        if action_chunking != "sync":
            raise ValueError("stateless requests require synchronous actions without RTC")

    @torch.no_grad()
    @profiled("manipulation.infer")
    def infer(
        self,
        request: dict[str, Any],
        *,
        payload_hash: str = "",
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        request_cancel = cancel_event or threading.Event()
        observation = self.simulator.parse_request(request)
        raw = observation.raw
        action_request = self._resolve_action_request(raw)
        scope = raw.get("request_scope", "episode")
        if scope not in {"episode", "stateless"}:
            raise ValueError("request_scope must be 'episode' or 'stateless'")
        with self._lifecycle_lock:
            generation = self._request_generation
        with self._request_lock:
            with self._lifecycle_lock:
                self._ensure_open()
                self._check_control_context_locked(raw)
                if request_cancel.is_set() or (scope == "episode" and generation != self._request_generation):
                    raise ManipulationRequestCancelled("manipulation request was cancelled before execution")
                # Independent stateless requests do not inherit another client's
                # cancellation while waiting for the shared inference lock.
                generation = self._request_generation
                self._active_cancel_event = request_cancel
            try:
                session_id = raw.get("client_session_id")
                request_id = raw.get("request_id")
                if not isinstance(session_id, str) or not session_id.strip():
                    raise ValueError("request requires a non-empty client_session_id")
                if not isinstance(request_id, str) or not request_id.strip():
                    raise ValueError("request requires a non-empty request_id")
                session_id, request_id = session_id.strip(), request_id.strip()
                request_sequence = None
                reset_requested = False
                if scope == "stateless":
                    self._validate_stateless_request(raw, action_request.chunking)
                else:
                    identity_values = [raw.get(key) for key in ("assignment_id", "env_id", "episode_id")]
                    if any(not isinstance(value, str) or not value.strip() for value in identity_values):
                        raise ManipulationSessionConflict(
                            "episode request requires assignment_id, env_id, and episode_id"
                        )
                    canonical_identity = tuple(value.strip() for value in identity_values)
                    request_sequence = raw.get("request_sequence")
                    if (
                        isinstance(request_sequence, bool)
                        or not isinstance(request_sequence, int)
                        or request_sequence < 0
                    ):
                        raise ManipulationSessionConflict("request_sequence must be a non-negative integer")
                    reset_requested = raw.get("reset")
                    if not isinstance(reset_requested, bool):
                        raise ManipulationSessionConflict("episode request requires boolean reset")
                if not payload_hash:
                    payload_hash = policy_payload_digest(request)
                cache_key = (scope, session_id, request_id)
                cached = self._response_cache.get(cache_key)
                if cached is not None:
                    cached_hash, cached_response = cached
                    if cached_hash != payload_hash:
                        raise ManipulationSessionConflict("request_id was reused with a different manipulation payload")
                    if scope == "episode" and reset_requested and self._next_request_sequence != request_sequence + 1:
                        raise ManipulationSessionConflict("reset request_id belongs to an earlier session generation")
                    if not self._request_is_current(generation, request_cancel):
                        raise ManipulationRequestCancelled("manipulation request was cancelled before cache replay")
                    self._response_cache.move_to_end(cache_key)
                    return deepcopy(cached_response)

                if scope == "episode":
                    self._claim_session(
                        session_id,
                        observation.episode_id,
                        identity=canonical_identity,
                        request_sequence=request_sequence,
                        reset=reset_requested,
                    )
                self._pending_policy_state = None
                self._pending_visual_history = None
                response = wire_safe_action_response(self._infer_observation(
                    observation, action_request=action_request, cancel_event=request_cancel,
                ))
                with self._lifecycle_lock:
                    if (
                        generation != self._request_generation
                        or self._active_cancel_event is not request_cancel
                        or request_cancel.is_set()
                    ):
                        raise ManipulationRequestCancelled("manipulation request was cancelled before commit")
                    self._check_control_context_locked(raw)
                    if "control_epoch" in raw:
                        response["control_epoch"] = raw["control_epoch"]
                    self._response_cache[cache_key] = (payload_hash, deepcopy(response))
                    self._response_cache.move_to_end(cache_key)
                    while len(self._response_cache) > _RESPONSE_CACHE_LIMIT:
                        self._response_cache.popitem(last=False)
                    commit_stateful_policy_candidate(self, self._pending_policy_state, memory_mode="episode")
                    if self._pending_visual_history is not None:
                        self._visual_history, self._visual_history_clock = self._pending_visual_history
                    if scope == "episode":
                        self._next_request_sequence = int(request_sequence) + 1
                    return response
            except Exception as exc:
                if isinstance(exc, ResponsesCancelledError) or not self._request_is_current(generation, request_cancel):
                    if scope == "episode":
                        self._reset_cancelled_episode()
                    raise ManipulationRequestCancelled("manipulation request was cancelled") from exc
                raise
            finally:
                self._pending_policy_state = None
                self._pending_visual_history = None
                self._clear_active_request(request_cancel)

    def _claim_session(
        self,
        session_id: str,
        episode_id: str,
        *,
        identity: tuple[str, str, str],
        request_sequence: int,
        reset: bool,
    ) -> None:
        if self._active_client_session_id and self._active_client_session_id != session_id:
            raise ManipulationSessionConflict(
                "manipulation policy already has an active client; reset or finish it before connecting another client"
            )
        ended_sessions = self._ended_sessions
        ended = ended_sessions.get(identity)
        if ended is not None:
            raise ManipulationSessionConflict("episode identity has ended")
        active_identity = self._active_identity
        if active_identity is None:
            if request_sequence != 0 or not reset:
                raise ManipulationSessionConflict("new identity requires reset=true and request_sequence=0")
            # Stateless requests may have consumed randomness since the last
            # reset. Honor the new episode's reset before its first inference.
            self._reset_locked(release_session=False)
            with self._lifecycle_lock:
                self._active_identity = identity
            self._next_request_sequence = 0
        elif identity != active_identity:
            raise ManipulationSessionConflict("manipulation policy already has an active episode")
        expected_sequence = self._next_request_sequence
        if reset and request_sequence == 0 and expected_sequence != 0:
            self._reset_locked(release_session=False)
            self._next_request_sequence = 0
            self._response_cache.clear()
            expected_sequence = 0
        if request_sequence != expected_sequence:
            raise ManipulationSessionConflict(
                f"stale or out-of-order request: expected {expected_sequence}, got {request_sequence}"
            )
        if reset and request_sequence != 0:
            raise ManipulationSessionConflict("reset request requires request_sequence=0")
        self._active_client_session_id = session_id
        normalized_episode = str(episode_id or "").strip()
        if normalized_episode and normalized_episode != self._active_episode_id:
            if self._active_episode_id:
                self._reset_locked(release_session=False)
            self._active_episode_id = normalized_episode

    def release_session(
        self,
        *,
        client_session_id: str = "",
        episode_id: str = "",
        assignment_id: str = "",
        env_id: str = "",
        event_id: str = "",
        termination_kind: str = "episode_end",
        last_primitive_result: dict[str, Any] | None = None,
        task_success: bool | None = None,
    ) -> dict[str, Any]:
        if task_success is not None and not isinstance(task_success, bool):
            raise ValueError("episode_end task_success must be a boolean or null")
        if last_primitive_result is not None and not isinstance(last_primitive_result, dict):
            raise ValueError("episode_end last_primitive_result must be a mapping or null")
        identity = (assignment_id, env_id, episode_id)
        if any(not isinstance(value, str) or not value.strip() for value in identity):
            raise ManipulationSessionConflict("episode_end requires assignment_id, env_id, and episode_id")
        identity = tuple(value.strip() for value in identity)
        if not isinstance(client_session_id, str) or not client_session_id.strip():
            raise ManipulationSessionConflict("episode_end requires client_session_id")
        if not isinstance(event_id, str) or not event_id.strip():
            raise ManipulationSessionConflict("episode_end requires event_id")
        requested_session = client_session_id.strip()
        prior = self._ended_sessions.get(identity)
        if prior is not None:
            if prior[0] != event_id:
                raise ManipulationSessionConflict("ended identity received a different event_id")
            return deepcopy(prior[1])
        session_conflict = None
        try:
            self._invalidate_active_request(expected_identity=identity, expected_client_session_id=requested_session)
        except ManipulationSessionConflict as exc:
            # Another end may commit its ACK while this caller waits for the lock.
            session_conflict = exc
        with self._request_lock:
            self._ensure_open()
            prior = self._ended_sessions.get(identity)
            if prior is not None:
                if prior[0] != event_id:
                    raise ManipulationSessionConflict("ended identity received a different event_id")
                return deepcopy(prior[1])
            if session_conflict is not None:
                with self._lifecycle_lock:
                    if (
                        self._active_identity is None
                        and not self._active_client_session_id
                        and self._active_cancel_event is None
                    ):
                        # An attempted request may never have claimed a session.
                        # Tombstone only its identity so a delayed request cannot start it.
                        result = {"status": "success", "event_id": event_id}
                        self._ended_sessions[identity] = (event_id, deepcopy(result))
                        return result
                raise session_conflict
            # Successful invalidation can clear the same identity while a
            # cancelled inference unwinds. A replacement identity is never ours.
            if self._active_identity is not None and self._active_identity != identity:
                raise ManipulationSessionConflict("episode_end identity is not active")
            if self._active_client_session_id and self._active_client_session_id != requested_session:
                raise ManipulationSessionConflict("episode_end client_session_id is not active")
            if self.high_policy is not None:
                self.high_policy.finalize_episode(
                    termination_kind=termination_kind,
                    last_primitive_result=last_primitive_result,
                    task_success=task_success,
                )
            self._reset_locked(release_session=True)
            result = {"status": "success", "event_id": event_id}
            self._ended_sessions[identity] = (event_id, deepcopy(result))
            return result

    def _visual_memory_inputs(self, observation):
        """Sample causal observations; callers commit history only after inference succeeds."""
        config = getattr(self, "_visual_memory_history_config", None)
        if not config:
            return {}, None, None
        raw = observation.raw or {}
        timestamp = raw.get("timestamp_s")
        clock = "timestamp_s"
        if timestamp is None:
            sensors = raw.get("sensor_timestamps")
            if isinstance(sensors, dict) and sensors:
                values = list(sensors.values())
                if (
                    any(isinstance(value, bool) for value in values)
                    or not np.isfinite(np.asarray(values, dtype=float)).all()
                ):
                    raise ValueError("Visual-memory sensor timestamps must all be finite seconds")
                timestamp, clock = max(float(value) for value in values), "sensor_timestamps"
            else:
                timestamp, clock = time.monotonic(), "arrival"
        if isinstance(timestamp, bool) or not np.isfinite(float(timestamp)):
            raise ValueError("Visual-memory observation timestamp must be finite seconds")
        timestamp = float(timestamp)
        previous = getattr(self, "_visual_history", [])
        if previous and (timestamp < previous[-1][0] or clock != self._visual_history_clock):
            raise ValueError("Visual-memory timestamps must retain one monotone clock within an episode")
        available = self.model_runtime_metadata["policy_image_views"]
        views = validate_visual_history_views(
            {"type": "video_vit", "history": config},
            current_views=[view for view in available if view in observation.rgb_views],
            history_views=available,
        )
        if previous and tuple(previous[-1][1]) != tuple(views):
            raise ValueError("Visual-memory camera streams changed within an episode")
        frame_views = {view: np.asarray(observation.rgb_views[view]).copy() for view in views}
        sampling = dict(config.get("sampling") or {"mode": "timestamp"})
        sampling.setdefault("num_frames", config["num_frames"])
        sampling.setdefault("interval_seconds", config["interval_seconds"])
        timestamp_sampling = sampling.get("mode", "timestamp") == "timestamp"
        history = list(previous)
        history.append((timestamp, frame_views))
        timestamps = np.asarray([record[0] for record in history], dtype=np.float64)
        indices = sample_history_indices(timestamps=timestamps, config=sampling)
        inputs = {
            "visual_memory_frames": {view: [history[index][1][view] for index in indices] for view in views},
            "visual_memory_frame_gaps": ((timestamps[indices] - timestamp) / config["interval_seconds"]).astype(
                np.float32
            ),
        }
        # Fixed-time sampling only needs its window and boundary predecessor.
        # Frame-based sampling needs episode indices and stable per-sample RNG.
        if timestamp_sampling:
            history = history[int(indices[0]) :]
        return inputs, history, clock

    def _validate_joint_environment(self, observation) -> None:
        environment = (observation.raw or {}).get("joint_environment_contract")
        if environment is None:
            return
        if not isinstance(environment, dict) or type(environment.get("version")) is not int or environment["version"] != 1:
            raise ValueError("Expected joint_environment_contract version 1")
        period = environment.get("period_ns")
        if type(period) is not int or period <= 0:
            raise ValueError("Expected a positive environment period_ns")
        modalities = self._joint_policy_modalities
        for modality, width in (("state", observation.proprio_state.size), ("action", self._expected_action_shape[1])):
            feature = modalities.get(modality, {}).get("joint_position", {})
            names = feature.get("dimension_names", ())
            if feature.get("shape") != [width] or len(names) != width:
                raise ValueError(f"Checkpoint must declare {width} ordered joint {modality} axes")
            expected = [{"name": name, "unit": joint_axis_unit(name)} for name in names]
            if any(axis["unit"] is None for axis in expected) or environment.get(f"{modality}_axes") != expected:
                raise ValueError(f"Environment joint {modality} axes or units differ from the checkpoint")
        views = modalities.get("video", {})
        cameras = environment.get("cameras")
        if not views or not isinstance(cameras, dict) or not set(views).issubset(cameras.keys() & observation.rgb_views.keys()):
            raise ValueError("Environment is missing checkpoint camera views")
        for view in views.values():
            fps = view.get("fps")
            if fps and abs(period * fps - 1_000_000_000) > fps:
                raise ValueError("Environment control period differs from checkpoint camera cadence")

    def _infer_observation(
        self,
        observation,
        *,
        action_request: _ActionRequest,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        self._validate_joint_environment(observation)
        started = time.monotonic()
        high_policy_output = None
        policy_instruction = observation.instruction
        if self.high_policy is not None:
            raw = observation.raw if isinstance(observation.raw, dict) else {}
            supported = raw.get("manipulation_primitives", ())
            if not isinstance(supported, (list, tuple)):
                supported = ()
            depth_m = None if observation.depth is None else np.asarray(observation.depth)
            if depth_m is not None and (depth_m.ndim not in (2, 3) or depth_m.shape[:2] != observation.rgb.shape[:2]):
                raise ValueError(
                    "manipulation depth must share the canonical RGB pixel frame: "
                    f"rgb={observation.rgb.shape[:2]}, depth={depth_m.shape}"
                )
            depth_views: dict[str, np.ndarray] = {}
            camera_to_world_views: dict[str, np.ndarray] = {}
            raw_depth_views = raw.get("depth_views")
            raw_transform_views = raw.get("camera_to_world_views")
            if isinstance(raw_depth_views, dict) or isinstance(raw_transform_views, dict):
                if not isinstance(raw_depth_views, dict) or not isinstance(raw_transform_views, dict):
                    raise ValueError("manipulation depth_views and camera_to_world_views must be paired mappings")
                if set(raw_depth_views) != set(raw_transform_views):
                    raise ValueError("manipulation calibrated view names must match between depth and transforms")
                for name, raw_depth in raw_depth_views.items():
                    view_name = str(name)
                    rgb_view = observation.rgb_views.get(view_name)
                    if rgb_view is None:
                        raise ValueError(f"manipulation calibrated view {view_name!r} has no matching RGB view")
                    view_depth = np.asarray(raw_depth)
                    view_transform = np.asarray(raw_transform_views[name], dtype=np.float64)
                    if (
                        view_depth.ndim not in (2, 3)
                        or view_depth.shape[:2] != rgb_view.shape[:2]
                        or view_transform.shape != (4, 4)
                    ):
                        raise ValueError(
                            "manipulation calibrated view must share its RGB pixel frame and "
                            f"use a 4x4 transform: view={view_name!r}, "
                            f"rgb={rgb_view.shape[:2]}, depth={view_depth.shape}, "
                            f"transform={view_transform.shape}"
                        )
                    depth_views[view_name] = view_depth
                    camera_to_world_views[view_name] = view_transform
            if (
                depth_m is not None
                and raw.get("camera_to_world") is not None
                and "base" in observation.rgb_views
                and "base" not in depth_views
            ):
                depth_views["base"] = depth_m
                camera_to_world_views["base"] = np.asarray(raw["camera_to_world"], dtype=np.float64)
            high_policy_output = self.high_policy.plan(
                ManipulationHighPolicyInput(
                    episode_id=observation.episode_id,
                    scene_id=observation.scene_id,
                    step_id=observation.step_id,
                    instruction=observation.instruction,
                    rgb=observation.rgb,
                    rgb_views=observation.rgb_views,
                    proprio_state=np.asarray(observation.proprio_state, dtype=np.float32),
                    task_success=bool(raw.get("task_success", False)),
                    completion_authority=str(raw.get("completion_authority", "environment")),
                    supported_primitives=tuple(str(name) for name in supported),
                    last_primitive_result=(
                        dict(raw["last_primitive_result"]) if isinstance(raw.get("last_primitive_result"), dict) else {}
                    ),
                    depth_m=depth_m,
                    camera_to_world=(
                        np.asarray(raw["camera_to_world"], dtype=np.float64)
                        if raw.get("camera_to_world") is not None
                        else None
                    ),
                    depth_views=depth_views,
                    camera_to_world_views=camera_to_world_views,
                    metadata=raw,
                ),
                cancel_event=cancel_event,
            )
            if high_policy_output.requests_finish:
                return self.simulator.action_response(
                    SimulatorActionPlan(
                        wants_stop=True,
                        extra=self._high_policy_response_fields(high_policy_output),
                    )
                )
            if high_policy_output.is_analytic:
                event = {
                    "type": "manipulation_primitive",
                    "name": high_policy_output.action,
                    "arguments": high_policy_output.arguments,
                }
                return self.simulator.action_response(
                    SimulatorActionPlan(
                        wants_stop=False,
                        extra={
                            "control_event": event,
                            **self._high_policy_response_fields(high_policy_output),
                        },
                    )
                )
            if high_policy_output.is_vla:
                policy_instruction = str(high_policy_output.arguments.get("prompt") or observation.instruction)
        history_inputs, pending_history, history_clock = self._visual_memory_inputs(observation)
        inputs = self.model.build_policy_inputs(
            instruction=policy_instruction,
            rgb_views=observation.rgb_views,
            proprio_state=observation.proprio_state,
            device=self.device,
            **history_inputs,
        )
        rtc_prefix_length = 0 if action_request.prefix is None else len(action_request.prefix)
        if action_request.prefix is not None:
            inputs["action_prefix"] = self.model.encode_policy_action_prefix(
                action_request.prefix,
                proprio_state=observation.proprio_state,
                device=self.device,
            )
            inputs["action_prefix_length"] = rtc_prefix_length
            inputs["action_prefix_strategy"] = action_request.rtc_strategy
        policy_call = prepare_stateful_policy_call(
            model=self.model,
            capabilities=self.model.get_stream_capabilities(),
            current_state=getattr(self, "policy_state", None),
            memory_mode="episode",
            batch_size=1,
            device=self.device,
        )
        inputs.update(policy_call.kwargs)
        with span("manipulation.low_policy"), self.runtime.precision.autocast(self.device):
            model_output = self.model.infer_policy(inputs)
        candidate_state = pop_stateful_policy_candidate(model_output, policy_call) if policy_call.enabled else None
        actions = np.asarray(
            self.model.decode_policy_actions(
                model_output,
                proprio_state=observation.proprio_state,
            ),
            dtype=np.float32,
        )
        if actions.shape != self._expected_action_shape:
            raise ValueError(f"Policy action shape must be {self._expected_action_shape}, got {actions.shape}")
        if high_policy_output is not None and high_policy_output.is_vla and self.high_policy is not None:
            actions = np.asarray(self.high_policy.transform_vla_actions(actions), dtype=np.float32)
            if actions.shape != self._expected_action_shape:
                raise ValueError(
                    "Manipulation High Policy VLA action transform must preserve shape "
                    f"{self._expected_action_shape}, got {actions.shape}"
                )
        response = self.simulator.action_response(
            SimulatorActionPlan(
                wants_stop=False,
                action_chunk=actions,
                trajectory_representation="joint",
                extra={"action_reference_frame": self.model_runtime_metadata.get("action_reference_frame", "robot")},
                execute_horizon=action_request.execute_horizon,
                action_transport="chunk",
            )
        )
        response["policy_timing"] = {
            "total_ms": (time.monotonic() - started) * 1000.0,
        }
        response["action_chunking"] = action_request.chunking
        response["rtc_strategy"] = action_request.rtc_strategy
        response["rtc_prefix_length"] = rtc_prefix_length
        if high_policy_output is not None:
            response.update(self._high_policy_response_fields(high_policy_output))
            response["low_policy_instruction"] = policy_instruction
        self._pending_policy_state = candidate_state
        if pending_history is not None:
            self._pending_visual_history = pending_history, history_clock
        return response

    def _high_policy_response_fields(self, output) -> dict[str, Any]:
        provider_name = self.high_policy.name if self.high_policy is not None else "off"
        return {
            "high_policy_active": True,
            "high_policy_mode": provider_name,
            "high_policy_output_enabled": bool(output.enabled),
            "high_policy_instruction": str(output.arguments.get("prompt", "")),
            "high_policy_action": output.action,
            "high_policy_arguments": dict(output.arguments),
            "high_policy_confidence": float(output.confidence),
            "high_policy_summary": output.summary,
            "high_policy_debug": dict(output.debug),
            "high_policy_events": [dict(event) for event in output.events],
        }


def _consume_background_result(task: asyncio.Task) -> None:
    try:
        task.result()
    except asyncio.CancelledError:
        pass
    except Exception:  # noqa: BLE001 - disconnected callers cannot consume the result
        pass


def create_manipulation_policy_app(handler: ManipulationPolicyHandler):
    """Expose manipulation inference through the shared canonical HTTP API."""

    def status() -> dict[str, Any]:
        return {"status": "ok", **handler.status()}

    def reset() -> dict[str, str]:
        try:
            handler.reset(manual=True)
        except ManipulationSessionConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"status": "success"}

    async def episode_end(request: Request) -> dict[str, str]:
        try:
            payload = json_numpy.loads((await request.body()).decode("utf-8"))
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail="episode_end payload must be valid JSON") from exc
        if not isinstance(payload, dict):
            raise HTTPException(status_code=422, detail="episode_end payload must be an object")
        identity_source = payload.get("observation") if isinstance(payload.get("observation"), dict) else payload
        if (
            all(str(identity_source.get(key) or "").strip() for key in ("assignment_id", "env_id", "episode_id"))
            and not str(payload.get("event_id") or "").strip()
        ):
            raise HTTPException(status_code=422, detail="episode_end requires event_id")
        try:
            result = await asyncio.to_thread(
                handler.release_session,
                client_session_id=str(identity_source.get("client_session_id") or ""),
                episode_id=str(identity_source.get("episode_id") or ""),
                assignment_id=str(identity_source.get("assignment_id") or ""),
                env_id=str(identity_source.get("env_id") or ""),
                event_id=str(payload.get("event_id") or ""),
                termination_kind=str(payload.get("termination_kind") or "episode_end"),
                last_primitive_result=payload.get("last_primitive_result"),
                task_success=payload.get("task_success"),
            )
        except ManipulationSessionConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return result

    async def policy_context(request: Request) -> dict[str, Any]:
        try:
            payload = json_numpy.loads((await request.body()).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("policy context must be an object")
            return await asyncio.to_thread(handler.policy_context, payload)
        except ManipulationSessionConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    async def act(request: Request) -> dict[str, Any]:
        cancel_event = threading.Event()
        worker = None
        try:
            body = await request.body()
            with span("http.json_decode"):
                payload = json_numpy.loads(body.decode("utf-8"))
            if not isinstance(payload, dict):
                raise TypeError("Canonical policy request must be a mapping")
            with span("http.payload_hash"):
                payload_hash = policy_payload_digest(payload)
            worker = asyncio.create_task(
                asyncio.to_thread(
                    handler.infer,
                    payload,
                    payload_hash=payload_hash,
                    cancel_event=cancel_event,
                )
            )
            while True:
                done, _ = await asyncio.wait((worker,), timeout=0.1)
                if done:
                    return worker.result()
                if await request.is_disconnected():
                    handler.cancel_request(cancel_event)
                    worker.add_done_callback(_consume_background_result)
                    raise HTTPException(status_code=499, detail="manipulation client disconnected")
        except asyncio.CancelledError:
            handler.cancel_request(cancel_event)
            if worker is not None:
                worker.add_done_callback(_consume_background_result)
            raise
        except ManipulationRequestCancelled as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ManipulationSessionConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (ResponsesTransientError, TimeoutError) as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc
        except ResponsesRequestError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return create_policy_app(
        status=status,
        reset=reset,
        act=act,
        episode_end=episode_end,
        policy_context=policy_context,
        close=handler.close,
    )


def run_manipulation_policy_server(config: ManipulationServerConfig | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    resolved = config or ManipulationServerConfig.from_env()
    runtime = load_inference_runtime(
        resolved.runtime_path,
        compute_precision=resolved.compute_precision,
        compile_mode=resolved.compile_mode,
    )
    handler = ManipulationPolicyHandler(
        resolved.checkpoint,
        runtime=runtime,
        num_inference_steps=resolved.num_inference_steps,
        seed=resolved.seed,
        debug_dir=resolved.debug_dir,
        visual_memory_history_override=resolved.visual_memory_history_override,
        high_policy_config=resolved.high_policy,
    )
    logger.info(
        "Starting canonical manipulation policy server: model_family=%s precision=%s",
        handler.metadata.get("model_family"),
        runtime.as_dict(),
    )
    run_policy_service(
        create_manipulation_policy_app(handler),
        host=resolved.host,
        port=resolved.port,
    )


__all__ = [
    "ManipulationPolicyHandler",
    "ManipulationRequestCancelled",
    "ManipulationSessionConflict",
    "create_manipulation_policy_app",
    "run_manipulation_policy_server",
]

from __future__ import annotations

import math
from typing import Any

import numpy as np


ACTION_CHUNKING_MODES = ("auto", "sync", "rtc")
RTC_STRATEGY_AUTO = "auto"
RTC_STRATEGY_TRAINED_PREFIX = "trained_prefix"
RTC_STRATEGY_TRAINING_FREE = "training_free"
RTC_STRATEGIES = (
    RTC_STRATEGY_AUTO,
    RTC_STRATEGY_TRAINED_PREFIX,
    RTC_STRATEGY_TRAINING_FREE,
)
RTC_STRATEGY_CLI_CHOICES = (
    RTC_STRATEGY_AUTO,
    "trained-prefix",
    "training-free",
)
_DEFAULT_TRAINING_FREE_PREFIX_STEPS = 5


def normalize_action_chunking_mode(value: str | None) -> str:
    mode = str(value or "auto").strip().lower()
    if mode not in ACTION_CHUNKING_MODES:
        raise ValueError(
            "action chunking mode must be one of "
            f"{', '.join(ACTION_CHUNKING_MODES)}, got {value!r}"
        )
    return mode


def normalize_rtc_strategy(value: str | None) -> str:
    strategy = str(value or RTC_STRATEGY_AUTO).strip().lower().replace("-", "_")
    if strategy not in RTC_STRATEGIES:
        choices = ", ".join(choice.replace("_", "-") for choice in RTC_STRATEGIES)
        raise ValueError(f"rtc strategy must be one of {choices}, got {value!r}")
    return strategy


def _trained_delay(runtime_status: dict[str, Any]) -> int:
    try:
        return int(runtime_status.get("rtc_training_max_delay_steps", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _positive_int_or_none(value: Any, name: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return parsed


def _advertised_action_chunking_modes(runtime_status: dict[str, Any]) -> set[str]:
    advertised_modes = runtime_status.get("action_chunking_modes", ())
    if not isinstance(advertised_modes, (list, tuple, set)):
        return set()
    return {str(item).strip().lower() for item in advertised_modes}


def _advertised_rtc_strategies(runtime_status: dict[str, Any]) -> set[str]:
    raw = runtime_status.get("rtc_strategies")
    if isinstance(raw, (list, tuple, set)):
        strategies = set()
        for item in raw:
            try:
                strategies.add(normalize_rtc_strategy(str(item)))
            except ValueError:
                continue
        return strategies
    if (
        "rtc" in _advertised_action_chunking_modes(runtime_status)
        and _trained_delay(runtime_status) > 0
    ):
        return {RTC_STRATEGY_TRAINED_PREFIX}
    return set()


def supported_rtc_strategies(
    *,
    action_prefix_conditioning: bool,
    action_prefix_guidance: bool = False,
    trained_delay: int = 0,
) -> list[str]:
    """Advertise available RTC strategies from explicit capabilities."""

    strategies: list[str] = []
    if action_prefix_conditioning and int(trained_delay) > 0:
        strategies.append(RTC_STRATEGY_TRAINED_PREFIX)
    if action_prefix_guidance:
        strategies.append(RTC_STRATEGY_TRAINING_FREE)
    return strategies


def supported_action_chunking_modes(
    *,
    action_prefix_conditioning: bool,
    action_prefix_guidance: bool = False,
    trained_delay: int | None = None,
) -> list[str]:
    """Advertise modes from one handler capability, independent of task identity."""

    if trained_delay is not None:
        has_rtc = bool(
            supported_rtc_strategies(
                action_prefix_conditioning=action_prefix_conditioning,
                action_prefix_guidance=action_prefix_guidance,
                trained_delay=int(trained_delay),
            )
        )
    else:
        has_rtc = action_prefix_conditioning or action_prefix_guidance
    return list(
        ACTION_CHUNKING_MODES
        if has_rtc
        else ACTION_CHUNKING_MODES[:2]
    )


def model_supports_action_prefix_conditioning(model: Any) -> bool:
    """Resolve a loaded model's structural prefix capability without family checks."""

    declared = getattr(model, "supports_policy_action_prefix_conditioning", None)
    if declared is not None:
        return bool(declared() if callable(declared) else declared)
    return callable(getattr(model, "encode_policy_action_prefix", None))


def model_supports_action_prefix_guidance(model: Any) -> bool:
    """Resolve a loaded model's structural training-free prefix capability."""

    declared = getattr(model, "supports_policy_action_prefix_guidance", None)
    return bool(declared() if callable(declared) else declared)


def _strategy_supported(strategy: str, runtime_status: dict[str, Any]) -> bool:
    advertised = _advertised_rtc_strategies(runtime_status)
    if strategy == RTC_STRATEGY_TRAINED_PREFIX:
        return strategy in advertised and _trained_delay(runtime_status) > 0
    if strategy == RTC_STRATEGY_TRAINING_FREE:
        return strategy in advertised
    raise ValueError(f"unsupported resolved RTC strategy {strategy!r}")


def resolve_rtc_strategy(
    value: str | None,
    runtime_status: dict[str, Any],
    *,
    action_chunking: str = "rtc",
) -> str | None:
    """Resolve how an RTC prefix should be consumed by the policy model."""

    mode = normalize_action_chunking_mode(action_chunking)
    strategy = normalize_rtc_strategy(value)
    if mode == "sync":
        if strategy != RTC_STRATEGY_AUTO:
            raise ValueError("rtc-strategy requires action-chunking=auto or rtc")
        return None

    if strategy == RTC_STRATEGY_AUTO:
        if _strategy_supported(RTC_STRATEGY_TRAINED_PREFIX, runtime_status):
            return RTC_STRATEGY_TRAINED_PREFIX
        if _strategy_supported(RTC_STRATEGY_TRAINING_FREE, runtime_status):
            return RTC_STRATEGY_TRAINING_FREE
        if mode == "auto":
            return None
        raise ValueError(
            "action-chunking=rtc requires either a trained-prefix RTC checkpoint "
            "or a model that advertises training-free RTC guidance"
        )

    if strategy == RTC_STRATEGY_TRAINED_PREFIX:
        if _strategy_supported(strategy, runtime_status):
            return strategy
        if mode == "auto":
            return None
        if _trained_delay(runtime_status) <= 0:
            raise ValueError(
                "rtc-strategy=trained-prefix requires a checkpoint trained with "
                "rtc_training_max_delay_steps > 0"
            )
        raise ValueError(
            "rtc-strategy=trained-prefix requires a policy handler that advertises "
            "trained_prefix RTC support"
        )

    if strategy == RTC_STRATEGY_TRAINING_FREE:
        if _strategy_supported(strategy, runtime_status):
            return strategy
        if mode == "auto":
            return None
        raise ValueError(
            "rtc-strategy=training-free requires a policy handler/model that advertises "
            "training_free RTC guidance"
        )
    raise ValueError(f"unsupported RTC strategy {strategy!r}")


def resolve_action_chunking_mode(
    value: str | None,
    runtime_status: dict[str, Any],
    *,
    rtc_strategy: str | None = None,
) -> str:
    mode = normalize_action_chunking_mode(value)
    strategy = normalize_rtc_strategy(rtc_strategy)
    if mode == "sync":
        if strategy != RTC_STRATEGY_AUTO:
            raise ValueError("rtc-strategy requires action-chunking=auto or rtc")
        return mode
    resolved_strategy = resolve_rtc_strategy(
        strategy,
        runtime_status,
        action_chunking=mode,
    )
    supported = resolved_strategy is not None
    if mode == "auto":
        return "rtc" if supported else "sync"
    return "rtc"


def rtc_strategy_max_prefix_steps(
    strategy: str,
    runtime_status: dict[str, Any],
    *,
    action_horizon: int,
    requested_max_prefix_steps: int | None = None,
) -> int:
    """Return the strategy-specific deployment prefix cap."""

    resolved = normalize_rtc_strategy(strategy)
    if resolved == RTC_STRATEGY_AUTO:
        resolved = (
            resolve_rtc_strategy(resolved, runtime_status)
            or RTC_STRATEGY_TRAINED_PREFIX
        )
    if requested_max_prefix_steps is not None:
        requested = _positive_int_or_none(
            requested_max_prefix_steps,
            "rtc_max_prefix_steps",
        )
    else:
        requested = 0
    if resolved == RTC_STRATEGY_TRAINED_PREFIX:
        limit = _trained_delay(runtime_status)
        if requested:
            limit = min(limit, requested)
    elif resolved == RTC_STRATEGY_TRAINING_FREE:
        raw_default = runtime_status.get(
            "rtc_training_free_default_prefix_steps",
            _DEFAULT_TRAINING_FREE_PREFIX_STEPS,
        )
        try:
            limit = int(raw_default)
        except (TypeError, ValueError):
            limit = _DEFAULT_TRAINING_FREE_PREFIX_STEPS
        if requested:
            limit = requested
    else:
        raise ValueError(f"unsupported RTC strategy {resolved!r}")
    return max(0, min(int(limit), int(action_horizon) - 1))


def resolve_action_prefix_request(
    observation: dict[str, Any],
    runtime_status: dict[str, Any],
) -> tuple[str, str | None, np.ndarray | None]:
    """Resolve RTC mode, strategy, and one canonical physical action prefix."""

    mode = resolve_action_chunking_mode(
        observation.get("action_chunking", "sync"),
        runtime_status,
        rtc_strategy=observation.get("rtc_strategy", RTC_STRATEGY_AUTO),
    )
    if mode != "rtc":
        return mode, None, None
    strategy = resolve_rtc_strategy(
        observation.get("rtc_strategy", RTC_STRATEGY_AUTO),
        runtime_status,
        action_chunking=mode,
    )
    if strategy is None:
        raise ValueError("action_chunking=rtc did not resolve an RTC strategy")
    client_capabilities = observation.get("client_capabilities")
    if not isinstance(client_capabilities, dict) or not bool(
        client_capabilities.get("temporal_action_chunks", False)
    ):
        raise ValueError(
            "action_chunking=rtc requires client_capabilities.temporal_action_chunks=true"
        )
    raw_prefix = observation.get("rtc_action_prefix")
    if raw_prefix is None:
        return mode, strategy, None
    prefix = np.asarray(raw_prefix, dtype=np.float32)
    max_prefix = rtc_strategy_max_prefix_steps(
        strategy,
        runtime_status,
        action_horizon=int(
            runtime_status.get("policy_action_horizon", prefix.shape[0] + 1)
        ),
        requested_max_prefix_steps=(
            _positive_int_or_none(
                observation["rtc_max_prefix_steps"],
                "rtc_max_prefix_steps",
            )
            if observation.get("rtc_max_prefix_steps") is not None
            else None
        ),
    )
    if (
        prefix.ndim != 2
        or not 1 <= prefix.shape[0] <= max_prefix
        or not np.all(np.isfinite(prefix))
    ):
        raise ValueError(
            "rtc_action_prefix must be a finite non-empty [prefix, action_dim] array "
            f"with prefix <= {max_prefix}, got {prefix.shape}"
        )
    return mode, strategy, np.ascontiguousarray(prefix)


def resolve_action_prefix_conditioning(
    observation: dict[str, Any],
    runtime_status: dict[str, Any],
) -> tuple[str, np.ndarray | None]:
    """Backward-compatible wrapper returning only mode and prefix."""

    mode, _, prefix = resolve_action_prefix_request(observation, runtime_status)
    return mode, prefix


def resolve_rtc_overlap_window(
    *,
    action_horizon: int,
    execute_horizon: int,
    trained_delay: int | None = None,
    max_prefix_steps: int | None = None,
) -> tuple[int, int]:
    """Return the temporal overlap start/count while preserving a non-empty postfix."""

    horizon = int(action_horizon)
    execute = int(execute_horizon)
    delay = int(max_prefix_steps if max_prefix_steps is not None else trained_delay or 0)
    overlap = min(delay, execute - 1, horizon - execute)
    if horizon <= 0 or delay <= 0 or overlap <= 0:
        raise ValueError(
            "RTC requires a non-empty overlap and postfix within the returned chunk: "
            f"horizon={horizon}, execute={execute}, trained_delay={delay}"
        )
    return execute, overlap


def resolve_rtc_latency_delay(
    measured_ms: float,
    *,
    model_hz: float,
    max_prefix_steps: int,
) -> tuple[int, int]:
    """Convert measured policy latency to raw and executable RTC delay steps."""

    latency_ms = float(measured_ms)
    hz = float(model_hz)
    cap = int(max_prefix_steps)
    if not math.isfinite(latency_ms) or latency_ms < 0.0:
        raise ValueError(f"measured RTC latency must be finite and non-negative, got {measured_ms!r}")
    if not math.isfinite(hz) or hz <= 0.0:
        raise ValueError(f"RTC model_hz must be finite and positive, got {model_hz!r}")
    if cap < 0:
        raise ValueError(f"RTC max_prefix_steps must be non-negative, got {max_prefix_steps!r}")
    raw_steps = max(0, int(math.ceil(latency_ms * hz / 1000.0)))
    return raw_steps, min(raw_steps, cap)


def validate_rtc_response_horizons(
    *,
    prefix_length: int,
    execute_horizon: int,
    action_horizon: int,
) -> None:
    """Validate that a conditioned response leaves new actions to execute."""

    prefix = int(prefix_length)
    if prefix <= 0:
        return
    execute = int(execute_horizon)
    horizon = int(action_horizon)
    if not 0 < prefix < execute <= horizon - prefix:
        raise ValueError(
            "RTC horizons must satisfy 0 < prefix < execute <= action_horizon - prefix: "
            f"prefix={prefix}, execute={execute}, action_horizon={horizon}"
        )


__all__ = [
    "ACTION_CHUNKING_MODES",
    "RTC_STRATEGIES",
    "RTC_STRATEGY_AUTO",
    "RTC_STRATEGY_CLI_CHOICES",
    "RTC_STRATEGY_TRAINED_PREFIX",
    "RTC_STRATEGY_TRAINING_FREE",
    "normalize_action_chunking_mode",
    "normalize_rtc_strategy",
    "model_supports_action_prefix_conditioning",
    "model_supports_action_prefix_guidance",
    "resolve_action_prefix_conditioning",
    "resolve_action_prefix_request",
    "resolve_action_chunking_mode",
    "resolve_rtc_strategy",
    "resolve_rtc_overlap_window",
    "resolve_rtc_latency_delay",
    "rtc_strategy_max_prefix_steps",
    "supported_action_chunking_modes",
    "supported_rtc_strategies",
    "validate_rtc_response_horizons",
]

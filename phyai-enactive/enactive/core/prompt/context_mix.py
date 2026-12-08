from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class ContextModeSpec:
    sub_mode: int
    prompt_sub_mode: int
    has_cot_label: bool
    has_future_tokens: bool
    generator_sees_labels: bool = False
    infer_generate: bool = False
    action_loss_enabled: bool = True

    @property
    def gen_block_threshold(self) -> int:
        if not self.generator_sees_labels:
            return 1
        return 3 if self.has_future_tokens else 2


CONTEXT_MODE_SPECS = {
    "cot_only": ContextModeSpec(
        0,
        0,
        has_cot_label=True,
        has_future_tokens=False,
        infer_generate=True,
        action_loss_enabled=False,
    ),
    "cot_fut": ContextModeSpec(1, 1, has_cot_label=True, has_future_tokens=True, infer_generate=True),
    "fut_only": ContextModeSpec(2, 2, has_cot_label=False, has_future_tokens=True),
    "none": ContextModeSpec(3, 3, has_cot_label=False, has_future_tokens=False),
    "cot_only_gen": ContextModeSpec(
        4,
        0,
        has_cot_label=True,
        has_future_tokens=False,
        generator_sees_labels=True,
        infer_generate=True,
        action_loss_enabled=False,
    ),
    "cot_fut_gen": ContextModeSpec(
        5,
        1,
        has_cot_label=True,
        has_future_tokens=True,
        generator_sees_labels=True,
        infer_generate=True,
    ),
    "fut_only_gen": ContextModeSpec(
        6,
        2,
        has_cot_label=False,
        has_future_tokens=True,
        generator_sees_labels=True,
        infer_generate=True,
    ),
}

CONTEXT_SAMPLE_MODES = {name: spec.sub_mode for name, spec in CONTEXT_MODE_SPECS.items()}
CONTEXT_MODE_NAMES = {spec.sub_mode: name for name, spec in CONTEXT_MODE_SPECS.items()}

CONTEXT_INFERENCE_FLAGS = {
    name: dict(
        generator_prompt_only=not spec.generator_sees_labels,
        infer_generate=spec.infer_generate,
    )
    for name, spec in CONTEXT_MODE_SPECS.items()
}


def get_context_mode_spec(mode: str | int) -> ContextModeSpec:
    if isinstance(mode, str):
        key = mode.strip().lower()
    else:
        try:
            key = CONTEXT_MODE_NAMES[int(mode)]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Unsupported context sub-mode {mode!r}") from exc
    try:
        return CONTEXT_MODE_SPECS[key]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported context_mix mode {key!r}; choose from {list(CONTEXT_MODE_SPECS)}"
        ) from exc


def prompt_sub_mode_for_context_mode(mode: str | int) -> int:
    return get_context_mode_spec(mode).prompt_sub_mode


def prompt_sub_mode_for_inference(mode: str | int | None) -> int:
    if mode is None:
        return CONTEXT_MODE_SPECS["none"].prompt_sub_mode
    spec = get_context_mode_spec(mode)
    if spec.generator_sees_labels:
        return spec.prompt_sub_mode
    return CONTEXT_MODE_SPECS["none"].prompt_sub_mode


def parse_context_mix(context_mix) -> dict[str, float]:
    if context_mix is None or context_mix == "":
        return {}
    if isinstance(context_mix, Mapping):
        raw_items = context_mix.items()
    else:
        raw_items = []
        for part in str(context_mix).split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                raise ValueError(
                    "context_mix entries must use name=weight format, "
                    f"got {part!r}"
                )
            name, value = part.split("=", 1)
            raw_items.append((name.strip(), value.strip()))

    parsed: dict[str, float] = {}
    for name, value in raw_items:
        key = str(name).strip().lower()
        if key not in CONTEXT_SAMPLE_MODES:
            raise ValueError(
                f"Unsupported context_mix mode {key!r}; "
                f"choose from {list(CONTEXT_SAMPLE_MODES)}"
            )
        weight = float(value)
        if weight < 0.0:
            raise ValueError(f"context_mix weight must be non-negative, got {key}={weight}")
        if weight > 0.0:
            parsed[key] = weight
    if parsed and sum(parsed.values()) <= 0.0:
        raise ValueError("context_mix must contain at least one positive weight")
    return parsed


def build_context_mix_cumprobs(context_mix: dict[str, float]) -> list[tuple[float, str]]:
    total = sum(float(v) for v in context_mix.values())
    if total <= 0.0:
        return []
    cum = 0.0
    result = []
    for name, weight in context_mix.items():
        cum += float(weight) / total
        result.append((cum, name))
    result[-1] = (1.0, result[-1][1])
    return result


def context_mix_uses_only_none(context_mix) -> bool:
    parsed = parse_context_mix(context_mix or "")
    return set(parsed) == {"none"}


def context_mix_requires_cot_label(context_mix) -> bool:
    return any(get_context_mode_spec(mode).has_cot_label for mode in parse_context_mix(context_mix or ""))


def context_mix_requires_future_tokens(context_mix) -> bool:
    return any(get_context_mode_spec(mode).has_future_tokens for mode in parse_context_mix(context_mix or ""))


def context_mix_requires_generator_label_context(context_mix) -> bool:
    return any(get_context_mode_spec(mode).generator_sees_labels for mode in parse_context_mix(context_mix or ""))


def serialize_context_mix(context_mix) -> str:
    parsed = parse_context_mix(context_mix or "")
    return ",".join(f"{name}={float(weight)}" for name, weight in parsed.items())


def resolve_context_mix_for_inference(context_mix="none=1.0") -> tuple[str, int, bool, bool]:
    parsed = parse_context_mix(context_mix or "none=1.0")
    if not parsed:
        parsed = {"none": 1.0}
    if len(parsed) != 1:
        raise ValueError(
            "Inference/eval context_mix must contain exactly one positive mode, "
            f"got {parsed!r}. Use e.g. 'none=1.0' or 'cot_only=1.0'."
        )
    mode_name = next(iter(parsed))
    spec = get_context_mode_spec(mode_name)
    flags = CONTEXT_INFERENCE_FLAGS[mode_name]
    return (
        mode_name,
        spec.sub_mode,
        bool(flags["generator_prompt_only"]),
        bool(flags["infer_generate"]),
    )

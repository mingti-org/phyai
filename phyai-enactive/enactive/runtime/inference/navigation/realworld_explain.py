from __future__ import annotations

import json
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from transformers import BatchFeature



_FALSE = {"0", "false", "no", "off", "none", "disable", "disabled"}
_TRUE = {"1", "true", "yes", "on", "enable", "enabled", "full"}


@contextmanager
def _temporary_rng_state(rng_state: Mapping[str, Any] | None):
    if not rng_state:
        yield
        return
    cpu_now = torch.random.get_rng_state()
    cuda_now = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        cpu_state = rng_state.get("cpu")
        if torch.is_tensor(cpu_state):
            torch.random.set_rng_state(cpu_state.detach().cpu())
        cuda_state = rng_state.get("cuda")
        if cuda_state is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.detach().cpu() for s in cuda_state])
        yield
    finally:
        torch.random.set_rng_state(cpu_now)
        if cuda_now is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(cuda_now)


@dataclass(frozen=True)
class RealworldExplainConfig:
    enabled: bool
    every_n: int = 1
    save_replay: bool = True
    save_images: bool = True
    save_activations: bool = True
    save_attention: bool = True
    save_attention_weights: bool = True
    attention_layers: str = "last"
    denoise_steps: str = "0,last"
    save_gradient: bool = True
    save_und_embeds: bool = True
    max_tokens_json: int = 24000

    @classmethod
    def from_sim_config(cls, cfg) -> "RealworldExplainConfig":
        mode = str(getattr(cfg, "explain_mode", "0") or "0").strip().lower()
        if mode == "auto":
            enabled = False
        elif mode in _FALSE:
            enabled = False
        elif mode in _TRUE:
            enabled = True
        else:
            raise ValueError(f"Unsupported ENACTIVE_SIM_EXPLAIN={mode!r}; expected on/off/1/0/true/false/auto.")
        return cls(enabled=enabled)

    def should_capture(self, step_id: int | None, act_call_index: int | None) -> bool:
        if not self.enabled:
            return False
        idx = act_call_index if step_id is None else step_id
        try:
            return int(idx or 0) % self.every_n == 0
        except Exception:
            return True


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if torch.is_tensor(value):
        if value.numel() <= 256:
            return value.detach().cpu().float().tolist() if value.is_floating_point() else value.detach().cpu().tolist()
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "device": str(value.device),
        }
    if isinstance(value, Mapping):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return str(value)


def _to_cpu_tree(value: Any, *, include_large: bool = True) -> Any:
    if torch.is_tensor(value):
        if not include_large and value.numel() > 2_000_000:
            return {
                "_omitted_tensor": True,
                "shape": tuple(value.shape),
                "dtype": str(value.dtype),
                "device": str(value.device),
            }
        return value.detach().cpu()
    if isinstance(value, BatchFeature):
        return BatchFeature({k: _to_cpu_tree(v, include_large=include_large) for k, v in value.items()})
    if isinstance(value, Mapping):
        return {k: _to_cpu_tree(v, include_large=include_large) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_to_cpu_tree(v, include_large=include_large) for v in value)
    return value


def _tensor_shapes(value: Any) -> Any:
    if torch.is_tensor(value):
        return {"shape": list(value.shape), "dtype": str(value.dtype), "device": str(value.device)}
    if isinstance(value, BatchFeature):
        return {k: _tensor_shapes(v) for k, v in value.items()}
    if isinstance(value, Mapping):
        return {str(k): _tensor_shapes(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_tensor_shapes(v) for v in value]
    if value is None:
        return None
    return type(value).__name__


def _safe_stem(value: Any, default: str = "episode") -> str:
    text = str(value or "").strip()
    if not text:
        return default
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text[:120] or default


def explain_step_dir(
    debug_base_dir: Path, folder_name: str | None, step_id: int | None, act_call_index: int | None
) -> Path:
    idx = int(act_call_index if step_id is None else step_id or 0)
    base = Path(debug_base_dir)
    if folder_name:
        base = base / _safe_stem(folder_name)
    return base / "enactive_explain" / f"sample_{idx:06d}"


def _image_video_token_ids(processor) -> tuple[set[int], set[int]]:
    image_token_id = getattr(processor, "image_token_id", None)
    video_token_id = getattr(processor, "video_token_id", None)
    tokenizer = getattr(processor, "tokenizer", None)
    if image_token_id is None and tokenizer is not None:
        image_token_id = getattr(tokenizer, "image_token_id", None)
    if video_token_id is None and tokenizer is not None:
        video_token_id = getattr(tokenizer, "video_token_id", None)
    image_ids = {int(image_token_id)} if image_token_id is not None else {151655}
    video_ids = {int(video_token_id)} if video_token_id is not None else {151656}
    return image_ids, video_ids


def _special_id(tokenizer, token: str) -> int | None:
    try:
        value = tokenizer.convert_tokens_to_ids(token)
    except Exception:
        return None
    return int(value) if isinstance(value, int) and value >= 0 else None


def segment_input_ids(input_ids: torch.Tensor | None, processor, *, und_len: int | None = None) -> dict[int, str]:
    if input_ids is None:
        return {i: "unknown" for i in range(int(und_len or 0))}
    tokenizer = processor.tokenizer
    ids = input_ids[0].detach().cpu().tolist()
    hist_start_id = _special_id(tokenizer, "<|traj_history_start|>")
    hist_end_id = _special_id(tokenizer, "<|traj_history_end|>")
    cot_start_id = _special_id(tokenizer, "<|cot_start|>")
    cot_end_id = _special_id(tokenizer, "<|cot_end|>")
    image_ids, video_ids = _image_video_token_ids(processor)

    segments: dict[int, str] = {}
    in_hist = False
    in_cot = False
    for idx, tok_id in enumerate(ids):
        tok_id = int(tok_id)
        if tok_id in image_ids:
            segments[idx] = "image"
        elif tok_id in video_ids:
            segments[idx] = "video"
        elif hist_start_id is not None and tok_id == hist_start_id:
            in_hist = True
            segments[idx] = "hist_action"
        elif hist_end_id is not None and tok_id == hist_end_id:
            segments[idx] = "hist_action"
            in_hist = False
        elif cot_start_id is not None and tok_id == cot_start_id:
            in_cot = True
            segments[idx] = "cot"
        elif cot_end_id is not None and tok_id == cot_end_id:
            segments[idx] = "cot"
            in_cot = False
        elif in_hist:
            segments[idx] = "hist_action"
        elif in_cot:
            segments[idx] = "cot"
        else:
            segments[idx] = "text"
    if und_len is not None:
        for idx in range(len(ids), int(und_len)):
            segments[idx] = "geometry"
    return segments


def _token_json(
    input_ids: torch.Tensor | None, processor, segments: dict[int, str], max_tokens: int
) -> list[dict[str, Any]]:
    if input_ids is None or max_tokens == 0:
        return []
    tokenizer = processor.tokenizer
    ids = input_ids[0].detach().cpu().tolist()
    limit = min(len(ids), max_tokens) if max_tokens > 0 else len(ids)
    out = []
    for idx, tok_id in enumerate(ids[:limit]):
        tok_id = int(tok_id)
        try:
            token = tokenizer.convert_ids_to_tokens(tok_id)
        except Exception:
            token = ""
        try:
            text = tokenizer.decode([tok_id], skip_special_tokens=False)
        except Exception:
            text = token
        out.append(
            {
                "index": idx,
                "id": tok_id,
                "token": token,
                "text": text,
                "segment": segments.get(idx, "unknown"),
            }
        )
    return out


def _segment_counts(segments: Mapping[int, str], n: int | None = None) -> dict[str, int]:
    counts: dict[str, int] = {}
    for idx, seg in segments.items():
        if n is not None and idx >= n:
            continue
        counts[seg] = counts.get(seg, 0) + 1
    return counts


def _segment_percent(
    values: np.ndarray, segments: Mapping[int, str], *, include_self_ratio: float | None = None
) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    sums: dict[str, float] = {}
    for idx, value in enumerate(arr):
        seg = segments.get(idx, "unknown")
        sums[seg] = sums.get(seg, 0.0) + max(0.0, float(value))
    total = sum(sums.values())
    out = {k: (v / total * 100.0 if total > 0 else 0.0) for k, v in sorted(sums.items())}
    if include_self_ratio is not None:
        out["generator_self"] = float(include_self_ratio) * 100.0
    return out


def _collect_text_words(
    input_ids: torch.Tensor | None, segments: Mapping[int, str], values: np.ndarray, processor
) -> list[dict[str, Any]]:
    if input_ids is None:
        return []
    tokenizer = processor.tokenizer
    ids = input_ids[0].detach().cpu().tolist()
    visual_positions = [idx for idx, seg in segments.items() if seg in {"image", "video"}]
    last_visual = max(visual_positions) if visual_positions else -1
    skip_ids = {
        tid
        for tid in (
            _special_id(tokenizer, "<|im_start|>"),
            _special_id(tokenizer, "<|im_end|>"),
            _special_id(tokenizer, "<|endoftext|>"),
            _special_id(tokenizer, "<|vision_start|>"),
            _special_id(tokenizer, "<|vision_end|>"),
            _special_id(tokenizer, "<|traj_history_start|>"),
            _special_id(tokenizer, "<|traj_history_end|>"),
            _special_id(tokenizer, "<|cot_start|>"),
            _special_id(tokenizer, "<|cot_end|>"),
        )
        if tid is not None
    }
    skip_words = {"system", "user", "assistant"}
    special_prefixes = ("<|", "<nav_bpe_", "<reason>", "</reason>", "<answer>", "</answer>")
    arr = np.asarray(values, dtype=np.float64).reshape(-1)

    words = []
    current = ""
    current_values = []
    current_positions = []
    for idx, tok_id in enumerate(ids):
        if idx <= last_visual or segments.get(idx) != "text" or int(tok_id) in skip_ids:
            continue
        try:
            tok = tokenizer.decode([int(tok_id)], skip_special_tokens=False)
        except Exception:
            tok = str(tok_id)
        stripped = tok.strip()
        if not stripped or stripped in skip_words or any(stripped.startswith(p) for p in special_prefixes):
            continue
        value = float(arr[idx]) if idx < len(arr) else 0.0
        starts_word = tok.startswith(" ") or tok.startswith("\n") or not current
        if starts_word and current:
            words.append(
                {
                    "word": current,
                    "value": float(max(current_values)) if current_values else 0.0,
                    "value_mean": float(np.mean(current_values)) if current_values else 0.0,
                    "orig_positions": list(current_positions),
                    "shifted_positions": list(current_positions),
                }
            )
            current = tok.lstrip()
            current_values = [value]
            current_positions = [idx]
        else:
            current += tok.lstrip() if not current else tok
            current_values.append(value)
            current_positions.append(idx)
    if current:
        words.append(
            {
                "word": current,
                "value": float(max(current_values)) if current_values else 0.0,
                "value_mean": float(np.mean(current_values)) if current_values else 0.0,
                "orig_positions": list(current_positions),
                "shifted_positions": list(current_positions),
            }
        )
    total = sum(max(0.0, float(w["value"])) for w in words)
    for idx, word in enumerate(words):
        word["index"] = idx
        word["fraction"] = float(max(0.0, float(word["value"])) / total) if total > 0 else 0.0
    return [w for w in words if str(w.get("word", "")).strip()]


def _resolve_flow_model(model):
    generator = getattr(model, "generator", None)
    flow_model = getattr(generator, "flow_model", None)
    if flow_model is not None:
        return flow_model
    if hasattr(generator, "_run_inference_denoising"):
        return generator
    return None


def _resolve_layers(flow_model, spec: str) -> list[int]:
    decoder = flow_model._decoder()
    n_layers = len(decoder.layers(flow_model.generator_model))
    if n_layers <= 0:
        raise RuntimeError("generator attention requires at least one decoder layer")
    spec = (spec or "last").strip().lower()
    if spec in {"last", "-1"}:
        return [n_layers - 1]
    if spec.startswith("last"):
        suffix = spec[4:].strip("_:-, ")
        count = int(suffix) if suffix else 1
        return list(range(max(0, n_layers - count), n_layers))
    if spec in {"all", "*"}:
        return list(range(n_layers))
    layers = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        idx = int(part)
        if idx < 0:
            idx = n_layers + idx
        if 0 <= idx < n_layers:
            layers.append(idx)
    return sorted(set(layers))


def _resolve_denoise_steps(spec: str, num_inference_steps: int) -> list[int]:
    last = int(num_inference_steps) - 1
    if last < 0:
        raise ValueError("num_inference_steps must be positive")
    spec = (spec or "0,last").strip().lower()
    if spec in {"all", "*"}:
        return list(range(last + 1))
    steps = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if part == "last":
            steps.append(last)
        else:
            steps.append(int(part))
    return sorted({s for s in steps if 0 <= s <= last})


def _copy_context_for_grad(und_context: BatchFeature) -> BatchFeature:
    out = {}
    for key, value in und_context.items():
        if torch.is_tensor(value):
            out[key] = value.detach()
        elif isinstance(value, list):
            out[key] = [v.detach() if torch.is_tensor(v) else v for v in value]
        else:
            out[key] = value
    return BatchFeature(out)


def compute_gradient_saliency(
    flow_model,
    und_context: BatchFeature,
    state: torch.Tensor,
    *,
    num_inference_steps: int,
    action_dim: int,
    cfg_scale: float | None = None,
    seed: int | None = 42,
    initial_noise: torch.Tensor | None = None,
    generator_memory_context_factory=None,
    action_mask: torch.Tensor | None = None,
) -> tuple[np.ndarray, torch.Tensor]:
    _validate_memory_replay(flow_model, generator_memory_context_factory)
    prev_grad_state = [(p, p.requires_grad) for p in flow_model.parameters()]
    for param, _ in prev_grad_state:
        param.requires_grad_(False)
    try:
        ctx = _copy_context_for_grad(und_context)
        embeds = und_context["inputs_embeds"].detach().clone().requires_grad_(True)
        ctx["inputs_embeds"] = embeds
        with torch.enable_grad():
            if seed is not None:
                torch.manual_seed(seed)
            result = flow_model._run_inference_denoising(
                und_context=ctx,
                state=state,
                num_inference_steps=num_inference_steps,
                cfg_scale=cfg_scale,
                initial_noise=initial_noise,
                action_mask=action_mask,
                generator_memory_context_factory=generator_memory_context_factory,
            )
            actions = result["action_pred"]
            loss = actions[..., :action_dim].float().norm()
            gradient = (
                torch.autograd.grad(loss, embeds, allow_unused=True)[0]
                if loss.requires_grad else None
            )
        # A constant action prediction has zero sensitivity to the observation.
        if gradient is None:
            gradient = torch.zeros_like(embeds)
        saliency = gradient[0].float().norm(dim=-1).detach().cpu().numpy()
        return saliency, actions.detach().cpu()
    finally:
        for param, requires_grad in prev_grad_state:
            param.requires_grad_(requires_grad)


def _validate_memory_replay(flow_model, factory):
    if getattr(flow_model, "generator_memory", None) is not None:
        if factory is None:
            raise ValueError("Stateful analysis requires the original in-memory policy state; a snapshot cannot reconstruct it")



def policy_memory_replay_factory(model, policy_state, *, action_dim: int, memory_bypass: bool = False):
    """Use explicit pre-action memory, never a candidate or a persisted tensor."""
    return model.analysis_memory_context_factory(policy_state, action_dim=action_dim, memory_bypass=memory_bypass)



def extract_generator_attention(
    flow_model,
    und_context: BatchFeature,
    state: torch.Tensor,
    *,
    num_inference_steps: int,
    layers: list[int],
    denoise_steps: list[int],
    cfg_scale: float | None = None,
    initial_noise: torch.Tensor | None = None,
    action_mask: torch.Tensor | None = None,
    generator_memory_context_factory=None,
) -> dict[str, Any]:
    """Capture one pass of the production denoising loop without committing memory."""
    _validate_memory_replay(flow_model, generator_memory_context_factory)
    result = flow_model._run_inference_denoising(
        und_context=und_context, state=state, num_inference_steps=num_inference_steps,
        cfg_scale=cfg_scale, initial_noise=initial_noise, action_mask=action_mask,
        generator_memory_context_factory=generator_memory_context_factory,
        attention_capture_layers=set(layers), attention_capture_steps=set(denoise_steps),
    )
    return {**result["attention_capture"], "action_pred": result["action_pred"].detach().cpu()}


def _save_images(out_dir: Path, pil_videos: list[Any]) -> None:
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for idx, image in enumerate(pil_videos or []):
        try:
            image.convert("RGB").save(frames_dir / f"understander_{idx:02d}.jpg", quality=92)
        except Exception:
            continue


def _save_activation_stats(
    out_dir: Path, und_context: BatchFeature, result: Mapping[str, Any], *, save_und_embeds: bool
) -> dict[str, Any]:
    stats: dict[str, Any] = {}
    embeds = und_context.get("inputs_embeds") if isinstance(und_context, Mapping) else None
    if torch.is_tensor(embeds):
        embeds_f = embeds.detach().float()
        token_l2 = embeds_f.norm(dim=-1).cpu().numpy()
        token_mean = embeds_f.mean(dim=-1).cpu().numpy()
        token_std = embeds_f.std(dim=-1).cpu().numpy()
        np.savez_compressed(
            out_dir / "understander_activation_stats.npz",
            token_l2=token_l2,
            token_mean=token_mean,
            token_std=token_std,
        )
        stats["inputs_embeds"] = {
            "shape": list(embeds.shape),
            "dtype": str(embeds.dtype),
            "token_l2_min": float(token_l2.min()) if token_l2.size else 0.0,
            "token_l2_max": float(token_l2.max()) if token_l2.size else 0.0,
            "token_l2_mean": float(token_l2.mean()) if token_l2.size else 0.0,
        }
        if save_und_embeds:
            torch.save(embeds.detach().cpu(), out_dir / "understander_inputs_embeds.pt")
    for key in ("und_pad_mask", "position_ids", "visual_pos_masks"):
        value = und_context.get(key) if isinstance(und_context, Mapping) else None
        if torch.is_tensor(value):
            stats[key] = {"shape": list(value.shape), "dtype": str(value.dtype)}
            if value.numel() <= 2_000_000:
                torch.save(value.detach().cpu(), out_dir / f"{key}.pt")
    for key in ("action_pred", "action_pred_full", "discrete_action_logits", "discrete_action_pred"):
        value = result.get(key)
        if torch.is_tensor(value):
            torch.save(value.detach().cpu(), out_dir / f"{key}.pt")
            stats[key] = {"shape": list(value.shape), "dtype": str(value.dtype)}
    return stats


def dump_realworld_explain_step(
    *,
    model,
    processor,
    config: RealworldExplainConfig,
    debug_base_dir: Path,
    folder_name: str | None,
    sim_obs,
    step_id: int | None,
    act_call_index: int | None,
    num_inference_steps: int,
    action_dim: int,
    result: Mapping[str, Any],
    vlm_inputs: Mapping[str, Any],
    visual_memory_inputs: Mapping[str, Any],
    action_input: BatchFeature,
    past_actions_t: torch.Tensor | None,
    hist_abs_path: torch.Tensor | np.ndarray | None,
    hist_token_text: str,
    vm_pose_delta_t: torch.Tensor | None,
    vm_frame_gaps_t: torch.Tensor | None,
    geometry_token_spans: torch.Tensor | None,
    generator_images: torch.Tensor | None,
    pil_videos: list[Any],
    formatted_prompt: str,
    prompt_payload: Mapping[str, Any],
    decision_payload: Mapping[str, Any],
    initial_noise: torch.Tensor | None = None,
    rng_state_before_action: Mapping[str, Any] | None = None,
    generator_memory_context_factory=None,
    logger,
) -> Path | None:
    if not config.enabled or "_enactive_intermediates" not in result:
        return None
    out_dir = explain_step_dir(debug_base_dir, folder_name, step_id, act_call_index)
    out_dir.mkdir(parents=True, exist_ok=True)

    intermediates = result.get("_enactive_intermediates") or {}
    und_context = intermediates.get("understander_condition")
    if isinstance(und_context, dict) and not isinstance(und_context, BatchFeature):
        und_context = BatchFeature(und_context)
    action_context_input_ids = intermediates.get("action_context_input_ids")
    if action_context_input_ids is None:
        action_context_input_ids = vlm_inputs.get("input_ids")
    und_len = None
    if isinstance(und_context, Mapping) and torch.is_tensor(und_context.get("inputs_embeds")):
        und_len = int(und_context["inputs_embeds"].shape[1])
    segments = segment_input_ids(action_context_input_ids, processor, und_len=und_len)
    token_count_n = int(
        und_len or (action_context_input_ids.shape[1] if torch.is_tensor(action_context_input_ids) else 0)
    )

    prompt_text = formatted_prompt or ""
    (out_dir / "enactive_formatted_prompt.txt").write_text(prompt_text, encoding="utf-8")
    (out_dir / "tokens.json").write_text(
        json.dumps(
            {
                "input_ids_shape": _tensor_shapes(action_context_input_ids),
                "und_len": und_len,
                "segment_counts": _segment_counts(segments, token_count_n),
                "tokens": _token_json(action_context_input_ids, processor, segments, config.max_tokens_json),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "visual_token_grids.json").write_text(
        json.dumps(
            {
                "image_grid_thw": json_safe(vlm_inputs.get("image_grid_thw")),
                "video_grid_thw": json_safe(vlm_inputs.get("video_grid_thw")),
                "visual_memory_video_grid_thw": json_safe(
                    visual_memory_inputs.get("video_grid_thw")
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    if config.save_images:
        _save_images(out_dir, pil_videos)

    activation_stats = {}
    if config.save_activations and isinstance(und_context, Mapping):
        activation_stats = _save_activation_stats(
            out_dir,
            und_context,
            result,
            save_und_embeds=config.save_und_embeds,
        )

    if config.save_replay:
        replay = {
            "vlm_inputs": _to_cpu_tree(vlm_inputs),
            "visual_memory_inputs": _to_cpu_tree(visual_memory_inputs),
            "action_input": _to_cpu_tree(action_input),
            "raw_model_inputs": _to_cpu_tree((intermediates or {}).get("raw_inputs", {}), include_large=False),
            "action_context_input_ids": _to_cpu_tree(action_context_input_ids),
            "action_context_attention_mask": _to_cpu_tree(intermediates.get("action_context_attention_mask")),
            "past_actions": _to_cpu_tree(past_actions_t),
            "hist_abs_path": _to_cpu_tree(hist_abs_path),
            "vm_pose_delta": _to_cpu_tree(vm_pose_delta_t),
            "vm_frame_gaps": _to_cpu_tree(vm_frame_gaps_t),
            "geometry_token_spans": _to_cpu_tree(geometry_token_spans),
            "initial_noise": _to_cpu_tree(initial_noise),
            "generator_images_shape": _tensor_shapes(generator_images),
            "rng_state_before_action": _to_cpu_tree(rng_state_before_action),
        }
        torch.save(replay, out_dir / "replay_inputs.pt")

    token_importance_payload: dict[str, Any] = {
        "sample_id": int(act_call_index if step_id is None else step_id or 0),
        "step_id": None if step_id is None else int(step_id),
        "act_call_index": None if act_call_index is None else int(act_call_index),
        "instruction": str(prompt_payload.get("instruction", "")),
        "original_instruction": str(prompt_payload.get("original_instruction", "")),
        "summary_context": str(prompt_payload.get("summary_context", "")),
        "state_context": str(prompt_payload.get("state_prompt_context", "")),
        "hist_shift": 0,
        "trajectory_metrics": {},
        "segment_summary": {},
        "text": {
            "gradient_saliency": [],
            "attention_layers": {},
        },
    }

    attention_summary: dict[str, Any] = {}
    flow_model = _resolve_flow_model(model)
    state = action_input.get("state") if isinstance(action_input, Mapping) else None
    if (
        config.save_attention
        and flow_model is not None
        and isinstance(und_context, Mapping)
        and torch.is_tensor(und_context.get("inputs_embeds"))
        and torch.is_tensor(state)
    ):
        try:
            layers = _resolve_layers(flow_model, config.attention_layers)
            denoise_steps = _resolve_denoise_steps(config.denoise_steps, num_inference_steps)
            attention_summary["resolved_layers"] = layers
            attention_summary["resolved_denoise_steps"] = denoise_steps
            with torch.no_grad(), _temporary_rng_state(rng_state_before_action):
                attn_results = extract_generator_attention(
                    flow_model,
                    und_context,
                    state,
                    num_inference_steps=num_inference_steps,
                    layers=layers,
                    denoise_steps=denoise_steps,
                    initial_noise=initial_noise,
                    generator_memory_context_factory=generator_memory_context_factory,
                    action_mask=action_input.get("action_mask"),
                )
            attention_summary["captured_denoise_steps"] = sorted(
                key for key in attn_results if key != "action_pred"
            )
            if config.save_attention_weights:
                torch.save(attn_results, out_dir / "generator_attention_weights.pt")
            attention_action = attn_results.get("action_pred")
            reference_action = result.get("action_pred")
            if torch.is_tensor(attention_action) and torch.is_tensor(reference_action):
                compared_dim = min(
                    int(action_dim),
                    int(attention_action.shape[-1]),
                    int(reference_action.shape[-1]),
                )
                attention_summary["action_replay_max_abs_error"] = float(
                    (
                        attention_action[..., :compared_dim].float().cpu()
                        - reference_action[..., :compared_dim].detach().float().cpu()
                    )
                    .abs()
                    .max()
                    .item()
                )
            per_token_values = []
            self_ratios = []
            for step_key, step_data in attn_results.items():
                if step_key == "action_pred":
                    continue
                step_summary: dict[str, Any] = {
                    "time": step_data.get("time"),
                    "und_len": step_data.get("und_len"),
                    "gen_len": step_data.get("gen_len"),
                    "action_start": step_data.get("action_start"),
                    "query_population": step_data.get("query_population"),
                    "layers": {},
                }
                for layer_idx, weights in (step_data.get("weights") or {}).items():
                    und_len_i = int(step_data.get("und_len") or 0)
                    avg_all = weights.float().mean(dim=(0, 1, 2)).numpy()
                    cross = avg_all[:und_len_i]
                    self_mass = float(avg_all[und_len_i:].sum())
                    cross_mass = float(cross.sum())
                    self_ratio = self_mass / (self_mass + cross_mass) if self_mass + cross_mass > 0 else 0.0
                    seg_pct = _segment_percent(cross, segments, include_self_ratio=self_ratio)
                    step_summary["layers"][str(layer_idx)] = {
                        "segment_percent": seg_pct,
                        "self_ratio": self_ratio,
                        "cross_mass": cross_mass,
                    }
                    token_importance_payload["segment_summary"][f"attention_step_{step_key}_layer_{layer_idx}"] = (
                        seg_pct
                    )
                    token_importance_payload["text"]["attention_layers"][f"{step_key}:{layer_idx}"] = (
                        _collect_text_words(
                            action_context_input_ids,
                            segments,
                            cross,
                            processor,
                        )
                    )
                    per_token_values.append(cross)
                    self_ratios.append(self_ratio)
                attention_summary[str(step_key)] = step_summary
            if per_token_values:
                min_len = min(len(v) for v in per_token_values)
                avg_attn = np.mean([v[:min_len] for v in per_token_values], axis=0)
                avg_self = float(np.mean(self_ratios)) if self_ratios else 0.0
                avg_seg = _segment_percent(avg_attn, segments, include_self_ratio=avg_self)
                token_importance_payload["segment_summary"]["attention_average"] = avg_seg
                token_importance_payload["text"]["attention_average"] = _collect_text_words(
                    action_context_input_ids,
                    segments,
                    avg_attn,
                    processor,
                )
                np.save(out_dir / "attention_average_per_token.npy", avg_attn)
            else:
                raise RuntimeError(
                    "generator attention extraction produced no per-token values; "
                    f"layers={layers}, denoise_steps={denoise_steps}, "
                    f"captured={attention_summary['captured_denoise_steps']}"
                )
        except Exception as exc:
            attention_summary["error"] = repr(exc)
            if logger is not None:
                logger.warning("Realworld explain attention dump failed: %s", exc)

    gradient_summary: dict[str, Any] = {}
    if (
        config.save_gradient
        and flow_model is not None
        and isinstance(und_context, Mapping)
        and torch.is_tensor(und_context.get("inputs_embeds"))
        and torch.is_tensor(state)
    ):
        try:
            with _temporary_rng_state(rng_state_before_action):
                saliency, grad_action_pred = compute_gradient_saliency(
                    flow_model,
                    und_context,
                    state,
                    num_inference_steps=num_inference_steps,
                    action_dim=action_dim,
                    seed=None if rng_state_before_action else 42,
                    initial_noise=initial_noise,
                    generator_memory_context_factory=generator_memory_context_factory,
                    action_mask=action_input.get("action_mask"),
                )
            np.save(out_dir / "gradient_saliency_per_token.npy", saliency)
            torch.save(grad_action_pred, out_dir / "gradient_action_pred.pt")
            grad_seg = _segment_percent(saliency, segments)
            token_importance_payload["segment_summary"]["gradient_saliency"] = grad_seg
            token_importance_payload["text"]["gradient_saliency"] = _collect_text_words(
                action_context_input_ids,
                segments,
                saliency,
                processor,
            )
            gradient_summary = {
                "segment_percent": grad_seg,
                "min": float(np.min(saliency)) if saliency.size else 0.0,
                "max": float(np.max(saliency)) if saliency.size else 0.0,
                "mean": float(np.mean(saliency)) if saliency.size else 0.0,
            }
        except Exception as exc:
            gradient_summary["error"] = repr(exc)
            if logger is not None:
                logger.warning("Realworld explain gradient dump failed: %s", exc)

    if "gradient_saliency" not in token_importance_payload["segment_summary"]:
        token_importance_payload["segment_summary"]["gradient_saliency"] = {}

    metadata = {
        "episode_id": getattr(sim_obs, "episode_id", ""),
        "scene_id": getattr(sim_obs, "scene_id", ""),
        "step_id": step_id,
        "act_call_index": act_call_index,
        "config": json_safe(config.__dict__),
        "prompt": json_safe(prompt_payload),
        "decision": json_safe(decision_payload),
        "hist_token_text": hist_token_text,
        "tensor_shapes": {
            "vlm_inputs": _tensor_shapes(vlm_inputs),
            "visual_memory_inputs": _tensor_shapes(visual_memory_inputs),
            "action_input": _tensor_shapes(action_input),
            "understander_condition": _tensor_shapes(und_context),
            "generator_images": _tensor_shapes(generator_images),
            "past_actions": _tensor_shapes(past_actions_t),
            "vm_pose_delta": _tensor_shapes(vm_pose_delta_t),
            "vm_frame_gaps": _tensor_shapes(vm_frame_gaps_t),
        },
        "token_segments": {
            "und_len": und_len,
            "segment_counts": _segment_counts(segments, token_count_n),
        },
        "activation_stats": activation_stats,
        "attention_summary": attention_summary,
        "gradient_summary": gradient_summary,
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=json_safe),
        encoding="utf-8",
    )
    (out_dir / "token_importance.json").write_text(
        json.dumps(token_importance_payload, ensure_ascii=False, indent=2, default=json_safe),
        encoding="utf-8",
    )
    return out_dir

#!/usr/bin/env python3
"""InternVLA-N1 text/image shuffle and pixel-goal occlusion diagnostics.

This eval-only tool reuses Enactive closed-loop snapshot frames as the input stream
for InternVLA-N1. It compares baseline outputs with text ablations, image
shuffle, full-image ablations, and pixel-level occlusion. The target signal is
InternVLA's explicit intermediate pixel goal / discrete action text plus the
NavDP trajectory derived from the generated latent plan when available.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import sys
import types
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from safetensors import safe_open

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REFERENCE_ROOT = "../reference/InternNav"
MODEL_INTERP_ROOT = PROJECT_ROOT / "tools/model_interpretability"
sys.path.insert(0, str(MODEL_INTERP_ROOT))

from sample_sources import add_interpretability_source_args, load_visual_instruction_samples  # noqa: E402


@dataclass
class ReplaySample:
    sample_id: str
    episode_id: str
    step_id: int
    instruction: str
    images: list[Image.Image]
    source_path: str
    understander_indices: list[int]


@dataclass
class Prediction:
    variant: str
    output_text: str
    pixel_yx: list[int] | None
    text_discrete_actions: list[int]
    discrete_actions: list[int]
    trajectory_xy: list[list[float]] | None
    latent_norm: float | None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "InternVLA-N1 perturbation diagnostic. Pass exactly one explicit source: "
            "--source dataset with --dataset_config/--data-checkpoint, or "
            "--source closed_loop with --closed_loop_dir."
        )
    )
    p.add_argument(
        "--reference-root",
        default=DEFAULT_REFERENCE_ROOT,
        help="External InternNav source tree containing internnav/ and checkpoints/InternVLA-N1.",
    )
    p.add_argument(
        "--checkpoint",
        default="",
        help="InternVLA-N1 checkpoint directory. Defaults to <reference-root>/checkpoints/InternVLA-N1.",
    )
    p.add_argument("--device", default="cuda:0")
    add_interpretability_source_args(
        p,
        checkpoint_help=(
            "Enactive checkpoint used only when --source dataset to build dataset samples "
            "with Enactive's processor/metadata/prompt layout."
        ),
    )
    p.add_argument("--num_history", type=int, default=8)
    p.add_argument("--resize", type=int, default=384)
    p.add_argument("--occlusion_grid", type=int, default=3)
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--navdp_version", type=float, default=0.1)
    p.add_argument(
        "--text_ablation_mode",
        default="extended",
        choices=["basic", "extended"],
        help="basic keeps only wrong_instruction; extended adds empty/generic/opposite instructions.",
    )
    p.add_argument(
        "--output_dir",
        default=str(PROJECT_ROOT / "outputs/model_analysis/model_interpretability/internvla_n1/shuffle_occlusion"),
    )
    return p.parse_args()


def _safe_id(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_") or "unknown"


def _parse_scalar_field(text: str, key: str) -> str:
    match = re.search(rf"^{re.escape(key)}:\s*(.*?)\s*$", text, flags=re.MULTILINE)
    return match.group(1).strip() if match else ""


def _parse_list_field(text: str, key: str) -> list[Any] | None:
    match = re.search(rf"^{re.escape(key)}:\s*(\[.*?\])\s*$", text, flags=re.MULTILINE)
    if not match:
        return None
    try:
        value = ast.literal_eval(match.group(1))
    except (SyntaxError, ValueError):
        return None
    return value if isinstance(value, list) else None


def _pick_infer_txt_paths(root: Path, spec: str, limit: int) -> list[Path]:
    all_txt = sorted(root.glob("enactive_server_snapshots/*/infer_*.txt"))
    if not spec or spec.lower() == "auto":
        if limit <= 0 or len(all_txt) <= limit:
            return all_txt
        positions = np.linspace(0, len(all_txt) - 1, num=limit)
        return [all_txt[int(round(p))] for p in positions]

    by_episode_step: dict[tuple[str, int], Path] = {}
    for path in all_txt:
        text = path.read_text(errors="ignore")
        episode = _parse_scalar_field(text, "episode_id")
        step_s = _parse_scalar_field(text, "step_id")
        if episode and step_s.isdigit():
            by_episode_step[(episode, int(step_s))] = path

    selected: list[Path] = []
    for part in spec.split(","):
        item = part.strip()
        if not item:
            continue
        candidate = Path(item)
        if candidate.exists():
            selected.append(candidate)
            continue
        if ":" in item:
            episode, step_s = item.split(":", 1)
            if step_s.strip().isdigit():
                path = by_episode_step.get((episode.strip(), int(step_s.strip())))
                if path is not None:
                    selected.append(path)
    return selected[:limit] if limit > 0 else selected


def _load_frames(txt_path: Path, understander_indices: list[int]) -> list[Image.Image]:
    frames_dir = txt_path.parent / "frames"
    images: list[Image.Image] = []
    for idx in understander_indices:
        path = frames_dir / f"frame_{idx:06d}.png"
        if path.exists():
            images.append(Image.open(path).convert("RGB"))
    if images:
        return images
    png_path = txt_path.with_suffix(".png")
    if png_path.exists():
        img = Image.open(png_path).convert("RGB")
        return [img.copy() for _ in understander_indices]
    return []


def load_replay_samples(closed_loop_dir: str, spec: str, limit: int) -> list[ReplaySample]:
    root = Path(closed_loop_dir)
    paths = _pick_infer_txt_paths(root, spec, limit)
    samples: list[ReplaySample] = []
    for i, path in enumerate(paths):
        text = path.read_text(errors="ignore")
        instruction = _parse_scalar_field(text, "instruction")
        episode = _parse_scalar_field(text, "episode_id") or path.parent.name.split("_", 1)[0]
        step_s = _parse_scalar_field(text, "step_id")
        step_id = int(step_s) if step_s.isdigit() else i
        raw_indices = _parse_list_field(text, "understander_indices") or []
        understander_indices = [int(x) for x in raw_indices if str(x).strip().lstrip("-").isdigit()]
        images = _load_frames(path, understander_indices)
        if not instruction or not images:
            print(f"[warn] skip {path}: instruction={bool(instruction)} images={len(images)}")
            continue
        samples.append(
            ReplaySample(
                sample_id=f"ep{episode}_step{step_id:05d}",
                episode_id=str(episode),
                step_id=step_id,
                instruction=instruction,
                images=images,
                source_path=str(path),
                understander_indices=understander_indices,
            )
        )
    return samples


def select_internvla_images(images: list[Image.Image], num_history: int, resize: int) -> list[Image.Image]:
    if not images:
        return []
    current = images[-1]
    history_pool = images[:-1]
    if history_pool and num_history > 0:
        ids = np.unique(np.linspace(0, len(history_pool) - 1, min(num_history, len(history_pool)), dtype=np.int32))
        selected = [history_pool[int(i)] for i in ids.tolist()]
    else:
        selected = []
    out = selected + [current]
    return [img.convert("RGB").resize((resize, resize)) for img in out]


def split_and_clean(text: str) -> list[str]:
    parts = re.split(r"(<image>)", text)
    out: list[str] = []
    for part in parts:
        if part == "<image>":
            out.append(part)
        else:
            clean = part.replace("\n", "").strip()
            if clean:
                out.append(clean)
    return out


def build_internvla_prompt(instruction: str, images: list[Image.Image], processor) -> tuple[str, list[Image.Image]]:
    default_image_token = "<image>"
    prompt = (
        "You are an autonomous navigation assistant. Your task is to <instruction>. "
        "Where should you go next to stay on track? Please output the next waypoint's "
        "coordinates in the image. Please output STOP when you have successfully completed the task."
    )
    value = prompt.replace("<instruction>.", instruction)
    if len(images) > 1:
        placeholder = (default_image_token + "\n") * (len(images) - 1)
        value += f" These are your historical observations: {placeholder}."
    value += f" you can see {default_image_token}."

    parts = split_and_clean(value)
    content = []
    image_idx = 0
    for part in parts:
        if part == default_image_token:
            content.append({"type": "image", "image": images[image_idx]})
            image_idx += 1
        else:
            content.append({"type": "text", "text": part})
    conversation = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
    return text, images


def make_ablated_images(images: list[Image.Image], mode: str, rng: np.random.Generator) -> list[Image.Image]:
    out: list[Image.Image] = []
    for img in images:
        if mode == "gray":
            out.append(Image.new("RGB", img.size, (128, 128, 128)))
        elif mode == "noise":
            arr = rng.integers(0, 256, (img.size[1], img.size[0], 3), dtype=np.uint8)
            out.append(Image.fromarray(arr))
        else:
            raise ValueError(f"unknown ablation mode: {mode}")
    return out


def patch_gray_current(images: list[Image.Image], row: int, col: int, grid: int) -> list[Image.Image]:
    out = [img.copy() for img in images]
    img = out[-1].convert("RGB")
    arr = np.asarray(img, dtype=np.uint8).copy()
    h, w = arr.shape[:2]
    y0 = int(round(row * h / grid))
    y1 = int(round((row + 1) * h / grid))
    x0 = int(round(col * w / grid))
    x1 = int(round((col + 1) * w / grid))
    arr[y0:y1, x0:x1, :] = 128
    out[-1] = Image.fromarray(arr)
    return out


def patch_region_current(images: list[Image.Image], box: tuple[float, float, float, float]) -> list[Image.Image]:
    out = [img.copy() for img in images]
    if not out:
        return out
    img = out[-1].convert("RGB")
    arr = np.asarray(img, dtype=np.uint8).copy()
    h, w = arr.shape[:2]
    x0, y0, x1, y1 = box
    px0 = int(round(max(0.0, min(1.0, x0)) * w))
    px1 = int(round(max(0.0, min(1.0, x1)) * w))
    py0 = int(round(max(0.0, min(1.0, y0)) * h))
    py1 = int(round(max(0.0, min(1.0, y1)) * h))
    arr[py0:py1, px0:px1, :] = 128
    out[-1] = Image.fromarray(arr)
    return out


def semantic_proxy_regions() -> dict[str, tuple[float, float, float, float]]:
    """Fixed image-space proxy boxes for door/exit/path sensitivity smoke tests."""
    return {
        "semantic_proxy_center_doorway": (0.32, 0.18, 0.68, 0.78),
        "semantic_proxy_left_exit": (0.00, 0.16, 0.48, 0.86),
        "semantic_proxy_right_exit": (0.52, 0.16, 1.00, 0.86),
        "semantic_proxy_far_center": (0.24, 0.00, 0.76, 0.52),
        "semantic_proxy_floor_path": (0.22, 0.48, 0.78, 1.00),
    }


def shuffle_images(images: list[Image.Image], rng: np.random.Generator) -> list[Image.Image]:
    if len(images) <= 1:
        return [img.copy() for img in images]
    order = rng.permutation(len(images)).tolist()
    return [images[int(i)].copy() for i in order]


def replace_current_with(images: list[Image.Image], replacement: Image.Image) -> list[Image.Image]:
    if not images:
        return []
    out = [img.copy() for img in images]
    out[-1] = replacement.copy().resize(out[-1].size)
    return out


def shuffle_history_keep_current(images: list[Image.Image], rng: np.random.Generator) -> list[Image.Image]:
    if len(images) <= 2:
        return [img.copy() for img in images]
    order = rng.permutation(len(images) - 1).tolist()
    return [images[int(i)].copy() for i in order] + [images[-1].copy()]


def reverse_history_keep_current(images: list[Image.Image]) -> list[Image.Image]:
    if len(images) <= 2:
        return [img.copy() for img in images]
    return [img.copy() for img in reversed(images[:-1])] + [images[-1].copy()]


def gray_history_keep_current(images: list[Image.Image]) -> list[Image.Image]:
    if len(images) <= 1:
        return [img.copy() for img in images]
    return [Image.new("RGB", img.size, (128, 128, 128)) for img in images[:-1]] + [images[-1].copy()]


def current_only(images: list[Image.Image]) -> list[Image.Image]:
    return [images[-1].copy()] if images else []


def opposite_instruction(instruction: str) -> str:
    """Create a deliberately conflicting navigation instruction."""
    low = instruction.lower()
    if "left" in low and "right" not in low:
        return re.sub("left", "right", instruction, flags=re.IGNORECASE)
    if "right" in low and "left" not in low:
        return re.sub("right", "left", instruction, flags=re.IGNORECASE)
    if "turn left" in low:
        return re.sub("turn left", "turn right", instruction, flags=re.IGNORECASE)
    if "turn right" in low:
        return re.sub("turn right", "turn left", instruction, flags=re.IGNORECASE)
    return "Turn around, go back the way you came, and stop near the previous doorway."


def parse_pixel_yx(output: str) -> list[int] | None:
    nums = [int(x) for x in re.findall(r"\d+", output)]
    if len(nums) < 2:
        return None
    return [nums[1], nums[0]]


def parse_discrete_actions(output: str) -> list[int]:
    mapping = {"STOP": 0, "↑": 1, "←": 2, "→": 3, "↓": 5}
    pattern = re.compile("|".join(re.escape(k) for k in mapping))
    return [mapping[m] for m in pattern.findall(output)]


def dp_to_mean_trajectory(dp_actions: torch.Tensor) -> np.ndarray:
    arr = dp_actions.detach().float().cpu().numpy().copy()
    arr[:, :, :2] /= 4.0
    xy = np.cumsum(arr[:, :, :2], axis=1)
    xy = np.concatenate([np.zeros((xy.shape[0], 1, 2), dtype=xy.dtype), xy], axis=1)
    return xy.mean(axis=0)


def action_edit_distance(a: list[int], b: list[int]) -> int:
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + (0 if a[i - 1] == b[j - 1] else 1),
            )
    return dp[m][n]


def _resolve_path(path_s: str | Path) -> Path:
    path = Path(path_s).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


def _resolve_internvla_checkpoint(reference_root: Path, checkpoint: str) -> Path:
    if str(checkpoint or "").strip():
        return _resolve_path(checkpoint)
    return (reference_root / "checkpoints" / "InternVLA-N1").resolve()


def _install_internnav_import_guards(reference_root: Path) -> None:
    # `internnav.model.utils.misc` imports `internnav.utils.common_log_util`.
    # Upstream `internnav.utils.__init__` imports AgentServer and gym as a side
    # effect, which is unnecessary for this offline model probe. Provide the
    # exact submodule needed by model code without importing agents.
    if "internnav.utils.common_log_util" not in sys.modules:
        common_log_util = types.ModuleType("internnav.utils.common_log_util")

        class _Logger:
            def info(self, *args, **kwargs):
                print(*args)

            def warning(self, *args, **kwargs):
                print(*args)

            def error(self, *args, **kwargs):
                print(*args)

        common_log_util.common_logger = _Logger()
        sys.modules["internnav.utils.common_log_util"] = common_log_util
        if "internnav.utils" not in sys.modules:
            utils_pkg = types.ModuleType("internnav.utils")
            utils_pkg.__path__ = [str(reference_root / "internnav" / "utils")]
            utils_pkg.common_log_util = common_log_util
            sys.modules["internnav.utils"] = utils_pkg
    try:
        import transformers.modeling_utils as modeling_utils  # noqa: PLC0415

        if not hasattr(modeling_utils, "apply_chunking_to_forward"):
            from transformers.pytorch_utils import apply_chunking_to_forward  # noqa: PLC0415

            modeling_utils.apply_chunking_to_forward = apply_chunking_to_forward
    except Exception:
        pass
    if "gym" not in sys.modules:
        gym_mod = types.ModuleType("gym")

        class _Space:
            pass

        spaces_mod = types.SimpleNamespace(Box=_Space, Discrete=_Space, Dict=_Space, Tuple=_Space)
        gym_mod.Space = _Space
        gym_mod.spaces = spaces_mod
        sys.modules["gym"] = gym_mod
    # Importing InternNav's depth encoder package also imports CLIP/LongCLIP
    # encoder modules from package __init__.py. The InternVLA-N1 offline probe
    # does not instantiate those encoders, but the import must succeed.
    longclip_root = "internnav.model.basemodel.LongCLIP"
    if longclip_root not in sys.modules:
        pkg = types.ModuleType(longclip_root)
        pkg.__path__ = []
        sys.modules[longclip_root] = pkg
    model_pkg_name = f"{longclip_root}.model"
    if model_pkg_name not in sys.modules:
        model_pkg = types.ModuleType(model_pkg_name)
        model_pkg.__path__ = []
        sys.modules[model_pkg_name] = model_pkg
    longclip_mod_name = f"{model_pkg_name}.longclip"
    if longclip_mod_name not in sys.modules:
        longclip_mod = types.ModuleType(longclip_mod_name)

        def _missing_longclip_load(*args, **kwargs):
            raise RuntimeError("LongCLIP is not available in this offline InternVLA-N1 probe")

        longclip_mod.load = _missing_longclip_load
        sys.modules[longclip_mod_name] = longclip_mod
        sys.modules[model_pkg_name].longclip = longclip_mod


def _patch_internvla_gradient_checkpointing(reference_root: Path) -> None:
    """Adapt InternNav's older DiT checkpointing hook to newer diffusers."""
    sys.path.insert(0, str(reference_root))
    from internnav.model.basemodel.internvla_n1.nextdit_traj import (  # noqa: PLC0415
        LuminaNextDiT2DModel,
    )

    if getattr(LuminaNextDiT2DModel, "_enactive_gc_compat_patched", False):
        return
    original = LuminaNextDiT2DModel._set_gradient_checkpointing

    def compat_set_gradient_checkpointing(
        self,
        module=None,
        value: bool = False,
        *,
        enable: bool | None = None,
        gradient_checkpointing_func=None,
    ):
        if module is None:
            for child in self.modules():
                if child is self:
                    continue
                original(self, child, bool(enable))
            return
        return original(self, module, bool(enable) if enable is not None else value)

    LuminaNextDiT2DModel._set_gradient_checkpointing = compat_set_gradient_checkpointing
    LuminaNextDiT2DModel._enactive_gc_compat_patched = True


def load_model(reference_root: str, checkpoint: str, device: str, navdp_version: float):
    reference_root_path = _resolve_path(reference_root)
    if not reference_root_path.exists():
        raise FileNotFoundError(f"missing InternNav reference root: {reference_root_path}")
    checkpoint_path = _resolve_internvla_checkpoint(reference_root_path, checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"missing InternVLA-N1 checkpoint: {checkpoint_path}")

    sys.path.insert(0, str(reference_root_path))
    # Upstream InternNav imports `diffusion_policy.*` from this nested package.
    sys.path.insert(0, str(reference_root_path / "internnav" / "model" / "encoder"))
    _install_internnav_import_guards(reference_root_path)
    _patch_internvla_gradient_checkpointing(reference_root_path)

    from internnav.model.basemodel.internvla_n1.internvla_n1 import (  # noqa: PLC0415
        InternVLAN1ForCausalLM,
        InternVLAN1ModelConfig,
    )
    from internnav.model.utils.vln_utils import traj_to_actions  # noqa: PLC0415
    from transformers import AutoProcessor, AutoTokenizer  # noqa: PLC0415

    cfg = InternVLAN1ModelConfig.from_pretrained(str(checkpoint_path))
    _patch_internvla_nextdit_shape(checkpoint_path)
    # The public w-NavDP checkpoint stores the upstream `system1=navdp_async`
    # field, but the local
    # benchmark model only initializes NavDP when `config.navdp` exists.
    # Inject these transient attributes in this diagnostic process only.
    if getattr(cfg, "system1", None) and not hasattr(cfg, "navdp"):
        cfg.navdp = SimpleNamespace(enabled=True)
    cfg.navdp_version = float(navdp_version)
    cfg.navdp_pretrained = None

    orig_torch_load = torch.load
    orig_load_state_dict = torch.nn.Module.load_state_dict
    allow_empty_depthanything_state = False

    def _torch_load_with_depthanything_fallback(path, *load_args, **load_kwargs):
        nonlocal allow_empty_depthanything_state
        path_s = os.fspath(path) if isinstance(path, (str, os.PathLike)) else str(path)
        filename = Path(path_s).name
        if filename.startswith("depth_anything_v2") and filename.endswith(".pth") and not Path(path_s).exists():
            print(f"[warn] missing {path_s}; using empty init before safetensors restore")
            allow_empty_depthanything_state = True
            return {}
        return orig_torch_load(path, *load_args, **load_kwargs)

    def _load_state_dict_with_depthanything_fallback(module, state_dict, *load_args, **load_kwargs):
        nonlocal allow_empty_depthanything_state
        if allow_empty_depthanything_state and not state_dict and module.__class__.__name__ == "DepthAnythingV2":
            allow_empty_depthanything_state = False
            print("[warn] skip strict DepthAnythingV2 .pth load; expecting checkpoint safetensors to restore rgb_model")
            load_kwargs["strict"] = False
        return orig_load_state_dict(module, state_dict, *load_args, **load_kwargs)

    torch.load = _torch_load_with_depthanything_fallback
    torch.nn.Module.load_state_dict = _load_state_dict_with_depthanything_fallback
    try:
        model = InternVLAN1ForCausalLM.from_pretrained(
            str(checkpoint_path),
            config=cfg,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map={"": device},
            low_cpu_mem_usage=True,
        )
    finally:
        torch.load = orig_torch_load
        torch.nn.Module.load_state_dict = orig_load_state_dict
    if not hasattr(model.model, "embed_tokens") and hasattr(model.model, "language_model"):
        if hasattr(model.model.language_model, "embed_tokens"):
            model.model.embed_tokens = model.model.language_model.embed_tokens
    if not hasattr(model, "get_rope_index") and hasattr(model.model, "get_rope_index"):
        model.get_rope_index = model.model.get_rope_index
    _restore_internvla_navigation_keys(model, str(checkpoint_path))
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_path), use_fast=True)
    processor = AutoProcessor.from_pretrained(str(checkpoint_path))
    processor.tokenizer = tokenizer
    processor.tokenizer.padding_side = "left"
    return model, processor, traj_to_actions, checkpoint_path


def _restore_internvla_navigation_keys(model, checkpoint: str) -> None:
    """Restore InternVLA-N1 custom navigation keys after HF key remapping.

    The public InternVLA-N1 checkpoint was saved with transformers 4.51 style
    Qwen2.5-VL keys. Newer transformers remap old Qwen language keys under
    `model.language_model.*`; during that pass, custom navigation modules such
    as `model.traj_dit.*` and `model.rgb_model.*` can be treated as unexpected
    remapped keys. Load these exact-key modules explicitly so interpretability
    diagnostics use the real navigation/action weights.
    """
    ckpt = Path(checkpoint)
    index_path = ckpt / "model.safetensors.index.json"
    if not index_path.exists():
        return
    weight_map = json.loads(index_path.read_text()).get("weight_map", {})
    module_roots = (
        "model.navdp.",
        "model.traj_dit.",
        "model.rgb_model.",
        "model.memory_encoder.",
        "model.rgb_resampler.",
        "model.cond_projector.",
        "model.action_encoder.",
        "model.action_decoder.",
    )
    wanted = [
        key
        for key in weight_map
        if key == "model.latent_queries" or any(key.startswith(module_root) for module_root in module_roots)
    ]
    if not wanted:
        return
    grouped: dict[str, list[str]] = {}
    for key in wanted:
        grouped.setdefault(weight_map[key], []).append(key)

    model_state = model.state_dict()
    state = {}
    skipped: list[tuple[str, str]] = []
    for shard, keys in grouped.items():
        with safe_open(ckpt / shard, framework="pt", device="cpu") as handle:
            for key in keys:
                tensor = handle.get_tensor(key)
                model_tensor = model_state.get(key)
                if model_tensor is None:
                    skipped.append((key, "missing_in_model"))
                    continue
                if tuple(model_tensor.shape) != tuple(tensor.shape):
                    skipped.append((key, f"shape {tuple(tensor.shape)} != {tuple(model_tensor.shape)}"))
                    continue
                state[key] = tensor
    if not state:
        print(f"[warn] no matching InternVLA navigation keys restored; skipped={len(skipped)}")
        if skipped:
            print(f"[warn] first skipped InternVLA navigation keys: {skipped[:5]}")
        return
    missing, unexpected = model.load_state_dict(state, strict=False)
    restored = set(state)
    still_missing = [k for k in wanted if k not in restored or k in set(missing)]
    if still_missing:
        print(f"[warn] failed/skipped {len(still_missing)} InternVLA navigation keys; first={still_missing[:5]}")
    else:
        print(f"[load] restored InternVLA navigation keys: {len(wanted)}")
    if skipped:
        print(f"[warn] skipped {len(skipped)} InternVLA navigation keys due to incompatibility; first={skipped[:5]}")
    if unexpected:
        print(f"[warn] unexpected InternVLA navigation restore keys: {unexpected[:5]}")


def _patch_internvla_nextdit_shape(checkpoint_path: Path) -> None:
    """Patch local InternNav NextDiT construction to match checkpoint shapes.

    InternVLA-N1-DualVLN's public checkpoint was saved against older dependency
    versions where LuminaFeedForward's effective FFN width is 1024 for dim 384.
    diffusers 0.35 builds 1536 with the local reference defaults. Infer the
    multiplier from the checkpoint and patch only this diagnostic process.
    """
    index_path = checkpoint_path / "model.safetensors.index.json"
    if not index_path.exists():
        return
    key = "model.traj_dit.model.layers.0.feed_forward.linear_1.weight"
    weight_map = json.loads(index_path.read_text()).get("weight_map", {})
    shard = weight_map.get(key)
    if not shard:
        return
    with safe_open(checkpoint_path / shard, framework="pt", device="cpu") as handle:
        ckpt_shape = tuple(handle.get_tensor(key).shape)
    if len(ckpt_shape) != 2:
        return
    ckpt_inner, dim = ckpt_shape
    base_inner = 4 * dim
    if base_inner <= 0:
        return
    ffn_dim_multiplier = float(ckpt_inner) / float(base_inner)

    import internnav.model.basemodel.internvla_n1.internvla_n1_arch as arch  # noqa: PLC0415
    from diffusers.schedulers import FlowMatchEulerDiscreteScheduler  # noqa: PLC0415
    from internnav.model.basemodel.internvla_n1.nextdit_crossattn_traj import (  # noqa: PLC0415
        NextDiTCrossAttn,
        NextDiTCrossAttnConfig,
    )

    def build_traj_dit_checkpoint_compat(config):
        dit = NextDiTCrossAttn(
            NextDiTCrossAttnConfig(
                latent_embedding_size=arch.LatentEmbSize,
                ffn_dim_multiplier=ffn_dim_multiplier,
            )
        )
        noise_scheduler = FlowMatchEulerDiscreteScheduler()
        return dit, noise_scheduler

    arch.build_traj_dit = build_traj_dit_checkpoint_compat
    print(
        "[load] patched InternVLA NextDiT FFN shape: "
        f"dim={dim} checkpoint_inner={ckpt_inner} multiplier={ffn_dim_multiplier:.6f}"
    )


def predict_one(
    *,
    model,
    processor,
    traj_to_actions_fn,
    images: list[Image.Image],
    instruction: str,
    variant: str,
    device: str,
    max_new_tokens: int,
    seed: int,
) -> tuple[Prediction, torch.Tensor | None]:
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(model, "rope_deltas"):
        model.rope_deltas = None

    text, input_images = build_internvla_prompt(instruction, images, processor)
    inputs = processor(text=[text], images=input_images, return_tensors="pt").to(device)

    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    output_text = processor.tokenizer.decode(output_ids[0][inputs.input_ids.shape[1] :], skip_special_tokens=True)

    pixel_yx = parse_pixel_yx(output_text)
    text_discrete_actions = parse_discrete_actions(output_text)
    discrete_actions = text_discrete_actions[:]
    latent = None
    trajectory_xy = None
    latent_norm = None
    if pixel_yx is not None:
        image_grid_thw = torch.cat([thw.unsqueeze(0) for thw in inputs.image_grid_thw], dim=0)
        with torch.inference_mode():
            latent = model.generate_latents(output_ids, inputs.pixel_values, image_grid_thw)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            dp_actions = model.generate_traj(latent)
        latent_norm = float(latent.detach().float().norm().cpu().item())
        trajectory_xy = dp_to_mean_trajectory(dp_actions).tolist()
        try:
            discrete_actions = traj_to_actions_fn(dp_actions.detach().clone())[:16]
        except Exception as exc:
            print(f"[warn] traj_to_actions failed for {variant}: {exc}")

    return (
        Prediction(
            variant=variant,
            output_text=output_text,
            pixel_yx=pixel_yx,
            text_discrete_actions=[int(x) for x in text_discrete_actions],
            discrete_actions=[int(x) for x in discrete_actions],
            trajectory_xy=trajectory_xy,
            latent_norm=latent_norm,
        ),
        latent.detach().float().cpu() if latent is not None else None,
    )


def metric_against_baseline(
    baseline: Prediction,
    pred: Prediction,
    baseline_latent: torch.Tensor | None,
    pred_latent: torch.Tensor | None,
) -> dict[str, float | int | None]:
    out: dict[str, float | int | None] = {}
    if baseline.pixel_yx is not None and pred.pixel_yx is not None:
        b = np.asarray(baseline.pixel_yx, dtype=np.float32)
        p = np.asarray(pred.pixel_yx, dtype=np.float32)
        out["pixel_delta_px"] = float(np.linalg.norm(p - b))
    else:
        out["pixel_delta_px"] = None

    if baseline.trajectory_xy is not None and pred.trajectory_xy is not None:
        bt = np.asarray(baseline.trajectory_xy, dtype=np.float32)
        pt = np.asarray(pred.trajectory_xy, dtype=np.float32)
        n = min(len(bt), len(pt))
        out["traj_ade_delta_m"] = float(np.linalg.norm(pt[:n] - bt[:n], axis=1).mean())
        out["traj_endpoint_delta_m"] = float(np.linalg.norm(pt[n - 1] - bt[n - 1]))
    else:
        out["traj_ade_delta_m"] = None
        out["traj_endpoint_delta_m"] = None

    if baseline_latent is not None and pred_latent is not None:
        b = baseline_latent.flatten().double()
        p = pred_latent.flatten().double()
        out["latent_l2"] = float(torch.linalg.norm(p - b).item())
        denom = float(torch.linalg.norm(b).item() * torch.linalg.norm(p).item())
        out["latent_cos_delta"] = float(1.0 - torch.dot(b, p).item() / denom) if denom > 0 else None
    else:
        out["latent_l2"] = None
        out["latent_cos_delta"] = None

    out["action_edit_distance"] = action_edit_distance(baseline.discrete_actions, pred.discrete_actions)
    out["text_changed"] = int(baseline.output_text.strip() != pred.output_text.strip())
    return out


def plot_sample(
    *,
    sample: ReplaySample,
    images: list[Image.Image],
    predictions: dict[str, Prediction],
    metrics: dict[str, dict[str, Any]],
    occlusion_grid: np.ndarray | None,
    out_path: Path,
) -> None:
    variants = [k for k in predictions if k != "baseline"]
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.15, 0.9])

    ax_img = fig.add_subplot(gs[0, 0])
    current = images[-1]
    ax_img.imshow(current)
    ax_img.set_title("current image + pixel goals")
    colors = {
        "baseline": "lime",
        "wrong_instruction": "cyan",
        "empty_instruction": "deepskyblue",
        "generic_instruction": "dodgerblue",
        "opposite_instruction": "navy",
        "image_shuffle": "orange",
        "gray_image": "white",
        "noise_image": "magenta",
    }
    for name, pred in predictions.items():
        if name.startswith("occ_") or pred.pixel_yx is None:
            continue
        y, x = pred.pixel_yx
        ax_img.scatter([x], [y], s=60, marker="x", c=colors.get(name, "red"), label=name)
    ax_img.legend(fontsize=8, loc="lower right")
    ax_img.axis("off")

    ax_occ = fig.add_subplot(gs[0, 1])
    ax_occ.imshow(current)
    if occlusion_grid is not None and occlusion_grid.size:
        ax_occ.imshow(
            occlusion_grid,
            cmap="magma",
            alpha=0.45,
            extent=[0, current.size[0], current.size[1], 0],
            interpolation="nearest",
        )
    ax_occ.set_title("current-frame occlusion effect")
    ax_occ.axis("off")

    ax_bar = fig.add_subplot(gs[0, 2])
    bar_names = [v for v in variants if not v.startswith("occ_")]
    values = [
        metrics.get(v, {}).get("traj_endpoint_delta_m")
        or metrics.get(v, {}).get("pixel_delta_px")
        or metrics.get(v, {}).get("action_edit_distance")
        or 0
        for v in bar_names
    ]
    ax_bar.bar(range(len(bar_names)), values, color=[colors.get(v, "gray") for v in bar_names])
    ax_bar.set_xticks(range(len(bar_names)))
    ax_bar.set_xticklabels(bar_names, rotation=30, ha="right")
    ax_bar.set_title("variant effect: endpoint m, pixel px, or action edit")
    ax_bar.grid(True, axis="y", alpha=0.3)

    ax_traj = fig.add_subplot(gs[1, :2])
    for name in [
        "baseline",
        "wrong_instruction",
        "empty_instruction",
        "generic_instruction",
        "opposite_instruction",
        "image_shuffle",
        "gray_image",
        "noise_image",
    ]:
        pred = predictions.get(name)
        if pred is None or pred.trajectory_xy is None:
            continue
        xy = np.asarray(pred.trajectory_xy)
        ax_traj.plot(xy[:, 0], xy[:, 1], marker="o", ms=2, label=name, color=colors.get(name))
    ax_traj.scatter([0], [0], c="green", marker="^", label="start")
    ax_traj.set_aspect("equal", adjustable="box")
    ax_traj.set_title("NavDP mean trajectory from VLM latent")
    ax_traj.set_xlabel("x (m)")
    ax_traj.set_ylabel("y (m)")
    ax_traj.grid(True, alpha=0.3)
    ax_traj.legend(fontsize=8)

    ax_text = fig.add_subplot(gs[1:, 2])
    lines = [
        f"sample: {sample.sample_id}",
        f"episode={sample.episode_id} step={sample.step_id}",
        f"source: {sample.source_path}",
        "",
        f"instruction: {sample.instruction[:260]}",
        "",
    ]
    for name in ["baseline", "text_shuffle", "image_shuffle", "gray_image", "noise_image"]:
        pred = predictions.get(name)
        if pred is None:
            continue
        m = metrics.get(name, {})
        lines.extend(
            [
                f"[{name}]",
                f"  text: {pred.output_text[:160]}",
                f"  pixel_yx: {pred.pixel_yx}",
                f"  actions: {pred.discrete_actions[:16]}",
                f"  pixel_delta: {m.get('pixel_delta_px')}",
                f"  traj_endpoint_delta: {m.get('traj_endpoint_delta_m')}",
                f"  action_edit: {m.get('action_edit_distance')}",
                f"  latent_cos_delta: {m.get('latent_cos_delta')}",
                "",
            ]
        )
    ax_text.text(0, 1, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=8)
    ax_text.axis("off")

    ax_frames = fig.add_subplot(gs[2, :2])
    strip = np.concatenate([np.asarray(img.resize((128, 128))) for img in images], axis=1)
    ax_frames.imshow(strip)
    ax_frames.set_title(f"InternVLA input frames: {len(images) - 1} history + current")
    ax_frames.axis("off")

    fig.suptitle("InternVLA-N1 shuffle / occlusion diagnostic", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    def mean_metric(variant: str, key: str) -> float | None:
        vals = []
        for record in records:
            value = record.get("metrics", {}).get(variant, {}).get(key)
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                vals.append(float(value))
        return float(np.mean(vals)) if vals else None

    variants = [
        "wrong_instruction",
        "empty_instruction",
        "generic_instruction",
        "opposite_instruction",
        "image_shuffle",
        "gray_image",
        "noise_image",
        "current_gray",
        "current_noise",
        "current_from_early_history",
        "history_shuffle_keep_current",
        "history_reverse_keep_current",
        "history_gray_keep_current",
        "current_only_single_frame",
    ] + sorted(SEMANTIC_VARIANTS)
    summary = {
        "samples": len(records),
        "variant_means": {
            v: {
                "pixel_delta_px": mean_metric(v, "pixel_delta_px"),
                "traj_ade_delta_m": mean_metric(v, "traj_ade_delta_m"),
                "traj_endpoint_delta_m": mean_metric(v, "traj_endpoint_delta_m"),
                "latent_l2": mean_metric(v, "latent_l2"),
                "latent_cos_delta": mean_metric(v, "latent_cos_delta"),
                "action_edit_distance": mean_metric(v, "action_edit_distance"),
            }
            for v in variants
        },
        "occlusion": {
            "max_pixel_delta_px_mean": mean_metric("occlusion", "max_pixel_delta_px"),
            "max_traj_endpoint_delta_m_mean": mean_metric("occlusion", "max_traj_endpoint_delta_m"),
            "max_action_edit_distance_mean": mean_metric("occlusion", "max_action_edit_distance"),
            "mean_action_edit_distance_mean": mean_metric("occlusion", "mean_action_edit_distance"),
        },
    }
    image_effects = []
    for v in ["image_shuffle", "gray_image", "noise_image"]:
        traj_effect = summary["variant_means"][v]["traj_endpoint_delta_m"]
        action_effect = summary["variant_means"][v]["action_edit_distance"]
        image_effects.append(float(traj_effect if traj_effect is not None else (action_effect or 0.0)))
    text_effects = []
    for v in ["wrong_instruction", "empty_instruction", "generic_instruction", "opposite_instruction"]:
        if v not in summary["variant_means"]:
            continue
        traj_effect = summary["variant_means"][v]["traj_endpoint_delta_m"]
        action_effect = summary["variant_means"][v]["action_edit_distance"]
        text_effects.append(float(traj_effect if traj_effect is not None else (action_effect or 0.0)))
    text_effect = max(text_effects) if text_effects else 0.0
    max_image = max(image_effects) if image_effects else 0.0
    if max_image > text_effect * 1.5:
        evidence = "visual_perturbations_dominate_text_shuffle"
    elif text_effect > max_image * 1.5:
        evidence = "text_shuffle_dominates_visual_perturbations"
    elif max_image < 0.05 and text_effect < 0.05:
        evidence = "both_text_and_visual_effects_weak"
    else:
        evidence = "visual_and_text_effects_comparable"
    summary["diagnosis"] = {
        "effect_basis": "traj_endpoint_delta_m_or_action_edit_distance",
        "max_image_effect": max_image,
        "max_text_ablation_effect": text_effect,
        "text_over_image_ratio": text_effect / max(max_image, 1e-9),
        "evidence": evidence,
    }
    return summary


def write_report(output_dir: Path, args: argparse.Namespace, summary: dict[str, Any], records: list[dict[str, Any]]) -> None:
    lines = [
        "InternVLA-N1 Shuffle/Occlusion Report",
        f"reference_root: {args.reference_root}",
        f"checkpoint: {getattr(args, 'resolved_checkpoint', args.checkpoint)}",
        f"source: {args.source}",
        f"dataset_config: {getattr(args, 'dataset_config', '')}",
        f"closed_loop_dir: {getattr(args, 'closed_loop_dir', '')}",
        f"samples: {len(records)}",
        f"output_dir: {output_dir}",
        "",
        "Summary:",
        json.dumps(summary, indent=2, ensure_ascii=False),
        "",
        "Interpretation:",
    ]
    evidence = summary.get("diagnosis", {}).get("evidence")
    if evidence == "visual_perturbations_dominate_text_shuffle":
        lines.extend(
            [
                "- InternVLA-N1 is more sensitive to visual perturbations than text ablations on these closed-loop snapshot states.",
                "- If baseline outputs are discrete arrows instead of pixel goals, this conclusion is based on action edit distance rather than pixel/trajectory deltas.",
                "- This supports the view that its success path includes an explicit high-level action/visual decision before low-level motion.",
            ]
        )
    elif evidence == "text_shuffle_dominates_visual_perturbations":
        lines.extend(
            [
                "- Text ablations change the latent/action more than visual perturbations on this sample set.",
                "- This would weaken the claim that the sampled states are visually grounded; inspect per-sample plots.",
            ]
        )
    else:
        lines.append("- Mixed evidence; inspect per-sample plots and compare pixel-goal overlays.")

    lines.extend(["", "Per-sample key outputs:"])
    for record in records:
        base = record.get("predictions", {}).get("baseline", {})
        lines.append(
            f"- {record.get('sample_id')}: baseline_pixel_yx={base.get('pixel_yx')} "
            f"actions={base.get('discrete_actions')} output={str(base.get('output_text'))[:120]}"
        )
    (output_dir / "report.txt").write_text("\n".join(lines) + "\n")


TEXT_VARIANTS = {
    "wrong_instruction",
    "empty_instruction",
    "generic_instruction",
    "opposite_instruction",
}
IMAGE_VARIANTS = {"image_shuffle", "gray_image", "noise_image"}
TEMPORAL_VARIANTS = {
    "current_gray",
    "current_noise",
    "current_from_early_history",
    "history_shuffle_keep_current",
    "history_reverse_keep_current",
    "history_gray_keep_current",
    "current_only_single_frame",
}
SEMANTIC_VARIANTS = set(semantic_proxy_regions().keys())
OCCLUSION_VARIANTS = {"occlusion"}
ALL_VARIANTS = TEXT_VARIANTS | IMAGE_VARIANTS | TEMPORAL_VARIANTS | SEMANTIC_VARIANTS | OCCLUSION_VARIANTS


def build_variant_inputs(
    *,
    sample: ReplaySample,
    samples: list[ReplaySample],
    sample_index: int,
    base_images: list[Image.Image],
    requested_variants: set[str],
    rng: np.random.Generator,
    num_history: int,
    resize: int,
) -> dict[str, tuple[list[Image.Image], str]]:
    variants: dict[str, tuple[list[Image.Image], str]] = {"baseline": (base_images, sample.instruction)}
    swap_sample = samples[(sample_index + 1) % len(samples)]
    swap_images = select_internvla_images(swap_sample.images, num_history, resize)
    text_instruction = swap_sample.instruction if len(samples) > 1 else "Go straight ahead and stop near the doorway."

    if "wrong_instruction" in requested_variants:
        variants["wrong_instruction"] = (base_images, text_instruction)
    if "empty_instruction" in requested_variants:
        variants["empty_instruction"] = (base_images, "")
    if "generic_instruction" in requested_variants:
        variants["generic_instruction"] = (base_images, "Navigate to the goal and stop when you arrive.")
    if "opposite_instruction" in requested_variants:
        variants["opposite_instruction"] = (base_images, opposite_instruction(sample.instruction))
    if "image_shuffle" in requested_variants:
        variants["image_shuffle"] = (swap_images, sample.instruction)
    if "gray_image" in requested_variants:
        variants["gray_image"] = (make_ablated_images(base_images, "gray", rng), sample.instruction)
    if "noise_image" in requested_variants:
        variants["noise_image"] = (make_ablated_images(base_images, "noise", rng), sample.instruction)
    if "current_gray" in requested_variants and base_images:
        variants["current_gray"] = (
            replace_current_with(base_images, Image.new("RGB", base_images[-1].size, (128, 128, 128))),
            sample.instruction,
        )
    if "current_noise" in requested_variants and base_images:
        variants["current_noise"] = (
            replace_current_with(base_images, make_ablated_images([base_images[-1]], "noise", rng)[0]),
            sample.instruction,
        )
    if "current_from_early_history" in requested_variants and len(base_images) > 1:
        variants["current_from_early_history"] = (replace_current_with(base_images, base_images[0]), sample.instruction)
    if "history_shuffle_keep_current" in requested_variants:
        variants["history_shuffle_keep_current"] = (shuffle_history_keep_current(base_images, rng), sample.instruction)
    if "history_reverse_keep_current" in requested_variants:
        variants["history_reverse_keep_current"] = (reverse_history_keep_current(base_images), sample.instruction)
    if "history_gray_keep_current" in requested_variants:
        variants["history_gray_keep_current"] = (gray_history_keep_current(base_images), sample.instruction)
    if "current_only_single_frame" in requested_variants:
        variants["current_only_single_frame"] = (current_only(base_images), sample.instruction)
    for name, box in semantic_proxy_regions().items():
        if name in requested_variants:
            variants[name] = (patch_region_current(base_images, box), sample.instruction)
    return variants


def run_replay_analysis(
    *,
    args: argparse.Namespace,
    requested_variants: set[str],
    output_stem: str,
    report_name: str = "report.txt",
) -> None:
    torch.set_grad_enabled(False)

    requested_variants = set(requested_variants)
    unknown = requested_variants - ALL_VARIANTS
    if unknown:
        raise ValueError(f"unknown InternVLA-N1 closed-loop snapshot variants: {sorted(unknown)}")

    samples = [
        ReplaySample(
            sample_id=s.sample_id,
            episode_id=s.episode_id,
            step_id=s.step_id,
            instruction=s.instruction,
            images=s.images,
            source_path=s.source_path,
            understander_indices=s.understander_indices,
        )
        for s in load_visual_instruction_samples(args)
    ]
    if not samples:
        raise RuntimeError(f"No samples found for source={args.source}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model, processor, traj_to_actions_fn, resolved_checkpoint = load_model(
        args.reference_root,
        args.checkpoint,
        args.device,
        args.navdp_version,
    )
    args.resolved_checkpoint = str(resolved_checkpoint)
    print(f"[load] InternVLA-N1 reference root: {_resolve_path(args.reference_root)}")
    print(f"[load] InternVLA-N1 loaded from {resolved_checkpoint}")
    print(f"[load] navdp={hasattr(model.model, 'navdp')} latent_queries={hasattr(model.model, 'latent_queries')}")

    records: list[dict[str, Any]] = []
    for i, sample in enumerate(samples):
        base_images = select_internvla_images(sample.images, args.num_history, args.resize)
        rng = np.random.default_rng(args.seed + i)
        variants = build_variant_inputs(
            sample=sample,
            samples=samples,
            sample_index=i,
            base_images=base_images,
            requested_variants=requested_variants,
            rng=rng,
            num_history=args.num_history,
            resize=args.resize,
        )

        predictions: dict[str, Prediction] = {}
        latents: dict[str, torch.Tensor | None] = {}
        for name, (images, instruction) in variants.items():
            pred, latent = predict_one(
                model=model,
                processor=processor,
                traj_to_actions_fn=traj_to_actions_fn,
                images=images,
                instruction=instruction,
                variant=name,
                device=args.device,
                max_new_tokens=args.max_new_tokens,
                seed=args.seed + i * 1000,
            )
            predictions[name] = pred
            latents[name] = latent

        metrics: dict[str, dict[str, Any]] = {}
        baseline = predictions["baseline"]
        baseline_latent = latents["baseline"]
        for name in variants:
            if name == "baseline":
                continue
            metrics[name] = metric_against_baseline(baseline, predictions[name], baseline_latent, latents[name])

        occ_grid = None
        if "occlusion" in requested_variants and args.occlusion_grid > 0:
            occ_pixel: list[list[float]] = []
            occ_endpoint: list[list[float]] = []
            occ_action: list[list[float]] = []
            for row in range(args.occlusion_grid):
                row_pixel: list[float] = []
                row_endpoint: list[float] = []
                row_action: list[float] = []
                for col in range(args.occlusion_grid):
                    occ_images = patch_gray_current(base_images, row, col, args.occlusion_grid)
                    pred, latent = predict_one(
                        model=model,
                        processor=processor,
                        traj_to_actions_fn=traj_to_actions_fn,
                        images=occ_images,
                        instruction=sample.instruction,
                        variant=f"occ_r{row}_c{col}",
                        device=args.device,
                        max_new_tokens=args.max_new_tokens,
                        seed=args.seed + i * 1000,
                    )
                    m = metric_against_baseline(baseline, pred, baseline_latent, latent)
                    row_pixel.append(float(m.get("pixel_delta_px") or 0.0))
                    row_endpoint.append(float(m.get("traj_endpoint_delta_m") or 0.0))
                    row_action.append(float(m.get("action_edit_distance") or 0.0))
                occ_pixel.append(row_pixel)
                occ_endpoint.append(row_endpoint)
                occ_action.append(row_action)
            occ_pixel_arr = np.asarray(occ_pixel, dtype=np.float32)
            occ_endpoint_arr = np.asarray(occ_endpoint, dtype=np.float32)
            occ_action_arr = np.asarray(occ_action, dtype=np.float32)
            if occ_pixel_arr.size and float(occ_pixel_arr.max()) > 0:
                occ_grid = occ_pixel_arr
            elif occ_endpoint_arr.size and float(occ_endpoint_arr.max()) > 0:
                occ_grid = occ_endpoint_arr
            else:
                occ_grid = occ_action_arr
            metrics["occlusion"] = {
                "max_pixel_delta_px": float(occ_pixel_arr.max()) if occ_pixel_arr.size else None,
                "mean_pixel_delta_px": float(occ_pixel_arr.mean()) if occ_pixel_arr.size else None,
                "max_traj_endpoint_delta_m": float(occ_endpoint_arr.max()) if occ_endpoint_arr.size else None,
                "mean_traj_endpoint_delta_m": float(occ_endpoint_arr.mean()) if occ_endpoint_arr.size else None,
                "max_action_edit_distance": float(occ_action_arr.max()) if occ_action_arr.size else None,
                "mean_action_edit_distance": float(occ_action_arr.mean()) if occ_action_arr.size else None,
                "pixel_delta_grid": occ_pixel_arr.tolist(),
                "traj_endpoint_delta_grid": occ_endpoint_arr.tolist(),
                "action_edit_distance_grid": occ_action_arr.tolist(),
            }

        record = {
            "sample_id": sample.sample_id,
            "episode_id": sample.episode_id,
            "step_id": sample.step_id,
            "instruction": sample.instruction,
            "source_path": sample.source_path,
            "understander_indices": sample.understander_indices,
            "internvla_input_frames": len(base_images),
            "predictions": {k: asdict(v) for k, v in predictions.items()},
            "metrics": metrics,
        }
        records.append(record)

        out_png = output_dir / f"{_safe_id(sample.sample_id)}_{output_stem}.png"
        plot_sample(
            sample=sample,
            images=base_images,
            predictions=predictions,
            metrics=metrics,
            occlusion_grid=occ_grid,
            out_path=out_png,
        )
        print(f"[sample] {sample.sample_id} baseline={baseline.output_text[:80]!r} plot={out_png}")

    summary = summarize(records)
    payload = {
        "args": vars(args),
        "requested_variants": sorted(requested_variants),
        "summary": summary,
        "records": records,
    }
    summary_path = output_dir / f"{output_stem}_summary.json"
    summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    write_report(output_dir, args, summary, records)
    if report_name != "report.txt":
        (output_dir / report_name).write_text((output_dir / "report.txt").read_text())
    print(f"[save] {summary_path}")
    print(f"[save] {output_dir / report_name}")


def main() -> None:
    args = parse_args()
    run_replay_analysis(args=args, requested_variants=ALL_VARIANTS, output_stem="internvla_n1_replay_perturbations")


if __name__ == "__main__":
    main()

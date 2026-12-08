"""``enactive gpu``: detect local GPUs and recommend accelerate configs."""

from __future__ import annotations

import argparse

from ..core.gpu import (
    DEFAULT_BASE_OVERHEAD_GB,
    GPU_PROFILES,
    detect_gpus,
    pick_accelerate_for_profile,
)
from ..core.presets import PresetResolver
from enactive.core.config.accelerate_materialization import preferred_accelerate_backend_for_training


def _print_table(rows: list[tuple[str, str, str, str]]) -> None:
    """Tiny ASCII table; avoids pulling in tabulate."""
    if not rows:
        return
    widths = [max(len(r[col]) for r in rows) for col in range(len(rows[0]))]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    for row in rows:
        print(fmt.format(*row))


def gpu(args) -> int:
    info = detect_gpus()
    if info is None:
        print("enactive gpu: nvidia-smi unavailable or no GPU detected", flush=True)
        return 1

    print(
        f"Detected: {info.count} × {info.name}  "
        f"≈{info.vram_gb:.0f} GB/card  family={info.family}"
    )
    profile = str(args.profile)
    profile_spec = GPU_PROFILES[profile]
    print(
        f"Profile: {profile}  safety={float(profile_spec['safety']):.0%}  "
        f"extra_overhead={float(profile_spec['extra_overhead_gb']):+.0f} GB/card"
    )
    print(f"Default base overhead: {DEFAULT_BASE_OVERHEAD_GB:.0f} GB/card")
    print()

    resolver = PresetResolver(args.repo)
    models_data = resolver.load("models")
    accelerate_data = resolver.load("accelerate")
    accelerate_entries = accelerate_data.get("entries") or {}

    entries = models_data.get("entries") or {}
    if args.model:
        # PresetResolver keeps the user-typed name on ConfigRef; resolve back
        # to the canonical entry by matching path.
        ref = resolver.resolve("models", args.model)
        entry_names = [n for n, e in entries.items() if str(e.get("path")) == str(ref.path.relative_to(args.repo))]
        if not entry_names:
            entry_names = [ref.name]
    else:
        entry_names = sorted(entries.keys())

    rows: list[tuple[str, str, str, str]] = [
        ("MODEL PRESET", "vram/sample", "BEST B", "RECOMMEND"),
    ]
    for name in entry_names:
        entry = entries.get(name) or {}
        per_sample = entry.get("vram_per_sample_gb")
        overhead = entry.get("base_vram_overhead_gb", DEFAULT_BASE_OVERHEAD_GB)
        if per_sample is None:
            rows.append((name, "n/a", "n/a", "(missing vram_per_sample_gb)"))
            continue
        prefer_backend = preferred_accelerate_backend_for_training(model_preset_entry=entry)
        result = pick_accelerate_for_profile(
            gpu=info,
            vram_per_sample_gb=float(per_sample),
            base_overhead_gb=float(overhead),
            accelerate_entries=accelerate_entries,
            profile=profile,
            prefer_backend=prefer_backend,
        )
        rec = result["preset_name"] or f"(no g{info.count} topology preset)"
        rows.append(
            (
                name,
                f"{float(per_sample):.1f} GB",
                f"b{result['best_batch']}",
                rec,
            )
        )

    _print_table(rows)
    if args.verbose:
        print()
        print("Use `enactive train <model> --auto` to apply the recommended accelerate config.")
    return 0


def register(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        help="只针对某个 model preset 给建议；不传则列出全部。",
    )
    parser.add_argument(
        "--profile",
        default="balanced",
        choices=sorted(GPU_PROFILES),
        help="显存推荐策略：safe 更保守，balanced 默认，aggressive 更激进。",
    )
    parser.set_defaults(func=gpu)

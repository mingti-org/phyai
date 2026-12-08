from __future__ import annotations

import torch

from enactive.core.common.training_rng import require_training_rng_key, training_rng_seed


def attach_flow_training_seeds(
    batch: dict,
    *,
    domains: tuple[str, ...],
) -> dict:
    """Attach sample-stable flow seeds to a collated training batch."""

    sample_meta = batch.get("sample_meta")
    if not isinstance(sample_meta, list) or not sample_meta:
        raise KeyError("flow training batches require non-empty sample_meta")
    rng_keys = [require_training_rng_key(meta) for meta in sample_meta]
    adapted = dict(batch)
    for domain in domains:
        adapted[f"{domain}_seeds"] = torch.tensor(
            [training_rng_seed(key, domain=domain) for key in rng_keys],
            dtype=torch.long,
        )
    return adapted


def sample_rtc_training_prefix_lengths(
    action_mask: torch.Tensor,
    max_delay_steps: int,
    *,
    prefix_lengths: torch.Tensor | None = None,
    seeds: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample trained-RTC prefixes while preserving one valid postfix step."""

    batch_size, horizon = action_mask.shape[:2]
    if not 0 < max_delay_steps < horizon:
        raise ValueError(
            "trained RTC requires 0 < max_delay_steps < action horizon; "
            f"got max_delay_steps={max_delay_steps}, horizon={horizon}"
        )
    if (prefix_lengths is None) == (seeds is None):
        raise ValueError("Provide exactly one of RTC prefix_lengths or per-sample seeds")
    if seeds is not None:
        seed_values = seeds.detach().reshape(-1).to(device="cpu", dtype=torch.long)
        if seed_values.shape != (batch_size,):
            raise ValueError(
                "RTC prefix seed count must match batch size: "
                f"{seed_values.numel()} != {batch_size}"
            )
        draws = []
        for seed in seed_values.tolist():
            generator = torch.Generator(device=action_mask.device)
            generator.manual_seed(int(seed))
            draw = torch.randint(
                0,
                max_delay_steps + 1,
                (1,),
                device=action_mask.device,
                generator=generator,
            )
            draws.append(draw)
        sampled = torch.cat(draws, dim=0)
    else:
        assert prefix_lengths is not None
        sampled = prefix_lengths.to(
            device=action_mask.device,
            dtype=torch.long,
        ).reshape(-1)
        if sampled.shape != (batch_size,):
            raise ValueError(f"RTC prefix lengths must have shape [{batch_size}], got {tuple(sampled.shape)}")
        if torch.any(sampled < 0) or torch.any(sampled > max_delay_steps):
            raise ValueError(f"RTC prefix lengths must be within the trained range [0, {max_delay_steps}]")

    valid_steps = action_mask.detach().to(dtype=torch.bool).any(dim=-1).sum(dim=-1)
    max_valid_prefix = (valid_steps - 1).clamp(min=0, max=max_delay_steps)
    return torch.minimum(sampled, max_valid_prefix)


__all__ = [
    "attach_flow_training_seeds",
    "sample_rtc_training_prefix_lengths",
]

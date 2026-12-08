from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path
from typing import Callable

from safetensors.torch import save_file
import torch
import torch.nn.functional as F
from transformers.optimization import get_scheduler


PROBE_KEYS = (
    "action_proj_in.dec_pos",
    "time_ins_embed.out_net.0.weight",
    "transformer_blocks.0.attn.to_q.weight",
    "transformer_blocks.5.norm1_obs.linear.weight",
    "action_proj_out.linear.weight",
)


def _probe(tensor: torch.Tensor) -> dict[str, float]:
    value = tensor.detach().float()
    return {
        "sum": float(value.sum().item()),
        "l2": float(torch.linalg.vector_norm(value).item()),
        "max_abs": float(value.abs().max().item()),
    }


def run_lockstep_steps(
    *,
    model: torch.nn.Module,
    forward: Callable[[dict[str, torch.Tensor]], torch.Tensor],
    fixture_dir: str | Path,
    output_dir: str | Path,
    num_steps: int,
    device: torch.device,
    learning_rate: float,
    warmup_steps: int,
    max_grad_norm: float,
    snapshot_steps: set[int],
) -> dict:
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    model.to(device=device, dtype=torch.float32)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        betas=(0.9, 0.999),
        weight_decay=0.0,
        eps=1e-8,
    )
    scheduler = get_scheduler(
        "constant",
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max(num_steps, warmup_steps + 1),
    )
    records = []
    for step_index in range(num_steps):
        fixture_path = Path(fixture_dir) / f"step-{step_index:06d}.pt"
        fixture = torch.load(fixture_path, map_location="cpu", weights_only=True)
        fixture = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in fixture.items()
        }
        seed = int(fixture["dropout_seed"])
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        optimizer.zero_grad(set_to_none=True)
        autocast = (
            torch.autocast(device_type=device.type, dtype=torch.bfloat16)
            if device.type in {"cpu", "cuda"}
            else nullcontext()
        )
        with autocast:
            prediction = forward(fixture)
            target = fixture["noise"] - fixture["action"]
            element_loss = F.mse_loss(prediction.float(), target.float(), reduction="none")
            loss_mask = fixture["action_mask"]
            if "rtc_prefix_lengths" in fixture:
                prefix_mask = (
                    torch.arange(
                        fixture["action"].shape[1],
                        device=device,
                    )[None, :]
                    < fixture["rtc_prefix_lengths"][:, None]
                )
                loss_mask = loss_mask * (~prefix_mask).unsqueeze(-1).to(loss_mask.dtype)
            per_dim_loss = (element_loss * loss_mask).sum(dim=1).mean(dim=0)
            action_dim = int(fixture["action"].shape[-1])
            if action_dim == 7:
                weights = per_dim_loss.new_tensor([0.1] * 3 + [0.2] * 3 + [0.1])
                loss = (per_dim_loss * weights).sum()
            else:
                loss = per_dim_loss.mean()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        learning_rate_used = float(optimizer.param_groups[0]["lr"])
        grad_probes = {key: _probe(dict(model.named_parameters())[key].grad) for key in PROBE_KEYS}
        optimizer.step()
        scheduler.step()
        parameter_probes = {key: _probe(model.state_dict()[key]) for key in PROBE_KEYS}
        step_number = step_index + 1
        if step_number in snapshot_steps:
            save_file(
                {key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()},
                output_dir / f"step-{step_number:06d}.safetensors",
            )
        records.append(
            {
                "step": step_number,
                "loss": float(loss.detach().item()),
                "grad_norm": float(grad_norm.detach().item()),
                "learning_rate": learning_rate_used,
                "gradient_probes": grad_probes,
                "parameter_probes": parameter_probes,
            }
        )
    report = {"num_steps": num_steps, "steps": records}
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


__all__ = ["PROBE_KEYS", "run_lockstep_steps"]

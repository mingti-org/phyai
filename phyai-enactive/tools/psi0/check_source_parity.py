from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

from enactive.modeling.models.common.flow_matching_config import FlowmatchingGeneratorConfig
from enactive.modeling.models.conditioned.joint_attention_dit import (
    JointAttentionFlowMatchingGenerator,
    JointAttentionDiT,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare the official action-header source with the Enactive component."
    )
    parser.add_argument("--reference-root", default="../reference/Psi0")
    parser.add_argument("--output")
    return parser.parse_args()


def _models(action_transformer_cls):
    kwargs = {
        "attention_head_dim": 8,
        "num_attention_heads": 2,
        "action_num_blocks": 6,
        "action_pred_horizon": 3,
        "action_dim": 4,
        "action_hidden_dim": 16,
        "action_nheads": 2,
        "n_conditions": 0,
        "odim": 4,
        "view_feature_dim": 8,
        "use_film": False,
        "combined_temb": False,
    }
    torch.manual_seed(123)
    reference = action_transformer_cls(**kwargs)
    torch.manual_seed(123)
    enactive = JointAttentionFlowMatchingGenerator(
        FlowmatchingGeneratorConfig(
            action_dim=4,
            action_horizon=3,
            max_state_dim=4,
            und_embedding_dim=8,
            num_timestep_buckets=1000,
            num_inference_timesteps=10,
            state_input_mode="gen",
            joint_hidden_dim=16,
            joint_num_blocks=6,
            joint_num_attention_heads=2,
            joint_attention_head_dim=8,
            joint_time_dim=256,
        )
    )
    return reference, enactive


def _run_once(
    action_transformer_cls,
    *,
    bf16_compute: bool,
    rtc_prefix_lengths: torch.Tensor | None = None,
) -> dict:
    reference, enactive = _models(action_transformer_cls)
    initial_mismatches = [
        key for key, value in reference.state_dict().items() if not torch.equal(value, enactive.state_dict()[key])
    ]
    parameter_order_equal = [name for name, _ in reference.named_parameters()] == [
        name for name, _ in enactive.named_parameters()
    ]
    torch.manual_seed(456)
    action = torch.randn(2, 3, 4)
    noise = torch.randn_like(action)
    sigmas = torch.tensor([0.2, 0.8])
    loss_mask = torch.ones_like(action)
    model_sigmas = sigmas
    if rtc_prefix_lengths is not None:
        prefix_mask = (
            torch.arange(action.shape[1])[None, :] < rtc_prefix_lengths[:, None]
        )
        model_sigmas = sigmas[:, None].expand(-1, action.shape[1]).clone()
        model_sigmas.masked_fill_(prefix_mask, 0.0)
        loss_mask = loss_mask * (~prefix_mask).unsqueeze(-1)
    mixing_sigmas = model_sigmas
    while mixing_sigmas.ndim < action.ndim:
        mixing_sigmas = mixing_sigmas.unsqueeze(-1)
    noisy_action = (1 - mixing_sigmas) * action + mixing_sigmas * noise
    hidden = torch.randn(2, 5, 8)
    state = torch.randn(2, 1, 4)
    attention_mask = torch.ones(2, 5, dtype=torch.float32)
    target = noise - action
    optimizers = [
        torch.optim.AdamW(
            model.parameters(),
            lr=1e-4,
            betas=(0.9, 0.999),
            weight_decay=0.0,
            eps=1e-8,
        )
        for model in (reference, enactive)
    ]
    results = []
    for model, optimizer, is_reference in (
        (reference, optimizers[0], True),
        (enactive, optimizers[1], False),
    ):
        model.train()
        torch.manual_seed(777)
        optimizer.zero_grad(set_to_none=True)
        autocast = torch.autocast(device_type="cpu", dtype=torch.bfloat16) if bf16_compute else nullcontext()
        with autocast:
            if is_reference:
                prediction = model(
                    hidden_states=None,
                    timestep=model_sigmas * 1000,
                    joint_attention_kwargs={
                        "action_hidden_embeds": noisy_action,
                        "views": hidden.unsqueeze(1),
                        "obs": state,
                        "traj2ds": None,
                    },
                    vlm_attn_mask=attention_mask,
                    return_dict=True,
                ).action
            else:
                prediction = JointAttentionDiT.forward(
                    model,
                    action_samples=noisy_action,
                    observation_tokens=hidden.unsqueeze(1),
                    state=state,
                    timestep=model_sigmas * 1000,
                    attention_mask=attention_mask,
                )
            loss = (
                (
                    F.mse_loss(
                        prediction.float(),
                        target.float(),
                        reduction="none",
                    )
                    * loss_mask
                )
                .sum(1)
                .mean(0)
                .mean()
            )
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        results.append((prediction, loss, grad_norm))
    post_step_mismatches = []
    for key, value in reference.state_dict().items():
        max_abs = float((value - enactive.state_dict()[key]).abs().max().item())
        if max_abs != 0.0:
            post_step_mismatches.append({"key": key, "max_abs": max_abs})
    report = {
        "compute": "bf16" if bf16_compute else "fp32",
        "rtc_prefix_lengths": (
            rtc_prefix_lengths.tolist() if rtc_prefix_lengths is not None else None
        ),
        "initial_state_mismatches": initial_mismatches,
        "parameter_order_equal": parameter_order_equal,
        "forward_max_abs": float((results[0][0] - results[1][0]).abs().max().item()),
        "loss_abs": abs(float(results[0][1].item()) - float(results[1][1].item())),
        "grad_norm_abs": abs(float(results[0][2].item()) - float(results[1][2].item())),
        "post_step_parameter_mismatches": post_step_mismatches,
    }
    report["ok"] = (
        not initial_mismatches
        and parameter_order_equal
        and report["forward_max_abs"] == 0.0
        and report["loss_abs"] == 0.0
        and report["grad_norm_abs"] == 0.0
        and not post_step_mismatches
    )
    return report


def main() -> int:
    args = parse_args()
    source_root = Path(args.reference_root).expanduser().resolve() / "src"
    sys.path.insert(0, str(source_root))
    from psi.models.psi0 import ActionTransformerModel

    cases = [
        _run_once(ActionTransformerModel, bf16_compute=False),
        _run_once(ActionTransformerModel, bf16_compute=True),
        _run_once(
            ActionTransformerModel,
            bf16_compute=True,
            rtc_prefix_lengths=torch.tensor([1, 2]),
        ),
    ]
    report = {
        "schema": "psi0_action_header_source_parity",
        "version": 1,
        "reference_root": str(source_root.parent),
        "cases": cases,
        "ok": all(case["ok"] for case in cases),
    }
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        output = Path(args.output).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

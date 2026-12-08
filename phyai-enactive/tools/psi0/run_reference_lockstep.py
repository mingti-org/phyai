from __future__ import annotations

import argparse

from safetensors import safe_open
import torch

from tools.psi0.checkpoint import resolve_action_tensor_file
from tools.psi0.lockstep_common import run_lockstep_steps


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run official Psi0 action-header train steps.")
    parser.add_argument("--action-checkpoint", required=True)
    parser.add_argument("--fixture-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-steps", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--snapshot-steps", default="1")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    from psi.models.psi0 import ActionTransformerModel

    action_file = resolve_action_tensor_file(args.action_checkpoint)
    with safe_open(action_file, framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        if any(key.startswith("action_header.") for key in keys):
            action_state = {
                key.removeprefix("action_header."): handle.get_tensor(key)
                for key in keys
                if key.startswith("action_header.")
            }
        else:
            action_state = {key: handle.get_tensor(key) for key in keys}
    action_horizon = int(action_state["action_proj_in.dec_pos"].shape[0])
    action_dim = int(action_state["action_proj_out.linear.weight"].shape[0])
    model = ActionTransformerModel(
        action_num_blocks=6,
        action_pred_horizon=action_horizon,
        action_dim=action_dim,
        action_hidden_dim=1536,
        action_nheads=24,
        n_conditions=0,
        odim=action_dim,
        view_feature_dim=2048,
        use_film=False,
        combined_temb=False,
    )
    model.load_state_dict(
        action_state,
        strict=True,
    )

    def forward(fixture):
        sigmas = fixture["sigmas"]
        timestep = sigmas * 1000
        if "rtc_prefix_lengths" in fixture:
            prefix_mask = (
                torch.arange(action_horizon, device=sigmas.device)[None, :]
                < fixture["rtc_prefix_lengths"][:, None]
            )
            sigmas = sigmas[:, None].expand(-1, action_horizon).clone()
            sigmas.masked_fill_(prefix_mask, 0.0)
            timestep = sigmas * 1000
        sigma = sigmas
        while sigma.ndim < fixture["action"].ndim:
            sigma = sigma.unsqueeze(-1)
        noisy_action = (1 - sigma) * fixture["action"] + sigma * fixture["noise"]
        return model(
            hidden_states=None,
            timestep=timestep,
            joint_attention_kwargs={
                "action_hidden_embeds": noisy_action,
                "views": fixture["vlm_hidden_states"].unsqueeze(1),
                "obs": fixture["state"],
                "traj2ds": None,
            },
            vlm_attn_mask=fixture["attention_mask"],
            return_dict=True,
        ).action

    snapshots = {int(value) for value in args.snapshot_steps.split(",") if value}
    run_lockstep_steps(
        model=model,
        forward=forward,
        fixture_dir=args.fixture_dir,
        output_dir=args.output_dir,
        num_steps=args.num_steps,
        device=torch.device(args.device),
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        max_grad_norm=args.max_grad_norm,
        snapshot_steps=snapshots,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

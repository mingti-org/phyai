from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import BatchFeature

from enactive.modeling.models.common.flow_matching_config import FlowmatchingGeneratorConfig
from enactive.modeling.models.conditioned.assembly import (
    CONDITIONED_CONDITION_PROJECTOR_IDENTITY,
    CONDITIONED_CONDITION_SOURCE_UNDERSTANDER_HIDDEN_STATES,
)
from enactive.modeling.models.conditioned.config import ConditionedConfig
from enactive.modeling.models.conditioned.joint_attention_dit import (
    JointAttentionFlowMatchingGenerator,
)
from enactive.modeling.models.conditioned.model import ConditionedModel
from tools.psi0.checkpoint import read_tensor, tensor_index
from tools.psi0.lockstep_common import run_lockstep_steps


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Enactive joint-attention DiT train steps.")
    parser.add_argument("--enactive-checkpoint", required=True)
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
    checkpoint = Path(args.enactive_checkpoint).expanduser().resolve()
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    policy_config = ConditionedConfig(**config)
    assembly = policy_config.conditioned_assembly
    if (
        assembly.condition_source != CONDITIONED_CONDITION_SOURCE_UNDERSTANDER_HIDDEN_STATES
        or assembly.condition_projector != CONDITIONED_CONDITION_PROJECTOR_IDENTITY
    ):
        raise ValueError(
            "Psi0 lockstep requires the official hidden-state + identity condition contract"
        )
    condition_adapter = object.__new__(ConditionedModel)
    torch.nn.Module.__init__(condition_adapter)
    condition_adapter.config = policy_config
    condition_adapter.conditioned_assembly = assembly
    condition_adapter.vlm_layer_index = int(policy_config.conditioned_condition_layer_index)
    condition_adapter.num_latent_tokens = int(policy_config.num_latent_tokens)
    condition_adapter.condition_projector_type = assembly.condition_projector
    condition_adapter.bridge_use_two_stream = False
    condition_adapter.bridge = torch.nn.Identity()
    generator_cfg = FlowmatchingGeneratorConfig(**config["dit_config"]["generator_cfg"])
    model = JointAttentionFlowMatchingGenerator(generator_cfg)
    index = tensor_index(checkpoint)
    prefix = "generator.flow_model."
    state = {key.removeprefix(prefix): read_tensor(index, key) for key in index if key.startswith(prefix)}
    model.load_state_dict(state, strict=True)

    def forward(fixture):
        fixture_hidden = fixture["vlm_hidden_states"]
        condition_tokens, condition_mask = condition_adapter._condition_from_vlm_output(
            vlm_out=SimpleNamespace(hidden_states=(fixture_hidden,)),
            input_ids=torch.zeros(
                fixture_hidden.shape[:2],
                device=fixture_hidden.device,
                dtype=torch.long,
            ),
            attention_mask=fixture["attention_mask"],
        )
        output = model(
            condition=BatchFeature(
                data={
                    "nav_embeddings": condition_tokens,
                    "attention_mask": condition_mask,
                }
            ),
            observation=BatchFeature(data={}),
            action_input=BatchFeature(
                data={
                    "state": fixture["state"],
                    "action": fixture["action"],
                    "action_mask": fixture["action_mask"],
                }
            ),
            noise=fixture["noise"],
            sigmas=fixture["sigmas"],
            rtc_prefix_lengths=fixture.get("rtc_prefix_lengths"),
        )
        return output["prediction"]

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

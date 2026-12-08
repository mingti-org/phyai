"""Complete Model selection for the small Stage 1 checkpoint fixtures."""

from copy import deepcopy


def tiny_rlt_model(*, rlt=None, rlt_head=None) -> dict:
    return {"model": {
        "model_type": "layerwise",
        "generator_core": "action_flow",
        "rlt": deepcopy(rlt) if rlt is not None else {"embed_dim": 8},
        "rlt_head": deepcopy(rlt_head) if rlt_head is not None else {
            "component_type": "rlt_actor_critic",
            "component_version": 1,
            "actor": {"hidden_dims": [16, 16], "output_activation": "tanh", "action_std": 0.002},
            "critic": {"hidden_dims": [16, 16], "num_q_heads": 2, "input_projection": None},
        },
    }}

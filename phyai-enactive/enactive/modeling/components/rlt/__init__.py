"""Portable RLT Actor-Critic component and its checkpoint-facing configuration."""

from enactive.modeling.models.common.component_factory import register_component_type

from .config import RLT_ACTOR_CRITIC, bind_rlt_actor_critic_inputs, normalize_rlt_actor_critic_model, normalize_rlt_policy_model

register_component_type(
    RLT_ACTOR_CRITIC,
    "enactive.modeling.components.rlt.model:RLTActorCriticComponent",
    recursive=False,
    model_config_normalizer="enactive.modeling.components.rlt.config:normalize_rlt_actor_critic_model",
)

__all__ = ["RLT_ACTOR_CRITIC", "bind_rlt_actor_critic_inputs", "normalize_rlt_actor_critic_model", "normalize_rlt_policy_model"]

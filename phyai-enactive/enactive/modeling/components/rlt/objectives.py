"""Actor–Critic loss hooks, with objective weights supplied by the training Runtime."""

from torch.nn import functional as functional

from enactive.modeling.models.common.rlt_imitation import masked_mean


def offline_actor_critic_loss(
    policy, *, obs, valid_mask, actions, returns, bc_weight, mc_weight, reference_dropout, train_actor,
):
    actor = policy.actor
    target = actor.encoding.encode(actions, obs["proprio"]).masked_fill(~valid_mask[..., None], 0).detach()
    predicted_returns = policy.q_values({**obs, "valid_mask": valid_mask}, target)
    critic_loss = mc_weight * functional.mse_loss(predicted_returns, returns.detach().expand_as(predicted_returns))
    if not train_actor:
        return {"loss": critic_loss, "loss_critic": critic_loss.detach()}
    predicted_actions = actor(obs, deterministic=True, reference_dropout=reference_dropout)
    behavior_loss = masked_mean((predicted_actions - target).square(), valid_mask)
    return {
        "loss": critic_loss + bc_weight * behavior_loss,
        "loss_action": bc_weight * behavior_loss,
        "loss_critic": critic_loss.detach(),
        "bc_mse": behavior_loss.detach(),
    }

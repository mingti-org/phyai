"""Enactive-owned adapters around the read-only RLinf runtime.

Re-exports the modular actor, rollout worker, environment worker, runner,
and loss/advantage implementations.
"""

from __future__ import annotations

from enactive.training.rl.rlinf.actor import EnactiveOnPolicyActor
from enactive.training.rl.rlinf.env_worker import (  # noqa: F401
    EnactiveChunkedEnvWorker,
    EnactiveHabitatEnvWorker,
    EnactiveUEEnvWorker,
    _actions_to_chunk_payload,
    _env_auto_reset,
    _post_env_debug_status,
)
from enactive.training.rl.rlinf.losses import (  # noqa: F401
    ENACTIVE_ROLLOUT_CONTROL_KEY,
    _cfg_value,
    _clip_advantages_for_loss,
    _compute_ppo_critic_loss_safe,
    _episode_metadata,
    _expand_loss_mask_for_tensor,
    _get_worker_audit_logger,
    _masked_grpo_embodied_advantages,
    _mean_metric_values,
    _metric_to_cpu_scalar,
    _policy_loss,
    _record_worker_audit,
    _safe_explained_variance,
    _safe_masked_normalize,
    _safe_worker_log_info,
    _summarize_episode_value,
    filter_policy_advantages_for_loss,
)
from enactive.training.rl.rlinf.rollout_worker import EnactiveRolloutWorker
from enactive.training.rl.rlinf.runners import (
    EnactiveEmbodiedEvalRunner,
    EnactiveEmbodiedRunner,
)

__all__ = [
    "ENACTIVE_ROLLOUT_CONTROL_KEY",
    "EnactiveChunkedEnvWorker",
    "EnactiveEmbodiedEvalRunner",
    "EnactiveEmbodiedRunner",
    "EnactiveOnPolicyActor",
    "EnactiveHabitatEnvWorker",
    "EnactiveUEEnvWorker",
    "EnactiveRolloutWorker",
    "filter_policy_advantages_for_loss",
]

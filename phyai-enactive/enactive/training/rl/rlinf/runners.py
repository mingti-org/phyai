"""Embodied training and evaluation runner adapters for Enactive RLinf runtime."""

from __future__ import annotations

import logging
from pathlib import Path


from rlinf.runners.embodied_eval_runner import EmbodiedEvalRunner
from rlinf.runners.embodied_runner import EmbodiedRunner


ENACTIVE_ROLLOUT_CONTROL_KEY = "__enactive_rollout_control__"



class EnactiveEmbodiedRunner(EmbodiedRunner):
    """Save RLinf training state and a standard Enactive checkpoint together."""

    def init_workers(self) -> None:
        """Seed rollout weights when resume starts between scheduled syncs."""
        super().init_workers()
        if (
            self.cfg.runner.get("resume_dir") is not None
            and self.global_step < self.max_steps
            and self.global_step % self.weight_sync_interval != 0
        ):
            self.actor.set_global_step(self.global_step).wait()
            self.update_rollout_weights()

    def _finish_run(self) -> None:
        self._stop_env_workers()
        self._finish_metric_logging()

    def _stop_env_workers(self) -> None:
        try:
            env_group = getattr(self, "env", None)
            if env_group is not None:
                self.env.stop().wait()
        except Exception:
            logging.getLogger(__name__).exception(
                "failed to stop Enactive RL env workers"
            )

    def _finish_metric_logging(self) -> None:
        metric_logger = getattr(self, "metric_logger", None)
        if metric_logger is not None:
            metric_logger.finish()
        log_queue = getattr(self, "log_queue", None)
        if log_queue is not None:
            log_queue.join()
        self.stop_logging = True
        log_thread = getattr(self, "log_thread", None)
        if log_thread is not None:
            log_thread.join(timeout=1.0)

    def _save_checkpoint(self) -> None:
        """Reserve the step directory before writing either checkpoint."""
        base_dir = (
            Path(self.cfg.runner.logger.log_path)
            / self.cfg.runner.logger.experiment_name
            / f"checkpoints/global_step_{self.global_step}"
        )
        base_dir.mkdir(parents=True, exist_ok=False)
        super()._save_checkpoint()

        from enactive.training.rl.checkpoint import export_policy_checkpoint

        export_policy_checkpoint(
            base_model=str(self.cfg.actor.model.model_path),
            checkpoint=base_dir / "actor",
            output_dir=base_dir / "policy_checkpoint",
            global_step=int(self.global_step),
            finalize_source=True,
            require_policy_inputs=self.cfg.actor.model.get("prompt_path") is not None,
            visual_memory_history_override=self.cfg.actor.model.get(
                "visual_memory_history_override", None
            ),
        )


class EnactiveEmbodiedEvalRunner(EmbodiedEvalRunner):
    """Run online evaluation and release Enactive-managed env workers."""

    def run(self):
        try:
            super().run()
        finally:
            try:
                self.env.stop().wait()
            except Exception:
                logging.getLogger(__name__).exception(
                    "failed to stop Enactive RL eval env workers"
                )


from __future__ import annotations

__all__ = ["ensure_enactive_init_checkpoint", "migrate_checkpoint_model_type"]


def __getattr__(name: str):
    if name in __all__:
        if name == "ensure_enactive_init_checkpoint":
            from enactive.core.checkpoint.ensure import ensure_enactive_init_checkpoint

            return ensure_enactive_init_checkpoint
        from enactive.core.checkpoint.migrate import migrate_checkpoint_model_type

        return migrate_checkpoint_model_type
    raise AttributeError(name)

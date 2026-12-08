"""Enactive trainers — flat modules, named ``<family>_<role>``.

- ``train_builder.py``           — unified train construction/lifecycle
- ``args.py``                    — shared train argument dataclasses
- ``vla_trainer.py`` / ``vla_collator.py`` — concrete trainer/collator for every model family
- ``generator_collator.py``  — standalone conditioned-generator input collator, used by ``VLACoTrainer``

Import directly from the module (e.g. ``from enactive.training.sft.vla_trainer import
VLACoTrainer``).
"""

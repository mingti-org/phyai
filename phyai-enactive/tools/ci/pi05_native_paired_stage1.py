"""Opt-in RNG lifecycle around the original worker; no Enactive runtime imports.

The control launcher copies this file and pi05_matched_rng.py into its isolated
directory. The original entrypoint retains its runner, placement and trainer.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys

from pi05_matched_rng import PairedTrainingRNG
from pi05_native_rng_restore import require_native_rng_restore
from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker


class PairedNativeVlaSftWorker(FSDPVlaSftWorker):
    def init_worker(self):
        super().init_worker()
        settings = self.cfg.paired_training_rng
        if settings.get("source_overlay") is not None:
            from pi05_native_stem_overlay import observe_execution

            self._stem_execution_guard = observe_execution(
                self.model,
                settings.source_overlay,
                self.cfg,
                Path(settings.output) / f"stem-source-rank-{self._rank}.json",
            )
        if settings.get("compute") is not None:
            from pi05_matched_compute import configure_compute, observe_first_forward

            output = Path(settings.output)
            report = configure_compute(settings.compute)
            (output / f"compute-rank-{self._rank}.json").write_text(json.dumps(report, indent=2) + "\n")
            observe_first_forward(self.model, settings.compute, path=output / f"first-compute-rank-{self._rank}.json")

    def model_provider_func(self):
        settings = self.cfg.paired_training_rng
        self._paired_training_rng = PairedTrainingRNG.from_config(
            settings.protocol,
            rank=self._rank,
            world_size=self._world_size,
            report_path=Path(settings.output) / f"training-rng-rank-{self._rank}.jsonl",
        )
        self._paired_training_rng.before_model_construction()
        if settings.get("source_overlay") is not None:
            from pi05_native_stem_overlay import install_overlay, verify_model

            install_overlay(settings.source_overlay, self.cfg)
        model = super().model_provider_func()
        if settings.get("source_overlay") is not None:
            report = verify_model(model, settings.source_overlay, self.cfg)
            (Path(settings.output) / f"stem-source-construction-rank-{self._rank}.json").write_text(
                json.dumps(report, indent=2) + "\n"
            )
        return model

    def get_train_model_output(self, batch):
        self._paired_training_rng.before_first_training_step()
        return super().get_train_model_output(batch)

    def _rng_contract_path(self, directory):
        return Path(directory) / f"paired-training-rng-rank-{self._rank}.json"

    def _execution_contract(self):
        contract = self._paired_training_rng.checkpoint_contract()
        compute = self.cfg.paired_training_rng.get("compute")
        if compute is not None:
            contract = {
                **contract,
                "compute": dict(compute),
                "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            }
        overlay = self.cfg.paired_training_rng.get("source_overlay")
        if overlay is not None:
            from pi05_native_stem_overlay import resume_identity

            contract = {**contract, "source_overlay": resume_identity(overlay)}
        return contract

    def save_checkpoint(self, save_path: str, step: int = 0) -> None:
        super().save_checkpoint(save_path, step)
        path = self._rng_contract_path(save_path)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self._execution_contract(), indent=2) + "\n")
        temporary.replace(path)

    def load_checkpoint(self, load_path: str) -> None:
        path = self._rng_contract_path(load_path)
        if not path.is_file() or json.loads(path.read_text()) != self._execution_contract():
            raise ValueError(
                "Exact paired Stage1 resume requires the same recorded RNG protocol, world size, "
                "and any explicit compute/workspace contract"
            )
        with require_native_rng_restore(
            load_path, data_loader=self.data_loader, rank=self._rank, world_size=self._world_size
        ):
            super().load_checkpoint(load_path)
        self._paired_training_rng.after_checkpoint_restore()


def main():
    if os.environ.get("MATCHED_DETERMINISTIC_COMPUTE") == "1":
        from pi05_matched_compute import compute_contract, prepare_compute_environment

        prepare_compute_environment(compute_contract(deterministic_algorithms=True))
    # The remaining arguments belong to the original Hydra entrypoint.
    entry = Path(sys.argv.pop(1))
    spec = importlib.util.spec_from_file_location("native_sft_entry", entry)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load original entrypoint: {entry}")
    original = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = original
    spec.loader.exec_module(original)
    original.FSDPVlaSftWorker = PairedNativeVlaSftWorker
    original.main()


if __name__ == "__main__":
    main()

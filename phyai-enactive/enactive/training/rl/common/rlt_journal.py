"""Durable, idempotent episode journal owned by the environment worker."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import torch


PAIRED_TERMINAL_EVIDENCE = "paired_executor_receipt_v1"


def atomic_torch_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def contract_digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def matches_terminal_receipt(row, receipt):
    if row and row.get("source") == "human":
        from enactive.training.rl.common.rlt_arx_human import human_terminal_proof

        evidence = row.get("human_evidence") or {}
        boundary = receipt.get("human_boundary") if receipt else None
        return bool(
            isinstance(boundary, dict)
            and evidence.get("handback")
            and evidence.get("end_frame") == evidence.get("final_frame")
            and row.get("q_eligible") is True
            and receipt.get("status") == "observed"
            and receipt.get("owner") == "human"
            and receipt.get("result_id") == row["result_id"]
            and receipt.get("execution_authority") == evidence["handback"].get("execution_authority")
            and all(boundary.get(key) == evidence.get(key) for key in ("segment", "capture_id", "handback"))
            and human_terminal_proof(receipt, evidence["handback"])
        )
    return bool(
        row
        and receipt
        and row.get("q_eligible") is True
        and receipt.get("status") == "observed"
        and receipt.get("owner") == "model"
        and receipt.get("execution_authority")
        and receipt["execution_authority"] == row.get("execution_authority")
        and receipt.get("result_id")
        and receipt["result_id"] == row.get("result_id")
    )


class EpisodeJournal:
    def __init__(self, root, *, create=True):
        self.root = Path(root)
        if create:
            self.root.mkdir(parents=True, exist_ok=True)
            return
        try:
            if self.root.is_dir() and os.access(self.root, os.R_OK | os.X_OK):
                return
        except OSError:
            pass
        raise ValueError(
            f"Cannot resume RLT: episode journal directory {self.root} must already exist and be readable and searchable. "
            "Restore the original journal or set training.journal_dir to its relocated directory."
        )

    def begin(self, episode_id, metadata):
        path = self.root / episode_id
        path.mkdir(exist_ok=False)
        atomic_torch_save(metadata, path / "metadata.pt")

    def record_intent(self, episode_id, index, request):
        atomic_torch_save(request, self.root / episode_id / f"intent-{index:06d}.pt")

    def reliable_prefix(self, episode_id):
        directory = self.root / episode_id
        intents = {p.stem.removeprefix("intent-") for p in directory.glob("intent-*.pt")}
        receipts = {p.stem.removeprefix("chunk-") for p in directory.glob("chunk-*.pt")}
        cancelled = {p.stem.removeprefix("cancelled-") for p in directory.glob("cancelled-*.pt")}
        return bool(receipts) and intents.issubset(receipts | cancelled)

    def append(self, episode_id, index, transition):
        path = self.root / episode_id / f"chunk-{index:06d}.pt"
        if path.exists():
            raise ValueError("Duplicate transition journal index")
        atomic_torch_save(transition, path)

    def record_terminal_receipt(self, episode_id, receipt):
        path = self.root / episode_id / "terminal.pt"
        if path.exists():
            raise ValueError("Episode terminal receipt was already recorded")
        atomic_torch_save(receipt, path)

    def finalize(self, episode_id, outcome, *, reliable=True):
        if outcome not in {"success", "failure", "discard"}:
            raise ValueError("An explicit operator label is required")
        directory = self.root / episode_id
        path = directory / "outcome.pt"
        value = {"outcome": outcome, "reliable": bool(reliable)}
        if path.exists():
            if torch.load(path, weights_only=False) != value:
                raise ValueError("Episode outcome already finalized")
            return
        atomic_torch_save(value, path)

    def read(self, episode_id):
        directory = self.root / episode_id
        label = torch.load(directory / "outcome.pt", weights_only=False)
        metadata = torch.load(directory / "metadata.pt", weights_only=False)
        rows = [torch.load(path, weights_only=False) for path in sorted(directory.glob("chunk-*.pt"))]
        if not label["reliable"] or label["outcome"] == "discard" or not rows:
            return metadata, [], label
        human = [row for row in rows if row.get("source") == "human"]
        if human:
            from enactive.training.rl.common.rlt_arx_human import HUMAN_REPLAY_SCHEMA, validate_human_journal_rows

            if (
                metadata.get("terminal_semantics") != PAIRED_TERMINAL_EVIDENCE
                or metadata.get("human_critic", {}).get("schema") != HUMAN_REPLAY_SCHEMA
            ):
                raise ValueError("ARX human replay requires its paired journal contract")
            validate_human_journal_rows(directory, human, metadata)
            for row in human:
                row["human_bc_eligible"] = label["outcome"] == "success"
            rows.sort(key=lambda row: (
                row["execution_authority"]["generation"], row.get("human_evidence", {}).get("start_frame", 0),
            ))
        if metadata.get("terminal_semantics") == PAIRED_TERMINAL_EVIDENCE:
            terminal_path = directory / "terminal.pt"
            if not terminal_path.is_file():
                return metadata, [], {**label, "reliable": False}
            terminal = torch.load(terminal_path, weights_only=False)
            final_row = rows[-1]
            if not matches_terminal_receipt(final_row, terminal) or not isinstance(terminal.get("next_obs"), dict):
                return metadata, [], {**label, "reliable": False}
            if final_row.get("source") != "human":
                final_row["next_obs"] = terminal["next_obs"]
                final_row["feedback_after"] = terminal["feedback_after"]
            final_row["end_result"] = {
                key: value for key, value in terminal.items() if key not in {"next_obs", "feedback_after"}
            }
            final_row["execution_truncated"] = bool(final_row.get("truncated", False))
            final_row["truncated"] = False
        for index, row in enumerate(rows):
            count = int(row["valid_count"])
            row["rewards"] = torch.zeros(count)
            row["terminated"] = index == len(rows) - 1
            row["bootstrap"] = not row["terminated"]
        rows[-1]["rewards"][-1] = float(label["outcome"] == "success")
        return metadata, rows, label

    def pending(self):
        return [
            p.name
            for p in sorted(self.root.iterdir())
            if p.is_dir() and (p / "metadata.pt").exists() and not (p / "outcome.pt").exists()
        ]

    def finalized(self):
        paths = [p for p in self.root.iterdir() if p.is_dir() and (p / "outcome.pt").exists()]
        return [p.name for p in sorted(paths, key=lambda item: (item / "outcome.pt").stat().st_mtime_ns)]

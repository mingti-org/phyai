"""Explicit, provenance-bound transition import; never restores old optimizers."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from enactive.training.rl.common.rlt_journal import EpisodeJournal, contract_digest
from enactive.training.rl.common.rlt_replay import eligible_replay_rows


def file_hash(path: str | Path) -> str:
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def source_identity(snapshot: str | Path, current_contract: dict) -> dict:
    root = Path(snapshot).expanduser().resolve()
    if not (root / "complete").is_file():
        raise ValueError("Replay import requires a complete source snapshot")
    saved = torch.load(root / "runner.pt", map_location="cpu", weights_only=False)
    old = saved.get("contract_payload")
    if not old or contract_digest(old) != saved["contract"]:
        raise ValueError("Replay source contract is missing or corrupt")
    for key in (
        "version", "feature", "actor", "robot", "environment", "critic_action", "replay_semantics", "terminal_semantics",
        "human_critic",
    ):
        if old.get(key) != current_contract.get(key):
            raise ValueError(f"Replay import changes immutable {key} semantics")
    return saved


def journal_files(directory: str | Path) -> dict[str, str]:
    directory = Path(directory)
    paths = [*directory.iterdir(), *(directory / "human_raw").rglob("*")]
    return {str(p.relative_to(directory)): file_hash(p) for p in sorted(paths) if p.is_file()}


def prepare_replay_import(spec: dict, current_contract: dict) -> dict:
    if set(spec) != {"snapshot", "episode_ids"}:
        raise ValueError("Replay import requires snapshot and explicit episode_ids only")
    saved = source_identity(spec["snapshot"], current_contract)
    ids = list(spec["episode_ids"])
    if not ids or len(set(ids)) != len(ids) or any(Path(x).name != x for x in ids):
        raise ValueError("Replay import episode ids must be unique safe names")
    journal = EpisodeJournal(saved["journal_dir"])
    episodes = []
    for identity in ids:
        metadata, rows, label = journal.read(identity)
        if metadata["contract"] != saved["contract"] or not label["reliable"] or label["outcome"] == "discard":
            raise ValueError("Replay import requires a reliable source-contract episode")
        rows = eligible_replay_rows(rows, current_contract)
        if not rows:
            raise ValueError("Replay import episode has no eligible model transitions")
        episodes.append({"id": identity, "chunks": len(rows), "files": journal_files(journal.root / identity)})
    payload = {
        "snapshot": str(Path(spec["snapshot"]).resolve()),
        "journal_dir": str(journal.root.resolve()),
        "source_contract": saved["contract"],
        "episodes": episodes,
    }
    if current_contract.get("terminal_semantics"):
        payload["replay"] = {
            "replay_semantics": current_contract["replay_semantics"],
            "critic_action": current_contract["critic_action"],
            "actor": {"action_dim": current_contract["actor"]["action_dim"]},
            **({"human_critic": current_contract["human_critic"]} if current_contract.get("human_critic") else {}),
        }
    return {**payload, "digest": contract_digest(payload)}


def imported_episodes(manifest: dict):
    payload = {k: v for k, v in manifest.items() if k != "digest"}
    if contract_digest(payload) != manifest["digest"]:
        raise ValueError("Replay import manifest changed")
    journal = EpisodeJournal(manifest["journal_dir"])
    for item in manifest["episodes"]:
        if journal_files(journal.root / item["id"]) != dict(item["files"]):
            raise ValueError("Replay source episode changed after validation")
        metadata, rows, label = journal.read(item["id"])
        rows = eligible_replay_rows(rows, manifest.get("replay", {}))
        if (
            metadata["contract"] != manifest["source_contract"]
            or not label["reliable"]
            or label["outcome"] == "discard"
            or len(rows) != item["chunks"]
        ):
            raise ValueError("Replay source is no longer eligible")
        yield f"import:{manifest['digest']}:{item['id']}", metadata, rows

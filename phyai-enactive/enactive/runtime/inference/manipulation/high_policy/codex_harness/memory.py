"""Task, global, reference, and learned memory lifecycle."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any

import yaml

from ..contract import ManipulationHighPolicyInput
from ._constants import MEMORY_STOPWORDS


def _normalized_memory_phrase(value: Any) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(value).casefold()))

def _memory_frontmatter(text: str) -> dict[str, Any]:
    if not text.startswith("---"):
        return {}
    match = re.match(r"\A---\s*\n(.*?)\n---(?:\s*\n|\Z)", text, flags=re.DOTALL)
    if match is None:
        return {}
    try:
        payload = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError:
        return {}
    return dict(payload) if isinstance(payload, dict) else {}


class CodexHarnessMemoryMixin:
    """Load bounded memory context and gate durable seed-zero writes."""

    def _read_task_memory(self, planner_input: ManipulationHighPolicyInput) -> str:
        if self.config.memory_mode != "full":
            self._task_memory_loaded = self._reference_task_memory_loaded = False
            return ""
        root = self._task_memory_root()
        parts: list[str] = []
        if root is not None and self._task_key:
            audit = root / f"{self._task_key}_s0.json"
            trace = root / f"{self._task_key}_s0.jsonl"
            if audit.is_file():
                parts.append(audit.read_text(encoding="utf-8")[:12000])
            if trace.is_file():
                parts.append(trace.read_text(encoding="utf-8")[:16000])
        self._task_memory_loaded = bool(parts)
        reference_paths = self._reference_task_memory_paths(planner_input)
        exact_parts = [
            f"Source: {path.name}\n{path.read_text(encoding='utf-8')}"
            for path in reference_paths[:2]
            if path.is_file()
        ]
        sibling_parts = [
            f"Source: {path.name}\n{path.read_text(encoding='utf-8')}"
            for path in reference_paths[2:]
            if path.is_file()
        ]
        reference_parts = exact_parts + sibling_parts
        self._reference_task_memory_loaded = bool(reference_parts)
        if exact_parts:
            parts.append(
                "Seed-0 task reference. It may be a successful recipe or an explicit failure "
                "audit; inspect its status before using it. Treat literal coordinates as stale and "
                "re-localize every entity from current high-resolution RGB-D before acting.\n"
                + "\n".join(exact_parts)
            )
        if sibling_parts:
            parts.append(
                "Same-fixture sibling reference. Use it only for shared fixture topology, named "
                "spatial-relation semantics, and controller/contact limits. Do not copy the "
                "sibling target identity, grasp prompt, task action sequence, or literal "
                "coordinates; re-localize the current task from live RGB-D.\n"
                + "\n".join(sibling_parts)
            )
        return "\n".join(parts)

    def _episode_trace(self) -> str:
        if not self._trace and not self._notes:
            return ""
        return json.dumps(
            {
                "trace": self._trace[-24:],
                "notes": self._notes[-12:],
            },
            ensure_ascii=False,
        )[:16000]

    def _write_task_memory(self, *, summary: str) -> None:
        if (not self._memory_writes_allowed() or self.config.memory_mode != "full"
                or not self._episode_success_confirmed):
            return
        root = self._task_memory_root()
        if root is None or not self._task_key or not self._trace:
            return
        root.mkdir(parents=True, exist_ok=True)
        audit_path = root / f"{self._task_key}_s0.json"
        trace_path = root / f"{self._task_key}_s0.jsonl"
        audit = {
            "task_key": self._task_key,
            "benchmark_seed": self._benchmark_seed,
            "success": True,
            "summary": str(summary),
            "notes": self._notes,
            "trace_file": trace_path.name,
            "coordinate_policy": "re-ground all literal coordinates from the live RGB-D observation",
        }
        audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        trace_path.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in self._trace),
            encoding="utf-8",
        )

    def _read_global_memory(self, planner_input: ManipulationHighPolicyInput) -> str:
        if self.config.memory_mode == "none":
            self._global_memory_loaded = self._reference_global_memory_loaded = False
            return ""
        path = self._global_memory_path()
        memory = path.read_text(encoding="utf-8")[-20000:] if path is not None and path.is_file() else ""
        self._global_memory_loaded = bool(memory.strip())
        reference = self._read_reference_global_memory(planner_input)
        return (reference + "\n" + memory[-8000:]).strip()

    def _reference_task_memory_paths(
        self,
        planner_input: ManipulationHighPolicyInput,
    ) -> list[Path]:
        root = self._reference_memory_root()
        if root is None or self.config.memory_mode != "full":
            return []
        raw = planner_input.metadata
        suite = str(raw.get("benchmark_suite") or "").strip().lower()
        match = re.fullmatch(r"libero_(spatial|object|goal|10)_(task|swap)", suite)
        if match is None:
            return []
        task_id = int(raw.get("benchmark_task_id", 0))
        base, perturbation = match.groups()
        folder = root / f"results_{base}_pert"
        stem = f"{base}_{perturbation}_t{task_id}_s0"
        sibling_perturbation = "swap" if perturbation == "task" else "task"
        sibling_stem = f"{base}_{sibling_perturbation}_t{task_id}_s0"
        return [
            folder / f"{stem}.json",
            folder / f"recipe_{stem}.jsonl",
            folder / f"{sibling_stem}.json",
            folder / f"recipe_{sibling_stem}.jsonl",
        ]

    def _read_reference_global_memory(
        self,
        planner_input: ManipulationHighPolicyInput,
    ) -> str:
        if self.config.memory_mode == "none":
            self._reference_global_memory_loaded = False
            return ""
        root = self._reference_memory_root()
        memory_dir = root / "memory" if root is not None else None
        index = memory_dir / "MEMORY.md" if memory_dir is not None else None
        if index is None or not index.is_file():
            self._reference_global_memory_loaded = False
            return ""
        instruction_key = _normalized_memory_phrase(planner_input.instruction)
        task_tokens = {
            token
            for token in re.findall(r"[a-z0-9]+", planner_input.instruction.casefold())
            if len(token) >= 4 and token not in MEMORY_STOPWORDS
        }
        ranked: list[tuple[int, Path, str]] = []
        for path in memory_dir.glob("*.md"):
            if path.name in {"MEMORY.md", "README.md"}:
                continue
            text = path.read_text(encoding="utf-8")
            frontmatter = _memory_frontmatter(text)
            aliases = frontmatter.get("aliases")
            alias_values = aliases if isinstance(aliases, list) else []
            exact_alias = instruction_key in {
                _normalized_memory_phrase(value) for value in (frontmatter.get("name"), *alias_values) if value
            }
            stem = path.stem.replace("_", " ").casefold()
            head = text[:1600].casefold()
            body = text[:8000].casefold()
            score = 100000 * int(exact_alias) + sum(
                5 * int(token in stem) + 2 * int(token in head) + int(token in body) for token in task_tokens
            )
            if score:
                ranked.append((score, path, text))
        ranked.sort(key=lambda item: (-item[0], item[1].name))
        selected: list[tuple[Path, str]] = []
        selected_names: set[str] = set()

        def select(path: Path, text: str) -> None:
            if path.name in selected_names or len(selected) >= 4:
                return
            selected_names.add(path.name)
            selected.append((path, text))

        for _score, path, text in ranked[:3]:
            select(path, text)
            linked_names = [
                markdown_name or wiki_name
                for markdown_name, wiki_name in re.findall(
                    r"\[[^\]]+\]\(([^)#]+\.md)\)|\[\[([^\]|#]+)",
                    text,
                )
            ]
            for linked_name in linked_names:
                linked_filename = Path(linked_name).name
                if not linked_filename.endswith(".md"):
                    linked_filename += ".md"
                linked_path = memory_dir / linked_filename
                if linked_path.is_file():
                    select(linked_path, linked_path.read_text(encoding="utf-8"))
        index_text = index.read_text(encoding="utf-8")
        parts = ["Global Memory index:\n" + index_text]
        parts.extend(f"Relevant memory leaf: {path.name}\n{text}" for path, text in selected)
        self._reference_global_memory_loaded = True
        return "Global Memory (read-only reference):\n" + "\n".join(parts)

    def _record_pick_failure_memory(self, summary: dict[str, Any]) -> None:
        signature = json.dumps(
            {
                "task_key": self._task_key,
                "prompt": summary.get("prompt"),
                "reason": summary.get("reason"),
            },
            sort_keys=True,
        )
        if signature in self._persisted_failure_signatures:
            return
        self._persisted_failure_signatures.add(signature)
        note = {
            "source": "automatic_vla_pick_failure",
            "progress": "",
            "failure_model": (
                f"vla_pick prompt={summary.get('prompt')!r} failed with "
                f"reason={summary.get('reason')}, chunks={summary.get('chunks_used')}, "
                f"descent_m={float(summary.get('descent_m', 0.0)):.4f}, "
                f"post_min_ascent_m={float(summary.get('post_min_ascent_m', 0.0)):.4f}, "
                f"final_gripper_opening={float(summary.get('final_gripper_opening', 0.0)):.4f}."
            ),
            "success_rule": (
                "Change the grasp condition before retry: coarse base localization, approach "
                "15-20 cm above the same target, wrist RGB-D refinement, XY correction, then "
                "retry the prompt ladder; inspect images after two failed retries."
            ),
        }
        self._notes.append({key: str(value) for key, value in note.items()})
        self._append_global_note(note)

    def _append_global_note(self, note: dict[str, str]) -> None:
        if not self._memory_writes_allowed() or self._episode_score is None:
            return
        path = self._global_memory_path()
        if path is None or not (note.get("failure_model") or note.get("success_rule")):
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "task_key": self._task_key,
                        "benchmark_seed": self._benchmark_seed,
                        "environment_success": self._episode_score,
                        **note,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        self._global_memory_loaded = True

    def _memory_writes_allowed(self) -> bool:
        return bool(self.config.learn_memory and self._benchmark_seed == 0 and self.config.memory_mode != "none")

    def _memory_read_roots(self) -> list[Path]:
        roots = []
        if self.config.memory_mode == "none":
            return roots
        if self.config.memory_mode == "full" and self._task_memory_root() is not None:
            roots.append(self._task_memory_root())
        if self._global_memory_path() is not None:
            roots.append(self._global_memory_path())
        reference = self._reference_memory_root()
        if reference is not None:
            roots.append(reference if self.config.memory_mode == "full" else reference / "memory")
        return [path.resolve() for path in roots]

    def _memory_access_prompt(self) -> str:
        return (
            f"Memory mode: {self.config.memory_mode}. "
            f"Read-only persistent roots: {[str(p) for p in self._memory_read_roots()]}. "
            f"File tools may read/write this episode's output: {self._episode_artifact_dir().resolve()}. "
            "Relative tool paths resolve there. Learned persistent memory is admitted only after "
            "independent seed-zero scoring; successful episodes may teach task recipes, "
            "and scored failures may teach global failure lessons."
        )

    @staticmethod
    def _benchmark_seed_from_input(planner_input: ManipulationHighPolicyInput) -> int | None:
        value = planner_input.metadata.get("benchmark_seed")
        try:
            return int(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    def _task_memory_root(self) -> Path | None:
        value = str(self.config.task_memory_dir or "").strip()
        return Path(value).expanduser() if value else None

    def _global_memory_path(self) -> Path | None:
        value = str(self.config.global_memory_path or "").strip()
        return Path(value).expanduser() if value else None

    def _reference_memory_root(self) -> Path | None:
        value = str(self.config.reference_memory_dir or "").strip()
        return Path(value).expanduser() if value else None

    @staticmethod
    def _memory_key(planner_input: ManipulationHighPolicyInput) -> str:
        raw = planner_input.metadata
        source = str(raw.get("task_memory_key") or raw.get("scene_id") or planner_input.scene_id or "")
        source = source or planner_input.instruction
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", source).strip("_")[:80] or "task"
        digest = hashlib.sha256(planner_input.instruction.encode("utf-8")).hexdigest()[:10]
        return f"{slug}_{digest}"

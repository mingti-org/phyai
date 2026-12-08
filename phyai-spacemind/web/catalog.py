"""Model / evaluation / episode catalog over native benchmark outputs."""

from datetime import datetime, timezone
import json
import time


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _parse_iso_ts(value):
    if not value or not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _latest_mtime(directory):
    stamps = []
    for name in ("evaluation-status.json", "evaluation.json"):
        p = directory / name
        try:
            stamps.append(p.stat().st_mtime)
        except OSError:
            pass
    if not stamps:
        try:
            stamps.append(directory.stat().st_mtime)
        except OSError:
            return 0.0
    return max(stamps)


def counts(episodes):
    states = (
        "success",
        "failure",
        "recorded",
        "error",
        "interrupted",
        "running",
        "pending",
        "unrun",
    )
    result = {s: sum(e["state"] == s for e in episodes) for s in states}
    result["total"] = len(episodes)
    result["evaluated"] = result["success"] + result["failure"]
    result["success_rate"] = (
        result["success"] / result["evaluated"] if result["evaluated"] else None
    )
    result["complete"] = result["evaluated"] == result["total"] and bool(episodes)
    return result


def evaluation_context(root, recording):
    """Read planned episode identity independently of whether a result exists."""
    root, recording = root.resolve(), recording.resolve()
    for directory in recording.parents:
        if not directory.is_relative_to(root):
            break
        for entry in read(directory / "evaluation.json").get("episodes", []):
            if (directory / entry["recording"]).resolve() == recording:
                return entry, read(directory / "evaluation-status.json")
    return {}, {}


class Catalog:
    def __init__(self, root, cache_ttl_s: float = 0.0):
        self.root = root
        self.cache = {}
        self.cache_ttl_s = max(0.0, float(cache_ttl_s))
        self._all_cached_at = 0.0
        self._all_cache = None

    def result(self, path):
        try:
            stamp = (path.stat().st_mtime_ns, path.stat().st_size)
        except OSError:
            return {}
        if path not in self.cache or self.cache[path][0] != stamp:
            raw = read(path)
            mission = raw.get("mission", {})
            ts = raw.get("task_success") or {}
            ev = raw.get("evaluation") or {}
            self.cache[path] = (
                stamp,
                {
                    "passed": ts.get("passed"),
                    "success_available": ts.get("available", True),
                    "status": mission.get("status", raw.get("status")),
                    "task": raw.get("language") or mission.get("task"),
                    "source_episode_id": raw.get("source_episode_id"),
                    "elapsed_s": mission.get("elapsed_s"),
                    "total_cycles": mission.get("total_cycles"),
                    "control_steps": ev.get("control_steps"),
                    "error": raw.get("error") or mission.get("error"),
                }
                if raw
                else {},
            )
        return self.cache[path][1]

    def evaluation(self, directory):
        config = read(directory / "evaluation.json")
        phase = read(directory / "evaluation-status.json")
        episodes = []
        terminal = phase.get("state") in ("completed", "error", "interrupted")
        for item in config.get("episodes", []):
            recording = (directory / item["recording"]).resolve()
            result_path = (directory / item["result"]).resolve()
            if not recording.is_relative_to(
                self.root
            ) or not result_path.is_relative_to(self.root):
                continue
            result = self.result(result_path)
            calls = recording / "calls.jsonl"
            log = result_path.with_suffix(".log")
            if result.get("passed") is True:
                state = "success"
            elif result.get("status") in ("crashed", "killed") or (
                result.get("status") == "error"
                and (result.get("error") or "").startswith("cannot reach the model:")
            ):
                # An observed false predicate after a transport failure is not
                # a completed policy evaluation. Keep the original result intact.
                state = "error"
            elif result.get("passed") is False:
                state = "failure"
            elif (
                result.get("passed") is None
                and result.get("success_available") is False
                and result.get("status")
                and result.get("status") != "error"
            ):
                state = "recorded"
            elif result.get("status"):
                state = "error"
            elif terminal and phase.get("state") == "interrupted" and calls.exists():
                state = "interrupted"
            elif terminal:
                state = "unrun"
            elif calls.exists() or log.exists():
                state = "running"
            else:
                state = "pending"
            episodes.append(
                {
                    **item,
                    **result,
                    "task": result.get("task") or item.get("language"),
                    "source_episode_id": item.get("source_episode_id")
                    or result.get("source_episode_id"),
                    "id": recording.relative_to(self.root).as_posix(),
                    "state": state,
                    "has_recording": calls.exists(),
                }
            )
        tasks = {}
        for episode in episodes:
            task_key = (
                episode["task_number"]
                if episode.get("task_number") is not None
                else episode["id"]
            )
            key = (episode["suite"], task_key)
            tasks.setdefault(key, []).append(episode)
        task_rows = [
            {
                "suite": suite,
                "task_number": rows[0].get("task_number"),
                "source_episode_id": rows[0].get("source_episode_id"),
                "task": rows[0].get("task"),
                "counts": counts(rows),
                "episodes": rows,
            }
            for (suite, _task_key), rows in tasks.items()
        ]
        suites = []
        for suite in dict.fromkeys(e["suite"] for e in episodes):
            subset = [e for e in episodes if e["suite"] == suite]
            suites.append({"name": suite, "counts": counts(subset)})
        created_at = config.get("created_at")
        updated_at = phase.get("updated_at") or config.get("updated_at")
        sort_ts = (
            max(
                ts
                for ts in (
                    _parse_iso_ts(updated_at),
                    _parse_iso_ts(created_at),
                )
                if ts is not None
            )
            if any(_parse_iso_ts(x) is not None for x in (updated_at, created_at))
            else _latest_mtime(directory)
        )
        if not created_at:
            created_at = (
                updated_at
                or datetime.fromtimestamp(
                    _latest_mtime(directory), tz=timezone.utc
                ).isoformat()
            )
        return {
            **config,
            "id": directory.relative_to(self.root).as_posix(),
            "created_at": created_at,
            "updated_at": updated_at or created_at,
            "_sort_ts": sort_ts,
            "state": phase.get("state", "queued"),
            "job_id": phase.get("job_id", config.get("job_id")),
            "node": phase.get("node"),
            "error": phase.get("error"),
            "counts": counts(episodes),
            "tasks": task_rows,
            "suites": suites,
            "episodes": episodes,
        }

    def all(self):
        if self.cache_ttl_s > 0.0 and self._all_cache is not None:
            if (time.monotonic() - self._all_cached_at) < self.cache_ttl_s:
                return self._all_cache
        found = [
            self.evaluation(p.parent)
            for p in self.root.glob("*/*/evaluation.json")
            if p.resolve().is_relative_to(self.root)
        ]
        found.sort(
            key=lambda b: (b.get("_sort_ts", 0.0), b.get("id", "")), reverse=True
        )
        for item in found:
            item.pop("_sort_ts", None)
        if self.cache_ttl_s > 0.0:
            self._all_cache = found
            self._all_cached_at = time.monotonic()
        return found

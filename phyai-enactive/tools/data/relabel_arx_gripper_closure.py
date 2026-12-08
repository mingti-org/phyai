#!/usr/bin/env python3
"""Copy an AC One LeRobot v3 dataset and relabel inferred grasp phases.

The only supported physical layout is [left six joints, left gripper, right six
joints, right gripper], in radians. On this AC One profile negative gripper
positions are open and 0 is closed. Named axes must agree with that layout;
unnamed exports require the operator to verify it from the source calibration.
Observations remain measured feedback. These are heuristic position targets,
not reconstructed torque commands or guarantees about contact force.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from enactive.data.common.lerobot_metadata import feature_axis_labels


GRIPPERS = {"left": 6, "right": 13}


@dataclass(frozen=True)
class PhaseParameters:
    median_frames: int = 5
    opening_prominence: float = 0.06
    minimum_closure: float = 0.06
    closing_onset: float = 0.02
    plateau_range: float = 0.04
    plateau_seconds: float = 0.3
    minimum_phase_seconds: float = 0.4
    release_window_seconds: float = 0.2
    release_drop: float = 0.045
    release_confirm_seconds: float = 0.5
    release_confirm_drop: float = 0.12
    release_onset_drop: float = 0.01
    empty_closed_position: float = -0.2


def grasp_phases(position: np.ndarray, fps: float, params: PhaseParameters) -> list[tuple[int, int]]:
    """Return half-open intervals: close after opening, hold, stop before release.

    Effort is deliberately not used: most object-holding plateaus in this source
    have near-zero effort. A stable, partially open closing plateau is the cue.
    The cropped start of an episode can serve as an opening trough. Do not
    reinterpret a static initial position as a grasp without subsequent closure.
    """
    x = median_filter(np.asarray(position, dtype=np.float64), size=params.median_frames, mode="nearest")
    n = len(x)
    stable_n = max(2, int(round(params.plateau_seconds * fps)))
    release_n = max(1, int(round(params.release_window_seconds * fps)))
    confirm_n = max(release_n, int(round(params.release_confirm_seconds * fps)))
    minimum_n = max(1, int(round(params.minimum_phase_seconds * fps)))
    if n < max(stable_n, minimum_n):
        return []
    valleys, _ = find_peaks(-x, prominence=params.opening_prominence, distance=release_n)
    if x[0] < params.empty_closed_position:
        valleys = np.unique(np.concatenate(([0], valleys)))
    phases = []
    for j, valley in enumerate(valleys):
        end = int(valleys[j + 1]) if j + 1 < len(valleys) else n
        hits = np.flatnonzero(x[valley:end] >= x[valley] + params.closing_onset)
        if not len(hits):
            continue
        start = int(valley + hits[0])
        stable = None
        for k in range(start, end - stable_n + 1):
            window = x[k:k + stable_n]
            if (
                np.ptp(window) <= params.plateau_range
                and np.median(window) >= x[valley] + params.minimum_closure
                and np.median(window) < params.empty_closed_position
            ):
                stable = k
                break
        if stable is None:
            continue
        # Never connect a failed/empty closing attempt to a later unrelated
        # holding plateau across an intervening empty closed pose.
        if np.any(x[start:stable] >= params.empty_closed_position):
            continue
        stop = n
        for k in range(stable + stable_n, n):
            # A rising return to the empty closed pose ends the object-holding
            # interval too; do not relabel the idle tail after tool removal.
            if x[k] >= params.empty_closed_position:
                stop = k
                break
            confirm_end = min(k + confirm_n + 1, n)
            if (
                k + release_n < n
                and x[k + release_n] - x[k] < -params.release_drop
                and np.min(x[k + release_n:confirm_end]) - x[k] < -params.release_confirm_drop
            ):
                onset = np.flatnonzero(x[k:k + release_n + 1] < x[k] - params.release_onset_drop)
                stop = k + int(onset[0]) if len(onset) else k
                break
        if stop - start >= minimum_n:
            if phases and start <= phases[-1][1]:
                phases[-1] = (phases[-1][0], max(phases[-1][1], stop))
            else:
                phases.append((start, stop))
    return phases


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def refreshed_stats(original: dict, values: np.ndarray) -> dict:
    """Update only the two modified dimensions, retaining all other statistics."""
    result = json.loads(json.dumps(original))
    x = values[:, [6, 13]].astype(np.float64)
    computed = {"min": x.min(0), "max": x.max(0), "mean": x.mean(0), "std": x.std(0)}
    for key, quantile in (("q01", 0.01), ("q99", 0.99)):
        if key in result:
            computed[key] = np.quantile(x, quantile, axis=0)
    for key, pair in computed.items():
        if key not in result:
            continue
        for i, value in zip((6, 13), pair):
            result[key][i] = float(value)
    return result


def _physical_feature(table: pa.Table, info: dict, key: str) -> np.ndarray:
    """Read the declared 14D physical vector without changing its float dtype."""
    feature = info["features"].get(key, {})
    if feature.get("shape") != [14]:
        raise ValueError(f"{key} must declare shape [14] for the AC One profile")
    names = tuple(name.casefold() for name in feature_axis_labels(feature))
    if feature.get("names") and not names:
        raise ValueError(f"{key} must declare flat or nested axis names")
    if names and names != tuple(f"d{i}" for i in range(14)):
        grippers = tuple(i for i, name in enumerate(names) if "gripper" in name)
        if len(names) != 14 or grippers != tuple(GRIPPERS.values()) or any(
            side not in names[dimension] for side, dimension in GRIPPERS.items()
        ):
            raise ValueError(f"{key} named axes must place left/right grippers at indices 6/13")
    column = table[key]
    if not (pa.types.is_list(column.type) or pa.types.is_fixed_size_list(column.type)) or not (
        pa.types.is_float32(column.type.value_type) or pa.types.is_float64(column.type.value_type)
    ):
        raise ValueError(f"{key} must contain float32 or float64 physical vectors")
    values = np.asarray(column.to_pylist(), dtype=column.type.value_type.to_pandas_dtype())
    if feature.get("dtype") not in (None, str(values.dtype)):
        raise ValueError(f"{key} metadata dtype does not match its physical vectors ({values.dtype})")
    if values.shape != (len(table), 14) or not np.isfinite(values).all():
        raise ValueError(f"{key} must contain finite physical vectors with shape [frames, 14]")
    return values


def relabel(source: Path, output: Path, close_target: float = 0.0, params: PhaseParameters | None = None) -> dict:
    source, output = source.resolve(), output.resolve()
    params = params or PhaseParameters()
    if source == output or source in output.parents:
        raise ValueError("Output must be a separate dataset directory")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    if not np.isfinite(close_target):
        raise ValueError("Close target must be finite")
    info = json.loads((source / "meta/info.json").read_text())
    if info["codebase_version"] != "v3.0":
        raise ValueError("Expected the 14D AC One LeRobot v3 profile")
    fps = float(info["fps"])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Dataset FPS must be positive and finite")
    paths = sorted((source / "data").rglob("*.parquet"))
    tables = [pq.read_table(path) for path in paths]
    table = pa.concat_tables(tables)
    columns = {key: np.asarray(table[key].to_pylist()) for key in (
        "episode_index", "frame_index", "index",
    )}
    if len(table) != int(info["total_frames"]) or len(np.unique(columns["index"])) != len(table):
        raise ValueError("Frame count or global indices do not match the metadata")
    columns["observation.state"] = _physical_feature(table, info, "observation.state")
    action_features = ["action"] + (["action_eef"] if "action_eef" in table.column_names else [])
    originals = {key: _physical_feature(table, info, key) for key in action_features}
    for key, values in originals.items():
        if abs(close_target) > np.finfo(values.dtype).max:
            raise ValueError(f"Close target cannot be represented as finite {values.dtype} in {key}")
    revised = {key: value.copy() for key, value in originals.items()}
    mask = np.zeros((len(table), 2), dtype=bool)
    episodes = []
    for episode_id in np.unique(columns["episode_index"]):
        rows = np.flatnonzero(columns["episode_index"] == episode_id)
        rows = rows[np.argsort(columns["frame_index"][rows])]
        if not np.array_equal(columns["frame_index"][rows], np.arange(len(rows))):
            raise ValueError(f"Non-contiguous frame indices in episode {episode_id}")
        record = {"episode_index": int(episode_id), "length": len(rows), "arms": {}}
        for side_index, (side, dimension) in enumerate(GRIPPERS.items()):
            phases = grasp_phases(columns["observation.state"][rows, dimension], fps, params)
            for start, stop in phases:
                mask[rows[start:stop], side_index] = True
            record["arms"][side] = {
                "intervals": [{"from_frame": start, "to_frame_exclusive": stop,
                               "from_seconds": start / fps, "to_seconds": stop / fps} for start, stop in phases],
                "changed_frames": int(mask[rows, side_index].sum()),
            }
        episodes.append(record)
    if len(episodes) != int(info["total_episodes"]) or not mask.any():
        raise ValueError("Episode count mismatch or no grasp intervals found")
    for value in revised.values():
        for side_index, dimension in enumerate(GRIPPERS.values()):
            value[mask[:, side_index], dimension] = close_target

    # Copy every file independently. No links into the source dataset are used.
    # Publish under the requested path only after the complete copy verifies.
    stage = output.with_name(output.name + ".incomplete")
    stage.mkdir(parents=True, exist_ok=False)
    source_hashes = {}
    files = sorted(path for path in source.rglob("*") if path.is_file())
    print(f"Copying {len(files)} files into {stage}", flush=True)
    for i, path in enumerate(files):
        relative = path.relative_to(source)
        target = stage / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        with path.open("rb") as reader, target.open("xb") as writer:
            for block in iter(lambda: reader.read(8 * 1024 * 1024), b""):
                digest.update(block)
                writer.write(block)
        shutil.copystat(path, target)
        source_hashes[str(relative)] = digest.hexdigest()
        if sha256(target) != digest.hexdigest():
            raise RuntimeError(f"Copied file failed SHA256 verification: {relative}")
        if i % 10 == 0 or i + 1 == len(files):
            print(f"Copied and hash-verified {i + 1}/{len(files)} files", flush=True)

    offset = 0
    for path, old in zip(paths, tables):
        new = old
        for key in action_features:
            field_index = old.schema.get_field_index(key)
            array = pa.array(revised[key][offset:offset + len(old)].tolist(), type=old.schema.field(key).type)
            new = new.set_column(field_index, old.schema.field(key), array)
        target = stage / path.relative_to(source)
        pq.write_table(new, target)
        check = pq.read_table(target)
        for key in old.column_names:
            if key not in action_features and not old[key].equals(check[key]):
                raise RuntimeError(f"Unexpected change to {key} in {target}")
        for key in action_features:
            if not np.array_equal(np.asarray(check[key].to_pylist()), revised[key][offset:offset + len(old)]):
                raise RuntimeError(f"Action rewrite failed for {key}")
        offset += len(old)

    stats_path = stage / "meta/stats.json"
    stats = json.loads(stats_path.read_text())
    for key in action_features:
        stats[key] = refreshed_stats(stats[key], revised[key])
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")
    metadata_ids = []
    for path in sorted((stage / "meta/episodes").rglob("*.parquet")):
        old = pq.read_table(path)
        records = old.to_pylist()
        for record in records:
            episode_id = int(record["episode_index"])
            metadata_ids.append(episode_id)
            rows = columns["episode_index"] == episode_id
            for key in action_features:
                prefix = f"stats/{key}/"
                original = {field[len(prefix):]: value for field, value in record.items() if field.startswith(prefix)}
                updated = refreshed_stats(original, revised[key][rows])
                for field, value in updated.items():
                    record[prefix + field] = value
        pq.write_table(pa.Table.from_pylist(records, schema=old.schema), path)
    if sorted(metadata_ids) != sorted(record["episode_index"] for record in episodes):
        raise ValueError("Episode metadata does not match the frame data")

    # Verify the immutable channels and the exact mask, independently of Arrow.
    other_dimensions = [i for i in range(14) if i not in GRIPPERS.values()]
    for key in action_features:
        assert np.array_equal(revised[key][:, other_dimensions], originals[key][:, other_dimensions])
        for side_index, dimension in enumerate(GRIPPERS.values()):
            assert np.array_equal(revised[key][~mask[:, side_index], dimension],
                                  originals[key][~mask[:, side_index], dimension])
            assert np.all(revised[key][mask[:, side_index], dimension] == revised[key].dtype.type(close_target))
    print("Checking source files and unchanged copied files", flush=True)
    modified = {str(path.relative_to(source)) for path in paths}
    modified |= {"meta/stats.json"}
    modified |= {str(path.relative_to(stage)) for path in (stage / "meta/episodes").rglob("*.parquet")}
    for relative, digest in source_hashes.items():
        if sha256(source / relative) != digest:
            raise RuntimeError(f"Source changed during conversion: {relative}")
        if relative not in modified and sha256(stage / relative) != digest:
            raise RuntimeError(f"Unexpected copied-file change: {relative}")

    manifest = {
        "source": str(source), "output": str(output), "created_at": datetime.now(timezone.utc).isoformat(),
        "algorithm": "ac_one_position_phase_closed_target_v1", "phase_parameters": asdict(params),
        "close_target": close_target, "gripper_dimensions": GRIPPERS, "fps": fps,
        "action_dtypes": {key: str(value.dtype) for key, value in originals.items()},
        "total_frames": len(table), "total_episodes": len(episodes),
        "changed_features": action_features, "changed_frames_any_arm": int(mask.any(axis=1).sum()),
        "changed_frames_by_arm": {side: int(mask[:, i].sum()) for i, side in enumerate(GRIPPERS)},
        "segments_by_arm": {side: sum(len(ep["arms"][side]["intervals"]) for ep in episodes) for side in GRIPPERS},
        "unchanged_episodes": [ep["episode_index"] for ep in episodes
                               if not any(arm["changed_frames"] for arm in ep["arms"].values())],
        "validation": {"source_sha256_unchanged": True, "independent_copies_sha256_verified": True,
                       "observations_and_other_columns_unchanged": True,
                       "non_gripper_action_dimensions_unchanged": True, "action_statistics_refreshed": True},
        "limitations": "Grasp phases are inferred from position trajectories, not human annotations. "
                        "Closed position targets do not specify or guarantee physical grip force. "
                        "The existing checkpoint is unchanged; train on this new dataset to learn these targets.",
        "source_sha256": source_hashes, "episodes": episodes,
    }
    (stage / "gripper_relabel_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    stage.rename(output)
    print(json.dumps({key: value for key, value in manifest.items() if key not in {"episodes", "source_sha256"}},
                     ensure_ascii=False, indent=2), flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--close-target", type=float, default=0.0)
    args = parser.parse_args()
    relabel(args.source, args.output, args.close_target)


if __name__ == "__main__":
    main()

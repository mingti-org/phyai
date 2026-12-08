"""Compute exact physical normalization statistics for the 20 ManuFacet-1K releases.

From the repository root, run .venv/bin/python tools/data/compute_manufacet_1k_stats.py
--root /data/yrj/Enactive/datasets/manufacet_1k_verified. Scratch needs roughly
160 bytes per catalogued frame plus one float64 axis. The largest working mapping is
one axis. Each reader streams bounded Arrow batches into buffered axis files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory, TemporaryFile
from typing import BinaryIO

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


POSE = ("x", "y", "z", "rx", "ry", "rz", "gripper")
FIELDS = {
    "state": ("observation.state", (*POSE, "fx", "fy", "fz", "tx", "ty", "tz")),
    "actions": ("action", POSE),
}
AXES = sum(len(names) for _, names in FIELDS.values())
DTYPE = np.dtype("<f8")
RELEASES = tuple(f"Facet0-{number}" for number in range(1, 21))
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "enactive/data/trajectory/assets/manufacet_1k.json"


@dataclass
class Scan:
    directory: Path
    episodes: int
    frames: int
    sha256: str
    compared: int
    differing: int

    def counts(self) -> dict[str, int]:
        return {"episodes": self.episodes, "frames": self.frames}


@dataclass(frozen=True)
class Episode:
    index: int
    frames: int
    task_index: int


def physical_column(column: pa.Array, width: int) -> np.ndarray:
    if pa.types.is_fixed_size_list(column.type):
        valid_width = column.type.list_size == width
    elif pa.types.is_list(column.type) or pa.types.is_large_list(column.type):
        valid_width = np.all(column.value_lengths().to_numpy(zero_copy_only=False) == width)
    else:
        raise ValueError(f"Expected a list of physical values, got {column.type}")
    flat = column.flatten()
    if not valid_width or column.null_count or flat.null_count or not pa.types.is_floating(flat.type):
        raise ValueError(f"Expected {width} non-null floating-point values per row, got {column.type}")
    values = flat.to_numpy().reshape(len(column), width)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite physical value")
    return values


def read_episode(source: BinaryIO, episode: Episode, sinks: list[BinaryIO]) -> int:
    columns = [column for column, _ in FIELDS.values()] + ["episode_index", "frame_index", "task_index"]
    offset = 0
    with pq.ParquetFile(source, pre_buffer=False) as parquet:
        footer_rows = parquet.metadata.num_rows
        if footer_rows != episode.frames:
            raise ValueError(f"Footer has {footer_rows} rows, catalogue length is {episode.frames}")
        if "task_index" not in parquet.schema_arrow.names:
            raise ValueError("Parquet is missing task_index")
        for batch in parquet.iter_batches(batch_size=4096, columns=columns, use_threads=False):
            stop = offset + batch.num_rows
            if not np.all(batch.column("episode_index").to_numpy() == episode.index):
                raise ValueError(f"Row episode_index differs from catalogue index {episode.index}")
            if not np.array_equal(batch.column("frame_index").to_numpy(), np.arange(offset, stop)):
                raise ValueError(f"Unexpected frame_index in rows [{offset}, {stop})")
            task_ids = batch.column("task_index")
            if task_ids.null_count or not pa.types.is_integer(task_ids.type):
                raise ValueError(f"Expected non-null integer task_index in rows [{offset}, {stop})")
            mismatch = np.flatnonzero(task_ids.to_numpy() != episode.task_index)
            if mismatch.size:
                first = int(mismatch[0])
                raise ValueError(f"Frame {offset + first} has task_index {task_ids[first].as_py()}, "
                                 f"catalogue task_index is {episode.task_index}")
            axis = 0
            for column, names in FIELDS.values():
                values = physical_column(batch.column(column), len(names))
                for vector in values.T:
                    sinks[axis].write(np.ascontiguousarray(vector, dtype=DTYPE))
                    axis += 1
            offset = stop
    if offset != footer_rows:
        raise ValueError(f"Read {offset} rows, expected {footer_rows}")
    return offset


def scan_files(root: Path, directory: Path, files: dict[Path, Episode], hub_hashes: dict[str, str]) -> Scan:
    directory.mkdir(parents=True)
    digest = hashlib.sha256()
    frames = compared = differing = 0
    with ExitStack() as stack:
        sinks = [stack.enter_context((directory / str(axis)).open("wb", buffering=65536)) for axis in range(AXES)]
        for path, episode in sorted(files.items()):
            relative = path.relative_to(root).as_posix()
            with path.open("rb") as source:
                file_digest = hashlib.sha256()
                for block in iter(lambda: source.read(1 << 20), b""):
                    file_digest.update(block)
                checksum = file_digest.hexdigest()
                digest.update(f"{checksum}  {relative}\n".encode())
                if relative in hub_hashes:
                    compared += 1
                    differing += checksum != hub_hashes[relative]
                source.seek(0)
                try:
                    frames += read_episode(source, episode, sinks)
                except (ValueError, pa.ArrowException) as error:
                    raise ValueError(f"{path}: {error}") from error
    return Scan(directory, len(files), frames, digest.hexdigest(), compared, differing)


def scan_release(root: Path, name: str, scratch: Path, hub_hashes: dict[str, str]) -> tuple[str, Scan, int]:
    release = root / name
    meta = release / "meta"
    info = json.loads((meta / "info.json").read_bytes())
    manifest = json.loads((meta / "release_manifest.json").read_bytes())
    for column, names in FIELDS.values():
        feature = info["features"][column]
        if feature["shape"] != [len(names)] or feature["names"] != list(names):
            raise ValueError(f"{name}: incompatible axes for {column}")

    expected = {}
    with (meta / "episodes.jsonl").open("rb") as catalogue:
        for line in catalogue:
            entry = json.loads(line)
            episode = entry["episode_index"]
            path = release / info["data_path"].format(episode_index=episode, episode_chunk=episode // info["chunks_size"])
            if path in expected or not 0 <= episode < info["total_episodes"] or entry["length"] < 1:
                raise ValueError(f"{name}: invalid catalogue entry for episode {episode}")
            task_index = entry.get("task_index")
            if type(task_index) is not int or task_index < 0:
                raise ValueError(f"{name}: invalid catalogue task_index {task_index!r} for episode {episode}")
            expected[path] = Episode(episode, entry["length"], task_index)
    counts = (len(expected), sum(episode.frames for episode in expected.values()))
    if counts != (info["total_episodes"], info["total_frames"]) or counts != (manifest["episodes"], manifest["frames"]):
        raise ValueError(f"{name}: release metadata disagrees with catalogue counts {counts}")
    actual = set((release / "data").rglob("*.parquet"))
    missing = expected.keys() - actual
    if missing:
        raise ValueError(f"{name}: missing {len(missing)} episode files, first is {min(missing)}")
    scan = scan_files(root, scratch / name, expected, hub_hashes)
    unlisted = len(actual - expected.keys())
    print(f"{name}: {scan.episodes} episodes, {scan.frames} frames, {unlisted} unlisted files", flush=True)
    return manifest["release_id"], scan, unlisted


def axis_stats(values: np.ndarray) -> dict[str, float]:
    mean = float(values.mean())
    block_size = 1 << 17
    squared_sum = math.fsum(
        float(np.square(values[start:start + block_size] - mean).sum())
        for start in range(0, len(values), block_size)
    )
    low, high = np.quantile(values, [0.01, 0.99], method="linear", overwrite_input=True)
    return {
        "q01": float(low), "q99": float(high), "mean": mean,
        "std": math.sqrt(squared_sum / len(values)), "min": float(values.min()), "max": float(values.max()),
    }


def summarize(scratch: Path, scans: list[Scan]) -> dict:
    stats = {key: {} for key in FIELDS}
    axis = 0
    for key, (_, names) in FIELDS.items():
        for _ in names:
            with TemporaryFile(dir=scratch) as packed:
                for scan in scans:
                    source = scan.directory / str(axis)
                    if source.stat().st_size != scan.frames * DTYPE.itemsize:
                        raise ValueError(f"Incomplete axis file {source}")
                    with source.open("rb") as stream:
                        shutil.copyfileobj(stream, packed, 1 << 20)
                    source.unlink()
                packed.flush()
                values = np.memmap(packed, dtype=DTYPE, mode="r+")
                for field, value in axis_stats(values).items():
                    stats[key].setdefault(field, []).append(value)
                del values
            axis += 1
    return stats


def overlay_provenance(root: Path, payload: dict, hub_hashes: dict[str, str]) -> dict:
    report_path = root / ".verification" / "report.json"
    ledger_path = report_path.with_name("replacements.sha256")
    report_bytes = report_path.read_bytes()
    ledger_bytes = ledger_path.read_bytes()
    report = json.loads(report_bytes)
    snapshot = payload["provenance"].get("cached_hub_snapshot", {})
    if (report["repo"] != payload["provenance"]["dataset"] or report["revision"] != snapshot.get("revision")
            or snapshot.get("catalogued_files_compared") != payload["total_episodes"]
            or snapshot.get("local_file_hash_differences")):
        raise ValueError(f"{root}: catalogued Parquets do not all match the overlay's pinned revision")
    release_counts = {name: {key: counts[key] for key in ("episodes", "frames")}
                      for name, counts in report["releases"].items()}
    if release_counts != payload["releases"]:
        raise ValueError(f"{report_path}: release counts disagree with the Parquet scan")
    replacements = {}
    for line in ledger_bytes.decode().splitlines():
        checksum, relative = line.split("  ", 1)
        if relative.endswith(".parquet"):
            if relative in replacements or hub_hashes.get(relative) != checksum:
                raise ValueError(f"{ledger_path}: duplicate or incorrect replacement checksum for {relative}")
            replacements[relative] = checksum
    if len(replacements) != report["repaired_parquets"]:
        raise ValueError(f"{ledger_path}: repaired Parquet count disagrees with the report")
    return {
        "shared_source": report["shared_source"], "repaired_release": report["repaired_release"],
        "repaired_episode_range_inclusive": report["repaired_episode_range_inclusive"],
        "repaired_parquets": len(replacements), "repaired_videos": report["repaired_videos"],
        "report": {"path": report_path.relative_to(root).as_posix(), "sha256": hashlib.sha256(report_bytes).hexdigest()},
        "replacements": {"path": ledger_path.relative_to(root).as_posix(), "sha256": hashlib.sha256(ledger_bytes).hexdigest()},
    }


def compute(root: Path, scratch: Path, workers: int) -> dict:
    found = {path.name for path in root.glob("Facet0-*") if path.is_dir()}
    if found != set(RELEASES):
        raise ValueError(f"Expected Facet0-1 through Facet0-20, differing releases: {sorted(found ^ set(RELEASES))}")
    hub_path = root / ".hfd" / "repo_metadata.json"
    hub = json.loads(hub_path.read_bytes()) if hub_path.is_file() else {}
    hub_hashes = {
        entry["rfilename"]: entry["lfs"]["sha256"] for entry in hub.pop("siblings", [])
        if entry["rfilename"].endswith(".parquet") and entry.get("lfs")
    }
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda name: scan_release(root, name, scratch, hub_hashes), RELEASES))
    listed = [scan for _, scan, _ in results]
    total_frames = sum(scan.frames for scan in listed)
    provenance = {
        "dataset": "Pinelab/ManuFacet-1K", "source_root": str(root),
        "selection": "Every Parquet row of every episode in each release's meta/episodes.jsonl, once per frame.",
        "task_index_validation": {"catalogue": "meta/episodes.jsonl", "rows_checked": total_frames, "mismatches": 0},
        "quantiles": "Exact global linear interpolation at (frames - 1) * p, in float64.", "std_ddof": 0,
        "columns": {key: {"source": column, "axes": names} for key, (column, names) in FIELDS.items()},
        "release_ids": {name: release_id for name, (release_id, _, _) in zip(RELEASES, results)},
        "parquet_digest_method": "SHA-256 of sorted-by-path 'sha256  parent-relative-path\\n' records per release.",
        "parquet_sha256": {name: scan.sha256 for name, scan in zip(RELEASES, listed)},
        "excluded_unlisted_parquet_files": {name: count for name, (_, _, count) in zip(RELEASES, results) if count},
    }
    if hub_hashes:
        provenance["cached_hub_snapshot"] = {
            "revision": hub["sha"], "catalogued_files_compared": sum(scan.compared for scan in listed),
            "local_file_hash_differences": {name: scan.differing for name, scan in zip(RELEASES, listed) if scan.differing},
        }
    payload = {
        "norm_stats": summarize(scratch, listed),
        "releases": {name: scan.counts() for name, scan in zip(RELEASES, listed)},
        "total_episodes": sum(scan.episodes for scan in listed),
        "total_frames": total_frames,
        "provenance": provenance,
    }
    if (root / ".verification").is_dir():
        provenance["verified_overlay"] = overlay_provenance(root, payload, hub_hashes)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Parent containing Facet0-1 through Facet0-20")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--scratch-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--workers", type=int, choices=range(1, 21), default=12, metavar="1..20")
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.scratch_dir, prefix="manufacet-stats-") as scratch:
        payload = compute(args.root.resolve(), Path(scratch), args.workers)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as staging:
        staged = Path(staging.name)
    try:
        staged.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.chmod(0o644)
        staged.replace(output)
    finally:
        staged.unlink(missing_ok=True)
    print(f"{payload['total_episodes']} catalogued episodes, {payload['total_frames']} frames -> {output}")


if __name__ == "__main__":
    main()

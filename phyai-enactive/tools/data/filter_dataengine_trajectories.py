#!/usr/bin/env python3
"""Filter DataEngine trajectory datasets (LeRobot v2.1 layout) by quality.

This tool curates the two raw DataEngine captures used to bootstrap Enactive
training data:

* ``datasets/DataEngine/fps10_480x640``  (full 7D pose: xyz + real quaternion)
* ``datasets/DataEngine/fps30_360x640``  (xyz only; quaternion is the identity
  constant, i.e. heading is NOT recorded for this capture batch)

It runs two stages:

1. ``dedup``  -- remove duplicate / abandoned ``*.incomplete.<ts>`` scene dirs.
   These are interrupted re-capture attempts that lack ``episodes_extras.jsonl``
   and whose ``unreal_conversion_report.json`` never reached ``completed``; the
   sibling ``scene_XXXX`` final dir already holds the full episode set.

2. ``filter`` -- per-episode trajectory quality screening (see THRESHOLDS).
   The core screen is per-frame ego-motion: each step's displacement is
   projected into the robot body frame (body +x = forward) to detect BACKWARD,
   SIDEWAYS (strafe), and STATIONARY steps -- a trajectory dominated by these is
   bad data. The screen is *orientation-aware*: episodes whose quaternion never
   changes (heading missing, ~30% of fps30) cannot be ego-decomposed, so they
   are screened on translation only and flagged ``no_heading`` so the downstream
   pose pipeline (which derives dyaw from the quaternion) can weight/exclude them.

The filtered dataset is materialized as a parallel tree of SYMLINKS (the raw
parquet/mp4 payloads are large and live on CephFS), so no bytes are copied.
Only kept episodes are linked; ``meta/episodes.jsonl`` etc. are rewritten to the
kept subset with contiguous re-indexing.

Why these signals: the active training backend (``sharded trajectory``,
HABITAT_POSE_ONLY) derives the 4D target action ``[dx, dy, dz, dyaw_deg]`` from
``observation.state`` via relative-pose -> canonical 1.5m arc-length resampling
(enactive/data/sharded trajectory/data_types/_pose_common.py). Stationary, near-zero,
too-short, or pathologically spinning trajectories produce degenerate or
all-FORWARD-after-decel targets that the model already over-predicts (closed
loop early-stop is the dominant failure mode). This screen removes them up
front. There is no existing episode-level filter in the repo -- only sample
level forward-action subsampling (off) and broken-video skips.

Run ``--dry-run`` (default) to print the plan without touching the filesystem.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

# --------------------------------------------------------------------------- #
# THRESHOLDS -- trajectory-quality screen (tuned to the observed distribution; #
# see the module docstring and the printed histogram for provenance).          #
#                                                                              #
# The core screen is PER-FRAME EGO-MOTION: each step's global displacement is  #
# projected into the robot body frame (calibrated: body +x = forward). A       #
# healthy navigation step moves FORWARD (+x); steps that move BACKWARD (-x),   #
# strafe SIDEWAYS (large |y|, "crab walk"), or don't move at all are abnormal. #
# A trajectory dominated by these is bad data regardless of its net length.    #
# --------------------------------------------------------------------------- #
# Episode-level sanity (gross)
MIN_FRAMES = 20            # below this a window barely fills one h16 chunk
MIN_PATH_LEN_M = 2.0       # cumulative xyz travel; below = essentially idle
MIN_NET_DISP_M = 1.0       # start->end displacement; below = in-place / loop

# Per-frame ego-motion screen (the real filter; needs heading)
MOVE_EPS_M = 0.01          # per-step travel below this = a STATIONARY frame
BACKWARD_COS = -0.3        # forward-cos below this = a BACKWARD step (moving behind)
LATERAL_FRAC = 0.7         # |lateral|/|step| above this (+ weak forward) = STRAFE step
LATERAL_WEAK_FWD = 0.5     # forward-cos magnitude under this for a step to count as strafe
FORWARD_COS = 0.5          # forward-cos above this = a clean FORWARD step

MAX_FRAC_STATIONARY = 0.50   # >50% of frames not moving = stop-start / stuck capture
MAX_FRAC_BACKWARD = 0.10     # >10% of moving steps going backward = bad
MAX_FRAC_LATERAL = 0.30      # >30% of moving steps strafing sideways = bad
MIN_FRAC_FORWARD = 0.60      # <60% clean-forward steps = not coherent navigation
HEADING_STD_EPS = 1e-4       # quaternion std under this across an episode = no heading

# Orientation gross-rotation guards (only meaningful with heading)
MAX_TOTAL_TURN_DEG = 1080.0  # >3 full spins = pathological rotation


# --------------------------------------------------------------------------- #
# Trajectory metrics                                                           #
# --------------------------------------------------------------------------- #
def _quat_to_yaw_deg(quat_xyzw: np.ndarray) -> np.ndarray:
    """Yaw (deg) from a batch of xyzw quaternions."""
    x, y, z, w = quat_xyzw[:, 0], quat_xyzw[:, 1], quat_xyzw[:, 2], quat_xyzw[:, 3]
    return np.degrees(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _quat_rot_matrix(q: np.ndarray) -> np.ndarray:
    """xyzw quaternion -> 3x3 rotation matrix (body->world)."""
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


@dataclass
class EpisodeMetrics:
    scene: str
    ep: int
    n_frames: int
    path_len_m: float
    net_disp_m: float
    total_turn_deg: float
    has_heading: bool
    # per-frame ego-motion (NaN when no heading; only computed on moving frames)
    n_moving: int
    frac_stationary: float
    frac_forward: float
    frac_backward: float
    frac_lateral: float
    fwd_dist_m: float          # total forward-projected distance
    back_dist_m: float         # total backward-projected distance
    task: str
    keep: bool = True
    reasons: list[str] = field(default_factory=list)


def compute_metrics(scene: str, ep: int, state: np.ndarray, task: str) -> EpisodeMetrics:
    """Decompose per-step motion in the robot body frame (body +x = forward).

    state: (T, 7) = xyz + quat(xyzw).
    """
    T = int(state.shape[0])
    xyz = state[:, :3]
    quat = state[:, 3:7]
    nan = float("nan")
    if T <= 1:
        return EpisodeMetrics(scene, ep, T, 0.0, 0.0, 0.0, False, 0, 1.0,
                              nan, nan, nan, nan, nan, task)

    d = np.diff(xyz, axis=0)                       # (T-1,3) global per-step displacement
    dn = np.linalg.norm(d, axis=1)
    path_len = float(dn.sum())
    net_disp = float(np.linalg.norm(xyz[-1] - xyz[0]))
    moving = dn > MOVE_EPS_M
    n_moving = int(moving.sum())
    frac_stationary = float((~moving).mean())

    has_heading = bool(quat.std(axis=0).max() > HEADING_STD_EPS)
    if has_heading:
        yaw = _quat_to_yaw_deg(quat)
        dyaw = (np.diff(yaw) + 180.0) % 360.0 - 180.0
        total_turn = float(np.abs(dyaw).sum())
    else:
        total_turn = 0.0

    if not has_heading or n_moving == 0:
        return EpisodeMetrics(scene, ep, T, path_len, net_disp, total_turn,
                              has_heading, n_moving, frac_stationary,
                              nan, nan, nan, nan, nan, task)

    # Project each MOVING step into the body frame at that step.
    fwd_cos = np.empty(n_moving)
    lat_frac = np.empty(n_moving)
    fwd_dist = back_dist = 0.0
    j = 0
    for i in range(len(d)):
        if not moving[i]:
            continue
        R = _quat_rot_matrix(quat[i])
        ego_fwd = R @ np.array([1.0, 0.0, 0.0])
        ego_lat = R @ np.array([0.0, 1.0, 0.0])
        f = float(np.dot(d[i], ego_fwd))
        lat = float(np.dot(d[i], ego_lat))
        fwd_cos[j] = f / (dn[i] + 1e-9)
        lat_frac[j] = abs(lat) / (dn[i] + 1e-9)
        if f >= 0:
            fwd_dist += f
        else:
            back_dist += -f
        j += 1

    frac_forward = float((fwd_cos > FORWARD_COS).mean())
    frac_backward = float((fwd_cos < BACKWARD_COS).mean())
    frac_lateral = float(((lat_frac > LATERAL_FRAC) & (np.abs(fwd_cos) < LATERAL_WEAK_FWD)).mean())
    return EpisodeMetrics(scene, ep, T, path_len, net_disp, total_turn, True,
                          n_moving, frac_stationary, frac_forward, frac_backward,
                          frac_lateral, float(fwd_dist), float(back_dist), task)


def screen(m: EpisodeMetrics) -> EpisodeMetrics:
    """Apply quality rules. Per-frame ego-motion rules need heading."""
    reasons: list[str] = []
    # Gross sanity (all episodes)
    if m.n_frames < MIN_FRAMES:
        reasons.append(f"too_short(T={m.n_frames}<{MIN_FRAMES})")
    if m.path_len_m < MIN_PATH_LEN_M:
        reasons.append(f"idle(path={m.path_len_m:.2f}<{MIN_PATH_LEN_M})")
    if m.net_disp_m < MIN_NET_DISP_M:
        reasons.append(f"in_place(net={m.net_disp_m:.2f}<{MIN_NET_DISP_M})")
    if m.frac_stationary > MAX_FRAC_STATIONARY:
        reasons.append(f"mostly_static(stat={m.frac_stationary:.2f}>{MAX_FRAC_STATIONARY})")

    # Per-frame ego-motion (only trustworthy with heading)
    if m.has_heading and m.n_moving > 0:
        if m.frac_backward > MAX_FRAC_BACKWARD:
            reasons.append(f"backward(back={m.frac_backward:.2f}>{MAX_FRAC_BACKWARD})")
        if m.frac_lateral > MAX_FRAC_LATERAL:
            reasons.append(f"strafe(lat={m.frac_lateral:.2f}>{MAX_FRAC_LATERAL})")
        if m.frac_forward < MIN_FRAC_FORWARD:
            reasons.append(f"incoherent_fwd(fwd={m.frac_forward:.2f}<{MIN_FRAC_FORWARD})")
        if m.total_turn_deg > MAX_TOTAL_TURN_DEG:
            reasons.append(f"over_rotation({m.total_turn_deg:.0f}>{MAX_TOTAL_TURN_DEG:.0f})")
    m.reasons = reasons
    m.keep = len(reasons) == 0
    return m


# --------------------------------------------------------------------------- #
# Scene / episode discovery                                                    #
# --------------------------------------------------------------------------- #
def _is_incomplete_dir(name: str) -> bool:
    return ".incomplete." in name


def _scene_dirs(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if p.is_dir())


def _episode_parquets(scene_dir: Path) -> list[Path]:
    return sorted(scene_dir.glob("data/chunk-*/episode_*.parquet"))


def _load_tasks(scene_dir: Path) -> dict[int, str]:
    tasks: dict[int, str] = {}
    epj = scene_dir / "meta" / "episodes.jsonl"
    if epj.exists():
        for line in epj.read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            tasks[int(d["episode_index"])] = (d.get("tasks", [""]) or [""])[0]
    return tasks


def _conversion_status(scene_dir: Path) -> str:
    rep = scene_dir / "meta" / "unreal_conversion_report.json"
    if not rep.exists():
        return "missing"
    try:
        return json.loads(rep.read_text()).get("status", "unknown")
    except Exception:
        return "unparseable"


def find_duplicate_dirs(root: Path) -> list[tuple[Path, str]]:
    """Return (dir, reason) for ``*.incomplete.*`` dirs that are safe to delete.

    Safe = an ``.incomplete.<ts>`` dir whose base ``scene_XXXX`` final dir exists
    and is ``completed``. The incomplete dir is an abandoned retry (no extras
    metadata, conversion never completed).
    """
    by_base: dict[str, list[Path]] = {}
    for d in _scene_dirs(root):
        base = d.name.split(".incomplete.")[0]
        by_base.setdefault(base, []).append(d)

    victims: list[tuple[Path, str]] = []
    for base, variants in by_base.items():
        final = next((v for v in variants if v.name == base), None)
        for v in variants:
            if not _is_incomplete_dir(v.name):
                continue
            has_extras = (v / "meta" / "episodes_extras.jsonl").exists()
            status = _conversion_status(v)
            if final is not None and _conversion_status(final) == "completed":
                victims.append((v, f"incomplete retry of {base} (final completed; "
                                   f"this: extras={'Y' if has_extras else 'N'} status={status})"))
            elif not has_extras and status != "completed":
                victims.append((v, f"orphan incomplete (no final, extras=N status={status})"))
    return victims


def scan_dataset(root: Path, skip_incomplete: bool = True) -> list[EpisodeMetrics]:
    """Compute + screen metrics for every episode under a dataset root."""
    out: list[EpisodeMetrics] = []
    for scene_dir in _scene_dirs(root):
        if skip_incomplete and _is_incomplete_dir(scene_dir.name):
            continue
        tasks = _load_tasks(scene_dir)
        for pq in _episode_parquets(scene_dir):
            ep = int(pq.stem.split("episode_")[-1])
            try:
                df = pd.read_parquet(pq, columns=["observation.state"])
                state = np.stack(df["observation.state"].values)
                m = compute_metrics(scene_dir.name, ep, state, tasks.get(ep, ""))
            except Exception as exc:  # unreadable parquet = drop
                nan = float("nan")
                m = EpisodeMetrics(scene_dir.name, ep, 0, 0.0, 0.0, 0.0, False,
                                   0, 1.0, nan, nan, nan, nan, nan, tasks.get(ep, ""))
                m.keep = False
                m.reasons = [f"unreadable({str(exc)[:40]})"]
                out.append(m)
                continue
            out.append(screen(m))
    return out


# --------------------------------------------------------------------------- #
# Materialize filtered tree (symlinks, kept episodes only)                     #
# --------------------------------------------------------------------------- #
def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src.resolve())


def materialize(root: Path, out_root: Path, metrics: list[EpisodeMetrics]) -> dict:
    """Build a symlink tree under out_root containing only kept episodes.

    Per scene: symlink each kept episode's parquet + its videos/images, and
    rewrite meta/episodes.jsonl (+ stats/extras) to the kept subset, preserving
    original episode_index (no re-indexing -- keeps parquet<->meta join valid).
    info.json is copied with updated totals.
    """
    kept_by_scene: dict[str, set[int]] = {}
    for m in metrics:
        if m.keep:
            kept_by_scene.setdefault(m.scene, set()).add(m.ep)

    n_links = 0
    for scene, keep_eps in sorted(kept_by_scene.items()):
        sdir = root / scene
        odir = out_root / scene
        # episode payloads (parquet + per-episode videos/images)
        for ep in sorted(keep_eps):
            for pq in sdir.glob(f"data/chunk-*/episode_{ep:06d}.parquet"):
                _link(pq, odir / pq.relative_to(sdir))
                n_links += 1
            for vid in sdir.glob(f"videos/chunk-*/*/episode_{ep:06d}.mp4"):
                _link(vid, odir / vid.relative_to(sdir))
                n_links += 1
            for img in sdir.glob(f"images/chunk-*/*/episode_{ep:06d}*"):
                _link(img, odir / img.relative_to(sdir))
                n_links += 1
        # meta: rewrite jsonl to kept subset, copy the rest
        _rewrite_meta(sdir, odir, keep_eps)
    return {"scenes": len(kept_by_scene), "links": n_links,
            "episodes_kept": sum(len(v) for v in kept_by_scene.values())}


def _rewrite_meta(sdir: Path, odir: Path, keep_eps: set[int]) -> None:
    meta_in, meta_out = sdir / "meta", odir / "meta"
    meta_out.mkdir(parents=True, exist_ok=True)
    # filter jsonl files keyed by episode_index / original_episode_index
    for fn in ["episodes.jsonl", "episodes_stats.jsonl", "episodes_extras.jsonl"]:
        src = meta_in / fn
        if not src.exists():
            continue
        kept_lines = []
        for line in src.read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            idx = d.get("episode_index", d.get("original_episode_index"))
            if idx in keep_eps:
                kept_lines.append(line)
        (meta_out / fn).write_text("\n".join(kept_lines) + ("\n" if kept_lines else ""))
    # tasks.jsonl, modality.json, stats.json: copy verbatim
    for fn in ["tasks.jsonl", "modality.json", "stats.json", "unreal_conversion_report.json"]:
        if (meta_in / fn).exists():
            shutil.copy2(meta_in / fn, meta_out / fn)
    # info.json: copy with updated episode/frame totals
    info_src = meta_in / "info.json"
    if info_src.exists():
        info = json.loads(info_src.read_text())
        info["total_episodes"] = len(keep_eps)
        info["_filtered_by"] = "tools/data/filter_dataengine_trajectories.py"
        (meta_out / "info.json").write_text(json.dumps(info, indent=4))


# --------------------------------------------------------------------------- #
# Reporting                                                                    #
# --------------------------------------------------------------------------- #
def summarize(name: str, metrics: list[EpisodeMetrics]) -> dict:
    n = len(metrics)
    kept = [m for m in metrics if m.keep]
    dropped = [m for m in metrics if not m.keep]
    no_heading = sum(1 for m in metrics if not m.has_heading)
    reason_counts: dict[str, int] = {}
    for m in dropped:
        for r in m.reasons:
            tag = r.split("(")[0]
            reason_counts[tag] = reason_counts.get(tag, 0) + 1
    print(f"\n========== {name} ==========")
    print(f"  total episodes:   {n}")
    print(f"  kept:             {len(kept)} ({100*len(kept)/max(n,1):.1f}%)")
    print(f"  dropped:          {len(dropped)} ({100*len(dropped)/max(n,1):.1f}%)")
    print(f"  no_heading flag:  {no_heading} ({100*no_heading/max(n,1):.1f}%) "
          f"(quat constant -> dyaw rules skipped)")
    if reason_counts:
        print("  drop reasons:")
        for tag, c in sorted(reason_counts.items(), key=lambda kv: -kv[1]):
            print(f"    {tag:24s} {c}")
    return {"total": n, "kept": len(kept), "dropped": len(dropped),
            "no_heading": no_heading, "reason_counts": reason_counts}


def write_manifest(out_path: Path, name: str, metrics: list[EpisodeMetrics]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for m in metrics:
            rec = asdict(m)
            rec["dataset"] = name
            f.write(json.dumps(rec) + "\n")


def plot_distributions(by_dataset: dict[str, list[EpisodeMetrics]], out_png: Path) -> None:
    """Per-frame ego-motion + length/turn distribution histograms.

    Unlike the config-driven canonical tool (which feeds raw 7D state through an
    adapter that treats column 3 as yaw-degrees -- wrong for quaternion parquet),
    this plots the correctly quat->yaw-derived metrics from compute_metrics.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(by_dataset)
    panels = [
        ("frac_forward", "forward-step fraction", lambda m: m.frac_forward, True),
        ("frac_backward", "backward-step fraction", lambda m: m.frac_backward, True),
        ("frac_lateral", "lateral(strafe) fraction", lambda m: m.frac_lateral, True),
        ("frac_stationary", "stationary-frame fraction", lambda m: m.frac_stationary, False),
        ("path_len_m", "path length (m)", lambda m: m.path_len_m, False),
        ("total_turn_deg", "total |turn| (deg)", lambda m: m.total_turn_deg, True),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    for ax, (key, title, fn, need_heading) in zip(axes.flat, panels):
        for name in names:
            vals = [fn(m) for m in by_dataset[name]
                    if (m.has_heading or not need_heading)
                    and fn(m) is not None and not (isinstance(fn(m), float) and np.isnan(fn(m)))]
            if vals:
                ax.hist(vals, bins=60, alpha=0.55, density=True, label=name)
        suffix = " (heading only)" if need_heading else " (all kept)"
        ax.set_title(title + suffix)
        ax.set_ylabel("density")
        ax.legend()
        ax.grid(alpha=0.25)
    fig.suptitle("DataEngine trajectory distributions (correct quat->yaw ego-motion)", fontsize=14)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #
DATASETS = {
    "fps10": "datasets/DataEngine/fps10_480x640",
    "fps30": "datasets/DataEngine/fps30_360x640",
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS),
                    choices=list(DATASETS), help="which DataEngine captures to process")
    ap.add_argument("--out-root", default="datasets/DataEngine/filtered",
                    help="root for the filtered symlink trees + manifests")
    ap.add_argument("--apply", action="store_true",
                    help="actually delete incomplete dirs and write the filtered tree "
                         "(default is dry-run: scan + report only)")
    ap.add_argument("--no-dedup", action="store_true", help="skip incomplete-dir deletion")
    ap.add_argument("--no-materialize", action="store_true",
                    help="scan + report + manifest, but do not build the filtered tree")
    ap.add_argument("--plot", action="store_true",
                    help="also save distribution histograms (correct quat->yaw ego-motion) "
                         "to <out-root>/distributions.png; works in dry-run too")
    args = ap.parse_args()

    dry = not args.apply
    print(f"{'DRY-RUN (no changes)' if dry else 'APPLY MODE'}  project_root={PROJECT_ROOT}")
    out_root = (PROJECT_ROOT / args.out_root)
    overall = {}
    metrics_by_dataset: dict[str, list[EpisodeMetrics]] = {}

    for key in args.datasets:
        root = PROJECT_ROOT / DATASETS[key]
        if not root.exists():
            print(f"[skip] {key}: {root} not found")
            continue
        print(f"\n##### dataset {key}: {root} #####")

        # Stage 1: dedup incomplete dirs
        if not args.no_dedup:
            victims = find_duplicate_dirs(root)
            if victims:
                tot = 0
                failed = []
                print(f"  [dedup] {len(victims)} duplicate/incomplete dir(s):")
                for d, reason in victims:
                    sz = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
                    tot += sz
                    print(f"    {'DELETE' if not dry else 'would delete'} {d.name}  "
                          f"({sz/1e9:.1f} GB)  -- {reason}")
                    if not dry:
                        try:
                            shutil.rmtree(d)
                        except PermissionError as exc:
                            owner = d.owner() if hasattr(d, "owner") else "?"
                            failed.append((d, owner))
                            print(f"      ! PermissionError (owned by {owner!r}): {exc}")
                print(f"  [dedup] total reclaimed (planned): {tot/1e9:.1f} GB")
                if failed:
                    print(f"  [dedup] {len(failed)} dir(s) could not be removed (not owned by you).")
                    print("          Ask the data owner to run, e.g.:")
                    for d, owner in failed:
                        print(f"            rm -rf '{d}'   # owner={owner}")
            else:
                print("  [dedup] no duplicate/incomplete dirs")

        # Stage 2: scan + screen
        metrics = scan_dataset(root, skip_incomplete=True)
        stats = summarize(key, metrics)
        metrics_by_dataset[key] = [m for m in metrics if m.keep]
        manifest = out_root / f"{key}_manifest.jsonl"
        if not dry:
            write_manifest(manifest, key, metrics)
            print(f"  manifest -> {manifest}")

        # Stage 3: materialize filtered tree
        if not args.no_materialize:
            if dry:
                kept = stats["kept"]
                print(f"  [materialize] would link {kept} kept episodes -> {out_root/key}")
            else:
                res = materialize(root, out_root / key, metrics)
                print(f"  [materialize] {res} -> {out_root/key}")
        overall[key] = stats

    if args.plot and metrics_by_dataset:
        out_png = out_root / "distributions.png"
        plot_distributions(metrics_by_dataset, out_png)
        print(f"\n[plot] distribution histograms -> {out_png}")

    print("\n===== SUMMARY =====")
    for k, s in overall.items():
        print(f"  {k}: kept {s['kept']}/{s['total']} "
              f"({100*s['kept']/max(s['total'],1):.1f}%), no_heading {s['no_heading']}")
    if dry:
        print("\n(dry-run) re-run with --apply to delete incomplete dirs and build the filtered tree.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

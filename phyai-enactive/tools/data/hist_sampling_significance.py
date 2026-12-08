#!/usr/bin/env python3
"""Significance aggregator for the multi-strategy history-sampler comparison.

`analyze_history_sampling_recall.py` writes one JSON shard per (task, seed) with
per-episode rows holding every strategy's metrics under ``row["metrics"][name]``.
This tool pools shards per task and, for each metric, reports a *paired* verdict
of every strategy against a reference strategy (default arc_ebbinghaus) over the
matched episodes:

* reference / strategy means and the paired mean diff,
* a 95% bootstrap CI on that paired diff (resampling episodes),
* an exact two-sided sign test p-value on the per-episode win/loss,
* win / loss / tie counts.

Pairing is per episode (same trajectory, same K budget). Each diff is oriented as
"strategy advantage over reference": positive => the strategy beats the reference
on that metric, negative => the reference (arc) wins, CI straddling 0 => tie.

landmark_coverage comes from the VLM shards; geometry/control (recent_resolution,
spatial_gap_m, distinct_frac) from --no-vlm shards; tier2_agree_* from --tier2
shards. All pooled the same way.

Usage::

    uv run python tools/data/hist_sampling_significance.py \
        --vlm-glob 'outputs/data/analysis/history_sampling/hist_all/objnav_s*.json' --task ObjNav
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np

# metric -> +1 if higher is better, -1 if lower is better
METRIC_DIR = {
    "landmark_coverage": +1,
    "recent_resolution": +1,
    "distinct_frac": +1,
    "spatial_gap_m": -1,
    "tier2_agree_dense": +1,
    "tier2_agree_gt": +1,
}
VLM_METRICS = ["landmark_coverage"]
GEO_METRICS = ["recent_resolution", "spatial_gap_m", "distinct_frac"]
TIER2_METRICS = ["tier2_agree_dense", "tier2_agree_gt"]


def _load_rows(globpat: str) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(glob.glob(globpat)):
        rows.extend(json.loads(Path(path).read_text()).get("rows", []))
    return rows


def _strategies(rows: list[dict]) -> list[str]:
    seen: list[str] = []
    for r in rows:
        for name in r.get("metrics", {}):
            if name not in seen:
                seen.append(name)
    return seen


def _paired(rows: list[dict], ref: str, strat: str, metric: str) -> tuple[np.ndarray, np.ndarray]:
    """Matched (ref, strat) arrays over episodes where both metrics are finite."""
    a, b = [], []
    for r in rows:
        m = r.get("metrics", {})
        if ref not in m or strat not in m:
            continue
        x, y = m[ref].get(metric, float("nan")), m[strat].get(metric, float("nan"))
        if x == x and y == y:
            a.append(float(x))
            b.append(float(y))
    return np.asarray(a), np.asarray(b)


def _sign_test_p(wins: int, losses: int) -> float:
    """Exact two-sided sign test (ties excluded)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return float(min(1.0, 2 * tail))


def _bootstrap_ci(diff: np.ndarray, iters: int = 10000, seed: int = 0) -> tuple[float, float]:
    if diff.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(iters, diff.size))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _verdict(lo: float, hi: float, strat: str, ref: str) -> str:
    if lo != lo:
        return "n/a"
    if lo > 0:
        return f"{strat} > {ref} (sig.)"
    if hi < 0:
        return f"{ref} wins (sig.)"
    return "tie"


def _report(task: str, rows_by_metric: dict[str, list[dict]], ref: str) -> None:
    print(f"\n===== {task}  paired significance vs reference '{ref}' =====")
    for metric, rows in rows_by_metric.items():
        strats = [s for s in _strategies(rows) if s != ref]
        d = METRIC_DIR[metric]
        print(f"\n# {metric}  ({'higher' if d > 0 else 'lower'} better)")
        hdr = f"{'strategy':18}{'ref':>9}{'strat':>9}{'Δ(adv)':>9}{'95% CI':>20}  W/L/T      p   verdict"
        print(hdr)
        print("-" * len(hdr))
        for strat in strats:
            ra, sa = _paired(rows, ref, strat, metric)
            if ra.size == 0:
                print(f"{strat:18}  (no paired episodes)")
                continue
            adv = d * (sa - ra)                      # + => strat better than ref
            wins = int((adv > 1e-9).sum())
            losses = int((adv < -1e-9).sum())
            ties = int(ra.size - wins - losses)
            lo, hi = _bootstrap_ci(adv)
            p = _sign_test_p(wins, losses)
            print(f"{strat:18}{ra.mean():>9.3f}{sa.mean():>9.3f}{adv.mean():>+9.3f}"
                  f"{f'[{lo:+.3f},{hi:+.3f}]':>20}  {wins}/{losses}/{ties}"
                  f"  {p:>6.3f}  {_verdict(lo, hi, strat, ref)}")
        n = max((len(_paired(rows, ref, s, metric)[0]) for s in strats), default=0)
        print(f"(n≈{n} paired episodes; Δ + => strategy beats {ref}, - => {ref} wins)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vlm-glob", default=None, help="shards with landmark_coverage")
    ap.add_argument("--geo-glob", default=None, help="shards with geometry/control metrics")
    ap.add_argument("--tier2-glob", default=None, help="shards with tier2_agree_*")
    ap.add_argument("--ref", default="arc_ebbinghaus", help="reference strategy")
    ap.add_argument("--task", default="task")
    args = ap.parse_args()

    rows_by_metric: dict[str, list[dict]] = {}
    if args.vlm_glob:
        r = _load_rows(args.vlm_glob)
        for m in VLM_METRICS:
            rows_by_metric[m] = r
    if args.geo_glob:
        r = _load_rows(args.geo_glob)
        for m in GEO_METRICS:
            rows_by_metric[m] = r
    if args.tier2_glob:
        r = _load_rows(args.tier2_glob)
        for m in TIER2_METRICS:
            rows_by_metric[m] = r
    if not rows_by_metric:
        ap.error("provide --vlm-glob and/or --geo-glob and/or --tier2-glob")
    _report(args.task, rows_by_metric, args.ref)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

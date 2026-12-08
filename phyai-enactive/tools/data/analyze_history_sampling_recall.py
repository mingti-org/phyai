#!/usr/bin/env python3
"""Training-free comparison of history-frame samplers for VLN / ObjNav.

Question: given a fixed budget of ``K`` understander history frames selected
from the agent's PAST trajectory, which sampler retains more of the information
the task actually needs to decide the next action -- WITHOUT training a model?

The samplers under test are the actual training ``understander_sampling`` choices
(arc_ebbinghaus, frame_ebbinghaus, temporal_decay, latest, replan_sparse,
random_global) plus the inference-only ``visual_diverse`` (training weight 0%).

A single metric is biased: landmark_coverage only measures the GROUNDING axis,
which is exactly what visual_diverse optimises. So the method measures several
ORTHOGONAL axes and a de-biased tiebreaker, and reports paired significance via
``hist_sampling_significance.py``.

**Tier-1**, per episode, at the final step (current = last frame), over the
episode's own (subsampled) frames -- every strategy is scored on the SAME
per-frame VLM visibility matrix (computed once), so the comparison is fair:

* **landmark_coverage** (grounding axis): fraction of the instruction landmarks
  (VLN) / goal object (ObjNav) the K selected frames still *show*. Per-frame cue
  visibility is scored by a FROZEN Qwen3-VL (zero-shot), sampler-independent.
* **recent_resolution** (CONTROL / recency axis): how many selected frames fall
  in the last few metres of travelled arc -- fine local context for the next move.
* **spatial_gap_m**: largest XY pose gap (m) between consecutive selected frames.
* **distinct_frac**: fraction of the K frames that are non-redundant.

**Tier-2** (``--tier2``, de-biased tiebreaker): a NEUTRAL frozen VLM (the stock
Qwen3-VL-2B-Instruct backbone -- NOT the navigation checkpoint, so it never
trained on ANY sampler) decodes the next-move at an interior step from a dense
view vs each strategy's K frames. ``agree_dense`` = does the compression
reproduce the dense-view decision (sufficiency); ``agree_gt`` = does it recover
the GT next move (correctness). A neutral oracle removes the training-distribution
bias the real policy would have (it trained on arc, never on visual).

All inputs are GT data (poses, frames, instruction) + a frozen scorer, so no
training is involved. ``--no-vlm`` gives the geometry/control axes only (CPU, fast).

Usage::

    uv run python tools/data/analyze_history_sampling_recall.py \
        --dataset datasets/upload/ovon-habitat-lerobot-dataset --task-type objnav \
        --num-episodes 50 --output-json outputs/data/analysis/history_sampling/hist_all_objnav.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from enactive.core.common.understander_sampling import sample_understander_indices  # noqa: E402
from enactive.data.trajectory.sharded.episode_loader import LeRobotEpisodeLoader  # noqa: E402
from enactive.runtime.inference.navigation.visual_diverse_history import VisualDiverseHistoryPool  # noqa: E402

VIDEO_KEY = "video.front"
STATE_KEY = "observation.state"

# --------------------------------------------------------------------------- #
# Strategy registry: every training understander_sampling choice + visual.     #
# Params are representative midpoints of the training k/gamma/stride ranges.    #
# Each entry is a config dict for sample_understander_indices, except the       #
# online visual_diverse sentinel. Training weight shown for context.            #
# --------------------------------------------------------------------------- #
VISUAL_SENTINEL = "__visual_diverse__"
BLEND_SENTINEL = "__blend_arc__"
EQFAR_SENTINEL = "__arc_eqfar__"
STRATEGIES: dict[str, dict] = {
    "arc_ebbinghaus":   {"mode": "arc_ebbinghaus", "k": 2.5, "include_start": True, "include_current": True},
    "frame_ebbinghaus": {"mode": "frame_ebbinghaus", "k": 2.5, "include_start": True, "include_current": True},
    "temporal_decay":   {"mode": "temporal_decay", "gamma": 0.11, "include_start": False, "include_current": True},
    "latest":           {"mode": "latest", "include_start": False, "include_current": True},
    "replan_sparse":    {"mode": "replan_sparse", "stride": 6, "include_start": False, "include_current": True},
    "random_global":    {"mode": "random_global", "include_start": True, "include_current": True},
    "visual_diverse":   {"mode": VISUAL_SENTINEL},
    # candidate "perfect compromise": arc<->equal-spacing arc-length interpolation
    # (pose-only, deterministic, causal => offline-trainable). alpha=1 -> arc,
    # alpha=0 -> equal-spacing (replan-like). Tuned to keep arc's recency while
    # taking replan's route coverage.
    "blend_arc_a35":    {"mode": BLEND_SENTINEL, "alpha": 0.35, "kk": 2.5},
    "blend_arc_a50":    {"mode": BLEND_SENTINEL, "alpha": 0.50, "kk": 2.5},
    "blend_arc_a65":    {"mode": BLEND_SENTINEL, "alpha": 0.65, "kk": 2.5},
    # "perfect" candidate: keep arc's recent pack (locks recency), equalise only
    # the FAR points (zero recency cost) -> should DOMINATE arc on coverage.
    "arc_eqfar":        {"mode": EQFAR_SENTINEL, "recent_m": 3.0, "k": 2.5},
}
TRAIN_WEIGHT = {
    "arc_ebbinghaus": 0.40, "frame_ebbinghaus": 0.15, "temporal_decay": 0.15,
    "latest": 0.10, "replan_sparse": 0.10, "random_global": 0.10, "visual_diverse": 0.0,
    "blend_arc_a35": 0.0, "blend_arc_a50": 0.0, "blend_arc_a65": 0.0, "arc_eqfar": 0.0,
}


# --------------------------------------------------------------------------- #
# Pose helpers                                                                 #
# --------------------------------------------------------------------------- #
def _states_to_xyzyaw(state7: np.ndarray) -> np.ndarray:
    """(T,7) xyz + quat(xyzw) -> (T,4) [x, y, z, yaw_deg]."""
    xyz = state7[:, :3]
    q = state7[:, 3:7]
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    yaw = np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    return np.concatenate([xyz, yaw[:, None]], axis=1).astype(np.float64)


# --------------------------------------------------------------------------- #
# Samplers under test (all restricted to past frames [0, current])             #
# --------------------------------------------------------------------------- #
def select_visual(frames: list[np.ndarray], current: int, k: int) -> np.ndarray:
    pool = VisualDiverseHistoryPool()
    pool.configure(similarity_threshold=0.94, feature_size=32, max_entries=512)
    for i in range(current + 1):
        pool.update(frames[i], frame_index=i)
    return pool.select_indices(
        num_frames=k, current_index=current, include_current=True, include_start=False,
    ).astype(int)


def select_blend_arc(states4: np.ndarray, current: int, k: int,
                     alpha: float = 0.5, kk: float = 2.5) -> np.ndarray:
    """Arc-length interpolation between Ebbinghaus (recency) and equal spacing
    (coverage). Pose-only, deterministic, strictly causal (past [0, current]).

    u_j = (1-alpha)*p_j + alpha*(1-(1-p_j)^kk), p_j = j/(K-1); target arc = u_j*L,
    snapped to the nearest real frame. alpha->1 == arc_ebbinghaus, alpha->0 ==
    equal-spacing. Always anchors 0 and current; back-fills from most-recent
    unused frames if snapping collides."""
    if current + 1 <= k:
        return np.arange(current + 1, dtype=int)
    xy = states4[:current + 1, :2]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    L = float(s[-1])
    if L <= 0:
        return np.unique(np.linspace(0, current, k).round().astype(int))
    p = np.linspace(0.0, 1.0, k)
    u = (1.0 - alpha) * p + alpha * (1.0 - (1.0 - p) ** kk)
    targets = u * L
    sel: list[int] = []
    for t in targets:
        ii = int(np.searchsorted(s, t))
        cand = [c for c in (ii - 1, ii) if 0 <= c <= current]
        sel.append(min(cand, key=lambda c: abs(s[c] - t)))
    sel_set = set(sel)
    sel_set.add(0)
    sel_set.add(current)
    # back-fill toward K with the most-recent unused frames (favours recency)
    if len(sel_set) < k:
        for c in range(current, -1, -1):
            if len(sel_set) >= k:
                break
            sel_set.add(c)
    return np.array(sorted(sel_set), dtype=int)


def select_arc_eqfar(states4: np.ndarray, current: int, k: int,
                     recent_m: float = 3.0, arc_k: float = 2.5) -> np.ndarray:
    """Keep arc_ebbinghaus's frames inside the recent window (preserves recency
    exactly), and re-place the remaining FAR-region budget at equal arc spacing
    over [0, cutoff] (minimises the far max-gap at zero recency cost). Pose-only,
    deterministic, causal -> offline-trainable. Designed to DOMINATE arc."""
    if current + 1 <= k:
        return np.arange(current + 1, dtype=int)
    base = sample_understander_indices(
        current_index=current, max_length=states4.shape[0], states=states4,
        config={"mode": "arc_ebbinghaus", "k": arc_k, "include_start": True, "include_current": True},
        num_frames=k,
    ).astype(int)
    xy = states4[:current + 1, :2]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    L = float(s[-1])
    if L <= 0:
        return np.unique(base)
    cutoff = L - recent_m
    recent = [int(i) for i in np.unique(base) if s[min(i, current)] >= cutoff]
    n_far = max(0, k - len(recent))
    far: list[int] = [0]
    if n_far >= 2 and cutoff > 0:
        for t in np.linspace(0.0, cutoff, n_far):
            ii = int(np.searchsorted(s, t))
            cand = [c for c in (ii - 1, ii) if 0 <= c <= current and s[c] <= cutoff + 1e-9]
            if cand:
                far.append(min(cand, key=lambda c: abs(s[c] - t)))
    sel_set = set(recent) | set(far)
    sel_set.add(0)
    sel_set.add(current)
    if len(sel_set) < k:  # back-fill recent (favours recency) if snapping collided
        for c in range(current, -1, -1):
            if len(sel_set) >= k:
                break
            sel_set.add(c)
    return np.array(sorted(sel_set), dtype=int)


def select_indices(name: str, states4: np.ndarray, frames: list[np.ndarray],
                   current: int, k: int, arc_k: float = 2.5, seed: int = 0) -> np.ndarray:
    """Dispatch a named strategy to its selected past-frame indices."""
    cfg = STRATEGIES[name]
    if cfg["mode"] == VISUAL_SENTINEL:
        return select_visual(frames, current, k)
    if cfg["mode"] == BLEND_SENTINEL:
        return select_blend_arc(states4, current, k, alpha=cfg["alpha"], kk=cfg["kk"])
    if cfg["mode"] == EQFAR_SENTINEL:
        return select_arc_eqfar(states4, current, k, recent_m=cfg["recent_m"], arc_k=cfg["k"])
    c = dict(cfg)
    c["seed"] = seed
    if name in ("arc_ebbinghaus", "frame_ebbinghaus"):
        c["k"] = arc_k
    return sample_understander_indices(
        current_index=current, max_length=states4.shape[0], states=states4,
        config=c, num_frames=k,
    ).astype(int)


# --------------------------------------------------------------------------- #
# Metrics                                                                      #
# --------------------------------------------------------------------------- #
def spatial_coverage_gap(states4: np.ndarray, selected: np.ndarray, current: int) -> float:
    """Largest uncovered XY stretch (m) along the WALKED route [0, current].

    The route endpoints 0 and current are anchored before measuring consecutive
    gaps, so a sampler that skips the early route (e.g. `latest`, which clusters
    at the end) is honestly penalised for the long uncovered start span -- not
    rewarded for having tiny gaps among its end-clustered frames. This also
    removes the include_start asymmetry between strategies."""
    sel = list(np.unique(selected))
    if 0 not in sel:
        sel = [0] + sel
    if current not in sel:
        sel = sel + [current]
    xy = states4[np.asarray(sel), :2]
    if xy.shape[0] < 2:
        return float("nan")
    return float(np.max(np.linalg.norm(np.diff(xy, axis=0), axis=1)))


def recent_resolution(states4: np.ndarray, selected: np.ndarray, current: int,
                      recent_m: float = 3.0) -> float:
    """CONTROL axis: how many selected frames fall within the last ``recent_m``
    metres of travelled arc before current."""
    xy = states4[:current + 1, :2]
    if xy.shape[0] < 2:
        return float("nan")
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    cur_s = arc[current] if current < len(arc) else arc[-1]
    sel = np.unique(selected)
    sel = sel[sel <= current]
    return float(np.sum((cur_s - arc[sel]) <= recent_m))


def distinct_fraction(states4: np.ndarray, frames: list[np.ndarray], selected: np.ndarray,
                      pose_eps: float = 0.1, feat_eps: float = 0.03) -> float:
    """Fraction of selected frames distinct from the rest in BOTH pose and appearance."""
    sel = list(np.unique(selected))
    if len(sel) <= 1:
        return 1.0
    feats = {i: _small_feat(frames[i]) for i in sel}
    distinct = 0
    for a in range(len(sel)):
        i = sel[a]
        red = False
        for b in range(len(sel)):
            if a == b:
                continue
            j = sel[b]
            dpose = float(np.linalg.norm(states4[i, :2] - states4[j, :2]))
            dfeat = float(np.linalg.norm(feats[i] - feats[j]))
            if dpose < pose_eps and dfeat < feat_eps:
                red = True
                break
        distinct += 0 if red else 1
    return distinct / len(sel)


def _small_feat(frame: np.ndarray, size: int = 16) -> np.ndarray:
    import cv2
    g = cv2.resize(frame, (size, size)).astype(np.float32) / 255.0
    return g.reshape(-1)


def gt_next_action(states4: np.ndarray, current: int, lookahead: int = 2,
                   turn_deg: float = 20.0, move_m: float = 0.1) -> str:
    """GT discrete next move between current and current+lookahead poses.

    Model convention: +yaw = left (action 2). Returns forward/left/right/stop
    from the actual future pose -- the de-biased *absolute* reference for Tier-2."""
    j = min(current + lookahead, states4.shape[0] - 1)
    if j <= current:
        return "stop"
    dyaw = ((states4[j, 3] - states4[current, 3] + 180.0) % 360.0) - 180.0
    d = states4[j, :2] - states4[current, :2]
    yaw0 = np.radians(states4[current, 3])
    fwd = float(d[0] * np.cos(yaw0) + d[1] * np.sin(yaw0))  # progress along heading
    if abs(dyaw) > turn_deg:
        return "left" if dyaw > 0 else "right"
    if fwd > move_m:
        return "forward"
    return "stop"


# --------------------------------------------------------------------------- #
# Frozen Qwen3-VL landmark/goal scorer                                         #
# --------------------------------------------------------------------------- #
class FrozenVLMScorer:
    def __init__(self, model_path: str, device: str = "cuda"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, trust_remote_code=True
        ).to(device).eval()

    def _ask(self, image: np.ndarray, question: str, max_new_tokens: int = 24) -> str:
        from PIL import Image
        pil = Image.fromarray(image.astype(np.uint8))
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": question}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[pil], return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(gen, skip_special_tokens=True)[0].strip().lower()

    def extract_landmarks(self, instruction: str) -> list[str]:
        """Text-only: pull physical landmarks/objects from a navigation instruction."""
        q = ("Extract the physical places, objects and landmarks mentioned in this "
             "navigation instruction as a short comma-separated list (nouns only, no verbs): "
             f"\"{instruction}\"")
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": q}]}],
            tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=48, do_sample=False)
        ans = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:],
                                          skip_special_tokens=True)[0]
        items = [w.strip().lower() for w in ans.replace("\n", ",").split(",")]
        return [w for w in items if 1 < len(w) <= 30][:6]

    def visible(self, image: np.ndarray, landmarks: list[str]) -> dict[str, int]:
        """One forward: which landmarks are visible in this frame."""
        if not landmarks:
            return {}
        ll = ", ".join(landmarks)
        ans = self._ask(image, f"Which of these are clearly visible in the image: {ll}? "
                               "Reply only with the visible ones, comma-separated, or 'none'.")
        return {lm: int(lm in ans) for lm in landmarks}

    def next_move(self, images: list[np.ndarray], instruction: str) -> str:
        """Tier-2 neutral oracle: greedy next-move decision from a frame strip."""
        from PIL import Image
        pil = [Image.fromarray(f.astype(np.uint8)) for f in images]
        content = [{"type": "image"} for _ in pil]
        content.append({"type": "text", "text":
            f"These are onboard camera views in chronological order while following "
            f"the instruction: \"{instruction}\". Based only on them, what is the single "
            f"best next move? Answer with exactly one word: forward, left, right, or stop."})
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=pil, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=4, do_sample=False)
        ans = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:],
                                          skip_special_tokens=True)[0].strip().lower()
        for kk in ("forward", "left", "right", "stop"):
            if kk in ans:
                return kk
        return "unknown"


# --------------------------------------------------------------------------- #
# Episode loading                                                              #
# --------------------------------------------------------------------------- #
def _parse_instruction(raw: str) -> str:
    """tasks[] entries may be raw text or a JSON string {"task": "..."}."""
    raw = str(raw).strip()
    if raw.startswith("{"):
        try:
            return str(json.loads(raw).get("task", raw)).strip()
        except Exception:
            return raw
    return raw


def _load_instruction_map(dsroot: Path) -> dict[int, str]:
    """episode_index -> instruction text, from meta/episodes.jsonl."""
    m: dict[int, str] = {}
    epj = dsroot / "meta" / "episodes.jsonl"
    if not epj.exists():
        return m
    for line in epj.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        tasks = d.get("tasks") or []
        if tasks:
            m[int(d["episode_index"])] = _parse_instruction(tasks[0])
    return m


def _scene_dataset_roots(root: Path) -> list[Path]:
    """A dataset may be flat (meta/ at root) or split into scene subdirs."""
    if (root / "meta" / "info.json").exists():
        return [root]
    subs = [d for d in sorted(root.iterdir()) if d.is_dir() and (d / "meta" / "info.json").exists()]
    return subs or [root]


def iter_episodes(root: Path, num_episodes: int, max_frames: int, seed: int = 0):
    """Yield (instruction, states4[T,4], frames[list np HxWx3]) for sampled episodes."""
    rng = np.random.default_rng(seed)
    roots = _scene_dataset_roots(root)
    yielded = 0
    for dsroot in roots:
        loader = LeRobotEpisodeLoader(str(dsroot))
        instr_map = _load_instruction_map(dsroot)
        n = loader.num_episodes
        order = rng.permutation(n)
        for ei in order:
            if yielded >= num_episodes:
                return
            T = int(loader.episode_lengths[int(ei)])
            if T < 12:
                continue
            instruction = instr_map.get(int(ei), "")
            if not instruction:
                continue
            ep = loader.load_episode(int(ei))
            if T > max_frames:
                idx = np.unique(np.linspace(0, T - 1, max_frames).round().astype(int))
            else:
                idx = np.arange(T)
            state7 = np.asarray(ep.frames(STATE_KEY, list(idx)), dtype=np.float64)
            states4 = _states_to_xyzyaw(state7)
            frames = [np.asarray(f) for f in ep.frames(VIDEO_KEY, list(idx))]
            frames = [f[..., :3] if f.ndim == 3 and f.shape[-1] >= 3 else f for f in frames]
            yielded += 1
            yield instruction, states4, frames


# --------------------------------------------------------------------------- #
# Driver                                                                       #
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="LeRobot dataset root (flat or scene-split)")
    ap.add_argument("--task-type", choices=["vln", "objnav"], required=True)
    ap.add_argument("--num-episodes", type=int, default=30)
    ap.add_argument("--max-frames", type=int, default=48, help="subsample cap per episode")
    ap.add_argument("--num-history", type=int, default=10, help="K frame budget")
    ap.add_argument("--arc-k", type=float, default=2.5, help="k for arc/frame ebbinghaus")
    ap.add_argument("--objnav-goal", default=None, help="ObjNav goal noun if not in instruction")
    ap.add_argument("--no-vlm", action="store_true", help="geometry-only (skip Qwen3-VL landmark scoring)")
    ap.add_argument("--tier2", action="store_true",
                    help="Tier-2 sufficiency: neutral frozen-VLM next-move decision at an interior step")
    ap.add_argument("--tier2-frac", type=float, default=0.6, help="interior decision point (fraction of T)")
    ap.add_argument("--tier2-dense", type=int, default=16, help="frames in the dense oracle reference")
    ap.add_argument("--vlm-path", default="output/Qwen3-VL-2B-Instruct")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-json", default=None)
    args = ap.parse_args()

    if args.tier2:
        scorer = FrozenVLMScorer(str(PROJECT_ROOT / args.vlm_path), device=args.device)
        return _run_tier2(args, scorer)

    scorer = None
    if not args.no_vlm:
        scorer = FrozenVLMScorer(str(PROJECT_ROOT / args.vlm_path), device=args.device)

    rows: list[dict[str, Any]] = []
    n_done = 0
    for instruction, states4, frames in iter_episodes(
        PROJECT_ROOT / args.dataset, args.num_episodes, args.max_frames, args.seed
    ):
        F = len(frames)
        current = F - 1
        k = int(args.num_history)

        # per-episode VLM visibility matrix (computed ONCE, shared by all strategies)
        exists = None
        n_landmarks = 0
        vis = None
        if scorer is not None:
            if args.task_type == "objnav":
                landmarks = [args.objnav_goal] if args.objnav_goal else scorer.extract_landmarks(instruction)[:1]
            else:
                landmarks = scorer.extract_landmarks(instruction)
            vis = np.zeros((F, len(landmarks)), dtype=int)
            for fi in range(F):
                v = scorer.visible(frames[fi], landmarks)
                for li, lm in enumerate(landmarks):
                    vis[fi, li] = v.get(lm, 0)
            exists = vis.any(axis=0)
            n_landmarks = int(exists.sum())

        metrics: dict[str, dict] = {}
        for name in STRATEGIES:
            sel = np.unique(select_indices(name, states4, frames, current, k, args.arc_k))
            cov = float("nan")
            if scorer is not None and n_landmarks > 0:
                cov = float((vis[sel].any(axis=0) & exists).sum() / n_landmarks)
            metrics[name] = {
                "landmark_coverage": cov,
                "recent_resolution": recent_resolution(states4, sel, current),
                "spatial_gap_m": spatial_coverage_gap(states4, sel, current),
                "distinct_frac": distinct_fraction(states4, frames, sel),
            }

        rows.append({"instruction": instruction[:80], "n_frames": F,
                     "n_landmarks": n_landmarks, "metrics": metrics})
        n_done += 1
        if n_done % 5 == 0:
            print(f"  ...{n_done} episodes", flush=True)

    _report(args, rows, ["landmark_coverage", "recent_resolution", "spatial_gap_m", "distinct_frac"])
    _save(args, rows)
    return 0


def _run_tier2(args, scorer) -> int:
    """Neutral-oracle decision-preservation for ALL strategies at an interior step."""
    rows: list[dict[str, Any]] = []
    n_done = 0
    for instruction, states4, frames in iter_episodes(
        PROJECT_ROOT / args.dataset, args.num_episodes, args.max_frames, args.seed
    ):
        T = len(frames)
        current = max(2, min(int(round(args.tier2_frac * (T - 1))), T - 2))
        k = int(args.num_history)
        dense_idx = np.unique(np.linspace(0, current, min(args.tier2_dense, current + 1)).round().astype(int))
        d_dense = scorer.next_move([frames[i] for i in dense_idx], instruction)
        gt = gt_next_action(states4, current)

        metrics: dict[str, dict] = {}
        decisions: dict[str, str] = {"dense": d_dense, "gt": gt}
        for name in STRATEGIES:
            sel = np.unique(select_indices(name, states4, frames, current, k, args.arc_k))
            d = scorer.next_move([frames[i] for i in sel], instruction)
            decisions[name] = d
            metrics[name] = {"tier2_agree_dense": float(d == d_dense), "tier2_agree_gt": float(d == gt)}

        rows.append({"instruction": instruction[:80], "current": current, "n_frames": T,
                     "decisions": decisions, "metrics": metrics})
        n_done += 1
        if n_done % 5 == 0:
            print(f"  ...{n_done} episodes", flush=True)

    print(f"\n===== {args.task_type.upper()} TIER-2 sufficiency ({len(rows)} ep, K={args.num_history}, "
          f"frac={args.tier2_frac}) =====")
    _report(args, rows, ["tier2_agree_dense", "tier2_agree_gt"])
    _save(args, rows)
    return 0


def _mean(rows, strat, key):
    vals = [r["metrics"][strat][key] for r in rows
            if strat in r["metrics"] and r["metrics"][strat][key] == r["metrics"][strat][key]]
    return float(np.mean(vals)) if vals else float("nan")


def _report(args, rows, keys):
    print(f"\n===== {args.task_type.upper()}  ({len(rows)} episodes, K={args.num_history}) =====")
    hdr = f"{'strategy':18}{'train_w':>8}" + "".join(f"{k:>20}" for k in keys)
    print(hdr)
    print("-" * len(hdr))
    for name in STRATEGIES:
        cells = "".join(f"{_mean(rows, name, k):>20.3f}" for k in keys)
        star = " *" if name == "arc_ebbinghaus" else ("  (0%)" if name == "visual_diverse" else "")
        print(f"{name:18}{TRAIN_WEIGHT[name]:>8.2f}{cells}{star}")


def _save(args, rows):
    if args.output_json:
        outp = PROJECT_ROOT / args.output_json
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps({"args": vars(args), "rows": rows}, indent=2, ensure_ascii=False))
        print(f"\nsaved -> {outp}")


if __name__ == "__main__":
    raise SystemExit(main())

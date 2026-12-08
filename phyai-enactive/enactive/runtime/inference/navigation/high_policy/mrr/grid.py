from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


UNKNOWN = 0
FREE = 1
OCCUPIED = 2


@dataclass
class CandidatePoint:
    candidate_id: str
    xy: tuple[float, float]
    score: float
    reason: str = ""


@dataclass
class LocalGridMap:
    grid: np.ndarray
    origin_xy: tuple[float, float]
    resolution_m: float

    def world_to_grid(self, xy: tuple[float, float] | np.ndarray) -> tuple[int, int]:
        x, y = float(xy[0]), float(xy[1])
        ox, oy = self.origin_xy
        col = int(round((x - ox) / self.resolution_m))
        row = int(round((y - oy) / self.resolution_m))
        return row, col

    def grid_to_world(self, rc: tuple[int, int]) -> tuple[float, float]:
        row, col = int(rc[0]), int(rc[1])
        ox, oy = self.origin_xy
        return ox + col * self.resolution_m, oy + row * self.resolution_m

    def in_bounds(self, rc: tuple[int, int]) -> bool:
        row, col = int(rc[0]), int(rc[1])
        return 0 <= row < self.grid.shape[0] and 0 <= col < self.grid.shape[1]


def build_grid_from_points(
    *,
    agent_xy: tuple[float, float],
    world_points: np.ndarray | None,
    confidence: np.ndarray | None = None,
    resolution_m: float = 0.10,
    radius_m: float = 8.0,
    occupied_height_range: tuple[float, float] | None = None,
    min_confidence: float = 0.5,
    ground_axes: tuple[int, int] = (0, 1),
    height_axis: int = 2,
    raycast_free_space: bool = True,
) -> LocalGridMap:
    size = int(round((2.0 * radius_m) / resolution_m)) + 1
    grid = np.full((size, size), UNKNOWN, dtype=np.uint8)
    origin_xy = (float(agent_xy[0]) - radius_m, float(agent_xy[1]) - radius_m)
    local = LocalGridMap(grid=grid, origin_xy=origin_xy, resolution_m=float(resolution_m))
    center = local.world_to_grid(agent_xy)
    cv2.circle(grid, (center[1], center[0]), max(1, int(0.6 / resolution_m)), int(FREE), thickness=-1)

    if world_points is None or np.asarray(world_points).size == 0:
        return local

    pts = np.asarray(world_points, dtype=np.float32).reshape(-1, 3)
    if confidence is not None:
        conf = np.asarray(confidence, dtype=np.float32).reshape(-1)
        pts = pts[conf >= float(min_confidence)]
    if pts.size == 0:
        return local

    z = pts[:, int(height_axis)]
    if occupied_height_range is None:
        floor_z = float(np.nanpercentile(z, 5))
        occupied_height_range = (floor_z + 0.35, floor_z + 1.80)
    xy = pts[:, [int(ground_axes[0]), int(ground_axes[1])]]
    rows = np.round((xy[:, 1] - origin_xy[1]) / resolution_m).astype(np.int32)
    cols = np.round((xy[:, 0] - origin_xy[0]) / resolution_m).astype(np.int32)
    valid = (rows >= 0) & (rows < size) & (cols >= 0) & (cols < size)
    rows, cols, z, xy = rows[valid], cols[valid], z[valid], xy[valid]

    if raycast_free_space:
        step = max(1, int(round(0.04 / max(float(resolution_m), 1e-6))))
        for idx in range(0, rows.shape[0], step):
            end = (int(rows[idx]), int(cols[idx]))
            if local.in_bounds(end):
                _draw_free_ray(local, center, end, obstacle_margin_m=0.15, thickness_px=2)
        _mark_observed_sector_free(
            local,
            agent_xy=agent_xy,
            xy=xy,
            min_radius_m=0.25,
            angular_resolution_deg=3.0,
        )

    free_mask = z < occupied_height_range[0]
    occ_mask = (z >= occupied_height_range[0]) & (z <= occupied_height_range[1])
    grid[rows[free_mask], cols[free_mask]] = FREE
    if np.any(occ_mask):
        occ_rows = rows[occ_mask]
        occ_cols = cols[occ_mask]
        keep_free = grid[occ_rows, occ_cols] == FREE
        grid[occ_rows[~keep_free], occ_cols[~keep_free]] = OCCUPIED

    occ = (grid == OCCUPIED).astype(np.uint8)
    if occ.any():
        kernel = np.ones((3, 3), dtype=np.uint8)
        inflated = cv2.dilate(occ, kernel, iterations=1).astype(bool)
        free_now = grid == FREE
        grid[inflated & ~free_now] = OCCUPIED
        grid[center] = FREE

    return local


def _mark_observed_sector_free(
    local: LocalGridMap,
    *,
    agent_xy: tuple[float, float],
    xy: np.ndarray,
    min_radius_m: float,
    angular_resolution_deg: float,
) -> None:
    pts = np.asarray(xy, dtype=np.float32).reshape(-1, 2)
    if pts.size == 0:
        return
    rel = pts - np.asarray(agent_xy, dtype=np.float32)[None, :]
    radius = np.linalg.norm(rel, axis=1)
    valid = np.isfinite(rel).all(axis=1) & (radius >= float(min_radius_m))
    if not np.any(valid):
        return
    rel = rel[valid]
    radius = radius[valid]
    angles = np.degrees(np.arctan2(rel[:, 1], rel[:, 0]))
    bin_size = max(1.0, float(angular_resolution_deg))
    bins = np.round(angles / bin_size).astype(np.int32)
    for bin_id in sorted(set(bins.tolist())):
        idx = np.where(bins == bin_id)[0]
        if idx.size == 0:
            continue
        max_radius = float(np.nanpercentile(radius[idx], 90))
        angle = np.deg2rad(float(bin_id) * bin_size)
        end = (
            float(agent_xy[0]) + max_radius * float(np.cos(angle)),
            float(agent_xy[1]) + max_radius * float(np.sin(angle)),
        )
        end_rc = local.world_to_grid(end)
        if local.in_bounds(end_rc):
            _draw_free_ray(local, local.world_to_grid(agent_xy), end_rc, obstacle_margin_m=0.10, thickness_px=2)


def build_grid_from_depth(
    *,
    agent_xy: tuple[float, float] = (0.0, 0.0),
    depth: np.ndarray | None,
    yaw_deg: float = 0.0,
    hfov_deg: float = 79.0,
    min_depth_m: float = 0.2,
    max_depth_m: float = 8.0,
    resolution_m: float = 0.10,
    radius_m: float = 8.0,
    stride_px: int = 4,
    obstacle_margin_m: float = 0.25,
) -> LocalGridMap:
    """Build a local occupancy grid from Habitat depth.

    Coordinates follow the Enactive/Habitat local convention used by trajectory
    chunks: +x is forward, +y is left-lateral, yaw rotates this local frame
    into episode GPS coordinates.
    """
    size = int(round((2.0 * radius_m) / resolution_m)) + 1
    grid = np.full((size, size), UNKNOWN, dtype=np.uint8)
    origin_xy = (float(agent_xy[0]) - radius_m, float(agent_xy[1]) - radius_m)
    local = LocalGridMap(grid=grid, origin_xy=origin_xy, resolution_m=float(resolution_m))
    center = local.world_to_grid(agent_xy)
    cv2.circle(grid, (center[1], center[0]), max(1, int(0.4 / resolution_m)), int(FREE), thickness=-1)

    if depth is None:
        return local
    dep = np.asarray(depth, dtype=np.float32)
    if dep.ndim == 3:
        dep = dep[..., 0]
    if dep.ndim != 2 or dep.size == 0:
        return local
    dep = np.nan_to_num(dep, nan=0.0, posinf=0.0, neginf=0.0)
    if float(np.nanmax(dep)) <= 1.05:
        dep = dep * float(max_depth_m)

    h, w = dep.shape
    stride = max(1, int(stride_px))
    cols_i = np.arange(0, w, stride, dtype=np.int32)
    cols = cols_i.astype(np.float32)
    rows = np.arange(0, h, stride, dtype=np.int32)
    if cols_i.size == 0 or rows.size == 0:
        return local
    sampled = dep[rows[:, None], cols_i[None, :]]
    valid = (sampled >= float(min_depth_m)) & (sampled <= float(max_depth_m))
    if not np.any(valid):
        return local

    angle_per_col = (cols - (w - 1) / 2.0) / max(1.0, (w - 1) / 2.0) * np.deg2rad(float(hfov_deg) / 2.0)
    # Camera convention: positive image x is right. Enactive local +y is left.
    local_x = sampled * np.cos(angle_per_col[None, :])
    local_y = -sampled * np.sin(angle_per_col[None, :])

    yaw = np.deg2rad(float(yaw_deg))
    cos_y, sin_y = float(np.cos(yaw)), float(np.sin(yaw))
    world_x = float(agent_xy[0]) + local_x * cos_y - local_y * sin_y
    world_y = float(agent_xy[1]) + local_x * sin_y + local_y * cos_y

    valid_rows, valid_cols = np.where(valid)
    for rr, cc in zip(valid_rows.tolist(), valid_cols.tolist(), strict=False):
        end_xy = (float(world_x[rr, cc]), float(world_y[rr, cc]))
        end_rc = local.world_to_grid(end_xy)
        if not local.in_bounds(end_rc):
            continue
        # Ray trace free cells until just before the measured surface.
        _draw_free_ray(local, center, end_rc, obstacle_margin_m=obstacle_margin_m)
        if sampled[rr, cc] < float(max_depth_m) * 0.98:
            grid[end_rc] = OCCUPIED

    occ = (grid == OCCUPIED).astype(np.uint8)
    if occ.any():
        inflated = cv2.dilate(occ, np.ones((3, 3), dtype=np.uint8), iterations=1).astype(bool)
        grid[inflated] = OCCUPIED
        grid[center] = FREE
    return local


def _draw_free_ray(
    local: LocalGridMap,
    start_rc: tuple[int, int],
    end_rc: tuple[int, int],
    *,
    obstacle_margin_m: float,
    thickness_px: int = 1,
) -> None:
    r0, c0 = int(start_rc[0]), int(start_rc[1])
    r1, c1 = int(end_rc[0]), int(end_rc[1])
    steps = max(abs(r1 - r0), abs(c1 - c0))
    if steps <= 0:
        return
    margin_steps = max(1, int(round(float(obstacle_margin_m) / local.resolution_m)))
    free_steps = max(1, steps - margin_steps)
    for idx in range(free_steps):
        t = idx / max(1, steps)
        row = int(round(r0 + (r1 - r0) * t))
        col = int(round(c0 + (c1 - c0) * t))
        if local.in_bounds((row, col)) and local.grid[row, col] != OCCUPIED:
            if thickness_px <= 1:
                local.grid[row, col] = FREE
            else:
                cv2.circle(
                    local.grid,
                    (col, row),
                    int(thickness_px),
                    int(FREE),
                    thickness=-1,
                )


def extract_frontier_candidates(
    local: LocalGridMap,
    *,
    agent_xy: tuple[float, float],
    max_candidates: int = 5,
    min_distance_m: float = 0.8,
    max_distance_m: float = 6.0,
) -> list[CandidatePoint]:
    """Extract MRR frontier goals from free/unknown boundaries.

    A frontier is a reachable free cell adjacent to unknown space. Candidates
    are component centroids projected back to reachable free cells, then kept
    only if A* can reach them. This avoids the earlier sector heuristic, which
    could emit arbitrary directional points that were not actual frontiers.
    """
    grid = local.grid
    free = _reachable_free_mask(local=local, agent_xy=agent_xy)
    unknown = grid == UNKNOWN
    if not free.any() or not unknown.any():
        return []

    kernel = np.ones((3, 3), dtype=np.uint8)
    # Frontier cells in VLFM-style maps are unknown boundary cells adjacent to
    # reachable free space.  The goal itself is then projected back to the
    # nearest reachable free cell so A* remains defined on traversable space.
    free_near = cv2.dilate(free.astype(np.uint8), kernel, iterations=1).astype(bool)
    frontier = unknown & free_near
    labels, comps, stats, centroids = cv2.connectedComponentsWithStats(frontier.astype(np.uint8), connectivity=8)
    candidates: list[CandidatePoint] = []
    for label in range(1, labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < 3:
            continue
        ys, xs = np.where(comps == label)
        candidate = _frontier_component_candidate(
            local=local,
            agent_xy=agent_xy,
            reachable_free=free,
            rows=ys,
            cols=xs,
            centroid_rc=(float(centroids[label][1]), float(centroids[label][0])),
            area=area,
            min_distance_m=min_distance_m,
            max_distance_m=max_distance_m,
        )
        if candidate is not None:
            candidates.append(candidate)

    candidates.sort(key=lambda item: item.score, reverse=True)
    out = candidates[:max_candidates]
    for idx, candidate in enumerate(out, start=1):
        candidate.candidate_id = f"F{idx}"
    return out


def _frontier_component_candidate(
    *,
    local: LocalGridMap,
    agent_xy: tuple[float, float],
    reachable_free: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    centroid_rc: tuple[float, float],
    area: int,
    min_distance_m: float,
    max_distance_m: float,
) -> CandidatePoint | None:
    points = np.asarray(
        [local.grid_to_world((int(r), int(c))) for r, c in zip(rows, cols, strict=False)],
        dtype=np.float32,
    )
    if points.size == 0:
        return None
    rel = points - np.asarray(agent_xy, dtype=np.float32)[None, :]
    dists = np.linalg.norm(rel, axis=1)
    valid = (dists >= float(min_distance_m)) & (dists <= float(max_distance_m)) & np.isfinite(dists)
    if not np.any(valid):
        return None
    centroid = np.asarray([centroid_rc[1], centroid_rc[0]], dtype=np.float32)
    rc_points = np.stack([rows.astype(np.float32), cols.astype(np.float32)], axis=1)[valid]
    frontier_pick = int(np.argmin(np.linalg.norm(rc_points - centroid[None, :], axis=1)))
    frontier_rc = (int(rows[valid][frontier_pick]), int(cols[valid][frontier_pick]))
    goal_rc = _nearest_reachable_free_rc(reachable_free, frontier_rc)
    if goal_rc is None:
        return None
    wx, wy = local.grid_to_world(goal_rc)
    dist = float(np.linalg.norm(np.asarray([wx, wy], dtype=np.float32) - np.asarray(agent_xy, dtype=np.float32)))
    if dist < float(min_distance_m) or dist > float(max_distance_m):
        return None
    score = float(area) / max(dist, 0.25) + 0.25 * dist
    return CandidatePoint(
        candidate_id="F?",
        xy=(wx, wy),
        score=score,
        reason=f"frontier component area={area} dist={dist:.2f}m centroid_score={score:.3f}",
    )


def _nearest_reachable_free_rc(reachable_free: np.ndarray, rc: tuple[int, int], *, max_radius_px: int = 6) -> tuple[int, int] | None:
    row, col = int(rc[0]), int(rc[1])
    for radius in range(1, max(1, int(max_radius_px)) + 1):
        r0 = max(0, row - radius)
        r1 = min(reachable_free.shape[0], row + radius + 1)
        c0 = max(0, col - radius)
        c1 = min(reachable_free.shape[1], col + radius + 1)
        patch = reachable_free[r0:r1, c0:c1]
        ys, xs = np.where(patch)
        if ys.size == 0:
            continue
        coords = np.stack([ys + r0, xs + c0], axis=1)
        pick = int(np.argmin(np.linalg.norm(coords - np.asarray([row, col])[None, :], axis=1)))
        return int(coords[pick, 0]), int(coords[pick, 1])
    return None


def _reachable_free_mask(*, local: LocalGridMap, agent_xy: tuple[float, float]) -> np.ndarray:
    free = local.grid == FREE
    start = local.world_to_grid(agent_xy)
    if not local.in_bounds(start):
        return free
    seed = np.zeros_like(local.grid, dtype=np.uint8)
    seed[start] = 1
    labels, comps = cv2.connectedComponents(free.astype(np.uint8), connectivity=8)
    if labels <= 1:
        return free
    label = comps[start]
    if label == 0:
        return free
    return comps == label


def fallback_candidates(
    *,
    agent_xy: tuple[float, float],
    max_candidates: int = 3,
    yaw_deg: float = 0.0,
    distances: tuple[float, ...] = (2.5, 2.5, 2.5),
) -> list[CandidatePoint]:
    # Enactive state convention: x forward-ish, y lateral-ish in the current world frame.
    yaw = np.deg2rad(float(yaw_deg))
    forward = np.array([np.cos(yaw), np.sin(yaw)], dtype=np.float32)
    left = np.array([-np.sin(yaw), np.cos(yaw)], dtype=np.float32)
    dirs = [forward, forward + 0.6 * left, forward - 0.6 * left]
    names = ["ahead", "left-ahead", "right-ahead"]
    out: list[CandidatePoint] = []
    base = np.asarray(agent_xy, dtype=np.float32)
    for idx, direction in enumerate(dirs[:max_candidates]):
        norm = max(float(np.linalg.norm(direction)), 1e-6)
        xy = base + direction / norm * float(distances[min(idx, len(distances) - 1)])
        out.append(
            CandidatePoint(
                candidate_id=f"F{idx + 1}",
                xy=(float(xy[0]), float(xy[1])),
                score=float(max_candidates - idx),
                reason=f"fallback {names[idx]} candidate",
            )
        )
    return out

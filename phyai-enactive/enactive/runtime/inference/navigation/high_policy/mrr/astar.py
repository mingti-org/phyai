from __future__ import annotations

import heapq

import numpy as np

from enactive.runtime.inference.navigation.high_policy.mrr.grid import FREE, LocalGridMap


def astar_path(local: LocalGridMap, start_xy, goal_xy, *, max_expansions: int = 5000) -> list[tuple[float, float]]:
    start = local.world_to_grid(start_xy)
    goal = local.world_to_grid(goal_xy)
    if not local.in_bounds(start) or not local.in_bounds(goal):
        return []
    if local.grid[start] != FREE:
        local.grid[start] = FREE
    if local.grid[goal] != FREE:
        local.grid[goal] = FREE

    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

    def h(rc):
        return float(np.hypot(rc[0] - goal[0], rc[1] - goal[1]))

    frontier = [(h(start), 0.0, start)]
    came_from = {start: None}
    cost_so_far = {start: 0.0}
    expansions = 0
    while frontier and expansions < max_expansions:
        _, cost, current = heapq.heappop(frontier)
        expansions += 1
        if current == goal:
            break
        for dr, dc in neighbors:
            nxt = (current[0] + dr, current[1] + dc)
            if not local.in_bounds(nxt) or local.grid[nxt] != FREE:
                continue
            step = float(np.hypot(dr, dc))
            new_cost = cost + step
            if nxt not in cost_so_far or new_cost < cost_so_far[nxt]:
                cost_so_far[nxt] = new_cost
                heapq.heappush(frontier, (new_cost + h(nxt), new_cost, nxt))
                came_from[nxt] = current

    if goal not in came_from:
        return [tuple(map(float, start_xy)), tuple(map(float, goal_xy))]

    cells = []
    cur = goal
    while cur is not None:
        cells.append(cur)
        cur = came_from[cur]
    cells.reverse()
    return [local.grid_to_world(cell) for cell in cells]

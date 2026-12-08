"""Post-episode ground-truth checks using public RobotAdapter evaluation APIs (L6)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from src.kinematics.clearance import grasp_from_reading


@dataclass
class CheckResult:
    passed: bool
    detail: str
    measured: Optional[float] = None

    def __post_init__(self) -> None:
        self.passed = bool(self.passed)
        if self.measured is not None:
            self.measured = float(self.measured)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "detail": self.detail,
            "measured": None if self.measured is None else round(self.measured, 4),
        }


def _in_base(adapter: Any, world: Any) -> np.ndarray:
    arr = np.asarray(world, dtype=float)
    return adapter.base_from_world(arr) if hasattr(adapter, "base_from_world") else arr


def _sim_handles(adapter: Any):
    if hasattr(adapter, "query_eval_predicate"):
        return adapter.query_eval_predicate("sim_model"), adapter.query_eval_predicate(
            "sim_data"
        )
    raise RuntimeError(
        "Adapter does not expose query_eval_predicate for MuJoCo body checks"
    )


def body_position(adapter: Any, name: str) -> np.ndarray:
    model, data = _sim_handles(adapter)
    return _in_base(adapter, data.body_xpos[model.body_name2id(name)])


def site_position(adapter: Any, name: str) -> np.ndarray:
    model, data = _sim_handles(adapter)
    return _in_base(adapter, data.site_xpos[model.site_name2id(name)])


def tool_position(adapter: Any) -> np.ndarray:
    snap = adapter.observe_hardware(cameras=())
    pose = snap.arm_poses.get(snap.active_arm)
    if pose is None:
        raise RuntimeError(f"No pose reported for active arm {snap.active_arm!r}")
    return np.asarray(pose.position_m, dtype=float)


def gripper_reading(adapter: Any):
    snap = adapter.observe_hardware(cameras=())
    return snap.grippers.get(snap.active_arm)


def gripper_opening_m(adapter: Any) -> Optional[float]:
    reading = gripper_reading(adapter)
    return None if reading is None else reading.opening_m


def moved_axis(
    adapter: Any,
    start: Dict[str, Any],
    axis: str = "z",
    at_least_mm: Optional[float] = None,
    at_most_mm: Optional[float] = None,
) -> CheckResult:
    index = "xyz".index(axis)
    moved = (
        float(tool_position(adapter)[index]) - float(start["tool"][index])
    ) * 1000.0
    if at_least_mm is None and at_most_mm is None:
        at_least_mm = 80.0
    ok = True
    wanted = []
    if at_least_mm is not None:
        ok = ok and moved >= at_least_mm
        wanted.append(f"at least {at_least_mm:+.0f}")
    if at_most_mm is not None:
        ok = ok and moved <= at_most_mm
        wanted.append(f"at most {at_most_mm:+.0f}")
    return CheckResult(
        ok, f"moved {moved:+.0f} mm along {axis}, wanted {' and '.join(wanted)}", moved
    )


def above_object(
    adapter: Any, start: Dict[str, Any], body: str = "", within_mm: float = 70.0
) -> CheckResult:
    tool, target = tool_position(adapter), body_position(adapter, body)
    gap = float(np.linalg.norm(tool[:2] - target[:2])) * 1000.0
    return CheckResult(
        gap <= within_mm,
        f"{gap:.0f} mm from {body} horizontally, wanted <= {within_mm:.0f}",
        gap,
    )


def above_site(
    adapter: Any, start: Dict[str, Any], site: str = "", within_mm: float = 80.0
) -> CheckResult:
    tool, target = tool_position(adapter), site_position(adapter, site)
    gap = float(np.linalg.norm(tool[:2] - target[:2])) * 1000.0
    return CheckResult(
        gap <= within_mm,
        f"{gap:.0f} mm from {site} horizontally, wanted <= {within_mm:.0f}",
        gap,
    )


def height_between(
    adapter: Any, start: Dict[str, Any], low_m: float = 0.0, high_m: float = 1.0
) -> CheckResult:
    z = float(tool_position(adapter)[2])
    return CheckResult(
        low_m <= z <= high_m,
        f"tool at z={z:.3f} m, wanted [{low_m:.2f}, {high_m:.2f}]",
        z,
    )


def _jaws(adapter: Any, bound_mm: float, at_least: bool) -> CheckResult:
    opening = gripper_opening_m(adapter)
    if opening is None:
        return CheckResult(False, "gripper reports no opening")
    mm = opening * 1000.0
    ok = mm >= bound_mm if at_least else mm <= bound_mm
    rel = "at least" if at_least else "at most"
    return CheckResult(ok, f"jaws {mm:.1f} mm apart, wanted {rel} {bound_mm:.0f}", mm)


def gripper_open(
    adapter: Any, start: Dict[str, Any], at_least_mm: float = 60.0
) -> CheckResult:
    return _jaws(adapter, at_least_mm, at_least=True)


def gripper_closed(
    adapter: Any, start: Dict[str, Any], at_most_mm: float = 10.0
) -> CheckResult:
    return _jaws(adapter, at_most_mm, at_least=False)


def _near(adapter: Any, target: np.ndarray, name: str, within_mm: float) -> CheckResult:
    gap = float(np.linalg.norm(tool_position(adapter) - target)) * 1000.0
    return CheckResult(
        gap <= within_mm,
        f"{gap:.0f} mm from {name} in 3D, wanted <= {within_mm:.0f}",
        gap,
    )


def near_object(
    adapter: Any, start: Dict[str, Any], body: str = "", within_mm: float = 90.0
) -> CheckResult:
    return _near(adapter, body_position(adapter, body), body, within_mm)


def near_site(
    adapter: Any, start: Dict[str, Any], site: str = "", within_mm: float = 140.0
) -> CheckResult:
    return _near(adapter, site_position(adapter, site), site, within_mm)


def gripper_closed_or_holding(
    adapter: Any, start: Dict[str, Any], at_most_mm: float = 60.0
) -> CheckResult:
    reading = gripper_reading(adapter)
    if reading is None:
        return CheckResult(False, "no gripper reading")
    state = grasp_from_reading(reading)
    if reading.opening_m is None:
        return CheckResult(
            bool(state.holding), f"no width reading; holding={state.holding}"
        )
    mm = reading.opening_m * 1000.0
    return CheckResult(
        bool(state.holding) or mm <= at_most_mm,
        f"jaws {mm:.1f} mm, holding={state.holding}",
        mm,
    )


def holding_object(adapter: Any, start: Dict[str, Any]) -> CheckResult:
    reading = gripper_reading(adapter)
    if reading is None:
        return CheckResult(False, "no gripper reading")
    state = grasp_from_reading(reading)
    mm = None if reading.opening_m is None else reading.opening_m * 1000.0
    return CheckResult(
        state.holding is True, f"holding={state.holding} ({state.reason})", mm
    )


def object_lifted(
    adapter: Any,
    start: Dict[str, Any],
    body: str = "",
    at_least_mm: float = 60.0,
    still_held: bool = True,
) -> CheckResult:
    now = float(body_position(adapter, body)[2]) * 1000.0
    then = (start.get("objects") or {}).get(body)
    if then is None:
        return CheckResult(False, f"no start height recorded for {body}")
    rise = now - float(np.asarray(then)[2]) * 1000.0
    reading = gripper_reading(adapter)
    held = False if reading is None else bool(grasp_from_reading(reading).holding)
    passed = rise >= at_least_mm and (held or not still_held)
    return CheckResult(
        passed,
        f"{body} rose {rise:.0f} mm (wanted {at_least_mm:.0f}); holding={held}",
        rise,
    )


def body_extents(adapter: Any, name: str):
    model, data = _sim_handles(adapter)
    ids = [model.body_name2id(name)]
    grew = True
    while grew:
        grew = False
        for b in range(model.nbody):
            if model.body_parentid[b] in ids and b not in ids:
                ids.append(b)
                grew = True
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for g in range(model.ngeom):
        if model.geom_bodyid[g] not in ids:
            continue
        pos = data.geom_xpos[g]
        rot = data.geom_xmat[g].reshape(3, 3)
        if model.geom_type[g] == 7:
            mesh = model.geom_dataid[g]
            first, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            verts = model.mesh_vert[first : first + count] @ rot.T + pos
        else:
            size = model.geom_size[g]
            verts = (
                np.array(
                    [
                        [sx, sy, sz]
                        for sx in (-size[0], size[0])
                        for sy in (-size[1], size[1])
                        for sz in (-size[2], size[2])
                    ]
                )
                @ rot.T
                + pos
            )
        lo, hi = np.minimum(lo, verts.min(0)), np.maximum(hi, verts.max(0))
    return lo, hi


def task_success(adapter: Any, start: Dict[str, Any]) -> CheckResult:
    """Read post-episode evaluation via canonical RobotAdapter.collect_evaluation()."""
    report = adapter.collect_evaluation()
    if report.available:
        passed = bool(report.passed)
        detail = report.status or ("SUCCESS" if passed else "not done")
        return CheckResult(passed, detail, report.score)
    if hasattr(adapter, "query_eval_predicate"):
        done = bool(adapter.query_eval_predicate("check_success"))
        return CheckResult(done, f"task predicate={'SUCCESS' if done else 'not done'}")
    return CheckResult(False, "evaluation report unavailable")


CHECKS = {
    "moved_axis": moved_axis,
    "above_object": above_object,
    "height_between": height_between,
    "gripper_open": gripper_open,
    "gripper_closed": gripper_closed,
    "above_site": above_site,
    "near_object": near_object,
    "near_site": near_site,
    "gripper_closed_or_holding": gripper_closed_or_holding,
    "holding_object": holding_object,
    "task_success": task_success,
    "object_lifted": object_lifted,
}


def run_check(spec: Dict[str, Any], adapter: Any, start: Dict[str, Any]) -> CheckResult:
    arguments = {k: v for k, v in spec.items() if k != "fn"}
    function = CHECKS.get(spec.get("fn"))
    if function is None:
        return CheckResult(False, f"no check named {spec.get('fn')!r}")
    return function(adapter, start, **arguments)

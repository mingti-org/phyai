from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest


TOOL_PATH = Path(__file__).resolve().parents[1] / "eval" / "analyze_closed_loop_failure_timeline.py"
SPEC = importlib.util.spec_from_file_location("closed_loop_failure_timeline", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_projection_progress_and_distance() -> None:
    reference = MODULE.build_reference_path([[0, 0, 0], [100, 0, 0], [100, 100, 0]])

    first = MODULE.project_to_reference(reference, [0.4, 0.2])
    assert first.distance_m == pytest.approx(0.2)
    assert first.progress_m == pytest.approx(0.4)

    constrained = MODULE.project_to_reference(reference, [0.4, 0.2], min_progress_m=1.2)
    assert constrained.progress_m >= 1.2
    assert constrained.point_xy_m == pytest.approx(np.asarray([1.0, 0.2]))


@pytest.mark.parametrize(
    ("yaw_deg", "body_xy", "world_delta_xy"),
    [
        (0.0, [2.0, 1.0], [2.0, -1.0]),
        (90.0, [2.0, 1.0], [1.0, 2.0]),
        (-90.0, [2.0, 1.0], [-1.0, -2.0]),
        (180.0, [2.0, 1.0], [-2.0, 1.0]),
    ],
)
def test_ue_world_body_left_sign_and_roundtrip(
    yaw_deg: float,
    body_xy: list[float],
    world_delta_xy: list[float],
) -> None:
    # UE world +Y is right. Canonical body +Y is left, i.e. -AgentRight.
    body = MODULE.world_delta_to_body(world_delta_xy, yaw_deg)
    assert body == pytest.approx(np.asarray(body_xy))
    origin = np.asarray([10.0, 20.0])
    world = MODULE.body_point_to_world(body, origin, yaw_deg)
    assert world == pytest.approx(origin + np.asarray(world_delta_xy))


def test_first_sustained_index_points_to_first_bad_observation() -> None:
    # If observations t=3 and t=4 are both off path, onset is t=3.  The action
    # selected for causal replay must therefore be t=2, which is handled by the
    # GPU manifest builder rather than shifting the metric itself.
    assert MODULE.first_sustained_index([0.1, 0.4, 0.9, 1.1, 1.4], 1.0, 2) == 3
    assert MODULE.first_sustained_index([0.1, 1.2, 0.8, 1.3], 1.0, 2) is None


def test_lateral_direction_uses_deadband() -> None:
    assert MODULE.lateral_direction(0.2, 0.1) == "left"
    assert MODULE.lateral_direction(-0.2, 0.1) == "right"
    assert MODULE.lateral_direction(0.05, 0.1) == "center"


def test_attention_relation_includes_actual_executed_direction() -> None:
    rows = [
        {
            "oracle_direction": "left",
            "h8_direction": "right",
            "h16_direction": "right",
            "actual_direction": "left",
            "attention": {
                "side_views_lower": {"max_winner": "left", "mean_winner": "left"},
                "front_halves_lower": {"max_winner": "left", "mean_winner": "left"},
                "combined_front_side_lower": {"max_winner": "left", "mean_winner": "left"},
            },
        }
    ]

    relation = MODULE._relation_summary(rows)["pairwise"]

    actual = relation["combined_front_side_lower.max_vs_actual_direction"]
    assert actual == {
        "same": 1,
        "opposite": 0,
        "other": 0,
        "comparable": 1,
        "same_percent": 100.0,
    }


def test_persistent_collision_signature_uses_public_termination_kind() -> None:
    result = {"success_3m": False, "termination_kind": "collision", "termination_reason": "persistent_collision"}
    assert MODULE._episode_signature(result, [], None) == "persistent_collision"

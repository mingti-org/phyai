"""Focused contracts for the simulator-neutral external DAgger wire."""

from __future__ import annotations

from pathlib import Path

import pytest

from enactive.runtime.inference.navigation.dagger_wire import (
    DaggerWireError,
    active_dagger_context,
    build_dagger_execution,
    enforce_dagger_response_boundary,
    materialize_dagger_metrics,
    validate_dagger_context,
    validate_dagger_execution,
)


DIGEST = "a" * 64
OTHER_DIGEST = "b" * 64


def _context(
    *,
    digest: str = DIGEST,
    reference_id: str = "reference-1",
) -> dict[str, object]:
    return {
        "schema": "canonical_dagger_context",
        "schema_version": 1,
        "mode": "external",
        "config_sha256": digest,
        "reference_id": reference_id,
    }


def test_reset_establishes_immutable_reference_and_goal() -> None:
    cache: dict[str, object] = {}
    reset = validate_dagger_context(
        _context(),
        request_reset=True,
        reference_cache=cache,
        expected_config_sha256=DIGEST,
        reset_reference_path_gps=[[0.0, 0.0], [1.0, 0.0], [2.0, 1.0]],
        reset_goal_gps=[2.0, 1.0],
    )
    assert reset is not None
    assert reset.reference_path_gps[-1] == (2.0, 1.0)
    assert reset.goal_gps == (2.0, 1.0)

    following = validate_dagger_context(
        _context(),
        request_reset=False,
        reference_cache=cache,
        expected_config_sha256=DIGEST,
    )
    assert following is active_dagger_context(cache)
    assert following is not None and following.goal_gps == (2.0, 1.0)
    assert materialize_dagger_metrics(
        {
            "distance_to_goal": 0.75,
            "collisions": {"is_collision": True},
        },
        context=following,
    ) == {
        "distance_to_goal": 0.75,
        "collisions": {"is_collision": True},
        "reference_path_gps": [[0.0, 0.0], [1.0, 0.0], [2.0, 1.0]],
        "goal_gps": [2.0, 1.0],
    }


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"config_sha256": OTHER_DIGEST}, "config digest mismatch"),
        ({"reference_id": "reference-2"}, "reference_id changed"),
    ],
)
def test_non_reset_context_cannot_replace_episode_authority(
    change: dict[str, object],
    message: str,
) -> None:
    cache: dict[str, object] = {}
    validate_dagger_context(
        _context(),
        request_reset=True,
        reference_cache=cache,
        expected_config_sha256=DIGEST,
        reset_reference_path_gps=[[0.0, 0.0], [1.0, 0.0]],
        reset_goal_gps=[1.0, 0.0],
    )
    value = _context()
    value.update(change)
    with pytest.raises(DaggerWireError, match=message):
        validate_dagger_context(
            value,
            request_reset=False,
            reference_cache=cache,
            expected_config_sha256=DIGEST,
        )


def test_context_rejects_missing_reset_metrics_path_errors_and_unknown_fields() -> None:
    cache: dict[str, object] = {}
    with pytest.raises(DaggerWireError, match="reference_path_gps"):
        validate_dagger_context(
            _context(),
            request_reset=True,
            reference_cache=cache,
        )

    with pytest.raises(DaggerWireError, match="finite"):
        validate_dagger_context(
            _context(),
            request_reset=True,
            reference_cache=cache,
            reset_reference_path_gps=[[0.0, 0.0], [float("nan"), 1.0]],
            reset_goal_gps=[1.0, 0.0],
        )

    unknown = _context()
    unknown["simulator"] = "forbidden"
    with pytest.raises(DaggerWireError, match="unknown"):
        validate_dagger_context(
            unknown,
            request_reset=True,
            reference_cache=cache,
            reset_reference_path_gps=[[0.0, 0.0], [1.0, 0.0]],
            reset_goal_gps=[1.0, 0.0],
        )


def test_reset_goal_must_be_finite_xy() -> None:
    with pytest.raises(DaggerWireError, match="exactly x,y"):
        validate_dagger_context(
            _context(),
            request_reset=True,
            reference_cache={},
            reset_reference_path_gps=[[0.0, 0.0], [1.0, 0.0]],
            reset_goal_gps=[1.0, 0.0, 2.0],
        )


@pytest.mark.parametrize(
    ("record", "wants_stop", "expected"),
    [
        (None, False, {"kind": "student_motion"}),
        (None, True, {"kind": "student_stop"}),
        (
            {
                "execute_teacher": True,
                "teacher_wants_stop": False,
                "teacher_action_chunk": [[0.1, 0.0, 0.0, 0.0]],
            },
            False,
            {"kind": "teacher_motion"},
        ),
        (
            {"execute_teacher": True, "teacher_wants_stop": True},
            True,
            {"kind": "teacher_stop"},
        ),
        (
            {
                "execute_teacher": True,
                "teacher_wants_stop": False,
                "oracle_goal_gps": [2.0, 1.0],
                "oracle_goal_progress_index": 2,
                "oracle_goal_radius_m": 0.35,
                "oracle_max_steps": 80,
            },
            False,
            {
                "kind": "oracle_rejoin",
                "selector": {"reference_index": 2},
                "goal_radius_cm": 35.0,
                "max_steps": 80,
            },
        ),
        (
            {
                "execute_teacher": True,
                "teacher_wants_stop": False,
                "oracle_goal_gps": [2.0, 1.0],
                "oracle_goal_progress_index": None,
                "oracle_goal_radius_m": 0.5,
                "oracle_max_steps": 40,
            },
            False,
            {
                "kind": "oracle_rejoin",
                "selector": {"episode_goal": True},
                "goal_radius_cm": 50.0,
                "max_steps": 40,
            },
        ),
    ],
)
def test_collector_record_maps_to_exact_execution_union(
    record: dict[str, object] | None,
    wants_stop: bool,
    expected: dict[str, object],
) -> None:
    execution = build_dagger_execution(
        record,
        wants_stop=wants_stop,
        reference_length=3,
    )
    assert execution == expected
    assert validate_dagger_execution(
        execution,
        response_stop=wants_stop,
        reference_length=3,
    ) == expected


def test_free_form_stop_text_does_not_change_dagger_student_execution() -> None:
    execution = build_dagger_execution(
        {"raw_text": "STOP"},
        wants_stop=False,
        reference_length=3,
    )

    assert execution == {"kind": "student_motion"}


def test_execution_union_rejects_stop_mismatch_and_out_of_range_selector() -> None:
    with pytest.raises(DaggerWireError, match="disagrees"):
        validate_dagger_execution(
            {"kind": "teacher_stop"},
            response_stop=False,
            reference_length=3,
        )
    with pytest.raises(DaggerWireError, match="outside"):
        validate_dagger_execution(
            {
                "kind": "oracle_rejoin",
                "selector": {"reference_index": 3},
                "goal_radius_cm": 35.0,
                "max_steps": 80,
            },
            response_stop=False,
            reference_length=3,
        )


def test_response_boundary_never_leaks_directives_to_ordinary_requests() -> None:
    assert enforce_dagger_response_boundary(
        {"stop": False},
        context=None,
    ) == {"stop": False}
    with pytest.raises(DaggerWireError, match="ordinary"):
        enforce_dagger_response_boundary(
            {"stop": False, "dagger_execution": None},
            context=None,
        )

    cache: dict[str, object] = {}
    context = validate_dagger_context(
        _context(),
        request_reset=True,
        reference_cache=cache,
        reset_reference_path_gps=[[0.0, 0.0], [1.0, 0.0]],
        reset_goal_gps=[1.0, 0.0],
    )
    response = enforce_dagger_response_boundary(
        {"stop": True},
        context=context,
    )
    assert response["dagger_execution"] == {"kind": "student_stop"}


def test_policy_server_never_loads_simulator_dataset_references() -> None:
    root = Path(__file__).resolve().parents[2]
    handler = (root / "enactive/runtime/inference/navigation/handler.py").read_text(
        encoding="utf-8"
    )
    collector = (root / "enactive/data/dagger/collector.py").read_text(
        encoding="utf-8"
    )
    combined = handler + collector
    assert "load_reference_path_gps_from_dataset" not in combined
    assert "ENACTIVE_DAGGER_REFERENCE_DATASET" not in combined
    assert "Habitat-Navigation-Benchmark/data/subtasks" not in combined

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from enactive.data.dagger.evtbench_replay_teacher import (
    EVTBENCH_REPLAY_TEACHER_LABEL_MODE,
    EVTBENCH_REPLAY_TEACHER_POSE_ALIGNMENT_ATOL,
    EVTBENCH_STT_NATIVE_CONTROL,
    EVTBENCH_STT_SPATIAL_TARGET_CONTRACT,
    canonicalize_evtbench_replay_teacher_payload,
    evtbench_normalized_controls_to_spatial_target,
    load_evtbench_replay_teacher_config,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "scripts/configs/dagger/evtbench_pose_replay_teacher.yaml"
CONFIG_SHA256 = "1ae9cfbd46cbdc21957a055632399e91090d1fcb2295bb22cac553c0e87934cd"


def _payload() -> dict[str, object]:
    actions = np.zeros((16, 3), dtype=np.float64)
    actions[:, 0] = 0.5
    actions[:, 2] = 0.25
    poses = np.zeros((17, 4), dtype=np.float64)
    return {
        "schema": "evtbench_pose_replay_teacher_v1",
        "config_sha256": CONFIG_SHA256,
        "episode_id": "4",
        "source_step": 7,
        "decision_dt_s": 0.1,
        "action_horizon": 16,
        "actions_normalized": actions.tolist(),
        "robot_poses_world": poses.tolist(),
        "action_diagnostics": [
            {"distance_m": 2.0, "yaw_error_rad": 0.1} for _ in range(16)
        ],
        "main_state_digest_before": "a" * 64,
        "main_state_digest_after": "a" * 64,
        "alignment": {"max_pose_error": 0.0, "action_state_match": True},
        "simple_pid_version": "2.0.1",
    }


def test_evtbench_replay_teacher_config_is_frozen() -> None:
    config, digest = load_evtbench_replay_teacher_config(CONFIG)

    assert digest == CONFIG_SHA256
    assert config["expected_distance_m"] == 1.5
    assert config["decision_dt_s"] == 0.1
    assert config["action_horizon"] == 16
    assert EVTBENCH_REPLAY_TEACHER_LABEL_MODE == "evtbench_pose_replay"


def test_evtbench_replay_payload_builds_spatial_h16() -> None:
    payload = _payload()
    payload["alignment"]["max_pose_error"] = 1.80909e-6
    for action in payload["actions_normalized"]:
        action[2] = 0.0
    chunk, metadata = canonicalize_evtbench_replay_teacher_payload(
        payload,
        expected_config_sha256=CONFIG_SHA256,
        expected_episode_id="4",
        expected_source_step=7,
        action_horizon=16,
        control=EVTBENCH_STT_NATIVE_CONTROL,
    )

    assert chunk.shape == (16, 4)
    np.testing.assert_allclose(chunk[:, 0], 1.5 / 16)
    np.testing.assert_allclose(chunk[:, 1:3], 0.0)
    np.testing.assert_allclose(chunk[:, 3], 0.0)
    assert metadata["source_step"] == 7
    assert metadata["teacher_action_contract"] == EVTBENCH_STT_SPATIAL_TARGET_CONTRACT
    assert EVTBENCH_REPLAY_TEACHER_POSE_ALIGNMENT_ATOL == 1.0e-5


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda value: value.pop("alignment"), "keys mismatch"),
        (lambda value: value.update(source_step=8), "source step mismatch"),
        (
            lambda value: value.update(main_state_digest_after="b" * 64),
            "modified the main simulator state",
        ),
        (
            lambda value: value.update(actions_normalized=[[0.0, 0.0, 0.0]] * 15),
            "shape",
        ),
        (
            lambda value: value["alignment"].update(max_pose_error=1.00001e-5),
            "alignment failed",
        ),
    ],
)
def test_evtbench_replay_payload_fails_closed(mutation, message: str) -> None:
    payload = copy.deepcopy(_payload())
    mutation(payload)

    with pytest.raises(ValueError, match=message):
        canonicalize_evtbench_replay_teacher_payload(
            payload,
            expected_config_sha256=CONFIG_SHA256,
            expected_episode_id="4",
            expected_source_step=7,
            action_horizon=16,
            control=EVTBENCH_STT_NATIVE_CONTROL,
        )


def test_short_pid_window_preserves_nominal_motion_without_terminal_deceleration() -> None:
    actions = np.tile([0.02, 0.0, 0.5], (16, 1))
    chunk, contract = evtbench_normalized_controls_to_spatial_target(
        actions, control=EVTBENCH_STT_NATIVE_CONTROL
    )

    # Source steps all have equal arc length, so a short path retains each
    # correctly integrated body increment, including its previous-yaw frame.
    expected = np.tile([0.02 * 15 / 40, 0.0, 0.0, np.rad2deg(0.5 * 6.28 / 40)], (16, 1))
    np.testing.assert_allclose(chunk, expected, atol=1.0e-6)
    assert contract["decel_zone_m"] == 0.0
    contract["nominal_control"]["ctrl_freq"] = 1
    assert EVTBENCH_STT_SPATIAL_TARGET_CONTRACT["nominal_control"]["ctrl_freq"] == 40


def test_old_float32_controls_allow_roundoff_but_not_out_of_range_values() -> None:
    actions = np.zeros((16, 3))
    actions[:, 0] = float(np.float32(0.1)) / 0.1
    chunk, _ = evtbench_normalized_controls_to_spatial_target(
        actions, control=EVTBENCH_STT_NATIVE_CONTROL
    )
    np.testing.assert_allclose(chunk[:, 0], 1.5 / 16)
    actions[0, 0] = 1.001
    with pytest.raises(ValueError, match="outside"):
        evtbench_normalized_controls_to_spatial_target(actions, control=EVTBENCH_STT_NATIVE_CONTROL)


def test_stationary_labels_remain_zero() -> None:
    actions = np.zeros((16, 3))
    chunk, _ = evtbench_normalized_controls_to_spatial_target(
        actions, control=EVTBENCH_STT_NATIVE_CONTROL
    )
    np.testing.assert_array_equal(chunk, np.zeros((16, 4)))


@pytest.mark.parametrize("yaw", [[0.5] * 16, [0.5, -0.5] * 8])
def test_pure_turns_preserve_each_native_angular_increment(yaw) -> None:
    actions = np.zeros((16, 3))
    actions[:, 2] = yaw
    chunk, contract = evtbench_normalized_controls_to_spatial_target(
        actions, control=EVTBENCH_STT_NATIVE_CONTROL
    )
    np.testing.assert_array_equal(chunk[:, :3], np.zeros((16, 3)))
    np.testing.assert_allclose(chunk[:, 3], np.rad2deg(np.asarray(yaw) * 6.28 / 40), atol=1.0e-6)
    assert contract == EVTBENCH_STT_SPATIAL_TARGET_CONTRACT


def test_native_control_scale_mismatch_fails_instead_of_changing_target_units() -> None:
    control = {**EVTBENCH_STT_NATIVE_CONTROL, "angular_speed": 2 * np.pi}
    with pytest.raises(ValueError, match="angular_speed"):
        evtbench_normalized_controls_to_spatial_target(np.zeros((16, 3)), control=control)


def test_pid_compute_matches_prechange_fixtures() -> None:
    import json
    fixtures = json.loads((ROOT / "tools/ci/fixtures/evtbench_pid_compute.json").read_text())
    for case in fixtures.values():
        payload = _payload()
        payload["actions_normalized"] = case["actions"]
        kwargs = dict(expected_config_sha256=CONFIG_SHA256, expected_episode_id="4",
                      expected_source_step=7, action_horizon=16, control=EVTBENCH_STT_NATIVE_CONTROL)
        chunk, metadata = canonicalize_evtbench_replay_teacher_payload(payload, **kwargs)
        np.testing.assert_array_equal(chunk, np.asarray(case["expected"], dtype=np.float32))
        assert metadata["teacher_action_contract"] == EVTBENCH_STT_SPATIAL_TARGET_CONTRACT

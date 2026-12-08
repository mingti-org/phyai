"""Approved G1/G4/T4 contracts; no model, datasets or GPU required."""
import numpy as np
import pytest
import torch

from enactive.core.common.spatial_sampling import (
    EVENT_SPATIAL_RULE, sample_spatial_trajectory,
)
from enactive.core.common.trajectory_ops import decel_arc_schedule, keypoints_to_relative_actions, sample_forward_keypoints, sample_history_keypoints
from enactive.core.geometry.action import relative_action_to_trajectory, bounded_se2_command_from_spatial_trajectory


def sample(poses, **kw):
    return sample_spatial_trajectory(poses, horizon=16, target_path_length_m=1.5, sampling_rule="event_spatial_v1", **kw)


@pytest.mark.parametrize('angles, expected', [([0,45,90], [5.625]*16), ([179,-179], [0.125]*16), ([0,30,0], [3.75]*8+[-3.75]*8)])
def test_rotations_and_reversal(angles, expected):
    poses = np.zeros((len(angles),4))
    poses[:,3] = angles
    actions = keypoints_to_relative_actions(sample(poses).keypoints)
    np.testing.assert_allclose(actions[:,3], expected)
    np.testing.assert_array_equal(actions[:,:3], 0.0)


@pytest.mark.parametrize('poses, rotation_slice', [
    ([[0,0,0,0],[0,0,0,90],[0,1.5,0,90]], slice(0,4)),
    ([[0,0,0,0],[.75,0,0,0],[.75,0,0,90],[.75,.75,0,90]], slice(6,10)),
])
def test_mixed_event_slots_and_duplicate_invariance(poses, rotation_slice):
    poses = np.asarray(poses)
    result = sample(poses)
    actions = keypoints_to_relative_actions(result.keypoints)
    np.testing.assert_array_equal(actions[rotation_slice,:3], 0.0)
    np.testing.assert_allclose(actions[rotation_slice,3], 22.5)
    np.testing.assert_allclose(result.keypoints, sample(np.repeat(poses,3,axis=0)).keypoints)


def test_budget_keeps_anchored_prefix_or_recent_suffix():
    poses = np.zeros((25,4))
    poses[:,3] = np.arange(25)%2*30
    forward = sample(poses)
    history = sample(poses,direction='history')
    assert forward.window_end_reason == history.window_end_reason == 'representation_budget'
    assert forward.source_bounds == (0,16)
    assert history.source_bounds == (8,24)
    np.testing.assert_allclose(forward.keypoints, poses[:17], atol=1e-12)
    np.testing.assert_allclose(history.keypoints, poses[-17:], atol=1e-12)


def test_large_recorded_turns_never_wrap_the_direction():
    poses = np.zeros((41,4))
    poses[:,3] = (np.arange(41)*90+180)%360-180
    result = sample(poses)
    actions = keypoints_to_relative_actions(result.keypoints)
    assert result.window_end_reason == 'representation_budget'
    assert np.all((actions[:,3]>0)&(actions[:,3]<180))
    assert result.keypoints[0,3] == 0


def test_vertical_motion_is_not_erased_by_xy_sampling():
    poses = [[0,0,0,0],[0,0,.3,0],[1.5,0,.3,0]]
    result = sample(poses)
    assert np.any((np.diff(result.keypoints[:,2])>0)&(np.diff(result.keypoints[:,0])==0))
    np.testing.assert_allclose(result.keypoints[-1], poses[-1])


def test_ordinary_deceleration_unchanged_and_mixed_turn_retained():
    poses = np.array([[0,0,0,0],[.7,0,0,10],[1.6,0,0,20]])
    result = sample(poses,decel_zone_m=1.5,goal_dist=.8)
    s = decel_arc_schedule(0,1.5,16,available_arc_length=.8,target_path_length_m=1.5,decelerate=True,decel_zone_m=1.5)
    expected = np.column_stack([np.interp(s,[0,.7,1.6],poses[:,i]) for i in range(4)])
    np.testing.assert_array_equal(result.keypoints, expected)
    mixed = sample([[0,0,0,0],[0,0,0,90],[0,1.5,0,90]],decel_zone_m=1.5,goal_dist=.2)
    assert mixed.rotation_slots > 0
    assert mixed.keypoints[-1,3] == 90
    assert mixed.covered_path_length_m < .2


def test_all_consumers_share_history_and_future_sampling():
    from enactive.data.trajectory.sharded.transforms.pose import CanonicalSpatialTrajectoryTransform
    from enactive.runtime.inference.navigation.action_history_tokens import canonicalize_hist_actions_like_training
    poses = np.array([[0,0,0,0],[0,0,0,90],[0,.75,0,90],[0,.75,0,0],[.75,.75,0,0]])
    transform = CanonicalSpatialTrajectoryTransform(target_path_length_m=1.5, sampling_rule="event_spatial_v1")
    future = sample(poses).keypoints
    history = sample(poses,direction='history').keypoints
    np.testing.assert_allclose(transform._sample_forward_keypoints(poses), future)
    np.testing.assert_allclose(sample_forward_keypoints(poses,base_index=0,horizon=16,target_path_length_m=1.5,sampling_rule="event_spatial_v1"),future)
    np.testing.assert_allclose(sample_history_keypoints(poses,base_index=4,horizon=16,target_path_length_m=1.5,sampling_rule="event_spatial_v1"),history)
    actions = keypoints_to_relative_actions(poses)
    actual = canonicalize_hist_actions_like_training(torch.from_numpy(actions),16,1.5,sampling_rule="event_spatial_v1")
    np.testing.assert_allclose(actual,keypoints_to_relative_actions(history),atol=1e-6)


def test_training_and_online_window_boundaries_match_at_128_limit():
    from enactive.data.trajectory.sharded.data_types._pose_common import dynamic_pose_window_indices
    from enactive.runtime.inference.navigation.history import HistoryBuffer
    poses = np.zeros((180,4))
    poses[:,3] = np.arange(180)%2*30
    class Episode:
        def frames(self,key,indices): return poses[indices]
    indices = dynamic_pose_window_indices(direction='history',target_path_length_m=1.5)(179,180,Episode())
    assert indices == list(range(51,180))
    buffer = HistoryBuffer()
    buffer.action_full_buf = [np.zeros(4), *keypoints_to_relative_actions(poses)]
    actions = buffer.get_past_actions_for_distance_np(1.5,max_actions=128)
    assert len(actions) == 128
    np.testing.assert_array_equal(actions,keypoints_to_relative_actions(poses[indices]))



def test_batch_trajectory_and_broadcast_preserve_each_start():
    start = np.array([[0.,0,0,0],[10,0,0,0]])
    actions = np.array([[[1.,0,0,0]],[[1.,0,0,0]]])
    result = relative_action_to_trajectory(start,actions)
    np.testing.assert_allclose(result[:,0,0],[1,11])
    np.testing.assert_array_equal(start[:,0],[0,10])
    np.testing.assert_allclose(result,np.stack([relative_action_to_trajectory(b,a) for b,a in zip(start,actions)]))
    np.testing.assert_allclose(relative_action_to_trajectory(start[0],actions)[:,0,0],1)
    with pytest.raises(ValueError,match='base_pose'):
        relative_action_to_trajectory(np.zeros((3,4)),actions)


@pytest.mark.parametrize('pose',[[.3,0,0,8],[.3,.1,0,-8],[.6,0,0,30]])
def test_native_euler_endpoint_matches_selected_target(pose):
    cmd = bounded_se2_command_from_spatial_trajectory([pose],ctrl_freq=40,longitudinal_speed=15,lateral_speed=10,angular_speed=6.28)
    endpoint = np.array([cmd.velocity[0]*15/40,cmd.velocity[1]*10/40,0,np.rad2deg(cmd.velocity[2]*6.28/40)])
    np.testing.assert_allclose(endpoint,cmd.target_pose,atol=1e-6)
    if pose[0] <= .375:
        np.testing.assert_allclose(endpoint,pose,atol=1e-6)
    assert np.max(np.abs(cmd.velocity)) <= 1


def test_history_helpers_imported_by_handler_are_still_available():
    # Import the exact handler dependencies without starting a policy server.
    from enactive.runtime.inference.navigation.action_history_tokens import (
        canonicalize_hist_actions_like_training, format_hist_token_debug,
        interpolate_hist_actions_like_training, past_actions_to_hist_abs,
    )
    assert all(callable(fn) for fn in (
        canonicalize_hist_actions_like_training, format_hist_token_debug,
        interpolate_hist_actions_like_training, past_actions_to_hist_abs,
    ))
    assert format_hist_token_debug(None, None, None) == ""


@pytest.mark.parametrize("rule, yaw_total", [("arc_length_v1", 0.), ("event_spatial_v1", 90.)])
def test_algorithms_remain_distinct_and_rl_replays_the_selected_history(rule, yaw_total):
    from enactive.core.common.spatial_sampling import resolve_sampling_rule
    from enactive.runtime.inference.navigation.history import HistoryBuffer
    pytest.importorskip("rlinf")
    pytest.importorskip("ray")
    from enactive.training.rl.policies.enactive import RolloutProcessor
    from types import SimpleNamespace

    poses = np.array([[0., 0, 0, 0], [0, 0, 0, 90]])
    expected = keypoints_to_relative_actions(sample_spatial_trajectory(
        poses, horizon=16, target_path_length_m=1.5, sampling_rule=rule, direction="history",
    ).keypoints)
    history = HistoryBuffer()
    history.action_full_buf = [np.zeros(4), *keypoints_to_relative_actions(poses)]
    processor = SimpleNamespace(canonical_history_target_path_length_m=1.5,
                                canonical_sampling_rule=resolve_sampling_rule(rule), history_token_horizon=16)
    actual = RolloutProcessor._history_action_tokens(processor, history)
    np.testing.assert_allclose(actual, expected, atol=1e-6)
    assert actual[:, 3].sum().item() == pytest.approx(yaw_total)


@pytest.mark.parametrize("rule", ["arc_length_v1", "event_spatial_v1"])
def test_checkpoint_and_openloop_freeze_the_selected_contract(tmp_path, monkeypatch, rule):
    import json
    from types import SimpleNamespace
    from enactive.core.checkpoint.metadata import build_vla_checkpoint_metadata
    from enactive.core.common.spatial_sampling import resolve_sampling_rule
    from enactive.runtime.inference.navigation import checkpoint_runtime
    from enactive.evaluation.open_loop.runtime import patch_eval_config_with_checkpoint_normalization

    contract = resolve_sampling_rule(rule)
    runtime = build_vla_checkpoint_metadata(
        metadata_payload={}, reduce_action_horizon_stats=True,
        canonical_history_target_path_length_m=1.5, canonical_sampling_rule=contract,
        data_args=SimpleNamespace(), runtime_args=SimpleNamespace(online_policy_contract="navigation"),
        model_family="layerwise",
    )["manifest"]["runtime"]
    monkeypatch.setattr(checkpoint_runtime, "read_checkpoint_runtime", lambda _: runtime)
    (tmp_path / "checkpoint_manifest.json").write_text(json.dumps({"runtime": runtime}))
    assert checkpoint_runtime.resolve_canonical_sampling_rule(tmp_path) == contract
    config = {"traj_align_length_m": 0, "canonical_sampling_rule": "event_spatial_v1" if rule == "arc_length_v1" else "arc_length_v1",
              "datasets": [{"adapter": "habitat_discrete_pose", "path": str(tmp_path), "traj_align_length_m": 7.0}]}
    before = json.dumps(config, sort_keys=True)
    resolved, _ = patch_eval_config_with_checkpoint_normalization(config, tmp_path)
    assert resolved["canonical_sampling_rule"] == rule
    assert resolved["traj_align_length_m"] == 1.5
    assert "traj_align_length_m" not in resolved["datasets"][0]
    assert json.dumps(config, sort_keys=True) == before
    del runtime["canonical_sampling_rule"]
    (tmp_path / "checkpoint_manifest.json").write_text(json.dumps({"runtime": runtime}))
    with pytest.raises(ValueError, match="sampling rule"):
        checkpoint_runtime.resolve_canonical_sampling_rule(tmp_path)
    with pytest.raises(ValueError, match="sampling rule"):
        patch_eval_config_with_checkpoint_normalization(config, tmp_path)


def test_rule_is_part_of_map_and_sharded_statistics_identity(tmp_path):
    from enactive.core.common.spatial_sampling import resolve_sampling_rule
    from enactive.data.trajectory.map.post_transform_action_stats import canonical_post_transform_action_stats_path
    from tools.ci.test_enactive_norm_stats_contract import _write_dataset_metadata, _contract

    _write_dataset_metadata(tmp_path)
    paths, identities = [], []
    for rule in ("arc_length_v1", "event_spatial_v1"):
        paths.append(canonical_post_transform_action_stats_path(tmp_path, action_horizon=16,
                     target_path_length_m=1.5, sampling_rule=rule))
        identities.append(_contract(tmp_path, canonical_sampling_rule=resolve_sampling_rule(rule))["sha256"])
    assert paths[0] != paths[1]
    assert identities[0] != identities[1]
    assert paths[1] != canonical_post_transform_action_stats_path(tmp_path, action_horizon=16,
                       target_path_length_m=1.5, sampling_rule="event_spatial_v1", decel_zone_m=1.5)


def test_map_statistics_fit_exactly_the_event_targets(tmp_path):
    import json
    import pandas as pd
    from enactive.data.trajectory.map.post_transform_action_stats import (
        get_or_compute_canonical_post_transform_action_stats, sample_axis_statistics,
    )

    meta = tmp_path / "meta"
    meta.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    poses = np.array([[0., 0, 0, 0], [0, 0, 0, 90], [0, .75, 0, 90], [0, .75, 0, 0]])
    pd.DataFrame({"observation.state": list(poses)}).to_parquet(data / "0.parquet")
    (meta / "info.json").write_text(json.dumps({"data_path": "data/{episode_index}.parquet", "chunks_size": 1000}))
    (meta / "episodes.jsonl").write_text(json.dumps({"episode_index": 0, "length": len(poses)}) + "\n")
    event = get_or_compute_canonical_post_transform_action_stats(tmp_path, action_horizon=16,
            target_path_length_m=1.5, sampling_rule="event_spatial_v1", decel_zone_m=1.5)
    actions = np.concatenate([keypoints_to_relative_actions(sample_spatial_trajectory(
        poses[i:], horizon=16, target_path_length_m=1.5, sampling_rule="event_spatial_v1", decel_zone_m=1.5,
    ).keypoints) for i in range(len(poses))])
    assert event["action"]["delta_pose"] == sample_axis_statistics(actions)
    arc = get_or_compute_canonical_post_transform_action_stats(tmp_path, action_horizon=16,
          target_path_length_m=1.5, sampling_rule="arc_length_v1", decel_zone_m=1.5)
    assert event["action"] != arc["action"]


def test_mixed_sampling_contracts_are_rejected():
    from enactive.data.common.result import merge_canonical_sampling_rules
    from enactive.core.common.spatial_sampling import resolve_sampling_rule
    with pytest.raises(ValueError, match="incompatible canonical sampling"):
        merge_canonical_sampling_rules([resolve_sampling_rule("arc_length_v1"), resolve_sampling_rule("event_spatial_v1")])


@pytest.mark.parametrize("bad", ["event", {"version": "event_spatial_v1"}, {**EVENT_SPATIAL_RULE, "max_window_transitions": 129}])
def test_unknown_or_modified_rule_is_rejected(bad):
    from enactive.core.common.spatial_sampling import resolve_sampling_rule
    with pytest.raises(ValueError, match="sampling rule"):
        resolve_sampling_rule(bad)


@pytest.mark.parametrize("kwargs", [{"horizon": 1.5}, {"horizon": True}, {"horizon": 0},
    {"target_path_length_m": float("nan")}, {"target_path_length_m": float("inf")},
    {"decel_zone_m": -1}, {"goal_dist": float("inf")}])
def test_sampler_rejects_invalid_inputs(kwargs):
    options = {"horizon": 16, "target_path_length_m": 1.5, "sampling_rule": "event_spatial_v1", **kwargs}
    with pytest.raises(ValueError):
        sample_spatial_trajectory([[0., 0, 0, 0]], **options)


def test_sampler_rejects_nonfinite_poses():
    with pytest.raises(ValueError, match="finite"):
        sample([[0, 0, 0, 0], [float("nan"), 0, 0, 0]])


def test_explicit_data_rule_reaches_per_source_enabled_alignment():
    from enactive.data.common.canonical import _canonical_action_config_from_dataset_cfg
    from enactive.data.trajectory.sharded.factory import load_config, _per_dataset_transform_metadata
    assert _canonical_action_config_from_dataset_cfg({"traj_align_length_m": 1.5})["sampling_rule"] == {"version": "arc_length_v1"}
    cfg = load_config({"canonical_sampling_rule": "event_spatial_v1", "datasets": [
        {"adapter": "habitat_discrete_pose", "path": "unused", "traj_align_length_m": 1.5},
    ]})
    metadata = _per_dataset_transform_metadata(cfg.datasets[0], {"canonical_sampling_rule": cfg.canonical_sampling_rule})
    assert metadata["canonical_action"]["sampling_rule"] == EVENT_SPATIAL_RULE


def test_event_data_cannot_relabel_stored_teacher_actions():
    from types import SimpleNamespace
    from enactive.data.trajectory.builder import build_trajectory_data
    with pytest.raises(ValueError, match="recorded teacher contract"):
        build_trajectory_data(config={"canonical_sampling_rule": "event_spatial_v1", "traj_align_length_m": 1.5,
            "datasets": [{"adapter": "dagger_replay", "execution": "map", "path": "unused"}]},
            data_args=SimpleNamespace(), training_args=SimpleNamespace(), traj_repr="step_delta",
            action_horizon=16, resolved_inject_rel_pose_generator=False, world_size=1, rank=0, is_main_process=True)


def test_zero_online_canonical_distance_fails_before_sampling(monkeypatch):
    from enactive.runtime.inference.navigation import checkpoint_runtime
    monkeypatch.setattr(checkpoint_runtime, "read_checkpoint_runtime", lambda _: {})
    monkeypatch.setenv("ENACTIVE_SIM_CANONICAL_HISTORY_TARGET_PATH_LENGTH_M", "0")
    with pytest.raises(ValueError, match="positive"):
        checkpoint_runtime.resolve_canonical_history_target_path_length_m("unused")


def test_runtime_abi_validates_sampling_without_loading_a_manifest():
    from enactive.core.checkpoint.schema import validate_checkpoint_runtime_abi
    with pytest.raises(ValueError, match="sampling_rule"):
        validate_checkpoint_runtime_abi({"canonical_history_target_path_length_m": 1.5})
    with pytest.raises(ValueError, match="history target"):
        validate_checkpoint_runtime_abi({"canonical_sampling_rule": {"version": "arc_length_v1"}})
    validate_checkpoint_runtime_abi({"canonical_history_target_path_length_m": 1.5,
                                     "canonical_sampling_rule": dict(EVENT_SPATIAL_RULE)})


@pytest.mark.parametrize("axis", [0, 2])
@pytest.mark.parametrize("plateau", [False, True])
def test_moving_yaw_reversal_retains_turning_point_with_limited_budget(axis, plateau):
    angles = [0., 90., 90., 0.] if plateau else [0., 90., 0.]
    poses = np.zeros((len(angles), 4))
    poses[:, axis] = np.arange(len(angles)) * .25
    poses[:, 3] = angles
    results = [sample_spatial_trajectory(
        poses, horizon=1, target_path_length_m=1.5,
        sampling_rule="event_spatial_v1", direction=direction,
    ) for direction in ("future", "history")]
    forward, history = results
    assert forward.window_end_reason == history.window_end_reason == "representation_budget"
    assert forward.source_bounds == (0., float(len(angles) - 2))
    assert history.source_bounds == (float(len(angles) - 2), float(len(angles) - 1))
    np.testing.assert_allclose(forward.keypoints[:, 3], [0., 90.])
    np.testing.assert_allclose(history.keypoints[:, 3], [90., 0.])


def test_exact_distance_boundary_does_not_pull_in_later_stationary_events():
    poses = [[0., 0., 0., 0.], [1.5, 0., 0., 0.], [1.5, 0., 0., 90.]]
    result = sample(poses)
    assert result.source_bounds == (0., 1.)
    np.testing.assert_array_equal(result.keypoints[:, 3], 0.)

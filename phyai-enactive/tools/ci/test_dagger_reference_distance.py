"""Exercise shared path geometry and its real DAgger decision consumers on CPU."""

from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

from enactive.data.dagger.collector import DaggerCollector, HeuristicDaggerTeacher
from enactive.data.dagger.orchestrator import OracleRejoinOrchestrator
from enactive.data.dagger.schema import DaggerConfig
from tools.ci import test_hm3d_teacher as hm3d
from tools.ci import test_ovon_dagger as ovon
from tools.ci import test_evtbench_dagger_contract as evtbench


@pytest.fixture
def geometry():
    from enactive.runtime.inference.navigation.handler import NavigationPolicyHandler

    state = NS(gt_progress_index=0, last_gt_path_error_m=None,
               consecutive_gt_divergence_count=0, divergent_action_tail=[])
    runtime = NS(reference_cache={}, episode_state=state, collector=NS(config=DaggerConfig()))
    handler = object.__new__(NavigationPolicyHandler)
    return NS(distance=lambda xy, obs: handler._gt_path_error_and_progress(runtime, xy, obs),
              delta=lambda error, actions: handler._update_gt_divergence_state(runtime, error, actions),
              state=state)


def _obs(reference):
    return NS(episode_id="episode", scene_id="scene", raw={"reference_path_gps": reference})


@pytest.mark.parametrize("reference,position,expected", [
    ([[0, 0], [4, 0]], [2, 0], 0.0),
    ([[0, 0], [4, 0]], [2, 0.5], 0.5),
    ([[0, 0], [4, 0]], [-1, 0], 1.0),
    ([[0, 0], [4, 0]], [5, 0], 1.0),
    ([[0, 0], [4, 0], [4, 4]], [3, 1], 1.0),
    ([[0, 0], [4, 0], [4, 4]], [2, 2], 2.0),
    ([[0, 0], [4, 4]], [2, 2], 0.0),
    ([[0, 0], [0, 0], [4, 0]], [2, 0], 0.0),
    ([[1, 1], [1, 1]], [4, 5], 5.0),
])
def test_distance_to_finite_polyline(geometry, reference, position, expected):
    with np.errstate(divide="raise", invalid="raise"):
        error, _ = geometry.distance(position, _obs(reference))
    assert error == pytest.approx(expected)


def test_vertex_progress_remains_monotone_independently_of_distance(geometry):
    obs = _obs([[0, 0], [4, 0], [4, 4]])
    assert geometry.distance([4, 3], obs) == (0.0, 2)
    assert geometry.distance([1, 0], obs) == (0.0, 2)


@pytest.mark.parametrize("reference", [None, [], [[0, 0]]])
def test_missing_usable_path_has_no_error_or_progress(geometry, reference):
    assert geometry.distance([0, 0], _obs(reference)) == (None, None)


@pytest.mark.parametrize("backend", ["habitat", "hm3d", "ovon"])
@pytest.mark.parametrize("offset", [0.0, 0.5])
def test_on_path_motion_does_not_trigger_but_true_divergence_does(geometry, backend, offset):
    config = DaggerConfig(trajectory_representation="step_delta")
    reference = [[0, 0], [4, 0]]
    obs = _obs(reference)
    before, _ = geometry.distance([0.25, 0], obs)
    geometry.delta(before, [1])
    error, progress = geometry.distance([0.5, offset], obs)
    delta = geometry.delta(error, [1])
    if backend == "habitat":
        ctx = NS(sim_obs=obs, wants_stop=False, actions_list=[1], force_teacher_label=False,
                 gt_path_error_m=error, gt_path_error_delta_m=delta, gt_progress_index=progress,
                 divergent_action_tail=[1], stagnation_count=0, move_dist=0.25,
                 current_state=np.asarray([0.5, offset, 0, 0]),
                 recon_traj_4d=np.tile([0.1, 0, 0, 0], (16, 1)))
        label = HeuristicDaggerTeacher()._decision_label(ctx, config)
    else:
        module = hm3d if backend == "hm3d" else ovon
        ctx = module._context(module._plan(), gt_path_error_m=error, gt_path_error_delta_m=delta)
        teacher = hm3d.HM3DObjectNavTeacher() if backend == "hm3d" else ovon.OVONObjectNavTeacher()
        label = teacher.label(ctx, module._config())
    if backend == "habitat":
        assert ("gt_divergence" in label.failure_type) == (offset > 0)
    else:
        # Goal teachers use fixed-target progress, independently of route error.
        assert label.failure_type == f"{backend}_student_agree"
        assert label.correction_weight == 0.0


def test_rejoin_completes_at_segment_interior(geometry):
    orchestrator = OracleRejoinOrchestrator(
        post_error_distance_m=0, hold_distance_m=1.5, rejoin_max_distance_m=20,
        rejoin_done_error_m=0.35, finish_escort=False,
    )
    assert orchestrator.step(oracle_triggered=True, gt_path_error_m=0.5,
                             reference_available=True).phase == "rejoin"
    error, _ = geometry.distance([2, 0], _obs([[0, 0], [4, 0]]))
    assert orchestrator.step(oracle_triggered=False, gt_path_error_m=error,
                             move_dist_m=0.5, reference_available=True).phase == "hold"


@pytest.mark.parametrize("distance", [2.0, 4.0])
def test_evtbench_decision_does_not_depend_on_reference_error(tmp_path, distance):
    outcomes = []
    for error in (0.0, 2.0):
        config = evtbench._config()
        collector = DaggerCollector(config)
        ctx = replace(evtbench._context(tmp_path, step=0, x=0, distance=distance),
                      gt_path_error_m=error, gt_path_error_delta_m=error)
        label = collector.teacher.label(ctx, config)
        outcome = collector._orchestrate(ctx, label, config, client_machine_flag=False)
        outcomes.append((label.failure_type, label.correction_weight, label.execute_teacher,
                         outcome.phase, label.teacher_action_chunk))
    assert outcomes[0][:4] == outcomes[1][:4]
    np.testing.assert_array_equal(outcomes[0][4], outcomes[1][4])

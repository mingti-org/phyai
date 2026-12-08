from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import json
import logging
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from enactive.data.trajectory.studio.kinematics import derive_kinematic_scene
from enactive.evaluation.open_loop.action_space import (
    enrich_open_loop_action_space,
    resolve_checkpoint_open_loop_action_space,
    resolve_open_loop_action_space,
)
from enactive.evaluation.open_loop.config import (
    OpenLoopEvalConfig,
    select_eval_sample_indices,
)
from enactive.evaluation.open_loop.joint_position import (
    compute_joint_position_metrics,
    save_joint_position_comparison_animation,
    summarize_joint_position_metrics,
)
from enactive.evaluation.open_loop.metrics import (
    compute_open_loop_sample_metrics,
    format_open_loop_mean,
    record_open_loop_sample_metrics,
)


GOAL_TEXT = (
    "longitudinal: 100 cm forward; lateral: 0 cm left; "
    "vertical: 0 cm up;"
)


def _stats() -> dict[str, list]:
    return {
        key: []
        for key in (
            "ade",
            "fde",
            "ade_half",
            "fde_half",
            "length_ratio",
            "traj_success_half_20cm",
            "traj_success_20cm",
            "goal_dist",
            "goal_success_20cm",
            "goal_dir_success",
            "strict_understander_success",
            "pred_to_goal_dist",
            "teacher_to_goal_dist",
            "traj_reach_goal_20cm",
            "traj_better_than_teacher",
        )
    }


def test_metric_contract_uses_one_better_than_teacher_tolerance() -> None:
    pred = np.array([[0.0, 0.0, 0.0, 0.0], [1.04, 0.0, 0.0, 0.0]])
    teacher = np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])

    metrics = compute_open_loop_sample_metrics(
        pred_traj=pred,
        gt_traj=teacher,
        trajectory_representation="chunk_anchor",
        predicted_goal_text=GOAL_TEXT,
        gt_goal_text=GOAL_TEXT,
        instruction="move forward",
        sample_id=7,
        enable_text_metrics=True,
        understander_state=np.zeros(4),
        generator_state=np.zeros(4),
    )

    assert metrics is not None
    assert metrics.is_better_than_teacher == 1
    stats = _stats()
    record_open_loop_sample_metrics(stats, metrics, enable_text_metrics=True)
    assert stats["traj_better_than_teacher"] == [1]


@pytest.mark.parametrize("representation", ["step_delta", "chunk_anchor"])
def test_navigation_open_loop_scores_endpoints_in_the_generator_frame(representation) -> None:
    import torch

    from enactive.evaluation.open_loop.batch import _accumulate_batch_metrics
    from enactive.evaluation.open_loop.single.metrics import _single_compute_metrics

    prediction = torch.tensor([[[1.0, 2.0, 0.0, 0.0]]])
    target = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
    understander_pose = torch.tensor([[3.0, 4.0, 0.0, 180.0]])
    generator_pose = torch.tensor([[4.0, 3.0, 0.0, 90.0]])
    normalizer = SimpleNamespace(denormalize_action_pred=lambda actions: actions)
    runtime = SimpleNamespace(
        trajectory_representation=representation, normalizer=normalizer, infer_generate=True,
    )
    sample = SimpleNamespace(
        gt_action_normalized=target, gt_goal_str=GOAL_TEXT, instruction="move forward",
        understander_state=understander_pose, generator_state=generator_pose,
    )
    single_inference = SimpleNamespace(
        action_pred_full=prediction, predicted_understander_goal=GOAL_TEXT, normalizer=None,
    )
    single_stats = _stats()
    single = _single_compute_metrics(
        runtime, SimpleNamespace(action_dim=4), single_stats, [], sample, single_inference, 7, True,
    )

    batch_inference = SimpleNamespace(
        predicted_goals=[GOAL_TEXT], action_targets=(True,),
        b_understander_state=understander_pose, b_generator_state=generator_pose,
    )
    batch_stats = _stats()
    batch_logs = []
    _accumulate_batch_metrics(
        runtime, {}, "", False, [7],
        SimpleNamespace(gt_goal_strs=[GOAL_TEXT], instructions=["move forward"]), batch_inference,
        {"pred_denorm_np": prediction.numpy(), "gt_denorm_np": target.numpy(),
         "discrete_action_pred_np": None, "discrete_action_gt_np": None},
        batch_stats, batch_logs,
    )

    assert single.goal_dist_error == batch_logs[0]["goal_dist_error"] == 0.0
    assert single.dist_pred_to_goal == pytest.approx(0.0, abs=1e-12)
    assert single.dist_teacher_to_goal == pytest.approx(2.0)
    assert single.is_traj_reach_goal == single.is_better_than_teacher == 1
    assert batch_stats == single_stats
    assert batch_logs[0]["is_traj_reach_goal"] == 1


@pytest.mark.parametrize("understander_pose", [None, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, np.nan]])
def test_navigation_goal_text_is_scored_without_a_valid_world_pose(understander_pose) -> None:
    trajectory = np.array([[1.0, 0.0, 0.0, 0.0]])
    result = compute_open_loop_sample_metrics(
        pred_traj=trajectory, gt_traj=trajectory, trajectory_representation="chunk_anchor",
        predicted_goal_text=GOAL_TEXT, gt_goal_text=GOAL_TEXT, instruction="move forward",
        sample_id=7, enable_text_metrics=True,
        understander_state=None if understander_pose is None else np.asarray(understander_pose),
        generator_state=np.zeros(4),
    )
    stats = _stats()
    record_open_loop_sample_metrics(stats, result, enable_text_metrics=True)

    assert result.goal_dist_error == 0.0
    assert stats["goal_success_20cm"] == [1]
    assert stats["traj_reach_goal_20cm"] == []
    assert stats["traj_better_than_teacher"] == []


@pytest.mark.parametrize("representation", ["step_delta", "chunk_anchor"])
def test_navigation_length_includes_first_translation(representation) -> None:
    metrics = compute_open_loop_sample_metrics(
        pred_traj=np.array([[0.8, 0.0, 0.0, 0.0]]),
        gt_traj=np.array([[0.4, 0.0, 0.0, 0.0]]),
        trajectory_representation=representation,
        predicted_goal_text=None,
        gt_goal_text=None,
        instruction="move forward",
        sample_id=0,
        enable_text_metrics=False,
    )

    assert metrics.pred_length == pytest.approx(0.8)
    assert metrics.gt_length == pytest.approx(0.4)
    assert metrics.length_ratio == pytest.approx(2.0, abs=1e-4)
    assert metrics.fde_score == pytest.approx(0.4)
    assert metrics.geometry_bucket["length_overshoot"] == 1
    assert metrics.geometry_bucket["short_target"] == 0


def test_navigation_chunk_anchor_metrics_do_not_square_coordinates_in_float32() -> None:
    prediction = np.array([[1e20, 1e20, 0, 0], [2e20, 1e20, 0, 0]], dtype=np.float32)
    target = np.zeros_like(prediction)

    with np.errstate(over="raise", invalid="raise"):
        metrics = compute_open_loop_sample_metrics(
            pred_traj=prediction,
            gt_traj=target,
            trajectory_representation="chunk_anchor",
            predicted_goal_text=None,
            gt_goal_text=None,
            instruction="move forward",
            sample_id=7,
            enable_text_metrics=False,
        )

    first, final = np.linalg.norm(prediction[:, :2].astype(np.float64), axis=1)
    assert metrics.fde_score == pytest.approx(final)
    assert metrics.ade_score == pytest.approx((first + final) / 2)
    assert metrics.pred_length == pytest.approx(first + float(prediction[0, 0]))


@pytest.mark.parametrize(("prediction_x", "target_x"), [(3e38, -3e38), (0.20, 5e-9)])
def test_navigation_midpoint_preserves_physical_distance_and_success(prediction_x: float, target_x: float) -> None:
    prediction = np.array([[prediction_x, 0, 0, 0]] * 2, dtype=np.float32)
    target = np.array([[target_x, 0, 0, 0]] * 2, dtype=np.float32)
    expected_distance = abs(float(prediction[0, 0]) - float(target[0, 0]))

    with np.errstate(over="raise", invalid="raise"):
        metrics = compute_open_loop_sample_metrics(
            pred_traj=prediction,
            gt_traj=target,
            trajectory_representation="chunk_anchor",
            predicted_goal_text=None,
            gt_goal_text=None,
            instruction="move forward",
            sample_id=7,
            enable_text_metrics=False,
        )

    assert metrics.midpoint_step == 1
    assert metrics.is_traj_success_half == int(expected_distance < 0.20)
    assert metrics.ade_half_score == pytest.approx(expected_distance, rel=1e-12)
    assert metrics.fde_half_score == pytest.approx(expected_distance, rel=1e-12)


@pytest.mark.parametrize("pred_steps, gt_steps", [(1, 2), (2, 1), (0, 0)])
def test_navigation_metrics_reject_mismatched_or_empty_horizons(pred_steps, gt_steps) -> None:
    with pytest.raises(ValueError, match="matching non-empty"):
        compute_open_loop_sample_metrics(
            pred_traj=np.zeros((pred_steps, 4)),
            gt_traj=np.zeros((gt_steps, 4)),
            trajectory_representation="step_delta",
            predicted_goal_text=None,
            gt_goal_text=None,
            instruction="move forward",
            sample_id=0,
            enable_text_metrics=False,
        )


@pytest.mark.parametrize(("source", "value"), [("prediction", np.nan), ("target", np.inf)])
def test_navigation_metrics_reject_nonfinite_action_chunks(source, value):
    prediction = np.zeros((2, 4), dtype=np.float32)
    target = prediction.copy()
    invalid_chunk = prediction if source == "prediction" else target
    invalid_chunk[1, 0] = value

    with pytest.raises(ValueError, match=rf"Sample 7 navigation {source} contains non-finite"):
        compute_open_loop_sample_metrics(
            pred_traj=prediction,
            gt_traj=target,
            trajectory_representation="chunk_anchor",
            predicted_goal_text=None,
            gt_goal_text=None,
            instruction="Move forward",
            sample_id=7,
            enable_text_metrics=False,
        )


def test_batch_metrics_and_plotting_run_without_entrypoint_globals(tmp_path: Path) -> None:
    import torch

    from enactive.evaluation.open_loop.batch import _accumulate_batch_metrics
    from enactive.evaluation.open_loop.metrics_plot import init_discrete_action_metrics
    from enactive.evaluation.open_loop.types import BatchInference, BatchSamples

    decoded_widths = []

    def denormalize(actions):
        decoded_widths.append(actions.shape[-1])
        return actions

    tokenizer = SimpleNamespace(
        encode_future=lambda actions: actions,
        decode=lambda codes, T: torch.zeros((T, 6)),
    )
    runtime = SimpleNamespace(
        device="cpu", logger=logging.getLogger(__name__), infer_generate=False,
        trajectory_representation="step_delta",
        model=SimpleNamespace(get_action_tokenizer=lambda: tokenizer),
        normalizer=SimpleNamespace(denormalize_action_pred=denormalize),
    )
    samples = BatchSamples(
        pil_videos=[[Image.new("RGB", (8, 8))]],
        pil_generator=[[Image.new("RGB", (8, 8))]],
        instructions=["move forward"], gt_goal_strs=[None], eval_user_texts=["move forward"],
    )
    inference = BatchInference(
        action_pred_full=None, predicted_goals=[], result=None, action_input={},
        gt_action_normalized=torch.zeros((1, 2, 4)), past_actions_t=None,
        b_generator_state=None, b_understander_state=None,
    )
    trajectory = np.array([[[0.5, 0, 0, 0], [0.5, 0, 0, 0]]], dtype=np.float32)
    stats = _stats()
    init_discrete_action_metrics(stats)
    logs = []

    _accumulate_batch_metrics(
        runtime, {"action_dim": 4}, str(tmp_path), True,
        [7], samples, inference,
        {"pred_denorm_np": trajectory, "gt_denorm_np": trajectory,
         "discrete_action_pred_np": np.array([1]), "discrete_action_gt_np": np.array([1])},
        stats, logs,
    )

    assert stats["ade"] == [0.0]
    assert stats["fde"] == [0.0]
    assert stats["discrete_action_acc"] == [1.0]
    assert logs[0]["real_idx"] == 7
    np.testing.assert_array_equal(logs[0]["pred_abs_path"], [[0.5, 0, 0, 0], [1, 0, 0, 0]])
    assert decoded_widths == [4]
    with Image.open(tmp_path / "sample_0007.png") as plot:
        assert plot.width > 0 and plot.height > 0


def test_missing_goal_does_not_create_fake_endpoint_distances() -> None:
    trajectory = np.zeros((2, 4), dtype=np.float32)
    metrics = compute_open_loop_sample_metrics(
        pred_traj=trajectory,
        gt_traj=trajectory,
        trajectory_representation="chunk_anchor",
        predicted_goal_text=None,
        gt_goal_text=None,
        instruction="wait",
        sample_id=8,
        enable_text_metrics=True,
    )

    assert metrics is not None
    stats = _stats()
    record_open_loop_sample_metrics(stats, metrics, enable_text_metrics=True)
    assert stats["ade"] == [0.0]
    assert stats["goal_success_20cm"] == []
    assert stats["goal_dir_success"] == []
    assert stats["strict_understander_success"] == []
    assert stats["pred_to_goal_dist"] == []
    assert stats["teacher_to_goal_dist"] == []
    assert stats["traj_better_than_teacher"] == []


def test_unrepresentable_goal_text_counts_as_a_failed_prediction() -> None:
    trajectory = np.zeros((2, 4), dtype=np.float32)
    prediction = GOAL_TEXT.replace("100", "1" + "0" * 329)
    metrics = compute_open_loop_sample_metrics(
        pred_traj=trajectory,
        gt_traj=trajectory,
        trajectory_representation="chunk_anchor",
        predicted_goal_text=prediction,
        gt_goal_text=GOAL_TEXT,
        instruction="move forward",
        sample_id=8,
        enable_text_metrics=True,
    )

    assert metrics.pred_goal_pt is None
    stats = _stats()
    record_open_loop_sample_metrics(stats, metrics, enable_text_metrics=True)
    assert stats["goal_dist"] == []
    assert stats["goal_success_20cm"] == [0]


def test_large_finite_text_goal_metrics_and_mean_remain_finite() -> None:
    trajectory = np.zeros((2, 4), dtype=np.float32)
    prediction = GOAL_TEXT.replace("100", "1" + "0" * 200)
    target = prediction.replace("forward", "backward")
    with np.errstate(over="raise", invalid="raise"):
        metrics = compute_open_loop_sample_metrics(
            pred_traj=trajectory,
            gt_traj=trajectory,
            trajectory_representation="chunk_anchor",
            predicted_goal_text=prediction,
            gt_goal_text=target,
            instruction="move forward",
            sample_id=8,
            enable_text_metrics=True,
            understander_state=np.zeros(4),
            generator_state=np.zeros(4),
        )
        assert format_open_loop_mean([1e306] * 256, ".6g") == "1e+306"

    assert metrics.goal_dist_error == pytest.approx(2e198)
    assert metrics.goal_angle_diff == pytest.approx(180.0)
    assert metrics.dist_pred_to_goal == pytest.approx(1e198)


def test_open_loop_config_carries_the_explicit_repo_root(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("EVAL_MODEL_PATH", raising=False)
    cfg = OpenLoopEvalConfig.from_env(tmp_path)
    assert cfg.repo_root == str(tmp_path.resolve())
    assert cfg.seed == 42
    assert cfg.inference_runtime is None


def test_batch_eval_explicit_output_is_the_final_directory(
    monkeypatch,
    tmp_path: Path,
) -> None:
    output = tmp_path / "requested"
    monkeypatch.delenv("EVAL_MODEL_PATH", raising=False)
    monkeypatch.setenv("EVAL_OUTPUT_DIR", str(output))
    monkeypatch.setenv("EVAL_BATCH_OUTPUT_PREFIX", str(tmp_path / "legacy"))

    cfg = OpenLoopEvalConfig.from_env(tmp_path)

    assert cfg.batch_output_directory("data.yaml") == output
    assert replace(cfg, output_is_exact=False).batch_output_directory("data.yaml") == tmp_path / "legacy_batch"


def test_batch_default_output_separates_same_named_checkpoints_and_data_yamls(monkeypatch, tmp_path):
    monkeypatch.delenv("EVAL_MODEL_PATH", raising=False)
    monkeypatch.delenv("EVAL_OUTPUT_DIR", raising=False)
    monkeypatch.delenv("EVAL_BATCH_OUTPUT_PREFIX", raising=False)
    cfg = replace(OpenLoopEvalConfig.from_env(tmp_path), model_path=str(tmp_path / "run1/checkpoint-10"))
    data_config = str(tmp_path / "first/data.yaml")
    output = cfg.batch_output_directory(data_config)

    assert output.parent == tmp_path / "outputs/eval"
    assert cfg.batch_output_directory(data_config) == output
    assert cfg.batch_output_directory(str(tmp_path / "second/data.yaml")) != output
    assert replace(cfg, model_path=str(tmp_path / "run2/checkpoint-10")).batch_output_directory(data_config) != output
    assert replace(cfg, dataset_path=str(tmp_path / "other-dataset")).batch_output_directory(data_config) != output


def test_eval_sample_selection_is_seeded_and_strict() -> None:
    first = select_eval_sample_indices(
        total_len=100,
        num_samples=5,
        seed=17,
        sample_indices=None,
        streaming_dataset=False,
    )
    second = select_eval_sample_indices(
        total_len=100,
        num_samples=5,
        seed=17,
        sample_indices=None,
        streaming_dataset=False,
    )
    assert first == second

    with pytest.raises(ValueError, match="out-of-range"):
        select_eval_sample_indices(
            total_len=10,
            num_samples=1,
            seed=17,
            sample_indices=(2, 10),
            streaming_dataset=False,
        )
    with pytest.raises(ValueError, match="duplicates"):
        select_eval_sample_indices(
            total_len=10,
            num_samples=1,
            seed=17,
            sample_indices=(2, 2),
            streaming_dataset=False,
        )
    with pytest.raises(ValueError, match="streaming datasets"):
        select_eval_sample_indices(
            total_len=10,
            num_samples=1,
            seed=17,
            sample_indices=(2,),
            streaming_dataset=True,
        )


def test_batch_eval_honors_explicit_sample_indices() -> None:
    assert select_eval_sample_indices(
        total_len=100,
        num_samples=2,
        seed=42,
        sample_indices=(70, 76, 89),
        streaming_dataset=False,
    ) == [70, 76, 89]


@pytest.mark.parametrize(
    ("sample_indices", "streaming", "message"),
    [
        ((1, 1), False, "duplicates"),
        ((100,), False, "out-of-range"),
        ((1,), True, "streaming datasets"),
    ],
)
def test_batch_eval_rejects_ambiguous_explicit_sample_indices(
    sample_indices: tuple[int, ...],
    streaming: bool,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        select_eval_sample_indices(
            total_len=100,
            num_samples=2,
            seed=42,
            sample_indices=sample_indices,
            streaming_dataset=streaming,
        )


def test_joint_position_contract_overrides_navigation_representation(tmp_path: Path) -> None:
    metadata = tmp_path / "vla_metadata.json"
    metadata.write_text(
        json.dumps(
            {
                "joint_position": {
                    "modalities": {
                        "action": {
                            "joint_position": {
                                "absolute": True,
                                "shape": [2],
                                "continuous": True,
                            }
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    contract = resolve_open_loop_action_space(metadata, fallback_action_dim=4)
    assert contract.kind == "joint_position"
    assert contract.is_absolute_target is True
    assert contract.action_dim == 2
    assert contract.dimension_names == ("d0", "d1")
    assert contract.delta_mask == (False, False)

    enriched = enrich_open_loop_action_space(
        contract,
        {
            "joint_position": {
                "modalities": {
                    "state": {"joint_position": {"shape": [2], "dimension_names": ["left.joint0", "right.joint0"]}},
                    "action": {
                        "joint_position": {
                            "absolute": True,
                            "shape": [2],
                            "dimension_names": ["left.joint0", "right.joint0"],
                        }
                    }
                }
            }
        },
    )
    assert enriched.dimension_names == ("left.joint0", "right.joint0")


def test_joint_position_contract_loads_chunk_anchor_delta_mask(tmp_path: Path) -> None:
    metadata = tmp_path / "vla_metadata.json"
    metadata.write_text(
        json.dumps(
            {
                "joint_position": {
                    "modalities": {
                        "action": {
                            "joint_position": {
                                "absolute": False,
                                "representation": "chunk_anchor",
                                "shape": [3],
                                "delta_mask": [True, True, False],
                            }
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    contract = resolve_open_loop_action_space(
        metadata,
        fallback_action_dim=4,
        online_policy_contract="manipulation",
        trajectory_representation="chunk_anchor",
    )
    assert contract.trajectory_representation == "chunk_anchor"
    assert contract.delta_mask == (True, True, False)
    assert contract.online_policy_contract == "manipulation"


def test_navigation_action_contract_supports_step_and_chunk_references(tmp_path: Path) -> None:
    metadata = tmp_path / "vla_metadata.json"
    metadata.write_text("{}\n", encoding="utf-8")

    relative = resolve_open_loop_action_space(
        metadata,
        fallback_action_dim=4,
        online_policy_contract="navigation",
        trajectory_representation="step_delta",
    )
    absolute = resolve_open_loop_action_space(
        metadata,
        fallback_action_dim=4,
        online_policy_contract="navigation",
        trajectory_representation="chunk_anchor",
    )

    assert relative.kind == "navigation_pose"
    assert relative.trajectory_representation == "step_delta"
    assert relative.online_policy_contract == "navigation"
    assert absolute.kind == "navigation_pose"
    assert absolute.trajectory_representation == "chunk_anchor"


@pytest.mark.parametrize(
    ("representation", "diagnostic"),
    [
        ("absolute", "Action representation"),
        ("absolute_target", "Navigation action representation"),
    ],
)
def test_invalid_navigation_checkpoint_action_contract_is_rejected(
    tmp_path: Path, representation, diagnostic,
) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "checkpoint_manifest.json").write_text(
        json.dumps(
            {
                "runtime": {
                    "online_policy_contract": "navigation",
                    "trajectory_representation": representation,
                }
            }
        ),
        encoding="utf-8",
    )
    metadata = checkpoint / "vla_metadata.json"
    metadata.write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match=diagnostic):
        resolve_checkpoint_open_loop_action_space(checkpoint, metadata, fallback_action_dim=4)


def test_open_loop_rejects_task_and_action_metadata_mismatch(tmp_path: Path) -> None:
    navigation_metadata = tmp_path / "navigation_metadata.json"
    navigation_metadata.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="joint_position action metadata is missing"):
        resolve_open_loop_action_space(
            navigation_metadata,
            fallback_action_dim=14,
            online_policy_contract="manipulation",
        )

    joint_metadata = tmp_path / "joint_metadata.json"
    joint_metadata.write_text(
        json.dumps(
            {
                "joint_position": {
                    "modalities": {
                        "action": {
                            "joint_position": {
                                "absolute": True,
                                "shape": [2],
                            }
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="joint_position action metadata is present"):
        resolve_open_loop_action_space(
            joint_metadata,
            fallback_action_dim=2,
            online_policy_contract="navigation",
        )


def test_open_loop_rejects_runtime_and_joint_representation_mismatch(tmp_path: Path) -> None:
    metadata = tmp_path / "vla_metadata.json"
    metadata.write_text(
        json.dumps(
            {
                "joint_position": {
                    "modalities": {
                        "action": {
                            "joint_position": {
                                "absolute": True,
                                "shape": [2],
                            }
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="trajectory representations disagree"):
        resolve_open_loop_action_space(
            metadata,
            fallback_action_dim=2,
            online_policy_contract="manipulation",
            trajectory_representation="step_delta",
        )


def test_joint_position_metrics_use_each_dimension() -> None:
    target = np.asarray([[0.0, 1.0], [1.0, 2.0], [9.0, 9.0]], dtype=np.float32)
    predicted = np.asarray([[0.5, 0.0], [1.5, 4.0], [-9.0, -9.0]], dtype=np.float32)
    metrics = compute_joint_position_metrics(predicted, target, valid_steps=2)

    assert metrics.valid_steps == 2
    assert metrics.per_dimension_mae == (0.5, 1.5)
    assert metrics.final_mae == 1.25
    summary = summarize_joint_position_metrics(
        [metrics],
        dimension_names=("left.joint0", "right.joint0"),
    )
    assert summary["per_dimension_mae"] == [0.5, 1.5]


def test_joint_position_metrics_keep_large_float32_errors_finite():
    predicted = np.array([[0.0], [np.nan]], dtype=np.float32)
    target = np.array([[1e20], [np.nan]], dtype=np.float32)

    metrics = compute_joint_position_metrics(predicted, target, valid_steps=1)

    assert metrics.rmse == pytest.approx(1e20)
    assert summarize_joint_position_metrics([metrics], dimension_names=("joint",))["mean_rmse"] == metrics.rmse
    with pytest.raises(ValueError, match="finite prediction and target"):
        compute_joint_position_metrics(predicted, target)


def test_joint_position_animation_uses_registered_cobot_fk(tmp_path: Path) -> None:
    horizon = 3
    state_names = tuple(
        f"arm.jointStatePosition.puppet{side}.joint{index}"
        for side in ("Left", "Right")
        for index in range(7)
    )
    action_names = tuple(
        f"arm.jointStatePosition.master{side}.joint{index}"
        for side in ("Left", "Right")
        for index in range(7)
    )
    state = np.zeros((horizon, 14), dtype=np.float64)
    target = np.zeros((horizon, 14), dtype=np.float64)
    predicted = np.zeros((horizon, 14), dtype=np.float64)
    target[:, 1] = [0.0, 0.25, 0.5]
    target[:, 8] = [0.0, -0.2, -0.4]
    predicted[:, 1] = [0.0, 0.18, 0.36]
    predicted[:, 8] = [0.0, -0.12, -0.24]
    features = {
        "observation.state": {"names": [list(state_names)]},
        "action": {"names": [list(action_names)]},
    }

    default_scene = derive_kinematic_scene(
        {"observation.state": state, "action": target},
        features=features,
        robot_type="cobot_magic",
    )
    assert [item.source_type for item in default_scene.articulations] == ["state"]
    target_scene = derive_kinematic_scene(
        {"observation.state": state, "action": target},
        features=features,
        robot_type="cobot_magic",
        include_action_articulation=True,
    )
    pred_scene = derive_kinematic_scene(
        {"observation.state": state, "action": predicted},
        features=features,
        robot_type="cobot_magic",
        include_action_articulation=True,
    )
    action_skeleton = next(
        item for item in target_scene.articulations if item.source_type == "action"
    )
    assert action_skeleton.points.shape == (horizon, 15, 3)
    assert len(action_skeleton.edges) == 14

    metrics = compute_joint_position_metrics(predicted, target)
    output = tmp_path / "sample_000003.gif"
    save_joint_position_comparison_animation(
        output,
        rgb_views={
            "base": np.zeros((24, 32, 3), dtype=np.uint8),
            "left_wrist": np.full((24, 32, 3), 96, dtype=np.uint8),
            "right_wrist": np.full((24, 32, 3), 192, dtype=np.uint8),
        },
        pred=predicted,
        target=target,
        dimension_names=action_names,
        metrics=metrics,
        pred_scene=pred_scene,
        target_scene=target_scene,
        instruction="place cube",
        sample_id=3,
        source_fps=30.0,
        playback_fps=4,
    )
    assert output.stat().st_size > 10_000
    assert not list(tmp_path.glob("*.png"))
    with Image.open(output) as image:
        assert image.n_frames == horizon + 1
        assert image.height > image.width
        frames = []
        for frame in range(image.n_frames):
            image.seek(frame)
            frames.append(np.asarray(image.convert("RGB"), dtype=np.uint8))
    assert all(float(np.std(frame)) > 10.0 for frame in frames)
    static_height = frames[0].shape[0] // 2
    assert all(np.array_equal(frames[0][:static_height], frame[:static_height]) for frame in frames[1:])
    assert not np.array_equal(frames[0], frames[1])
    assert not np.array_equal(frames[0], frames[-1])


def test_joint_position_visualization_falls_back_to_one_frame_gif(tmp_path: Path) -> None:
    target = np.asarray([[0.0, 1.0], [1.0, 2.0]], dtype=np.float32)
    predicted = np.asarray([[0.5, 0.0], [1.5, 4.0]], dtype=np.float32)
    output = tmp_path / "sample_000004.gif"

    save_joint_position_comparison_animation(
        output,
        rgb_views={"base": np.zeros((8, 8, 3), dtype=np.uint8)},
        pred=predicted,
        target=target,
        dimension_names=("left.joint0", "right.joint0"),
        metrics=compute_joint_position_metrics(predicted, target),
        pred_scene=None,
        target_scene=None,
        instruction="place cube",
        sample_id=4,
        source_fps=30.0,
    )

    with Image.open(output) as image:
        assert image.n_frames == 1
    assert not list(tmp_path.glob("*.png"))

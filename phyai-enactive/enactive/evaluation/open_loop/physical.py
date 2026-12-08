"""Production-path open-loop evaluation for physical action policies."""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from itertools import islice
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint
from enactive.core.common.file_lock import FileLock
from enactive.core.common.json_utils import atomic_write_text
from enactive.core.common.action_representation import ABSOLUTE_TARGET
from enactive.core.common.joint_action import JointPositionActionContract, validate_joint_delta_mask
from enactive.core.common.action_chunking import (
    model_supports_action_prefix_conditioning,
    model_supports_action_prefix_guidance,
    resolve_action_chunking_mode,
    resolve_rtc_strategy,
    resolve_rtc_overlap_window,
    rtc_strategy_max_prefix_steps,
    supported_action_chunking_modes,
    supported_rtc_strategies,
)
from enactive.data.trajectory.studio.kinematics import (
    KINEMATIC_MODEL_REGISTRY,
    DerivedKinematicScene,
    KinematicModel,
    derive_kinematic_scene,
)
from enactive.core.geometry.robot_description import (
    load_dataset_kinematic_models,
)
from enactive.evaluation.open_loop.action_space import (
    OpenLoopActionSpace,
    enrich_open_loop_action_space,
)
from enactive.evaluation.open_loop.artifacts import (
    DETAILED_METRICS_FILENAME,
    EVAL_INDICES_FILENAME,
    JOINT_METRICS_FILENAME,
    clear_open_loop_results,
)
from enactive.evaluation.open_loop.joint_position import (
    JointPositionSampleMetrics,
    compute_joint_position_metrics,
    save_joint_position_comparison_animation,
    summarize_joint_position_metrics,
)
from enactive.evaluation.open_loop.runtime import patch_eval_config_with_checkpoint_normalization
from enactive.runtime.inference.common.precision import load_inference_runtime


@dataclass(frozen=True)
class _JointKinematicContext:
    robot_type: str
    state_dimension_names: tuple[str, ...]
    action_dimension_names: tuple[str, ...]
    models: tuple[KinematicModel, ...]
    source_fps: float


def _joint_kinematic_context(build) -> _JointKinematicContext:
    root = build.checkpoint_metadata.get("joint_position")
    modalities = root.get("modalities") if isinstance(root, dict) else None
    state_modalities = modalities.get("state") if isinstance(modalities, dict) else None
    action_modalities = modalities.get("action") if isinstance(modalities, dict) else None
    state = state_modalities.get("joint_position") if isinstance(state_modalities, dict) else None
    action = action_modalities.get("joint_position") if isinstance(action_modalities, dict) else None
    state_names = state.get("dimension_names") if isinstance(state, dict) else None
    action_names = action.get("dimension_names") if isinstance(action, dict) else None
    if not isinstance(state_names, list) or not all(isinstance(item, str) for item in state_names):
        raise ValueError("Joint-position data metadata is missing state dimension_names")
    if not isinstance(action_names, list) or not all(isinstance(item, str) for item in action_names):
        raise ValueError("Joint-position data metadata is missing action dimension_names")
    dataset = build.train_dataset
    info = getattr(dataset, "info", None)
    dataset_root = getattr(dataset, "root", None)
    if not isinstance(info, dict) or dataset_root is None:
        raise ValueError("Joint-position kinematics requires dataset info and root metadata")
    local_models = load_dataset_kinematic_models(dataset_root, info)
    return _JointKinematicContext(
        robot_type=str(root.get("robot_type") or info.get("robot_type") or "unknown"),
        state_dimension_names=tuple(state_names),
        action_dimension_names=tuple(action_names),
        models=local_models or KINEMATIC_MODEL_REGISTRY,
        source_fps=float(getattr(dataset, "fps", info.get("fps") or 1.0)),
    )


def _derive_action_scene(
    context: _JointKinematicContext,
    *,
    state: np.ndarray,
    actions: np.ndarray,
) -> DerivedKinematicScene:
    action_chunk = np.asarray(actions, dtype=np.float64)
    current_state = np.asarray(state, dtype=np.float64).reshape(-1)
    if action_chunk.ndim != 2:
        raise ValueError(f"Joint-position kinematics requires [step, dim] actions, got {action_chunk.shape}")
    if len(current_state) != len(context.state_dimension_names):
        raise ValueError("State width differs from the registered kinematic state metadata")
    if action_chunk.shape[1] != len(context.action_dimension_names):
        raise ValueError("Action width differs from the registered kinematic action metadata")
    frame_count = len(action_chunk)
    return derive_kinematic_scene(
        {
            "observation.state": np.repeat(current_state[None, :], frame_count, axis=0),
            "action": action_chunk,
        },
        features={
            "observation.state": {"names": [list(context.state_dimension_names)]},
            "action": {"names": [list(context.action_dimension_names)]},
        },
        robot_type=context.robot_type,
        models=context.models,
        include_action_articulation=True,
    )


def _has_action_articulation(scene: DerivedKinematicScene) -> bool:
    return any(item.source_type == "action" for item in scene.articulations)


def _select_indices(
    total: int,
    *,
    sample_count: int,
    explicit: list[int] | None,
    seed: int,
) -> list[int]:
    if total <= 0:
        raise ValueError("Open-loop evaluation dataset is empty")
    if explicit:
        if len(set(explicit)) != len(explicit):
            raise ValueError("Open-loop sample indices must not contain duplicates")
        invalid = [index for index in explicit if index < 0 or index >= total]
        if invalid:
            raise ValueError(f"Open-loop sample indices are outside [0, {total}): {invalid}")
        return [int(index) for index in explicit]
    count = min(sample_count, total)
    generator = np.random.default_rng(int(seed))
    return sorted(int(index) for index in generator.choice(total, size=count, replace=False))


def _valid_action_steps(sample: dict[str, Any], horizon: int) -> int:
    metadata = sample.get("sample_meta")
    raw_padding = metadata.get("action_is_pad") if isinstance(metadata, dict) else None
    if raw_padding is None:
        return int(horizon)
    padding = np.asarray(raw_padding, dtype=np.bool_).reshape(-1)
    if padding.shape[0] != horizon:
        raise ValueError(
            f"action_is_pad has {padding.shape[0]} steps for action horizon {horizon}"
        )
    padded_indices = np.flatnonzero(padding)
    valid_steps = int(padded_indices[0]) if padded_indices.size else int(horizon)
    if valid_steps <= 0 or np.any(~padding[valid_steps:]):
        raise ValueError("action_is_pad must describe a non-empty prefix followed by padding")
    return valid_steps


def _output_directory(cfg, st) -> Path:
    explicit = os.environ.get("EVAL_OUTPUT_DIR", "").strip()
    if explicit:
        return Path(explicit).expanduser().resolve()
    dataset_name = (
        Path(st.vla_primary_dataset_path).name
        if st.vla_primary_dataset_path
        else Path(st.metadata_config_path).stem
    )
    return (
        Path(cfg.eval_output_base).expanduser().resolve()
        / dataset_name
        / Path(st.model_path).name
        / "joint_position"
    )


def _build_physical_dataset(
    st,
    *,
    seed: int,
    trajectory_representation: str,
    logger: logging.Logger,
):
    from enactive.data.trajectory.joint_position import JOINT_POSITION_PHYSICAL_CONTRACT
    from enactive.data.vla import build_vla_data, resolve_trajectory_representation_from_config
    from enactive.evaluation.open_loop.dataset_resolution import load_eval_dataset_config
    from enactive.runtime.inference.common.checkpoint import resolve_visual_memory_config

    raw_config = load_eval_dataset_config(
        st.metadata_config_path,
        repo_root=st.repo_root,
        dataset_path=st.eval_dataset_path,
        dataset_config=st.eval_data_config,
        dataset_backend=st.dataset_backend,
    )
    data_representation = resolve_trajectory_representation_from_config(raw_config)
    if data_representation != trajectory_representation:
        raise ValueError(
            f"Evaluation Data trajectory_representation={data_representation!r} differs from checkpoint {trajectory_representation!r}"
        )
    config_data = patch_eval_config_with_checkpoint_normalization(
        raw_config,
        st.model_path,
    )[0]
    eval_data_args = SimpleNamespace(
        visual_memory_config=resolve_visual_memory_config(st.model_path),
        memory_size=None,
        understander_memory_size=None,
        memory_step=None,
        goal_step=None,
        group_by_vla_length=False,
    )
    eval_training_args = SimpleNamespace(
        eval_strategy="no",
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        world_size=1,
        process_index=0,
        seed=int(seed),
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
    )
    build = build_vla_data(
        config_path=st.metadata_config_path,
        config_data=config_data,
        requested_backend=st.dataset_backend,
        data_args=eval_data_args,
        training_args=eval_training_args,
        traj_repr=trajectory_representation,
        resolved_inject_rel_pose_generator=False,
        world_size=1,
        rank=0,
        is_main_process=True,
        # Physical trajectory builders own their state/action transform contract.
        # The legacy transform metadata parser is navigation-specific ("drone").
        transform_metadata=None,
        eval_mode=True,
        inspect_sample=False,
    )
    if build.sample_contract != JOINT_POSITION_PHYSICAL_CONTRACT:
        raise ValueError(
            f"Joint-position evaluation requires sample contract {JOINT_POSITION_PHYSICAL_CONTRACT!r}, got {build.sample_contract!r}"
        )
    if not hasattr(build.train_dataset, "__getitem__"):
        raise ValueError("Physical open-loop evaluation currently requires a map-style dataset")
    logger.info(
        "Physical evaluation dataset ready: contract=%s samples=%s",
        build.sample_contract,
        len(build.train_dataset),
    )
    return build


def _load_policy_runtime(cfg, st, *, logger: logging.Logger):
    from enactive.modeling.models.common.registry import load_enactive_model
    from enactive.runtime.inference.common.checkpoint import resolve_visual_memory_config

    checkpoint = Path(st.model_path).expanduser().resolve()
    manifest = validate_loadable_policy_checkpoint(checkpoint)
    runtime = load_inference_runtime(cfg.inference_runtime)
    device = torch.device(st.device)
    runtime.precision.validate_device(device)
    model = load_enactive_model(
        str(checkpoint),
        torch_dtype="auto",
    )
    visual_memory_resolution: dict[str, Any] = {}
    model.set_visual_memory_config(
        resolve_visual_memory_config(checkpoint, diagnostics=visual_memory_resolution)
    )
    runtime.precision.validate_model(model)
    model.to(device)
    model.eval()
    configure_inference = getattr(model, "configure_inference_runtime", None)
    if not callable(configure_inference):
        if runtime.compile_mode != "none":
            raise ValueError(
                f"Loaded model does not support inference.compile_mode={runtime.compile_mode!r}"
            )
    else:
        configure_inference(
            compile_mode=runtime.compile_mode,
            training=False,
        )
    hooks = {
        name: getattr(model, name, None)
        for name in (
            "configure_policy_input_runtime",
            "build_policy_inputs",
            "infer_policy",
            "decode_policy_actions",
        )
    }
    missing = [name for name, hook in hooks.items() if not callable(hook)]
    if missing:
        raise ValueError(
            "Checkpoint does not provide the physical policy runtime hooks required by open-loop "
            f"evaluation: {missing}"
        )
    configure_hook = hooks["configure_policy_input_runtime"]
    runtime_kwargs = {
        "checkpoint": checkpoint,
        "manifest": manifest,
        "num_inference_steps": st.num_inference_steps,
    }
    if "prompt_path" in inspect.signature(configure_hook).parameters:
        runtime_kwargs["prompt_path"] = st.prompt_path
    runtime_metadata = configure_hook(**runtime_kwargs)
    runtime_metadata["visual_memory_history_resolution"] = visual_memory_resolution
    logger.info(
        "Physical policy runtime ready: device=%s compute=%s horizon=%s dim=%s",
        device,
        runtime.precision.compute_precision,
        runtime_metadata.get("policy_action_horizon"),
        runtime_metadata.get("policy_action_dim"),
    )
    return model, runtime, device, runtime_metadata


def run_joint_position_open_loop(
    cfg,
    st,
    action_space: OpenLoopActionSpace,
    *,
    logger: logging.Logger,
) -> Path:
    """Evaluate a joint-position checkpoint through its deployment-time model hooks."""

    if not action_space.is_joint_position:
        raise ValueError("Joint-position open-loop evaluation requires joint-position actions")
    if not st.sample_indices and st.num_test_samples <= 0:
        raise ValueError("Joint-position open-loop --samples must be positive")
    output_dir = _output_directory(cfg, st)
    output_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(output_dir / ".open_loop.lock"):
        return _run_joint_position_open_loop(cfg, st, action_space, output_dir=output_dir, logger=logger)


def _run_joint_position_open_loop(
    cfg,
    st,
    action_space: OpenLoopActionSpace,
    *,
    output_dir: Path,
    logger: logging.Logger,
) -> Path:
    build = _build_physical_dataset(
        st,
        seed=cfg.seed,
        trajectory_representation=action_space.trajectory_representation,
        logger=logger,
    )
    action_space = enrich_open_loop_action_space(action_space, build.checkpoint_metadata)
    if action_space.action_dim != int(getattr(build.train_dataset, "action_dim", -1)):
        raise ValueError(
            "Checkpoint and evaluation dataset action dimensions differ: "
            f"checkpoint={action_space.action_dim}, data={getattr(build.train_dataset, 'action_dim', None)}"
        )

    model, runtime, device, runtime_metadata = _load_policy_runtime(cfg, st, logger=logger)
    if int(runtime_metadata["policy_action_dim"]) != action_space.action_dim:
        raise ValueError(
            "Decoded policy action dimension differs from checkpoint action metadata: "
            f"runtime={runtime_metadata['policy_action_dim']}, metadata={action_space.action_dim}"
        )
    runtime_representation = runtime_metadata.get("model_action_representation")
    if (
        runtime_representation is not None
        and str(runtime_representation) != action_space.trajectory_representation
    ):
        raise ValueError(
            "Policy runtime and checkpoint action representations differ: "
            f"runtime={runtime_representation!r}, "
            f"metadata={action_space.trajectory_representation!r}"
        )
    for field, expected in (
        ("decoded_action_representation", ABSOLUTE_TARGET),
        ("model_action_reference_frame", action_space.reference_frame),
        ("action_reference_frame", action_space.reference_frame),
    ):
        if field in runtime_metadata and runtime_metadata[field] != expected:
            raise ValueError(f"Policy runtime {field}={runtime_metadata[field]!r} differs from expected {expected!r}")
    if "joint_delta_mask" in runtime_metadata:
        runtime_mask = validate_joint_delta_mask(runtime_metadata["joint_delta_mask"], action_dim=action_space.action_dim)
        if runtime_mask != action_space.delta_mask:
            raise ValueError("Policy runtime joint_delta_mask differs from checkpoint action metadata")
    trained_delay = int(runtime_metadata.get("rtc_training_max_delay_steps", 0))
    action_prefix_conditioning = model_supports_action_prefix_conditioning(model)
    action_prefix_guidance = model_supports_action_prefix_guidance(model)
    runtime_status = {
        "action_chunking_modes": supported_action_chunking_modes(
            action_prefix_conditioning=action_prefix_conditioning,
            action_prefix_guidance=action_prefix_guidance,
            trained_delay=trained_delay,
        ),
        "rtc_strategies": supported_rtc_strategies(
            action_prefix_conditioning=action_prefix_conditioning,
            action_prefix_guidance=action_prefix_guidance,
            trained_delay=trained_delay,
        ),
        **runtime_metadata,
    }
    action_chunking = resolve_action_chunking_mode(
        cfg.action_chunking,
        runtime_status,
        rtc_strategy=cfg.rtc_strategy,
    )
    rtc_strategy = resolve_rtc_strategy(
        cfg.rtc_strategy,
        runtime_status,
        action_chunking=action_chunking,
    )
    expected_horizon = int(runtime_metadata["policy_action_horizon"])
    execute_horizon = int(
        cfg.action_execute_horizon
        if cfg.action_execute_horizon is not None
        else max(1, expected_horizon // 2)
    )
    if not 1 <= execute_horizon <= expected_horizon:
        raise ValueError(
            "Open-loop action_execute_horizon must be within the policy horizon: "
            f"execute={execute_horizon}, horizon={expected_horizon}"
        )
    rtc_overlap_start = 0
    rtc_overlap_count = 0
    if action_chunking == "rtc":
        if rtc_strategy is None:
            raise ValueError("RTC open-loop did not resolve an RTC strategy")
        rtc_max_prefix_steps = rtc_strategy_max_prefix_steps(
            rtc_strategy,
            runtime_status,
            action_horizon=expected_horizon,
            requested_max_prefix_steps=cfg.rtc_max_prefix_steps,
        )
        rtc_overlap_start, rtc_overlap_count = resolve_rtc_overlap_window(
            action_horizon=expected_horizon,
            execute_horizon=execute_horizon,
            max_prefix_steps=rtc_max_prefix_steps,
        )
    action_contract = JointPositionActionContract(
        action_dim=action_space.action_dim,
        representation=action_space.trajectory_representation,
        delta_mask=(
            action_space.delta_mask
            if action_space.delta_mask
            else (False,) * action_space.action_dim
        ),
        dimension_names=action_space.dimension_names,
        reference_frame=action_space.reference_frame,
    )
    if action_chunking == "rtc" and not st.sample_indices:
        indices = list(
            islice(
                build.train_dataset.iter_episode_indices(step=execute_horizon),
                st.num_test_samples,
            )
        )
    else:
        indices = _select_indices(
            len(build.train_dataset),
            sample_count=st.num_test_samples,
            explicit=st.sample_indices,
            seed=cfg.seed,
        )
    if not indices:
        raise ValueError("Joint-position open-loop selected no samples")
    clear_open_loop_results(output_dir)
    metrics_path = output_dir / JOINT_METRICS_FILENAME
    detail_path = output_dir / DETAILED_METRICS_FILENAME
    atomic_write_text(
        output_dir / EVAL_INDICES_FILENAME,
        json.dumps(
            {
                "seed": cfg.seed,
                "indices": indices,
                "action_chunking": action_chunking,
                "rtc_strategy": rtc_strategy,
                "rtc_max_prefix_steps": cfg.rtc_max_prefix_steps,
                "action_execute_horizon": execute_horizon,
            },
            indent=2,
        )
        + "\n",
    )

    sample_metrics: list[JointPositionSampleMetrics] = []
    sample_records: list[dict[str, Any]] = []
    kinematic_context = _joint_kinematic_context(build) if st.save_plots and action_space.reference_frame == "robot" else None
    visualization_generated = 0
    animation_generated = 0
    animation_skip_reason: str | None = None
    compute_dtype = runtime.precision.compute_dtype
    previous_prediction: np.ndarray | None = None
    previous_episode = None
    previous_frame = None
    eval_context = (
        torch.enable_grad
        if action_chunking == "rtc" and rtc_strategy == "training_free"
        else torch.inference_mode
    )
    with eval_context():
        for ordinal, sample_index in enumerate(indices, start=1):
            sample = build.train_dataset[sample_index]
            target_model = np.asarray(sample["actions"], dtype=np.float32)
            if target_model.shape != (expected_horizon, action_space.action_dim):
                raise ValueError(
                    f"Sample {sample_index} action shape {target_model.shape} does not match "
                    f"policy {(expected_horizon, action_space.action_dim)}"
                )
            torch.manual_seed(int(cfg.seed) + int(sample_index))
            if device.type == "cuda":
                torch.cuda.manual_seed_all(int(cfg.seed) + int(sample_index))
            inputs = model.build_policy_inputs(
                instruction=str(sample["instruction"]),
                rgb_views=sample["rgb_views"],
                proprio_state=np.asarray(sample["state"], dtype=np.float32),
                device=device,
                **{
                    key: sample[key]
                    for key in ("visual_memory_frames", "visual_memory_frame_gaps")
                    if sample.get(key) is not None
                },
            )
            sample_meta = sample.get("sample_meta") or {}
            episode_identity = (
                sample_meta.get("mixture_component_index"),
                sample_meta.get("episode_index"),
            )
            frame_index = sample_meta.get("frame_index")
            is_rtc_continuation = (
                action_chunking == "rtc"
                and previous_prediction is not None
                and episode_identity == previous_episode
                and isinstance(frame_index, int)
                and isinstance(previous_frame, int)
                and frame_index == previous_frame + execute_horizon
            )
            rtc_prefix_length = 0
            if is_rtc_continuation:
                prefix = previous_prediction[
                    rtc_overlap_start : rtc_overlap_start + rtc_overlap_count
                ]
                if prefix.shape[0] > 0:
                    inputs["action_prefix"] = model.encode_policy_action_prefix(
                        prefix,
                        proprio_state=np.asarray(sample["state"], dtype=np.float32),
                        device=device,
                    )
                    rtc_prefix_length = int(prefix.shape[0])
                    inputs["action_prefix_length"] = rtc_prefix_length
                    inputs["action_prefix_strategy"] = rtc_strategy
            with torch.autocast(
                device_type=device.type,
                dtype=compute_dtype,
                enabled=compute_dtype != torch.float32,
            ):
                output = model.infer_policy(inputs)
            predicted_absolute = np.asarray(
                model.decode_policy_actions(
                    output,
                    proprio_state=np.asarray(sample["state"], dtype=np.float32),
                ),
                dtype=np.float32,
            )
            if action_chunking == "rtc":
                previous_prediction = predicted_absolute.copy()
                previous_episode = episode_identity
                previous_frame = frame_index
            current_state = np.asarray(sample["state"], dtype=np.float32)
            predicted_model = action_contract.to_model_space(
                predicted_absolute,
                current_state,
            )
            target_absolute = action_contract.to_absolute(target_model, current_state)
            valid_steps = _valid_action_steps(sample, expected_horizon)
            metrics = compute_joint_position_metrics(
                predicted_absolute,
                target_absolute,
                valid_steps=valid_steps,
            )
            sample_metrics.append(metrics)
            record = {
                "sample_index": int(sample_index),
                "instruction": str(sample["instruction"]),
                "metrics": metrics.as_dict(),
                "action_chunking": action_chunking,
                "rtc_strategy": rtc_strategy,
                "rtc_prefix_length": rtc_prefix_length,
                # Keep the established fields in deployment-ready absolute
                # coordinates and expose model-space values explicitly.
                "prediction": predicted_absolute[:valid_steps].tolist(),
                "target": target_absolute[:valid_steps].tolist(),
                "prediction_model_space": predicted_model[:valid_steps].tolist(),
                "target_model_space": target_model[:valid_steps].tolist(),
                "sample_meta": {
                    key: value
                    for key, value in (sample.get("sample_meta") or {}).items()
                    if key not in {"action_is_pad"}
                    and isinstance(value, (str, int, float, bool, type(None)))
                },
            }
            sample_records.append(record)
            if st.save_plots:
                pred_scene = target_scene = None
                if kinematic_context is not None:
                    pred_scene = _derive_action_scene(kinematic_context, state=sample["state"], actions=predicted_absolute[:valid_steps])
                    target_scene = _derive_action_scene(kinematic_context, state=sample["state"], actions=target_absolute[:valid_steps])
                    if _has_action_articulation(pred_scene) and _has_action_articulation(target_scene):
                        animation_generated += 1
                    else:
                        pred_scene = target_scene = None
                        animation_skip_reason = "No exact registered kinematic model matched robot_type plus complete state/action axis names"
                else:
                    animation_skip_reason = "Robot FK requires targets in the robot reference frame"
                visualization_name = f"sample_{sample_index:06d}.gif"
                save_joint_position_comparison_animation(
                    output_dir / visualization_name,
                    rgb_views=sample["rgb_views"],
                    pred=predicted_absolute,
                    target=target_absolute,
                    dimension_names=action_space.dimension_names,
                    metrics=metrics,
                    pred_scene=pred_scene,
                    target_scene=target_scene,
                    instruction=str(sample["instruction"]),
                    sample_id=sample_index,
                    source_fps=kinematic_context.source_fps if kinematic_context else float(build.train_dataset.fps),
                )
                record["visualization"] = visualization_name
                visualization_generated += 1
            logger.info(
                "Joint open-loop %s/%s sample=%s valid_steps=%s MAE=%.6f RMSE=%.6f final_MAE=%.6f",
                ordinal,
                len(indices),
                sample_index,
                valid_steps,
                metrics.mae,
                metrics.rmse,
                metrics.final_mae,
            )

    if animation_skip_reason is not None:
        logger.warning("Joint skeleton animations skipped: %s", animation_skip_reason)

    summary = summarize_joint_position_metrics(
        sample_metrics,
        dimension_names=action_space.dimension_names,
    )
    payload = {
        "schema": "enactive_open_loop_joint_position",
        "version": 3,
        "checkpoint": str(Path(st.model_path).expanduser().resolve()),
        "dataset_config": str(Path(st.metadata_config_path).expanduser().resolve()),
        "action_space": {
            "kind": action_space.kind,
            "representation": action_space.representation,
            "trajectory_representation": action_space.trajectory_representation,
            "delta_mask": list(action_space.delta_mask),
            "reference_frame": action_space.reference_frame,
            "robot_type": action_space.robot_type,
            "action_dim": action_space.action_dim,
            "dimension_names": list(action_space.dimension_names),
            "units": list(action_space.action_identity.units),
            "state_dimension_names": list(action_space.state_identity.names),
        },
        "metric_space": "absolute_joint_position",
        "runtime": {
            **runtime.precision.as_dict(),
            "compile_mode": runtime.compile_mode,
            "num_inference_steps": st.num_inference_steps,
            "seed": cfg.seed,
            "visual_memory_history_resolution": runtime_metadata.get("visual_memory_history_resolution", {}),
        },
        "visualization": {
            "enabled": bool(st.save_plots),
            "format": "gif",
            "layout": "static_observations_and_joint_curves_above_kinematic_animation",
            "generated_count": visualization_generated,
        },
        "kinematic_animation": {
            "enabled": bool(st.save_plots),
            "format": "gif",
            "robot_type": action_space.robot_type,
            "coordinate_frame": "registered_support_frame_flu_meters",
            "generated_count": animation_generated,
            "skip_reason": animation_skip_reason,
        },
        "summary": summary,
        "samples": sample_records,
    }
    report_lines = [
        "Joint-position Open-loop Evaluation",
        f"Checkpoint: {payload['checkpoint']}",
        f"Samples: {summary['sample_count']}",
        f"Mean MAE: {summary['mean_mae']:.6f}",
        f"Mean RMSE: {summary['mean_rmse']:.6f}",
        f"Mean final-step MAE: {summary['mean_final_mae']:.6f}",
        f"Maximum absolute error: {summary['max_abs_error']:.6f}",
        "",
        "Per-dimension metrics:",
        "dim  name  MAE  RMSE  final_abs_error",
    ]
    for index, name in enumerate(action_space.dimension_names):
        report_lines.append(
            f"{index:>3}  {name}  {summary['per_dimension_mae'][index]:.6f}  "
            f"{summary['per_dimension_rmse'][index]:.6f}  "
            f"{summary['per_dimension_final_abs_error'][index]:.6f}"
        )
    clear_caches = getattr(build.train_dataset, "clear_runtime_caches", None)
    if callable(clear_caches):
        clear_caches()
    metrics_json = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    atomic_write_text(detail_path, "\n".join(report_lines) + "\n")
    atomic_write_text(metrics_path, metrics_json)
    logger.info("Joint-position open-loop evaluation saved to %s", output_dir)
    return output_dir


__all__ = ["run_joint_position_open_loop"]

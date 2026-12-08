#!/usr/bin/env python3
"""Unified Enactive deployment client -- one thin CLI, simulator-owned clients.

The same client loop (get observation -> POST /act -> execute actions) drives a
real Unitree Go2, Habitat, MuJoCo, or UE, selected with
``--backend``. Every simulator client emits the policy-server wire observation,
so the Enactive online policy server (which reuses the model's ``get_action``) is unaware of
which embodiment is connected: one server, many clients.

The Go2 backend starts the RealSense D435i IN-PROCESS (pyrealsense2) -- no
separate ``ros2 launch`` terminal.

Examples
--------
Real robot (Go2 + auto camera)::

    uv run python -m cli online client --backend go2 \
        --server-url http://<server_ip>:9998/act --instruction "Walk to the door"

Habitat dashboard::

    uv run python -m cli online client --backend habitat \
        --server-url http://127.0.0.1:9998/act --dashboard --dashboard-port 18080

Server (embodiment-agnostic, reuses get_action) -- see run_server.sh.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from enactive.runtime.client.deploy import DEPLOYMENT_FAILURE_REASONS, run_episodes  # noqa: E402
from enactive.runtime.client.policy import EnactiveServerClient  # noqa: E402
from enactive.core.common.action_chunking import RTC_STRATEGY_CLI_CHOICES  # noqa: E402
from enactive.core.common.navigation_normalization import NAVIGATION_TASKS  # noqa: E402
from enactive.runtime.client.rollout_capture import RolloutCaptureConfig, RolloutCaptureSession  # noqa: E402
from enactive.runtime.simulator import SIMULATOR_CLIENTS, create_simulator_client  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--navigation-task", choices=NAVIGATION_TASKS)
    p.add_argument("--backend", required=True, choices=SIMULATOR_CLIENTS, help="registered simulator/client backend")
    p.add_argument(
        "--server-url", default="http://127.0.0.1:9998/act", help="Enactive online policy server /act endpoint"
    )
    p.add_argument(
        "--server-debug-output",
        default="",
        help="optional server-side debug dir path; must be writable on the server host",
    )
    p.add_argument(
        "--instruction",
        default="",
        help="task instruction; an empty value uses the live backend default",
    )
    p.add_argument("--num-episodes", type=int, default=10, help="episodes (habitat / ue)")
    p.add_argument(
        "--episode-indices-file",
        help="dataset-backed simulator episode indices JSON file",
    )
    p.add_argument("--output", default="output/deploy_run", help="output dir for artifacts")
    p.add_argument("--max-act-calls", type=int, help="positive /act call limit; defaults to the backend budget or 60")
    p.add_argument("--camera-height", type=float, default=0.88, help="camera height (m) in pose")
    p.add_argument("--save-snapshots", action="store_true", help="save per-step frames and episode videos")
    p.add_argument(
        "--disable-motion",
        action="store_true",
        help="disable AGX Cobot / ARX motion commands (default: motion enabled)",
    )
    p.add_argument("--human-intervention", action="store_true", help="enable audited human takeover within one raw episode; requires capture and motion; no RTC")
    p.add_argument("--video-fps", type=float, default=2.0, help="episode video fps (1 frame / act call)")
    # live web dashboard (FPV stream + projected 8-pt trajectory)
    p.add_argument("--dashboard", action="store_true", help="serve a live FPV web dashboard on the client")
    p.add_argument(
        "--rlt-executor-token-file", type=Path,
        help="Use this token file for the RLT executor on the loopback Dashboard.",
    )
    p.add_argument(
        "--collect-rollout",
        action="store_true",
        help="record a continuous robot rollout and enable dashboard labeling",
    )
    p.add_argument("--rollout-dir", default="outputs/rollout_raw", help="raw rollout dataset root")
    p.add_argument(
        "--rollout-capture-service",
        default="/data_tools_dataCapture/capture_service",
        help="ROS capture service name",
    )
    p.add_argument("--rollout-capture-timeout", type=float, default=15.0, help="capture service timeout in seconds")
    p.add_argument(
        "--rollout-sensor-tail-tolerance",
        type=float,
        default=1.0,
        help="seconds a sensor stream may end before the stop request (default 1.0)",
    )
    p.add_argument("--dashboard-port", type=int, default=8080, help="dashboard HTTP port")
    p.add_argument("--cam-hfov", type=float, default=79.0, help="camera horizontal FOV (deg) for projection")
    p.add_argument("--cam-pitch", type=float, default=0.0, help="camera down-pitch (deg) for projection")
    p.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="/act response read timeout in seconds; 0 waits indefinitely after a 10s connect timeout",
    )
    p.add_argument(
        "--stop-endpoint-threshold",
        type=float,
        default=0.25,
        help="dashboard initial STOP endpoint threshold in meters",
    )
    # go2
    p.add_argument("--go2-iface", default="", help="go2: CycloneDDS network interface (e.g. eth0)")
    p.add_argument("--cam-width", type=int, default=640, help="go2: D435i width (640 == VLN-CE training)")
    p.add_argument("--cam-height", type=int, default=480, help="go2: D435i height (480 == VLN-CE training)")
    p.add_argument("--history-fps", type=float, default=10.0, help="go2: client-side visual history sample rate")
    p.add_argument("--history-width", type=int, default=480, help="go2: uploaded visual history width")
    p.add_argument("--history-height", type=int, default=270, help="go2: uploaded visual history height")
    p.add_argument(
        "--go2-camera-views",
        default="auto",
        help="go2: auto | front | front,left,right,rear. front uses D435; four views use USB webcams",
    )
    p.add_argument(
        "--go2-fourcam-map",
        default="",
        help="go2: optional JSON mapping for USB four-camera front/left/right/rear devices",
    )
    p.add_argument("--go2-fourcam-width", type=int, default=480, help="go2 fourcam capture width")
    p.add_argument("--go2-fourcam-height", type=int, default=270, help="go2 fourcam capture height")
    p.add_argument("--go2-fourcam-fps", type=int, default=10, help="go2 fourcam capture fps")
    p.add_argument(
        "--go2-fourcam-capture-mode",
        choices=("auto", "stream", "snapshot"),
        default="auto",
        help="go2 fourcam capture mode; auto falls back to sequential snapshots if USB streaming fails",
    )
    # simulator environment/task selection
    p.add_argument("--env-profile", default="", help="backend-owned task/environment provider")
    p.add_argument(
        "--camera-profile",
        default="",
        help="evtbench: simulator-side camera profile YAML",
    )
    p.add_argument(
        "--env-variant",
        default="",
        help="Native profile variant: LIBERO standard/pro, RoboCasa split, RoboTwin task configuration",
    )
    p.add_argument("--env-config", default="", help="environment config path or provider suite name")
    p.add_argument(
        "--env-root",
        default="benchmarks/Habitat-Navigation-Benchmark",
        help="environment SDK/resource root",
    )
    p.add_argument("--env-python", default="", help="optional isolated Python for a legacy simulator SDK")
    p.add_argument("--replay-teacher-mode", default="")
    p.add_argument("--replay-teacher-config", default="")
    p.add_argument("--replay-teacher-config-sha256", default="")
    p.add_argument("--hm3d-collection", action="store_true")
    p.add_argument("--hm3d-subset-root", default="")
    p.add_argument("--hm3d-selection-identity", default="")
    p.add_argument("--ovon-collection", action="store_true")
    p.add_argument("--ovon-subset-root", default="")
    p.add_argument("--ovon-selection-identity", default="")
    p.add_argument("--trials-per-task", type=int, default=50, help="benchmark rollouts per task")
    p.add_argument(
        "--action-execute-horizon",
        type=int,
        default=None,
        help="action chunk prefix executed per /act; defaults to half the checkpoint action horizon",
    )
    p.add_argument(
        "--action-chunking",
        choices=("auto", "sync", "rtc"),
        default="auto",
        help="action chunk mode; auto enables RTC for a compatible trained checkpoint",
    )
    p.add_argument(
        "--rtc-strategy",
        choices=RTC_STRATEGY_CLI_CHOICES,
        default="auto",
        help="RTC strategy: trained-prefix uses learned prefix conditioning; training-free uses inference guidance",
    )
    p.add_argument(
        "--rtc-max-prefix-steps",
        type=int,
        default=None,
        help=(
            "maximum RTC overlap prefix length; trained-prefix remains capped by "
            "the checkpoint, training-free defaults to 5"
        ),
    )
    p.add_argument("--env-seed", type=int, default=7, help="simulator/task random seed")
    p.add_argument(
        "--env-max-steps",
        type=int,
        help="optional simulator episode step limit override; defaults to the suite budget",
    )
    p.add_argument(
        "--env-perception-resolution",
        type=int,
        default=0,
        help="paired calibrated agentview/wrist RGB-D resolution for High Policy; 0 disables",
    )
    p.add_argument("--habitat-config", dest="env_config", help=argparse.SUPPRESS)
    p.add_argument("--habitat-root", dest="env_root", help=argparse.SUPPRESS)
    p.add_argument("--task-type", default="vln", help="benchmark task type used for artifact grouping")
    p.add_argument("--eval-split", default="", help="benchmark split used for artifact grouping, e.g. val_seen")
    # ue
    p.add_argument("--ue-bridge-url", default="http://127.0.0.1:8900", help="ue: UE-side obs/act HTTP bridge base url")
    return p


def _run_client(args, logger) -> int:
    if args.human_intervention and (not args.collect_rollout or args.disable_motion):
        raise SystemExit("--human-intervention requires --collect-rollout and motion enabled")
    output_dir = Path(args.output).resolve()
    args.output = str(output_dir)
    rollout_config = RolloutCaptureConfig.from_args(args)
    executor_token_file = getattr(args, "rlt_executor_token_file", None)
    if executor_token_file is not None and (
        not args.dashboard or args.action_execute_horizon is None or rollout_config.enabled or args.human_intervention
    ):
        raise ValueError(
            "RLT executor requires --dashboard and --action-execute-horizon with ordinary rollout capture disabled"
        )
    if rollout_config.enabled and args.disable_motion:
        raise SystemExit("--collect-rollout requires motion enabled")

    server_debug_output = str(args.server_debug_output).strip() or None
    client = EnactiveServerClient(
        args.server_url,
        debug_output_path=server_debug_output,
        navigation_task=args.navigation_task,
        timeout=args.timeout,
        action_chunking=args.action_chunking,
        rtc_strategy=args.rtc_strategy,
        rtc_max_prefix_steps=args.rtc_max_prefix_steps,
    )
    logger.info("backend=%s server=%s output=%s", args.backend, args.server_url, args.output)
    ok, status = client.health_status()
    runtime_status = client.runtime_status()
    if args.human_intervention and (not ok or runtime_status.get("human_intervention_context") is not True):
        raise SystemExit("--human-intervention requires a ready server with scoped policy context support")
    server_current_view_names: tuple[str, ...] = ()
    raw_current_views = runtime_status.get("current_view_names", ())
    if isinstance(raw_current_views, (list, tuple)):
        server_current_view_names = tuple(str(view) for view in raw_current_views)
    logger.info(
        "server preflight: %s (%s), current_view_names=%s",
        "ok" if ok else "not ready",
        status,
        list(server_current_view_names),
    )
    backend = create_simulator_client(
        args.backend,
        server_ready=ok,
        server_runtime_status=runtime_status,
        output=args.output,
        navigation_task=args.navigation_task,
        instruction=args.instruction,
        num_episodes=args.num_episodes,
        episode_indices_file=args.episode_indices_file,
        camera_height=args.camera_height,
        max_act_calls=args.max_act_calls,
        go2_iface=args.go2_iface,
        cam_width=args.cam_width,
        cam_height=args.cam_height,
        history_fps=args.history_fps,
        history_width=args.history_width,
        history_height=args.history_height,
        go2_camera_views=args.go2_camera_views,
        server_current_view_names=server_current_view_names,
        go2_fourcam_map=args.go2_fourcam_map,
        go2_fourcam_width=args.go2_fourcam_width,
        go2_fourcam_height=args.go2_fourcam_height,
        go2_fourcam_fps=args.go2_fourcam_fps,
        go2_fourcam_capture_mode=args.go2_fourcam_capture_mode,
        env_profile=args.env_profile,
        camera_profile=args.camera_profile,
        env_variant=args.env_variant,
        env_config=args.env_config,
        env_root=args.env_root,
        env_python=args.env_python,
        replay_teacher_mode=args.replay_teacher_mode,
        replay_teacher_config=args.replay_teacher_config,
        replay_teacher_config_sha256=args.replay_teacher_config_sha256,
        hm3d_collection=args.hm3d_collection,
        hm3d_subset_root=args.hm3d_subset_root,
        hm3d_selection_identity=args.hm3d_selection_identity,
        ovon_collection=args.ovon_collection,
        ovon_subset_root=args.ovon_subset_root,
        ovon_selection_identity=args.ovon_selection_identity,
        trials_per_task=args.trials_per_task,
        action_execute_horizon=args.action_execute_horizon,
        env_seed=args.env_seed,
        env_max_steps=args.env_max_steps,
        env_perception_resolution=args.env_perception_resolution,
        habitat_config=args.env_config,
        habitat_root=args.env_root,
        task_type=args.task_type,
        eval_split=args.eval_split,
        ue_bridge_url=args.ue_bridge_url,
        timeout=args.timeout,
        robot_motion_enabled=not args.disable_motion,
    )
    action_chunking = client.configure_action_chunking_backend(
        temporal_action_chunks=backend.capabilities.temporal_action_chunks,
    )
    logger.info("action_chunking=%s rtc_strategy=%s", action_chunking, client.resolved_rtc_strategy())
    if args.human_intervention:
        if action_chunking != "sync":
            raise ValueError("human intervention requires --action-chunking sync to fence each control handover")
        backend.enable_human_intervention()
    if rollout_config.enabled and not backend.capabilities.rollout_capture:
        raise ValueError("backend does not support rollout capture")
    for key, value in backend.deployment_diagnostics().items():
        logger.info("backend diagnostic: %s=%s", key, value)

    dashboard = None
    if args.dashboard or rollout_config.enabled:
        from enactive.runtime.client.dashboard import Dashboard

        dashboard_pitch = backend.capabilities.default_camera_pitch_deg
        if dashboard_pitch is None:
            dashboard_pitch = args.cam_pitch
        dashboard = Dashboard(
            port=args.dashboard_port,
            host="127.0.0.1" if executor_token_file is not None else "0.0.0.0",
            instruction=backend.dashboard_initial_instruction() or args.instruction,
            camera_height=args.camera_height,
            hfov_deg=args.cam_hfov,
            pitch_deg=dashboard_pitch,
            autostart=False,
            require_instruction=True,
            server_url=args.server_url,
            stop_endpoint_threshold_m=args.stop_endpoint_threshold,
            mode="rollout" if rollout_config.enabled else "standard",
            human_intervention=args.human_intervention,
        )
        dashboard.set_scene_controls(
            backend.available_scenes(),
            episode_reset_supported=backend.capabilities.episode_reset,
            camera_pitch_control_supported=backend.capabilities.camera_pitch_control,
            robot_enable_supported=backend.capabilities.robot_enable,
        )
        if executor_token_file is not None:
            executor_factory = getattr(backend, "create_rlt_executor", None)
            if not callable(executor_factory):
                raise ValueError("This deployment backend does not support an RLT executor")
            dashboard.set_rlt_executor(executor_factory(
                idle=lambda: dashboard.rlt_executor_idle() and client.resolved_rtc_strategy() != "training_free",
                on_claim=client.reset_action_overlap,
                token_file=executor_token_file,
            ))
        dashboard.start()
        logger.info("dashboard (FPV + projected trajectory + 指令输入) -> http://<host>:%d/", args.dashboard_port)
        # live-instruction control: supporting backends re-read typed instruction.
        if hasattr(backend, "set_instruction_provider"):
            backend.set_instruction_provider(dashboard.get_instruction)

    scheduled_runner = None
    if os.environ.get("ENACTIVE_SCHEDULER_ADDRESS"):
        from enactive.evaluation.online.dynamic_evaluation import run_scheduled_backend

        scheduled_runner = run_scheduled_backend

    summary = run_episodes(
        backend,
        client,
        output_dir,
        max_act_calls=args.max_act_calls,
        save_snapshots=args.save_snapshots,
        human_intervention=args.human_intervention,
        video_fps=args.video_fps,
        dashboard=dashboard,
        rollout_capture=(RolloutCaptureSession(backend, rollout_config, logger=logger) if rollout_config.enabled else None),
        scheduled_runner=scheduled_runner,
        logger=logger,
    )

    if os.environ.get("ENACTIVE_SCHEDULER_ADDRESS"):
        logger.info("DONE: %d scheduled episodes; results owned by coordinator (%s)",
                    summary["completed"], summary["scheduler_stop"])
        return 0
    finalizer = getattr(backend, "finalize_results", None)
    if not callable(finalizer):
        from enactive.evaluation.online.results_registry import resolve_online_result_finalizer

        finalizer = resolve_online_result_finalizer(getattr(backend, "name", ""))
    exit_status = 0
    if callable(finalizer):
        exit_status = int(finalizer(output_dir, summary))
    else:
        done = sum(1 for episode in summary["episodes"] if episode["stopped_by_model"])
        logger.info(
            "DONE: %d episodes, %d stopped-by-model; summary -> %s/summary.json", summary["num_episodes"], done, args.output
        )
    if dashboard is None:
        failed = sum(episode["end_reason"] in DEPLOYMENT_FAILURE_REASONS for episode in summary["episodes"])
        if failed:
            logger.error("%d episode(s) ended with a policy request or action execution error", failed)
            return exit_status or 1
    return exit_status


def main() -> int:
    args = _build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [deploy] %(message)s")
    logger = logging.getLogger("deploy")
    return _run_client(args, logger)


if __name__ == "__main__":
    raise SystemExit(main())

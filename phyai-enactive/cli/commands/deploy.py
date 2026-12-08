from __future__ import annotations

import argparse
from pathlib import Path

from enactive.core.common.action_chunking import RTC_STRATEGY_CLI_CHOICES
from enactive.core.common.navigation_normalization import NAVIGATION_TASKS
from enactive.runtime.simulator import SIMULATOR_CLIENTS

from ..core.paths import python_executable
from ..core.process import run_process


def _entrypoint(args, name: str) -> Path:
    return Path(args.repo) / "scripts" / "entrypoints" / "realworld" / name


def _add_value(cmd: list[str | Path], flag: str, value: object, *, allow_empty: bool = False) -> None:
    if value is None:
        return
    if not allow_empty and isinstance(value, str) and not value:
        return
    cmd.extend([flag, str(value)])


def deploy_client(args) -> int:
    """Run the unified real-world/simulator client entrypoint."""

    cmd: list[str | Path] = [
        python_executable(args.repo),
        _entrypoint(args, "deploy_client.py"),
        "--backend",
        args.backend,
    ]
    for flag, value in (
        ("--server-url", args.server_url),
        ("--server-debug-output", args.server_debug_output),
        ("--output", args.output),
        ("--max-act-calls", args.max_act_calls),
        ("--navigation-task", args.navigation_task),
        ("--camera-height", args.camera_height),
        ("--video-fps", args.video_fps),
        ("--timeout", args.timeout),
        ("--instruction", args.instruction),
        ("--num-episodes", args.num_episodes),
        ("--env-profile", args.env_profile),
        ("--camera-profile", args.camera_profile),
        ("--env-variant", args.env_variant),
        ("--env-config", args.env_config),
        ("--env-root", args.env_root),
        ("--env-python", args.env_python),
        ("--trials-per-task", args.trials_per_task),
        ("--action-execute-horizon", args.action_execute_horizon),
        ("--action-chunking", args.action_chunking),
        ("--rtc-strategy", args.rtc_strategy),
        ("--rtc-max-prefix-steps", args.rtc_max_prefix_steps),
        ("--rlt-executor-token-file", getattr(args, "rlt_executor_token_file", None)),
        ("--env-seed", args.env_seed),
        ("--env-max-steps", args.env_max_steps),
        ("--env-perception-resolution", args.env_perception_resolution),
        ("--task-type", args.task_type),
        ("--eval-split", args.eval_split),
        ("--ue-bridge-url", args.env_url),
        ("--rollout-dir", args.rollout_dir),
        ("--rollout-capture-service", args.rollout_capture_service),
        ("--rollout-capture-timeout", args.rollout_capture_timeout),
        ("--rollout-sensor-tail-tolerance", args.rollout_sensor_tail_tolerance),
    ):
        _add_value(cmd, flag, value)
    for flag, value in (
        ("--cam-width", args.image_width),
        ("--cam-height", args.image_height),
        ("--go2-fourcam-width", args.image_width),
        ("--go2-fourcam-height", args.image_height),
        ("--go2-iface", args.net_iface),
        ("--history-fps", args.history_fps),
        ("--history-width", args.history_width),
        ("--history-height", args.history_height),
        ("--go2-camera-views", args.camera_views),
        ("--go2-fourcam-map", args.camera_map),
        ("--go2-fourcam-fps", args.image_fps),
        ("--go2-fourcam-capture-mode", args.capture_mode),
    ):
        _add_value(cmd, flag, value)
    if args.dashboard:
        cmd.append("--dashboard")
        for flag, value in (
            ("--dashboard-port", args.dashboard_port),
            ("--cam-hfov", args.camera_hfov),
            ("--cam-pitch", args.camera_pitch),
            ("--stop-endpoint-threshold", args.stop_endpoint_threshold),
        ):
            _add_value(cmd, flag, value)
    if args.save_snapshots:
        cmd.append("--save-snapshots")
    if args.disable_motion:
        cmd.append("--disable-motion")
    if args.collect_rollout:
        cmd.append("--collect-rollout")
    if args.human_intervention:
        cmd.append("--human-intervention")
    return run_process(args, cmd, cwd=args.repo)


def render_videos(args) -> int:
    cmd: list[str | Path] = [
        python_executable(args.repo),
        _entrypoint(args, "render_videos.py"),
        "--output",
        args.output,
        "--fps",
        str(args.fps),
    ]
    return run_process(args, cmd, cwd=args.repo)


def add_client_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--navigation-task", choices=NAVIGATION_TASKS)
    parser.add_argument("--backend", required=True, choices=SIMULATOR_CLIENTS, help="注册的 simulator/client backend。")
    parser.add_argument(
        "--server-url", default="http://127.0.0.1:9998/act", help="Enactive online policy server /act endpoint。"
    )
    parser.add_argument("--env-url", default="http://127.0.0.1:8900", help="环境/bridge HTTP endpoint；UE 使用该地址。")
    parser.add_argument(
        "--env-profile", default="", help="backend 内显式选择的环境/task provider，例如 MuJoCo 的 libero。"
    )
    parser.add_argument(
        "--camera-profile",
        default="",
        help="EVTBench simulator-side camera profile YAML；不改变通用 env profile 语义。",
    )
    parser.add_argument(
        "--env-variant",
        default="",
        help="Native profile variant: LIBERO standard/pro, RoboCasa split, or RoboTwin task configuration.",
    )
    parser.add_argument("--env-config", default="", help="环境 task/config；可为配置路径或 provider 定义的 suite 名。")
    parser.add_argument("--env-root", default="benchmarks/Habitat-Navigation-Benchmark", help="环境 SDK 与资源根目录。")
    parser.add_argument("--env-python", default="", help="可选隔离环境 Python；需要旧版 simulator SDK 时使用。")
    parser.add_argument("--trials-per-task", type=int, default=50, help="benchmark 每个 task 的 rollout 数。")
    parser.add_argument(
        "--action-execute-horizon",
        type=int,
        default=None,
        help="每次 /act 后执行的 action chunk 前缀长度；默认执行 checkpoint Horizon 的一半。",
    )
    parser.add_argument(
        "--action-chunking",
        choices=("auto", "sync", "rtc"),
        default="auto",
        help="action chunk 模式；auto 在 checkpoint、handler 和 backend 都声明 prefix 能力时启用 RTC。",
    )
    parser.add_argument(
        "--rtc-strategy",
        choices=RTC_STRATEGY_CLI_CHOICES,
        default="auto",
        help="RTC 策略；trained-prefix 使用训练过的 action prefix，training-free 使用推理期 guidance。",
    )
    parser.add_argument(
        "--rtc-max-prefix-steps",
        type=int,
        help="RTC overlap 前缀上限；trained-prefix 仍受 checkpoint 训练上限约束，training-free 默认 5。",
    )
    parser.add_argument("--env-seed", type=int, default=7, help="simulator/task 环境随机种子。")
    parser.add_argument(
        "--env-max-steps",
        type=int,
        help="可选 simulator episode 步数上限覆盖；不传时使用环境 suite 的基准预算。",
    )
    parser.add_argument(
        "--env-perception-resolution",
        type=int,
        default=0,
        help="额外发布给 High Policy 的标定 agentview/wrist RGB-D 分辨率；0 表示关闭。",
    )
    parser.add_argument("--net-iface", default="", help="机器人/中间件网络接口；Go2 CycloneDDS 可设为 eth0。")
    parser.add_argument(
        "--server-debug-output", default="", help="服务端可写的 debug 目录；为空则不请求服务端写调试输出。"
    )
    parser.add_argument(
        "--instruction",
        default="",
        help="任务指令；为空时由 live backend 提供默认值，有数据集 episode 时由 episode 覆盖。",
    )
    parser.add_argument("--episodes", dest="num_episodes", type=int, default=10, help="运行 episode 数。")
    parser.add_argument("--output", default="output/deploy_run", help="client artifacts 输出目录。")
    parser.add_argument("--max-act-calls", type=int, help="每个 episode 的 /act 调用上限，必须为正整数；省略时使用后端预算或 60 次。")
    parser.add_argument(
        "--camera-mount-height",
        dest="camera_height",
        type=float,
        default=0.88,
        help="发给 policy server 的相机安装高度，单位米。",
    )
    parser.add_argument("--camera-views", default="auto", help="相机视角合同：auto | front | front,left,right,rear。")
    parser.add_argument("--camera-map", default="", help="可选相机设备映射 JSON；Go2 四 USB 相机使用。")
    parser.add_argument("--image-width", type=int, help="相机采集宽度；不设则使用 backend 默认值。")
    parser.add_argument("--image-height", type=int, help="相机采集高度；不设则使用 backend 默认值。")
    parser.add_argument("--image-fps", type=int, default=10, help="相机采集 fps；当前用于 Go2 四 USB 相机。")
    parser.add_argument(
        "--capture-mode",
        choices=("auto", "stream", "snapshot"),
        default="auto",
        help="相机采集模式；当前用于 Go2 四 USB 相机。",
    )
    parser.add_argument("--history-fps", type=float, default=10.0, help="视觉历史采样 fps。")
    parser.add_argument("--history-width", type=int, default=480, help="上传视觉历史宽度。")
    parser.add_argument("--history-height", type=int, default=270, help="上传视觉历史高度。")
    parser.add_argument("--save-snapshots", action="store_true", help="保存每步 RGB frame 与 episode 视频。")
    parser.add_argument("--human-intervention", action="store_true", help="Enable in-episode human takeover and control-boundary recording.")
    parser.add_argument(
        "--disable-motion",
        action="store_true",
        help="关闭 AGX Cobot / ARX 运动命令发布，仅观测和验证策略输出；默认允许机械臂运动。",
    )
    parser.add_argument("--video-fps", type=float, default=2.0, help="client 视频 fps。")
    parser.add_argument("--dashboard", action="store_true", help="启动 live FPV dashboard。")
    parser.add_argument(
        "--rlt-executor-token-file", type=Path,
        help="Use this token file for the RLT executor on the loopback Dashboard.",
    )
    parser.add_argument(
        "--collect-rollout",
        action="store_true",
        help="Record a continuous robot rollout and enable dashboard labeling.",
    )
    parser.add_argument(
        "--rollout-dir",
        default="outputs/rollout_raw",
        help="Rollout 原始数据根目录；仅在 --collect-rollout 时使用。",
    )
    parser.add_argument(
        "--rollout-capture-service",
        default="/data_tools_dataCapture/capture_service",
        help="AGX data_tools capture service 名称。",
    )
    parser.add_argument(
        "--rollout-capture-timeout",
        type=float,
        default=15.0,
        help="Rollout capture service 请求超时（秒）。",
    )
    parser.add_argument("--dashboard-port", type=int, default=8080, help="dashboard HTTP 端口。")
    parser.add_argument("--rollout-sensor-tail-tolerance", type=float, default=1.0,
                        help="Maximum sensor tail gap at capture stop, in seconds.")
    parser.add_argument("--camera-hfov", type=float, default=79.0, help="轨迹投影使用的相机水平 FOV，单位度。")
    parser.add_argument(
        "--camera-pitch",
        type=float,
        default=0.0,
        help="轨迹投影使用的相机下俯角，单位度；Go2 dashboard 默认会覆盖为 30 度。",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="/act 响应读取超时秒数；0 表示读取无限等待，但连接仍限时 10 秒。",
    )
    parser.add_argument(
        "--stop-endpoint-threshold", type=float, default=0.25, help="dashboard 初始 STOP endpoint 阈值，单位米。"
    )
    parser.add_argument("--task-type", default="vln", help="用于 artifact 分组的 benchmark task type。")
    parser.add_argument("--eval-split", default="", help="用于 artifact 分组的 benchmark split，例如 val_seen。")

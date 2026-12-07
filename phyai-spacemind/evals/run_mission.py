"""Unified mission CLI entry point wired cleanly to L0-L5 (replaces 1,054-LOC run_mission.py, L6)."""

from __future__ import annotations

import argparse
import datetime
import fcntl
import json
import os
import re
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from adapters.registry import build_adapter  # noqa: E402
from src.contracts.evidence import EvidenceLog  # noqa: E402
from src.contracts.profiles import (
    ControlProfile,
    EnvProfile,
    load_control_profile,
    load_env_profile,
)  # noqa: E402
from src.contracts.robot import EvaluationReport, RobotAdapter  # noqa: E402
from src.core.execution.dispatcher import ActionDispatcher  # noqa: E402
from src.core.execution.primitives import PrimitiveExecutor  # noqa: E402
from src.core.execution.proposer import Proposer  # noqa: E402
from src.core.execution.safety_gates import build_safety_gates  # noqa: E402
from src.core.execution.subgoal_runner import SubgoalRunner  # noqa: E402
from src.core.execution.telemetry import TelemetryRenderer, build_observer  # noqa: E402
from src.core.grounding.locator import VisualLocator  # noqa: E402
from src.core.mission.memory import MemorySummarizer  # noqa: E402
from src.core.mission.monitor import SceneMonitor  # noqa: E402
from src.core.mission.planner import Planner, describe_plan  # noqa: E402
from src.core.mission.runner import (
    DEFAULT_MAX_REPLANS,
    MISSION_BUDGET_S,
    MissionResult,
    MissionRunner,
)  # noqa: E402
from src.core.mission.verifier import Verifier  # noqa: E402
from src.prompts.composer import PromptComposer  # noqa: E402
from src.recording import FPS as RECORD_FPS, MissionRecorder  # noqa: E402
from src.skills.registry import build_skill_registry  # noqa: E402
from src.vlm.endpoints import thinking_for  # noqa: E402
from src.vlm.router import build_role_client  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_BARE_TASK_ID_RE = re.compile(r"^[A-Za-z0-9_./:-]+$")
_PLACEHOLDER_INSTRUCTIONS = frozenset({"complete manipulation task"})


def validate_task_instruction(instruction: str) -> str:
    """Fail fast if a VLM mission is given an empty string, placeholder, or bare snake_case task ID."""
    text = str(instruction or "").strip()
    if not text or text.lower() in _PLACEHOLDER_INSTRUCTIONS:
        raise ValueError(
            "Missing natural-language task instruction; pass --instruction or --spacesim-instruction."
        )
    if _BARE_TASK_ID_RE.fullmatch(text):
        raise ValueError(
            f"Refusing bare task/episode ID {text!r} as VLM instruction; pass a natural-language instruction."
        )
    return text


def check_vlm_health(roles: Sequence[str], make_client: Callable[[str], Any]) -> bool:
    ok = True
    for role in roles:
        reachable, detail = make_client(role).health()
        print(f"{role + ':':<9} {detail}")
        ok = ok and bool(reachable)
    return ok


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one SpaceMind mission end to end."
    )
    parser.add_argument(
        "--env", default="libero", help="Environment profile under configs/envs/"
    )
    parser.add_argument(
        "--action-mode", default="", help="Control profile under configs/control/"
    )
    parser.add_argument(
        "--dagger-config",
        default="",
        help="Optional DAgger teacher/student routing YAML",
    )
    parser.add_argument("--task", type=int, default=None, help="LIBERO task index")
    parser.add_argument("--suite", default="libero_10", help="LIBERO suite name")
    parser.add_argument("--seed", type=int, default=0, help="Initial state seed")
    parser.add_argument("--spacesim-url", default="http://127.0.0.1:38000")
    parser.add_argument("--spacesim-episode", default="")
    parser.add_argument("--spacesim-layout-pool", default="")
    parser.add_argument("--spacesim-layout-id", default="")
    parser.add_argument("--spacesim-target-layout-id", default="")
    parser.add_argument("--spacesim-service-layout-id", default="")
    parser.add_argument("--spacesim-target-spacecraft", default="")
    parser.add_argument("--spacesim-task", default="")
    parser.add_argument(
        "--spacesim-gripper-variant", default="default", choices=("default", "v3")
    )
    parser.add_argument("--spacesim-credentials", default="")
    parser.add_argument("--spacesim-instruction", default="")
    parser.add_argument("--spacesim-capture-initial-state", default="")
    parser.add_argument("--spacesim-raw-record-dir", default="")
    parser.add_argument("--spacesim-no-start-scene", action="store_true")
    parser.add_argument("--xarm6-url", default="http://127.0.0.1:18765")
    parser.add_argument(
        "--instruction", default="", help="Task instruction override (e.g. for xarm6)"
    )
    parser.add_argument("--max-control-steps", type=int, default=None)
    parser.add_argument("--record-lerobot", action="store_true")
    parser.add_argument("--no-success-check", action="store_true")
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--budget-s", type=float, default=MISSION_BUDGET_S)
    parser.add_argument("--max-replans", type=int, default=DEFAULT_MAX_REPLANS)
    parser.add_argument("--monitor-period", type=float, default=4.0)
    parser.add_argument("--no-monitor", action="store_true")
    parser.add_argument("--no-memory", action="store_true")
    parser.add_argument(
        "--thinking", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--camera-px", type=int, default=0)
    parser.add_argument("--record-dir", default="")
    parser.add_argument("--record-fps", type=float, default=RECORD_FPS)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--continuous-video", action="store_true")
    parser.add_argument("--out", default="")
    parser.add_argument("--verbose", action="store_true")
    return parser


def _resolve_out_path(args: argparse.Namespace) -> Path:
    if args.out:
        return Path(args.out)
    folder = ROOT / "evals" / "runs" / f"mission-{datetime.date.today().isoformat()}"
    folder.mkdir(parents=True, exist_ok=True)
    if args.task is not None:
        stem = f"task{args.task}"
    elif args.spacesim_task and args.spacesim_layout_id:
        stem = f"{args.spacesim_task}_{args.spacesim_layout_id}".replace("/", "_")
    else:
        stem = (args.spacesim_task or args.spacesim_episode or args.env).replace(
            "/", "_"
        )
    if args.plan_only:
        return folder / f"plan_only_{stem}.json"
    idx = 1
    while (folder / f"{stem}_{idx}.json").exists():
        idx += 1
    return folder / f"{stem}_{idx}.json"


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _upsert_spacesim_catalog(
    result_path: str | Path,
    record_dir: str | Path,
    *,
    suite: str,
    source_episode_id: str,
    language: str,
    status: str,
    thinking_override: Optional[bool] = None,
) -> None:
    res_path = Path(result_path).resolve()
    batch_dir = res_path.parent
    rec = Path(record_dir).resolve()
    if rec.parent != batch_dir:
        return
    eval_path = batch_dir / "evaluation.json"
    status_path = batch_dir / "evaluation-status.json"
    lock_path = batch_dir / ".catalog.lock"
    batch_managed = os.environ.get(
        "SPACEMIND_BATCH_STATUS_MANAGED", ""
    ).strip().lower() in ("1", "true", "yes")
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            try:
                doc = (
                    json.loads(eval_path.read_text(encoding="utf-8"))
                    if eval_path.is_file()
                    else {}
                )
            except (OSError, ValueError):
                doc = {}
            any_think = (
                bool(thinking_override)
                if thinking_override is not None
                else any(thinking_for(r) for r in ("planner", "executor"))
            )
            doc.setdefault("name", f"SpaceSim ({batch_dir.name})")
            doc.setdefault(
                "model",
                f"{batch_dir.parent.name} ({'Thinking' if any_think else 'No-Thinking'})",
            )
            now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
            doc.setdefault("created_at", now_iso)
            doc["updated_at"] = now_iso
            episodes = [
                e for e in (doc.get("episodes") or []) if e.get("recording") != rec.name
            ]
            episodes.append(
                {
                    "suite": suite,
                    "task_number": None,
                    "seed": 0,
                    "source_episode_id": source_episode_id,
                    "language": language,
                    "recording": rec.name,
                    "result": res_path.name,
                }
            )
            episodes.sort(key=lambda e: str(e.get("recording") or ""))
            doc["episodes"] = episodes
            _atomic_write_json(eval_path, doc)
            if not batch_managed:
                state = (
                    "running"
                    if status == "running"
                    else (status if status in ("error", "interrupted") else "completed")
                )
                _atomic_write_json(status_path, {"state": state, "updated_at": now_iso})
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _instantiate_adapter(
    args: argparse.Namespace,
    env_profile: EnvProfile,
    control_profile: ControlProfile,
) -> RobotAdapter:
    kind = env_profile.adapter
    if kind == "libero":
        if args.task is None:
            raise ValueError("--task is required for --env libero")
        extra = (
            {"camera_size": args.camera_px, "side_camera_size": args.camera_px}
            if args.camera_px
            else {}
        )
        return build_adapter(
            env_profile, suite=args.suite, task_id=args.task, seed=args.seed, **extra
        )
    if kind == "xarm6":
        adapter = build_adapter(env_profile, url=args.xarm6_url)
        override = (args.instruction or args.spacesim_instruction or "").strip()
        if override:
            adapter.task_instruction = override
        return adapter

    common: Dict[str, Any] = {
        "base_url": args.spacesim_url,
        "credentials_path": args.spacesim_credentials or None,
        "instruction": args.spacesim_instruction or args.instruction,
        "record_lerobot": bool(args.record_lerobot),
        "control_hz": float(control_profile.control_hz),
        "max_chunk_steps": int(control_profile.max_chunk_steps),
        "start_scene": not bool(args.spacesim_no_start_scene),
    }
    if args.max_control_steps is not None:
        common["max_episode_steps"] = int(args.max_control_steps)
    if kind == "spacesim_workbench":
        if not args.spacesim_task:
            raise ValueError("--spacesim-task is required for spacesim_workbench")
        common.update(
            {
                "layout_pool_path": args.spacesim_layout_pool,
                "layout_id": args.spacesim_layout_id,
                "policy_evaluation_task": args.spacesim_task,
                "task_name": args.spacesim_task,
                "gripper_variant": args.spacesim_gripper_variant,
            }
        )
        return build_adapter(env_profile, **common)
    if kind == "spacesim_capture_service":
        if not args.spacesim_task:
            raise ValueError("--spacesim-task is required for spacesim_capture_service")
        cap_init = (
            json.loads(args.spacesim_capture_initial_state)
            if args.spacesim_capture_initial_state
            else None
        )
        common.update(
            {
                "policy_evaluation_task": args.spacesim_task,
                "task_name": args.spacesim_task,
                "layout_pool_path": args.spacesim_layout_pool,
                "layout_id": args.spacesim_layout_id,
                "target_layout_id": args.spacesim_target_layout_id,
                "service_layout_id": args.spacesim_service_layout_id,
                "target_spacecraft": args.spacesim_target_spacecraft,
                "capture_initial_state": cap_init,
                "stop_scene_on_close": not bool(args.spacesim_no_start_scene),
            }
        )
        return build_adapter(env_profile, **common)
    if kind == "spacesim_dual":
        if not args.spacesim_episode:
            raise ValueError(
                "--spacesim-episode is required for spacesim_dual_floating"
            )
        common["source_episode_id"] = args.spacesim_episode
        return build_adapter(env_profile, **common)
    raise ValueError(f"Unsupported adapter kind: {kind!r}")


def _build_mission_runner(
    *,
    args: argparse.Namespace,
    adapter: RobotAdapter,
    env_profile: EnvProfile,
    control_profile: ControlProfile,
    make_client: Callable[[str], Any],
    recorder: Optional[MissionRecorder],
    evidence: EvidenceLog,
) -> tuple[Planner, MissionRunner, Callable[[], Any]]:
    dir_table = env_profile.load_directions()
    directions = dir_table["directions"]
    caps = adapter.capabilities()
    skills = build_skill_registry(env_profile.skills, direction_table=directions)
    prompt_bundle = PromptComposer().compose(
        env_profile, caps, active_skills=skills.specs()
    )
    renderer = TelemetryRenderer(directions)
    observe = build_observer(adapter, env_profile)

    planner = Planner(
        make_client("planner"),
        prompt_bundle.planner,
        renderer,
        strip_foreign_labels=env_profile.adapter.startswith("spacesim"),
    )
    locator = VisualLocator(
        make_client("executor"), prompt_bundle.executor.get("locate") or {}
    )
    proposer = Proposer(
        make_client("executor"),
        prompt_bundle.executor,
        renderer,
        build_safety_gates(directions),
        allowed_frames=(caps.frame_name, "tool"),
        allowed_skills=skills.names(),
        terminating_skills=skills.terminating_names(),
    )
    dispatcher = ActionDispatcher(PrimitiveExecutor(dir_table), skills)
    subgoal_runner = SubgoalRunner(
        adapter=adapter,
        observe=observe,
        locator=locator,
        proposer=proposer,
        dispatcher=dispatcher,
        evidence=evidence,
        recorder=recorder,
    )
    verifier = Verifier(make_client("planner"), prompt_bundle.planner, renderer)
    monitor = (
        None
        if args.no_monitor
        else SceneMonitor(
            make_client("monitor"),
            prompt_bundle.planner,
            renderer,
            evidence,
            poll_interval_s=args.monitor_period,
        )
    )
    memory = (
        None
        if args.no_memory
        else MemorySummarizer(make_client("memory"), prompt_bundle.memory)
    )
    runner = MissionRunner(
        adapter=adapter,
        observe=observe,
        planner=planner,
        subgoal_runner=subgoal_runner,
        verifier=verifier,
        evidence=evidence,
        monitor=monitor,
        memory=memory,
        recorder=recorder,
        max_replans=args.max_replans,
        max_mission_s=None if args.budget_s <= 0 else float(args.budget_s),
        max_cycles_per_subgoal=args.budget,
    )
    return planner, runner, observe


def _serialize_mission(res: MissionResult) -> Dict[str, Any]:
    return {
        "task": res.task,
        "status": res.status,
        "elapsed_s": round(res.elapsed_s, 2),
        "total_cycles": res.total_cycles,
        "plans": list(res.plans),
        "subgoals": list(res.subgoals),
        "completed_subgoals": list(res.completed_subgoals),
        "replans": res.replans,
        "verdicts": list(res.verdicts),
        "notes": list(res.notes),
        "error": res.error,
    }


def _evaluation_to_dict(
    report: EvaluationReport, disabled: bool = False
) -> Dict[str, Any]:
    if disabled:
        return {
            "passed": None,
            "available": False,
            "detail": "evaluation disabled via --no-success-check",
        }
    return {
        "passed": report.passed,
        "available": report.available,
        "score": report.score,
        "status": report.status,
        "detail": report.status or ("SUCCESS" if report.passed else "not done"),
        "milestones": dict(report.milestones),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.continuous_video and (not args.record_dir or args.no_video):
        parser.error(
            "--continuous-video requires --record-dir and cannot use --no-video"
        )

    env_profile = load_env_profile(args.env)
    control_profile = load_control_profile(
        args.action_mode or env_profile.default_action_mode
    )
    if env_profile.adapter != "libero":
        validate_task_instruction(args.spacesim_instruction or args.instruction)
    recorder: Optional[MissionRecorder] = None
    if args.record_dir:
        recorder = MissionRecorder(
            args.record_dir, fps=args.record_fps, video=not args.no_video
        )
        signal.signal(signal.SIGTERM, lambda _n, _f: sys.exit(143))
        if hasattr(signal, "SIGHUP"):
            signal.signal(signal.SIGHUP, lambda _n, _f: sys.exit(129))

    runner_holder: List[MissionRunner] = []

    def dagger_state_provider() -> Dict[str, Any]:
        return runner_holder[0].dagger_state() if runner_holder else {}

    def make_client(role: str):
        kwargs: Dict[str, Any] = {}
        if recorder is not None:
            kwargs["recorder"] = recorder
        if args.thinking is not None:
            kwargs["enable_thinking"] = bool(args.thinking)
        return build_role_client(
            role,
            dagger_config_path=args.dagger_config or None,
            state_provider=dagger_state_provider,
            **kwargs,
        )

    roles = ["planner"] + ([] if args.plan_only else ["executor"])
    if not args.plan_only and not args.no_monitor:
        roles.append("monitor")
    if not args.plan_only and not args.no_memory:
        roles.append("memory")
    if not check_vlm_health(roles, make_client):
        return 2

    adapter = _instantiate_adapter(args, env_profile, control_profile)
    adapter.bind_recorder(recorder)
    evidence = EvidenceLog()
    out_file = _resolve_out_path(args)
    is_spacesim = env_profile.adapter.startswith("spacesim")
    source_ep = args.spacesim_task or args.spacesim_episode or args.env
    mission_result: Optional[MissionResult] = None
    task_language = ""
    counters: Dict[str, Any] = {}

    try:
        adapter.connect()
        task_language = validate_task_instruction(adapter.task_instruction)
        if recorder is not None:
            recorder.set_task(task_language)
        planner, runner, observe = _build_mission_runner(
            args=args,
            adapter=adapter,
            env_profile=env_profile,
            control_profile=control_profile,
            make_client=make_client,
            recorder=recorder,
            evidence=evidence,
        )
        runner_holder.append(runner)
        if args.plan_only:
            pres = planner.plan(task_language, observe())
            payload = {
                "env": env_profile.name,
                "action_mode": control_profile.name,
                "language": task_language,
                "ok": pres.ok,
                "plan": None if pres.plan is None else pres.plan.model_dump(),
                "error": pres.error,
            }
            if pres.plan is not None:
                print(describe_plan(pres.plan))
            _atomic_write_json(out_file, payload)
            return 0 if pres.ok else 1

        if is_spacesim and args.record_dir:
            _upsert_spacesim_catalog(
                out_file,
                Path(args.record_dir),
                suite=env_profile.name,
                source_episode_id=source_ep,
                language=task_language,
                status="running",
                thinking_override=args.thinking,
            )
        mission_result = runner.run(task_language)
        counters = dict(adapter.step_counters())
    finally:
        adapter.close()
        eval_report = adapter.collect_evaluation()
        if recorder is not None:
            recorder.write_evidence(evidence.rows)
            recorder.finish()

    if mission_result is None:
        return 1
    success_dict = _evaluation_to_dict(eval_report, disabled=args.no_success_check)
    payload = {
        "env": env_profile.name,
        "action_mode": control_profile.name,
        "task": args.task,
        "suite": args.suite if env_profile.adapter == "libero" else env_profile.name,
        "source_episode_id": source_ep,
        "seed": args.seed,
        "language": task_language,
        "budget": args.budget,
        "budget_s": args.budget_s,
        "evaluation": {
            "control_steps": counters.get("driven_steps"),
            "max_steps": counters.get("max_steps"),
            "benchmark_score": eval_report.score,
            "benchmark_status": eval_report.status,
        },
        "mission": _serialize_mission(mission_result),
        "task_success": success_dict,
    }
    _atomic_write_json(out_file, payload)
    if is_spacesim and args.record_dir:
        _upsert_spacesim_catalog(
            out_file,
            Path(args.record_dir),
            suite=env_profile.name,
            source_episode_id=source_ep,
            language=task_language,
            status=mission_result.status,
            thinking_override=args.thinking,
        )
    print(
        f"MISSION {mission_result.status.upper()} | eval={success_dict['detail']} | wrote {out_file}"
    )
    if success_dict["passed"] is None:
        return 0 if mission_result.status != "failed" else 1
    return 0 if success_dict["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

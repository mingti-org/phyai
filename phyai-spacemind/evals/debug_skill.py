"""Standalone MechanismSkill debugger using public checkpoints and SkillRegistry (replaces debug_controller.py, L6)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from adapters.registry import build_adapter  # noqa: E402
from adapters.spacesim.checkpoint import (
    restore_session_checkpoint,
    save_session_checkpoint,
)  # noqa: E402
from src.contracts.profiles import load_env_profile  # noqa: E402
from src.skills.registry import build_skill_registry  # noqa: E402


def run_skill_debug(
    *,
    env_name: str,
    skill_name: str,
    params: Dict[str, Any],
    spacesim_url: str,
    credentials: str = "",
    layout_pool: str = "",
    layout_id: str = "",
    spacesim_task: str = "",
    restore_path: Optional[Path] = None,
    save_after_path: Optional[Path] = None,
    start_scene: bool = False,
) -> Dict[str, Any]:
    """Connect to an adapter, optionally restore a checkpoint, invoke one MechanismSkill, and return its receipt."""
    profile = load_env_profile(env_name)
    kwargs: Dict[str, Any] = {
        "base_url": spacesim_url,
        "credentials_path": credentials or None,
        "start_scene": bool(start_scene),
        "stop_scene_on_close": False,
    }
    if profile.adapter == "spacesim_workbench":
        kwargs.update(
            {
                "layout_pool_path": layout_pool,
                "layout_id": layout_id,
                "policy_evaluation_task": spacesim_task,
                "task_name": spacesim_task,
            }
        )
    elif profile.adapter == "spacesim_capture_service":
        kwargs.update(
            {"policy_evaluation_task": spacesim_task, "task_name": spacesim_task}
        )

    adapter = build_adapter(profile, **kwargs)
    directions = profile.load_directions()["directions"]
    registry = build_skill_registry(
        profile.skills or (skill_name,), direction_table=directions
    )
    skill = registry.get(skill_name)
    try:
        adapter.connect()
        if restore_path is not None:
            session = getattr(adapter, "session", None)
            if session is None:
                raise RuntimeError(
                    f"Adapter {profile.adapter!r} does not expose a SpaceSim session for checkpoints"
                )
            bundle = restore_session_checkpoint(session, restore_path)
            valid_arms = {a.arm_id for a in adapter.capabilities().arms}
            if bundle.active_arm and bundle.active_arm in valid_arms:
                adapter.set_active_arm(bundle.active_arm)

        validated = skill.validate_params(params)
        snap0 = adapter.observe_hardware(cameras=())
        pre_err = skill.check_precondition(validated, snap0, adapter.capabilities())
        if pre_err:
            return {
                "outcome": "precondition_failed",
                "stop_reason": pre_err,
                "skill": skill_name,
            }
        receipt = skill.execute(validated, adapter)

        if save_after_path is not None:
            session = getattr(adapter, "session", None)
            if session is not None:
                snap = adapter.observe_hardware(cameras=())
                save_session_checkpoint(
                    session,
                    save_after_path,
                    frame_name=snap.frame_name,
                    frame_epoch=snap.frame_epoch,
                    active_arm=snap.active_arm,
                )
        return receipt.as_dict()
    finally:
        adapter.close()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Invoke one generic MechanismSkill directly for debugging"
    )
    parser.add_argument("--env", default="spacesim_single_workbench")
    parser.add_argument(
        "--skill", required=True, help="Registered skill name (e.g. keyed_insertion)"
    )
    parser.add_argument(
        "--params", default="{}", help="JSON object of skill parameters"
    )
    parser.add_argument("--spacesim-url", default="http://127.0.0.1:38000")
    parser.add_argument("--spacesim-credentials", default="")
    parser.add_argument("--spacesim-layout-pool", default="")
    parser.add_argument("--spacesim-layout-id", default="")
    parser.add_argument("--spacesim-task", default="")
    parser.add_argument("--restore-checkpoint", type=Path, default=None)
    parser.add_argument("--save-checkpoint", type=Path, default=None)
    parser.add_argument("--start-scene", action="store_true")
    args = parser.parse_args(argv)

    parsed_params = json.loads(args.params)
    if not isinstance(parsed_params, dict):
        parser.error("--params must decode to a JSON object")
    receipt = run_skill_debug(
        env_name=args.env,
        skill_name=args.skill,
        params=parsed_params,
        spacesim_url=args.spacesim_url,
        credentials=args.spacesim_credentials,
        layout_pool=args.spacesim_layout_pool,
        layout_id=args.spacesim_layout_id,
        spacesim_task=args.spacesim_task,
        restore_path=args.restore_checkpoint,
        save_after_path=args.save_checkpoint,
        start_scene=args.start_scene,
    )
    print(json.dumps(receipt, indent=2, ensure_ascii=False))
    return 0 if receipt.get("outcome") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

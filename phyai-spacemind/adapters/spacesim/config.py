"""Static parameters and defaults for SpaceSim adapters (L5)."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple


@dataclass
class SpaceSimConfig:
    base_url: str = "http://127.0.0.1:38000"
    username: str = "policy"
    password: str = ""
    credentials_path: Optional[str] = None
    source_episode_id: str = ""
    template_id: str = "dual-service-v2-floating"
    layout_pool_path: str = ""
    layout_id: str = ""
    target_layout_id: str = ""
    service_layout_id: str = ""
    target_spacecraft: str = ""
    policy_evaluation_task: str = ""
    gripper_variant: str = "default"
    floating_base: bool = False
    gripper_mode: Optional[str] = None
    instruction: str = ""
    task_name: str = ""
    record_lerobot: bool = False
    control_hz: float = 50.0
    max_chunk_steps: int = 15
    max_episode_steps: int = 4000
    idle_timeout_s: float = 1800.0
    request_timeout_s: float = 180.0
    start_scene: bool = True
    stop_scene_on_close: bool = True
    max_translation_m: float = 0.10
    max_rotation_rad: float = math.radians(30.0)
    max_command_translation_m: float = 0.25
    max_command_rotation_rad: float = math.radians(120.0)
    default_linear_speed_m_s: float = 0.10
    close_approach_linear_speed_m_s: float = 0.045
    close_approach_distance_m: float = 0.085
    default_angular_speed_rad_s: float = 0.50
    max_linear_speed_m_s: float = 0.15
    max_angular_speed_rad_s: float = 0.80
    gripper_close_rate_per_s: float = 0.157
    gripper_settle_steps: int = 15
    gripper_chunk_steps: int = 20
    gripper_max_close_steps: int = 560
    gripper_max_open_steps: int = 520
    gripper_close_hold_steps: int = 45
    gripper_stop_delta: float = 0.002
    gripper_stop_chunks: int = 2
    gripper_open_stop_chunks: int = 6
    gripper_moving_threshold: float = 0.004
    gripper_open_span_m: float = 0.0725
    gripper_pad_length_m: float = 0.0
    gripper_close_retreat_m: float = 0.009
    gripper_empty_band_m: float = 0.0025
    gripper_empty_band_fraction: float = 0.035
    gripper_wide_open_fraction: float = 0.94
    reach_m: float = 1.32
    arm_shoulder_xyz: Dict[str, Tuple[float, float, float]] = field(
        default_factory=lambda: {
            "left": (0.52, 0.50, 0.065),
            "right": (-0.52, 0.50, 0.065),
        }
    )
    arrival_tolerance_m: float = 0.010
    rotation_tolerance_rad: float = math.radians(5.0)
    motion_stall_distance_m: float = 0.001
    motion_stall_angle_rad: float = math.radians(0.3)
    motion_stall_chunks: int = 2
    table_z_m: Optional[float] = None
    floor_above_table_m: Optional[float] = None
    ceiling_above_table_m: Optional[float] = None
    single_arm_shoulder_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.095)
    camera_legend: str = ""
    camera_map: Dict[str, str] = field(default_factory=dict)
    capture_initial_state: Optional[Dict[str, float]] = None
    capture_source_colors: bool = False

    def effective_instruction(self) -> str:
        """Return caller instruction, or a sentinel placeholder for SpaceSim min_length=1 (never a bare task ID)."""
        text = str(self.instruction or "").strip()
        if text:
            return text
        return "complete manipulation task"

    @classmethod
    def for_dual_floating(cls, **kwargs) -> "SpaceSimConfig":
        defaults: Dict[str, object] = {
            "template_id": "dual-service-v2-floating",
            "floating_base": True,
        }
        defaults.update({k: v for k, v in kwargs.items() if v is not None})
        return cls(**defaults)  # type: ignore[arg-type]

    @classmethod
    def for_single_workbench(cls, **kwargs) -> "SpaceSimConfig":
        variant = (
            str(kwargs.get("gripper_variant", "default") or "default").strip().lower()
        )
        defaults: Dict[str, object] = {
            "template_id": "",
            "gripper_variant": variant,
            "gripper_mode": "firm",
            "max_episode_steps": 6000,
            "table_z_m": 0.0,
            "floor_above_table_m": 0.015,
            "reach_m": 0.95,
            "default_linear_speed_m_s": 0.06,
            "close_approach_linear_speed_m_s": 0.03,
            "close_approach_distance_m": 0.065,
            "default_angular_speed_rad_s": 0.90,
            "max_linear_speed_m_s": 0.12,
            "max_angular_speed_rad_s": 0.95,
            "max_translation_m": 0.08,
            "max_rotation_rad": math.radians(120.0),
            "max_command_translation_m": 0.25,
            "max_command_rotation_rad": math.radians(180.0),
            "arrival_tolerance_m": 0.005,
            "rotation_tolerance_rad": math.radians(4.0),
            "gripper_close_hold_steps": 30,
            "gripper_open_stop_chunks": 2,
        }
        if variant == "v3":
            defaults.update(
                gripper_open_span_m=0.0725,
                gripper_close_retreat_m=0.0065,
                gripper_empty_band_m=0.0025,
                gripper_empty_band_fraction=0.035,
                gripper_wide_open_fraction=0.80,
                gripper_close_rate_per_s=0.157,
            )
        else:
            defaults.update(
                gripper_open_span_m=0.105,
                gripper_close_retreat_m=0.0,
                gripper_empty_band_m=0.006,
                gripper_empty_band_fraction=0.058,
                gripper_wide_open_fraction=0.80,
                gripper_close_rate_per_s=0.20,
            )
        defaults.update({k: v for k, v in kwargs.items() if v is not None})
        return cls(**defaults)  # type: ignore[arg-type]

    @classmethod
    def for_capture_service(cls, **kwargs) -> "SpaceSimConfig":
        defaults: Dict[str, object] = {
            "template_id": "panel400-dual-service",
            "gripper_variant": "v3",
            "floating_base": True,
            "table_z_m": 0.0,
            "floor_above_table_m": -0.025,
            "ceiling_above_table_m": 0.165,
            "gripper_close_retreat_m": 0.004,
            "gripper_wide_open_fraction": 0.90,
            "capture_source_colors": False,
            "max_episode_steps": 20000,
            "start_scene": True,
            "stop_scene_on_close": False,
        }
        defaults.update({k: v for k, v in kwargs.items() if v is not None})
        return cls.for_single_workbench(**defaults)

    @property
    def control_dt(self) -> float:
        return 1.0 / float(self.control_hz)

    def resolve_credentials(self) -> Tuple[str, str]:
        if self.password:
            return self.username, self.password
        if self.credentials_path:
            raw = json.loads(Path(self.credentials_path).read_text(encoding="utf-8"))
            return str(raw["username"]), str(raw["password"])
        user = os.environ.get("SARM_USERNAME") or self.username
        pwd = os.environ.get("SARM_PASSWORD") or ""
        if not pwd:
            raise ValueError(
                "SpaceSim credentials required: set --spacesim-credentials or SARM_PASSWORD"
            )
        return user, pwd

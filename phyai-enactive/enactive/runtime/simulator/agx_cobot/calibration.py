"""One calibrated master-to-robot joint mapping for Cobot training and deployment."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
from enactive.runtime.simulator.agx_cobot.client import AGX_COBOT_ACTION_DIM

_GRIPPER_INDICES = (6, 13)
_ARM_INDICES = tuple(index for index in range(AGX_COBOT_ACTION_DIM) if index not in _GRIPPER_INDICES)

@dataclass(frozen=True)
class AgxCobotMasterCalibration:
    """Affine master-to-puppet mapping fitted from aligned teleoperation data."""

    scale: np.ndarray
    offset: np.ndarray

    @classmethod
    def from_json(cls, path: str | Path) -> "AgxCobotMasterCalibration":
        payload = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError("Cobot calibration report must be a JSON object")
        mappings = payload.get("joint_mapping")
        if not isinstance(mappings, list) or len(mappings) != AGX_COBOT_ACTION_DIM:
            raise ValueError("Cobot calibration report must contain 14 joint mappings")
        try:
            for expected_index, mapping in enumerate(mappings):
                if not isinstance(mapping, Mapping):
                    raise TypeError("joint mapping must be an object")
                index = mapping["index"]
                if isinstance(index, bool) or not isinstance(index, int) or index != expected_index:
                    raise ValueError("joint mappings must be ordered explicitly by index 0 through 13")
            scale = np.asarray([mappings[index]["scale"] for index in range(AGX_COBOT_ACTION_DIM)], dtype=np.float64)
            offset = np.asarray([mappings[index]["offset"] for index in range(AGX_COBOT_ACTION_DIM)], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "Cobot calibration mappings require ordered indices and finite scale and offset values"
            ) from exc
        if not np.isfinite(scale).all() or not np.isfinite(offset).all():
            raise ValueError("Cobot calibration mappings must be finite")
        if np.any(np.abs(scale[list(_ARM_INDICES)]) < 1e-8):
            raise ValueError("Arm calibration scales must be invertible")
        scale.setflags(write=False)
        offset.setflags(write=False)
        return cls(scale=scale, offset=offset)

    def puppet_targets(self, master_action: np.ndarray, puppet_state: np.ndarray) -> np.ndarray:
        master_action = np.asarray(master_action, dtype=np.float64)
        puppet_state = np.asarray(puppet_state, dtype=np.float64)
        if master_action.shape != (AGX_COBOT_ACTION_DIM,) or not np.isfinite(master_action).all():
            raise ValueError("Cobot gateway action must contain 14 finite master-space values")
        if puppet_state.shape != (AGX_COBOT_ACTION_DIM,) or not np.isfinite(puppet_state).all():
            raise ValueError("Cobot gateway feedback must contain 14 finite puppet-space values")
        target = puppet_state.copy()
        target[list(_ARM_INDICES)] = (
            master_action[list(_ARM_INDICES)] * self.scale[list(_ARM_INDICES)]
            + self.offset[list(_ARM_INDICES)]
        )
        # Cobot joint6 is physical gripper opening in metres, not LIBERO +/-1.
        # Match the validated Mingti command range; zero closes, larger opens.
        target[list(_GRIPPER_INDICES)] = np.clip(
            master_action[list(_GRIPPER_INDICES)], 0.0, 0.1
        )
        return target.astype(np.float32)



def rlt_action_encoding(config, *, calibration_path=None):
    """Build the portable numeric contract; robot calibration stays in simulator."""
    from enactive.core.common.joint_action import openpi_bimanual_joint_delta_mask

    if config.get("version") != "chunk_anchor_v1":
        raise ValueError("RLT action_encoding.version must be chunk_anchor_v1")
    scales = np.asarray(config.get("joint_delta_scale"), dtype=np.float64)
    if scales.shape != (12,) or not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("Set action_encoding.joint_delta_scale to 12 audited positive radian bounds")
    gripper = np.asarray(config.get("gripper_range"), dtype=np.float64)
    if gripper.shape != (2,) or not np.isfinite(gripper).all() or not 0 <= gripper[0] < gripper[1] <= 0.1:
        raise ValueError("RLT gripper_range must be within physical opening [0, 0.1] metres")
    scale, center = np.ones(14), np.zeros(14)
    scale[list(_ARM_INDICES)] = scales
    scale[list(_GRIPPER_INDICES)] = (gripper[1] - gripper[0]) / 2
    center[list(_GRIPPER_INDICES)] = gripper.mean()
    mapping_scale, mapping_offset = np.ones(14), np.zeros(14)
    if calibration_path:
        calibration = AgxCobotMasterCalibration.from_json(calibration_path)
        mapping_scale[list(_ARM_INDICES)] = calibration.scale[list(_ARM_INDICES)]
        mapping_offset[list(_ARM_INDICES)] = calibration.offset[list(_ARM_INDICES)]
    return {"version": "chunk_anchor_v1", "delta_mask": list(openpi_bimanual_joint_delta_mask(14)),
            "scale": scale.tolist(), "center": center.tolist(),
            "source_to_robot_scale": mapping_scale.tolist(), "source_to_robot_offset": mapping_offset.tolist()}

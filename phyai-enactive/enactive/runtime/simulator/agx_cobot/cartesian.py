"""Cobot Cartesian primitives routed through the existing authorized joint executor."""
from __future__ import annotations

from numbers import Real
import numpy as np
from scipy.spatial.transform import Rotation

from enactive.core.geometry.robot_kinematics import (
    COBOT_MAGIC_KINEMATIC_MODEL as MODEL, end_effector_pose, solve_end_effector_ik,
)

CARTESIAN_PRIMITIVES = ('move_to', 'move_pose', 'rotate_wrist', 'rotate_pitch')
CARTESIAN_PARAMETERS = {
    'move_to': ('arm', 'xyz', 'tol', 'step_clip', 'max_steps'),
    'move_pose': ('arm', 'xyz', 'target_yaw', 'target_pitch', 'tol', 'ori_tol', 'step_clip', 'max_steps'),
    'rotate_wrist': ('arm', 'target_yaw', 'delta_yaw', 'tol', 'max_steps'),
    'rotate_pitch': ('arm', 'target_pitch', 'delta_pitch', 'tol', 'max_steps'),
}



def _number(arguments, key, default, *, minimum=None, maximum=None):
    value = arguments.get(key, default)
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f'{key} must be a finite number')
    if (minimum is not None and value < minimum) or (maximum is not None and value > maximum):
        raise ValueError(f'{key} is outside [{minimum}, {maximum}]')
    return float(value)


def _angle(rotation, axis):
    matrix = rotation.as_matrix()
    return float(np.arctan2(matrix[1, 0], matrix[0, 0]) if axis == 'z'
                 else np.arctan2(matrix[1, 2], -matrix[2, 2]))


def _rotate_to(rotation, angle, axis):
    delta = (angle - _angle(rotation, axis) + np.pi) % (2*np.pi) - np.pi
    vector = [0., 0., delta] if axis == 'z' else [delta, 0., 0.]
    return Rotation.from_rotvec(vector) * rotation


def execute_cartesian_primitive(runtime, name, arguments):
    """Never publishes directly; every incremental IK target uses execute()."""
    if name not in CARTESIAN_PRIMITIVES:
        raise ValueError(f'Unsupported Cobot Cartesian primitive: {name}')
    if not isinstance(arguments, dict):
        raise ValueError('Cartesian arguments must be a mapping')
    if not runtime.motion_enabled or not runtime._motion_authorized:
        raise RuntimeError('Cobot Cartesian motion requires authorized physical enable')
    arm = arguments.get('arm')
    if arm not in runtime.enabled_arms:
        raise ValueError('Cartesian arm must be one of the explicitly enabled arms')
    context = {key: arguments[key] for key in ('grounding_id', 'grounding_stage') if key in arguments}
    arguments = {key: value for key, value in arguments.items() if key not in context}
    allowed = set(CARTESIAN_PARAMETERS[name])
    if set(arguments) - allowed:
        raise ValueError(f'{name} supports only {sorted(allowed)}')
    max_steps = arguments.get('max_steps', 80)
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or not 1 <= max_steps <= 200:
        raise ValueError('max_steps must be an integer in [1,200]')
    is_translation = name in {'move_to', 'move_pose'}
    tolerance = _number(arguments, 'tol', .012 if is_translation else .02, minimum=1e-5, maximum=.1)
    position_tol = tolerance if is_translation else .025
    orientation_tol = _number(arguments, 'ori_tol', .05, minimum=1e-5, maximum=.5) if name == 'move_pose' else (.05 if is_translation else tolerance)
    step_clip = _number(arguments, 'step_clip', .025, minimum=1e-5, maximum=.05) if is_translation else None
    role = f'{arm}_eef'
    start_index = 0 if arm == 'left' else 7
    indices = slice(start_index, start_index + 6)
    active = MODEL.joints[indices]
    state, _ = runtime._joint_feedback_snapshot()
    state = np.asarray(state, dtype=np.float64)
    initial = end_effector_pose(MODEL, state, role=role)
    target = initial.position_xyz.copy()
    rotation = initial.rotation
    if is_translation:
        raw = arguments.get('xyz')
        if not isinstance(raw, (list, tuple)) or len(raw) != 3 or any(isinstance(x, bool) or not isinstance(x, Real) for x in raw):
            raise ValueError('xyz must contain three finite numbers in cobot_base metres')
        target = np.asarray(raw, dtype=np.float64)
        if not np.isfinite(target).all():
            raise ValueError('xyz must contain three finite numbers in cobot_base metres')
        for key, axis in (('target_yaw', 'z'), ('target_pitch', 'x')):
            if key in arguments:
                rotation = _rotate_to(rotation, _number(arguments, key, None), axis)
    else:
        angle = 'yaw' if name == 'rotate_wrist' else 'pitch'
        absolute, relative = f'target_{angle}', f'delta_{angle}'
        if (absolute in arguments) == (relative in arguments):
            raise ValueError(f'Provide exactly one of {absolute} or {relative}')
        axis = 'z' if angle == 'yaw' else 'x'
        target_angle = (_number(arguments, absolute, None) if absolute in arguments else
                        _angle(rotation, axis) + _number(arguments, relative, None))
        rotation = _rotate_to(rotation, target_angle, axis)
    minimum = np.asarray(runtime.config['position_min'], dtype=np.float64)[indices]
    maximum = np.asarray(runtime.config['position_max'], dtype=np.float64)[indices]
    offsets = np.asarray(runtime.config['command_offsets'], dtype=np.float64)[indices]
    lower = np.maximum(minimum, minimum - offsets)
    upper = np.minimum(maximum, maximum - offsets)
    solve_options = dict(role=role, active_joints=active, joint_min=lower, joint_max=upper,
                         position_tolerance_m=min(1e-4, position_tol/10),
                         orientation_tolerance_rad=min(1e-4, orientation_tol/10))
    feasible = solve_end_effector_ik(MODEL, state, target, rotation, **solve_options)
    receipts = []
    failure = feasible.failure_reason
    final = initial
    if feasible.success:
        for _ in range(max_steps):
            state, _timestamps = runtime._joint_feedback_snapshot()
            state = np.asarray(state, dtype=np.float64)
            final = end_effector_pose(MODEL, state, role=role)
            position_error = float(np.linalg.norm(target-final.position_xyz))
            angle_error = float(np.linalg.norm((rotation*final.rotation.inv()).as_rotvec()))
            if position_error <= position_tol and angle_error <= orientation_tol:
                break
            next_position = target
            if step_clip is not None and position_error > step_clip:
                next_position = final.position_xyz+(target-final.position_xyz)*step_clip/position_error
            solved = solve_end_effector_ik(MODEL, state, next_position, rotation, **solve_options)
            if not solved.success:
                failure = solved.failure_reason
                break
            receipt = runtime.execute(solved.joint_positions[None, :], record_feedback=True)
            receipts.append({"requested_joint_target": solved.joint_positions.tolist(), **receipt})
        state, _timestamps = runtime._joint_feedback_snapshot()
        final = end_effector_pose(MODEL, np.asarray(state), role=role)
    position_error = float(np.linalg.norm(target-final.position_xyz))
    angle_error = float(np.linalg.norm((rotation*final.rotation.inv()).as_rotvec()))
    converged = feasible.success and position_error <= position_tol and angle_error <= orientation_tol
    return {
        **context, 'action': name, 'primitive': name, 'arm': arm, 'frame': 'cobot_base',
        'converged': bool(converged), 'completed': bool(converged), 'failed': not converged,
        'failure_reason': None if converged else failure or 'max_steps',
        'steps_used': len(receipts), 'max_steps': max_steps,
        'requested_target_xyz': target.tolist(), 'requested_target_quaternion_xyzw': rotation.as_quat().tolist(),
        'final_eef_pos': final.position_xyz.tolist(), 'final_eef_quat_xyzw': final.rotation.as_quat().tolist(),
        'position_error_m': position_error, 'orientation_error_rad': angle_error,
        'execution_receipts': receipts,
    }

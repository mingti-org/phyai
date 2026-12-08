"""Official BEHAVIOR evaluator transport attached to the canonical client loop.

The WebSocket endpoint only translates native observations/actions. Model loading,
HTTP request sequencing, planning and episode artifacts use the shared client.
"""
from __future__ import annotations

import asyncio
import http
from pathlib import Path
from queue import Queue
import threading
from typing import Any

import msgpack
import numpy as np
import yaml

from ..base import EpisodeSpec
from .analytic import (
    BEHAVIOR_ANALYTIC_PRIMITIVES, BEHAVIOR_PRIMITIVE_PARAMETERS,
    BEHAVIOR_GRIPPER_COMMAND_OPEN, BEHAVIOR_GRIPPER_COMMAND_CLOSED, BehaviorGripperPrimitive, BehaviorKinematicPrimitive,
)
from .geometry import camera_to_robot_base_matrix
from .schema import adapt_r1pro_observation, build_r1pro_hold_action, split_r1pro_action
from ..manipulation import ManipulationSimulatorClient, build_profile_client


def _pack_numpy(value):
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in 'buif':
            raise ValueError(f'unsupported native array dtype: {value.dtype}')
        return {b'__ndarray__': True, b'data': value.tobytes(), b'dtype': value.dtype.str, b'shape': value.shape}
    if isinstance(value, np.generic):
        return {b'__npgeneric__': True, b'data': value.item(), b'dtype': value.dtype.str}
    raise TypeError(f'cannot encode native {type(value).__name__}')


def _unpack_numpy(value):
    if b'__ndarray__' in value or b'__npgeneric__' in value:
        dtype = np.dtype(value[b'dtype'])
        if dtype.kind not in 'buif':
            raise ValueError(f'unsupported native array dtype: {dtype}')
        if b'__ndarray__' in value:
            return np.frombuffer(value[b'data'], dtype=dtype).reshape(value[b'shape'])
        return dtype.type(value[b'data'])
    return value


def _health_check(connection, request):
    if request.path == '/healthz':
        return connection.respond(http.HTTPStatus.OK, 'OK\n')
    return None


class _EvaluatorExchange:
    """One native evaluator connection, with each action acknowledged by its next observation."""

    def __init__(self, host, port):
        self.incoming = Queue()
        self.outgoing = Queue()
        self._ready = threading.Event()
        self._connected = False
        self._startup_error = None
        self._thread = threading.Thread(target=self._serve, args=(host, port), daemon=True)
        self._thread.start()
        self._ready.wait()
        if self._startup_error is not None:
            raise self._startup_error

    def _serve(self, host, port):
        try:
            asyncio.run(self._run(host, port))
        except Exception as exc:
            self._startup_error = exc
            self.incoming.put(exc)
            self._ready.set()

    async def _run(self, host, port):
        import websockets.asyncio.server as websocket_server
        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        async with websocket_server.serve(self._handle, host, port, compression=None, max_size=32 * 1024 * 1024,
                         process_request=_health_check) as server:
            self.port = server.sockets[0].getsockname()[1]
            self._ready.set()
            await self._stop.wait()

    async def _handle(self, websocket):
        if self._connected:
            await websocket.close(code=1008, reason='one evaluator per client')
            return
        self._connected = True
        packer = msgpack.Packer(default=_pack_numpy)
        try:
            await websocket.send(packer.pack({}))
            async for message in websocket:
                if not isinstance(message, bytes):
                    raise TypeError('BEHAVIOR evaluator must send msgpack bytes')
                request = msgpack.unpackb(message, object_hook=_unpack_numpy, strict_map_key=False)
                if not isinstance(request, dict):
                    raise TypeError('BEHAVIOR evaluator observation must be a mapping')
                if request.get('reset') is True:
                    self.incoming.put(None)
                    continue
                self.incoming.put(request)
                action = await asyncio.to_thread(self.outgoing.get)
                if action is None:
                    return
                await websocket.send(packer.pack({'action': action}))
        except Exception as exc:
            self.incoming.put(exc)
            raise
        finally:
            self._connected = False
            self.incoming.put(EOFError('BEHAVIOR evaluator disconnected'))

    def receive(self):
        value = self.incoming.get()
        if isinstance(value, Exception):
            raise value
        return value

    def close(self):
        self.outgoing.put(None)
        self._loop.call_soon_threadsafe(self._stop.set)
        self._thread.join(timeout=5)
        if self._thread.is_alive():
            raise RuntimeError('BEHAVIOR evaluator transport did not stop')


class BehaviorEnvironmentProfile:
    """Native R1Pro schema and primitives; evaluator scoring stays independent."""

    name = 'behavior'
    action_dim = 23
    temporal_action_chunks = False

    def __init__(self, *, env_root, env_config, num_episodes, max_steps, **options):
        del options
        path = Path(env_config).expanduser()
        config = yaml.safe_load(path.read_text())
        allowed = {'host', 'port', 'instruction', 'robot_name', 'urdf', 'eef_links'}
        if not isinstance(config, dict) or set(config) - allowed:
            raise ValueError(f'BEHAVIOR config supports only {sorted(allowed)}')
        self.instruction = str(config.get('instruction', '')).strip()
        if not self.instruction:
            raise ValueError('BEHAVIOR config requires an instruction')
        self.robot_name = str(config.get('robot_name', 'robot_r1'))
        self.max_steps = int(max_steps or 1000)
        if num_episodes < 1:
            raise ValueError('BEHAVIOR requires a positive explicit episode count')
        self._specs = [EpisodeSpec(f'behavior:{i}', self.instruction, 'behavior',
                                 extra={'max_steps': self.max_steps, 'max_act_calls': self.max_steps})
                       for i in range(num_episodes)]
        self._model = self._limits = None
        if config.get('urdf'):
            from enactive.core.geometry.robot_kinematics import load_urdf_kinematic_model
            links = config.get('eef_links')
            if not isinstance(links, dict) or set(links) != {'left', 'right'}:
                raise ValueError('BEHAVIOR analytic URDF requires explicit left/right eef_links')
            self._model, self._limits = load_urdf_kinematic_model(
                Path(env_root) / config['urdf'], root_link='base_link',
                end_effector_links={f'{side}_eef': link for side, link in links.items()},
            )
        self.primitives = BEHAVIOR_ANALYTIC_PRIMITIVES if self._model is not None else ('set_gripper', 'release')
        self._exchange = _EvaluatorExchange(str(config.get('host', '127.0.0.1')), int(config.get('port', 8000)))
        self._raw = None
        self._spec = None
        self._step = 0
        self._pending = False
        self._last_result = {}
        self._native_done = False
        self._reset_seen = False

    def episodes(self):
        return list(self._specs)

    def reset(self, spec):
        if self._pending:
            self._exchange.outgoing.put(build_r1pro_hold_action(self._raw.raw_proprio))
            self._pending = False
        # The evaluator owns reset. Subsequent episodes must observe its reset
        # marker before accepting frames as belonging to a new policy session.
        require_reset = self._spec is not None and not self._reset_seen
        while True:
            raw = self._exchange.receive()
            if raw is None:
                require_reset = False
                continue
            if require_reset:
                parsed = adapt_r1pro_observation(raw, robot_name=self.robot_name)
                self._exchange.outgoing.put(build_r1pro_hold_action(parsed.raw_proprio))
                continue
            break
        self._spec, self._step, self._last_result = spec, 0, {}
        self._native_done = self._reset_seen = False
        self._raw = adapt_r1pro_observation(raw, robot_name=self.robot_name)
        self._pending = True
        return self._response([])

    def _observation(self):
        raw = self._raw
        identity = f'{self._spec.episode_id}:{self._step}'
        views = {'head': raw.head_rgb, 'left_wrist': raw.left_wrist_rgb, 'right_wrist': raw.right_wrist_rgb}
        depths = {'head': raw.head_depth, 'left_wrist': raw.left_wrist_depth, 'right_wrist': raw.right_wrist_depth}
        transforms = {}
        for camera, calibration in raw.camera_calibrations.items():
            intrinsic = np.eye(4)
            intrinsic[:3, :3] = calibration.intrinsics
            transforms[camera] = camera_to_robot_base_matrix(calibration.pose_in_robot_base) @ np.linalg.inv(intrinsic)
        poses = {
            side: {'position_xyz': getattr(raw.proprio, f'eef_{side}_pos').tolist(),
                   'quaternion_xyzw': getattr(raw.proprio, f'eef_{side}_quat').tolist(),
                   'frame': 'robot_base',
                   'gripper_opening_m': float(np.abs(getattr(raw.proprio, f'gripper_{side}_qpos')).sum())}
            for side in ('left', 'right')
        }
        return {
            'backend': 'behavior', 'episode_id': self._spec.episode_id, 'scene_id': 'behavior',
            'step_id': self._step, 'instruction': self.instruction, 'task_type': 'manipulation',
            'rgb': views['head'], 'rgb_views': views, 'depth': depths['head'], 'depth_views': depths,
            'camera_to_world': transforms['head'], 'camera_to_world_views': transforms,
            'depth_unit': 'm', 'geometry_frame': 'robot_base', 'geometry_frame_id': f'robot_base@{identity}',
            'eef_poses': poses, 'proprio_state': raw.state.astype(np.float32),
            'state_xyzyaw': np.zeros(4, np.float32),
            'proprio_schema': ['base_vx', 'base_vy', 'base_omega', *[f'torso_joint{i+1}' for i in range(4)],
                              *[f'left_arm_joint{i+1}' for i in range(7)], 'left_gripper_opening_m',
                              *[f'right_arm_joint{i+1}' for i in range(7)], 'right_gripper_opening_m'],
            'manipulation_capabilities': {'arms': ['left', 'right'], 'dual_arm': True, 'mobile_base': True,
                                          'grasp_macros': False,
                                          'gripper_command': {'open': BEHAVIOR_GRIPPER_COMMAND_OPEN, 'close': BEHAVIOR_GRIPPER_COMMAND_CLOSED},
                                          'primitive_parameters': {name: list(BEHAVIOR_PRIMITIVE_PARAMETERS[name]) for name in self.primitives}},
            'manipulation_primitives': list(self.primitives), 'last_primitive_result': dict(self._last_result),
            'environment_success_available': False, 'completion_authority': 'high_policy_visual',
        }

    def _response(self, frames):
        return {'observation': self._observation(), 'frames': frames,
                'done': self._native_done or self._step >= self.max_steps, 'success': False, 'action_steps': self._step}

    def _advance(self, action):
        split_r1pro_action(action)
        if not self._pending:
            raise RuntimeError('BEHAVIOR action requires a pending native observation')
        self._pending = False
        self._exchange.outgoing.put(np.asarray(action, dtype=np.float32))
        raw = self._exchange.receive()
        if raw is None:
            self._native_done = self._reset_seen = True
            self._step += 1
            return None
        self._raw = adapt_r1pro_observation(raw, robot_name=self.robot_name)
        self._pending = True
        self._step += 1
        return self._raw.head_rgb.copy()

    def step(self, actions):
        chunk = np.asarray(actions, dtype=np.float32)
        if chunk.ndim != 2 or chunk.shape[1] != 23 or not len(chunk) or not np.isfinite(chunk).all():
            raise ValueError('BEHAVIOR actions require a finite nonempty [H,23] array')
        frames = []
        start_step = self._step
        for action in chunk:
            if self._native_done or self._step >= self.max_steps:
                break
            frame = self._advance(action)
            if frame is not None:
                frames.append(frame)
        self._last_result = {'primitive': 'joint_action_v1', 'requested_execution_horizon': len(chunk),
                             'actual_executed_steps': self._step-start_step, 'fresh_observation_available': self._pending}
        return {**self._response(frames), 'actual_executed_steps': self._step-start_step}

    def execute_primitive(self, name, arguments):
        if name not in self.primitives:
            raise ValueError(f'Unsupported BEHAVIOR primitive: {name}')
        context = {key: arguments[key] for key in ('grounding_id', 'grounding_stage') if key in arguments}
        arguments = {key: value for key, value in arguments.items() if key not in context}
        if name in {'set_gripper', 'release'}:
            primitive = BehaviorGripperPrimitive.from_decision(name, arguments, self._raw.raw_proprio)
        else:
            primitive = BehaviorKinematicPrimitive.from_decision(
                name, arguments, self._raw.raw_proprio, model=self._model, limits=self._limits)
        frames = []
        while not self._native_done and not primitive.should_complete(self._raw.raw_proprio) and self._step < self.max_steps:
            frame = self._advance(primitive.next_action(build_r1pro_hold_action(self._raw.raw_proprio)))
            if frame is not None:
                frames.append(frame)
        self._last_result = {**context, **primitive.result(self._raw.raw_proprio, fresh_observation_id=f'{self._spec.episode_id}:{self._step}')}
        return self._response(frames)

    def decorate_observation(self, observation, spec):
        return {**observation, 'max_act_calls': self.max_steps, 'benchmark_instruction': spec.instruction}

    def termination_info(self, spec, *, success, action_steps):
        del success
        return {'reason': 'evaluator_reset' if self._native_done else 'max_steps', 'episode_id': spec.episode_id, 'action_steps': action_steps,
                'environment_success_available': False}

    def diagnostics(self):
        return {'evaluator_transport': 'official_behavior_websocket', 'port': self._exchange.port,
                'environment_scoring': 'official_evaluator', 'analytic_urdf_loaded': self._model is not None}

    def close(self):
        self._exchange.close()


def build_simulator_client(**options: Any) -> ManipulationSimulatorClient:
    return build_profile_client(
        name='behavior', profile_builders={'behavior': BehaviorEnvironmentProfile},
        **{**options, 'env_profile': 'behavior'},
    )

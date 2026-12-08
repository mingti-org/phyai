from enactive.core.common.spatial_sampling import spatial_window_bounds

import numpy as np
import cv2

from enactive.core.common.understander_sampling import sample_history_indices
from enactive.runtime.inference.navigation.visual_diverse_history import VisualDiverseHistoryPool


class HistoryBuffer:
    """
    通用历史帧缓冲区，用于维护 generator 所需的原始图像滑动窗口，
    同时维护 understander (VLM) 所需的历史帧（保持原始分辨率）。

    State Buffer 现在存储的是相对于当前 Case 起始点的相对坐标。
    坐标系定义: 前(X+), 左(Y+), 上(Z+), 顺时针 Yaw 增大
    """

    def __init__(
        self,
        max_len=8,
        height=224,
        width=224,
        understander_memory_size=2,
        action_max_len=None,
        understander_sampling=None,
    ):
        self.max_len = max_len
        self.action_max_len = int(action_max_len) if action_max_len is not None else max_len
        self.action_max_len = max(1, self.action_max_len)
        self.max_state_len = 1
        self.H = height
        self.W = width
        self.understander_memory_size = understander_memory_size
        self.understander_sampling = understander_sampling or {"mode": "frame_ebbinghaus"}

        # Keep decoded pixels until the policy rank performs spatial processing.
        self.buffer = []
        self.state_buf = []  # list of relative state vectors (4,)

        # 全局状态缓存：保留当前帧的全局坐标 [x, y, z, yaw]
        # 用于 eval 端计算 relative pose 注入到 generator action_input.state[4:8]
        self.global_state_buf = []

        # Understander: 存储原始分辨率的帧 (Raw Resolution)
        self.understander_raw_frames = []  # 所有原始帧，用于采样
        # video_vit P1: full per-frame world-state history aligned with
        # ``understander_raw_frames``. Required for ``get_understander_pose_deltas`` so the
        # video_vit temporal sub-layer receives the same ego-motion signal
        # that PrepareEnactiveTransform attaches to training batches.
        self.understander_state_buf = []  # list of np.ndarray [4,] (x, y, z, yaw_deg)
        self.current_instruction = None  # 当前任务指令

        # 记录当前 Case 的起始绝对状态，用于计算相对坐标
        # 格式: [x_global, y_global, z_global, yaw_global]
        self.start_state = None

        # full_cot_hist_act: 滑动窗口历史 delta 动作缓冲区 (raw, 未归一化)
        # 每帧 update() 时由相邻 state_vec 差值计算并推入
        self.action_buf: list = []  # list of np.ndarray [4,]
        # Full per-episode history for canonical traj-align checkpoints.  The
        # fixed action_buf keeps key-horizon behavior; this preserves
        # enough online history to crop by traveled distance like training.
        self.action_full_buf: list = []  # list of np.ndarray [4,]
        self._prev_global_state = None  # 上一帧全局状态，用于增量 delta 计算
        self.visual_diverse_pool = VisualDiverseHistoryPool()
        self.visual_diverse_last_debug: dict = {}

    def reset(self):
        """完全重置（通常用于显式调用 /reset 接口时）"""
        self.buffer = []
        self.state_buf = []
        self.global_state_buf = []
        self.understander_raw_frames = []
        # video_vit P1: keep one entry per past understander frame so we can reproduce
        # the same per-frame pose deltas the trainer used. Parallel index to
        # ``understander_raw_frames``.
        self.understander_state_buf = []
        self.current_instruction = None
        self.start_state = None
        self.action_buf = []
        self.action_full_buf = []
        self._prev_global_state = None
        self.visual_diverse_pool.reset()
        self.visual_diverse_last_debug = {}

    def _configure_visual_diverse_pool(self):
        cfg = self.understander_sampling if isinstance(self.understander_sampling, dict) else {}
        if str(cfg.get("mode", "")).strip().lower() != "visual_diverse":
            return False
        self.visual_diverse_pool.configure(
            similarity_threshold=cfg.get("similarity_threshold"),
            feature_size=cfg.get("feature_size"),
            max_entries=cfg.get("max_pool_entries"),
        )
        return True

    def _update_visual_diverse_pool(self, rgb_img, *, frame_index: int):
        if not self._configure_visual_diverse_pool():
            return
        self.visual_diverse_pool.update(rgb_img, frame_index=frame_index)

    def _compute_relative_state(self, curr_state_vec):
        """
        计算相对坐标
        输入: curr_state_vec [x, y, z, yaw] (世界坐标)
        输出: rel_state_vec [x_rel, y_rel, z_rel, yaw_rel] (相对坐标)

        坐标系定义:
        - 前(X+), 左(Y+), 上(Z+)
        - Yaw: 逆时针(CCW)增大为正 [根据用户修正]
        """
        if self.start_state is None:
            return np.zeros(4, dtype=np.float32)

        # 1. 计算世界坐标系下的绝对差值
        dx_global = curr_state_vec[0] - self.start_state[0]
        dy_global = curr_state_vec[1] - self.start_state[1]
        dz_rel = curr_state_vec[2] - self.start_state[2]

        # 2. 计算相对 Yaw (逆时针增大)，wrap 到 [-180, 180] 与训练侧 action_input.py 对齐
        dyaw_rel = curr_state_vec[3] - self.start_state[3]
        dyaw_rel = (dyaw_rel + 180.0) % 360.0 - 180.0

        # 3. 坐标系旋转投影
        # 使用初始时刻的偏航角作为基准（角度制），与训练侧 action_input.py 对齐
        theta = np.deg2rad(self.start_state[3])

        # 反向旋转矩阵 R(-theta)，与 action_input.py 的 cos(-yaw_rad)/sin(-yaw_rad) 等价
        cos_a = np.cos(-theta)
        sin_a = np.sin(-theta)
        x_rel = dx_global * cos_a - dy_global * sin_a
        y_rel = dx_global * sin_a + dy_global * cos_a

        return np.array([x_rel, y_rel, dz_rel, dyaw_rel], dtype=np.float32)

    def update(self, rgb_img, state_vec, instruction=None):
        """
        rgb_img: numpy array (H_raw, W_raw, 3), uint8.
        state_vec: array-like (4,) -> [x, y, z, yaw] (Global Coords)
        instruction: str
        """
        # 确保 state_vec 是 float32 且形状正确
        state_vec = np.asarray(state_vec, dtype=np.float32).reshape(4)

        # === 0. 更新 understander 原始帧缓冲 ===
        self.understander_raw_frames.append(rgb_img.copy())
        # video_vit P1: parallel state buffer aligned with understander_raw_frames so the
        # Ebbinghaus-sampled indices map directly to known world-frame poses.
        self.understander_state_buf.append(state_vec.copy())
        self._update_visual_diverse_pool(rgb_img, frame_index=len(self.understander_raw_frames) - 1)

        # === 1. 新 Case 检测逻辑 ===
        if instruction is not None:
            if self.current_instruction is None or instruction != self.current_instruction:
                # [新 Case 开始]
                self.current_instruction = instruction
                self.understander_raw_frames = [rgb_img.copy()]  # 重置，首帧即 start frame
                self.understander_state_buf = [state_vec.copy()]  # video_vit P1 parallel reset
                self.visual_diverse_pool.reset()
                self._update_visual_diverse_pool(rgb_img, frame_index=0)

                # 记录起始状态 (Global)
                self.start_state = state_vec.copy()

                # 清空 Buffer
                self.buffer = []
                self.state_buf = []
                self.global_state_buf = []
                # 重置动作历史（新 Case 没有历史动作）
                self.action_buf = []
                self.action_full_buf = []
                self._prev_global_state = None

        # === 2. 计算相对坐标 ===
        # 如果是第一帧，rel_state 应该是 [0, 0, 0, 0]
        if self.start_state is None:
            self.start_state = state_vec.copy()

        rel_state_vec = self._compute_relative_state(state_vec)

        # === 3. 存入 Buffer ===
        self.buffer.append(rgb_img.copy())
        self.state_buf.append(rel_state_vec)  # 存入的是相对坐标

        # 保存全局坐标（用于 relative pose 注入），只保留最新 1 帧
        self.global_state_buf = [state_vec.copy()]

        # 维持窗口大小
        if len(self.buffer) > self.max_len:
            self.buffer.pop(0)
        if len(self.state_buf) > self.max_state_len:
            self.state_buf.pop(0)

        # --- full_cot_hist_act: 计算每步 delta 动作并推入滑动窗口 ---
        # delta 在 _prev 帧的机体坐标系中表示（与训练侧 ActionInterpolateTransform 一致）
        if self._prev_global_state is not None:
            dx_w = state_vec[0] - self._prev_global_state[0]
            dy_w = state_vec[1] - self._prev_global_state[1]
            dz = state_vec[2] - self._prev_global_state[2]
            dyaw = (state_vec[3] - self._prev_global_state[3] + 180.0) % 360.0 - 180.0
            theta = np.deg2rad(self._prev_global_state[3])
            cos_a, sin_a = np.cos(-theta), np.sin(-theta)
            dx = dx_w * cos_a - dy_w * sin_a
            dy = dx_w * sin_a + dy_w * cos_a
            delta = np.array([dx, dy, dz, dyaw], dtype=np.float32)
        else:
            delta = np.zeros(4, dtype=np.float32)
        self.action_buf.append(delta)
        self.action_full_buf.append(delta)
        if len(self.action_buf) > self.action_max_len:
            self.action_buf.pop(0)
        self._prev_global_state = state_vec.copy()

    def get_generator_frames(self) -> list[np.ndarray]:
        """Return raw HWC frames in the original padded temporal order."""
        if not self.buffer:
            return [np.zeros((self.H, self.W, 3), dtype=np.uint8) for _ in range(self.max_len)]

        frames = list(self.buffer)

        # 不足 8 张的用最老的一帧 (frames[0]) 填充
        # 对于新 Case，frames[0] 就是 Start Frame (t=0)
        while len(frames) < self.max_len:
            frames.insert(0, frames[0])

        return frames

    def get_generator_images_np(self):
        """CPU reference/export view; policy execution uses get_generator_frames."""
        return np.stack(
            [
                cv2.resize(frame, (self.W, self.H)) if frame.shape[:2] != (self.H, self.W) else frame.copy()
                for frame in self.get_generator_frames()
            ]
        )

    def get_generator_states_np(self):
        """
        返回 generator 所需的状态历史。
        [重要] 此时返回的已经是相对坐标了。
        """
        if not self.state_buf:
            return np.zeros((self.max_state_len, 4), dtype=np.float32)

        states = list(self.state_buf)

        # 填充逻辑：用最老的（即相对起点的 0,0,0,0）填充
        while len(states) < self.max_state_len:
            states.insert(0, states[0])

        return np.stack(states, axis=0)  # (T, 4)

    def get_current_global_state(self):
        """
        返回当前帧的全局坐标 (4,)，用于 relative pose 注入。
        推理时 generator/understander 都在当前帧调用，所以两者共用同一个全局状态。
        """
        if not self.global_state_buf:
            return None
        return self.global_state_buf[-1]

    def get_past_actions_np(self, k: int = None) -> np.ndarray:
        """返回最近 k 步的 raw delta 动作 [k, 4] float32。
        不足 k 步时在最前面补零（对应任务起始阶段无历史动作）。
        用于 full_cot_hist_act 模式：传入 build_understander_condition(past_actions=...) 前，
        归一化和量化在模型侧 (build_understander_condition) 完成，此处返回原始值。
        """
        k = k if k is not None else self.max_len
        buf = list(self.action_buf)
        while len(buf) < k:
            buf.insert(0, np.zeros(4, dtype=np.float32))
        return np.stack(buf[-k:], axis=0).astype(np.float32)  # [k, 4]

    def get_past_actions_for_distance_np(
        self,
        target_path_length_m: float,
        *,
        max_actions: int | None = None,
    ) -> np.ndarray:
        """Return recent raw deltas covering approximately target XY arc length.

        This is the online counterpart to dynamic history windows used by
        `traj_align_length_m` training.  The returned raw deltas are later
        canonicalized to the token horizon, so the exact count may vary with
        simulator step size.
        """
        target = max(float(target_path_length_m), 0.0)
        buf = list(self.action_full_buf)
        if len(buf) > 1 and np.allclose(np.asarray(buf[0], dtype=np.float32), 0.0):
            buf = buf[1:]
        if max_actions is not None and int(max_actions) > 0:
            buf = buf[-int(max_actions) :]
        if not buf:
            return np.zeros((1, 4), dtype=np.float32)
        if target <= 0.0:
            return np.stack(buf[-1:], axis=0).astype(np.float32)

        deltas = np.stack(buf, axis=0).astype(np.float32)
        # Body- and world-frame displacement have identical XY lengths.
        xy = np.zeros((len(deltas) + 1, 2))
        xy[1:, 0] = np.cumsum(np.linalg.norm(deltas[:, :2], axis=1))
        start, end = spatial_window_bounds(xy, target, direction="history", max_transitions=len(deltas))
        return deltas[start:end]

    def get_understander_input(self):
        """Return understander frames using the configured training-time schedule.

        The default is historical frame-index Ebbinghaus. Checkpoints trained
        with geometry-aware understander sampling can pass the same config here so sim
        inference uses the identical frame selection policy.
        """
        if not self.understander_raw_frames:
            return []
        n = int(self.understander_memory_size)
        if n <= 1:
            return [self.understander_raw_frames[-1]]

        indices = self.get_understander_indices()
        return [self.understander_raw_frames[int(i)] for i in indices]

    def get_understander_indices(self):
        """Return the understander frame indices used by :meth:`get_understander_input`."""
        if not self.understander_raw_frames:
            return np.array([], dtype=np.int64)
        n = int(self.understander_memory_size)
        if n <= 1:
            return np.array([len(self.understander_raw_frames) - 1], dtype=np.int64)

        step_index = len(self.understander_raw_frames) - 1
        states = np.stack(self.understander_state_buf, axis=0) if self.understander_state_buf else None
        cfg = self.understander_sampling if isinstance(self.understander_sampling, dict) else {}
        if str(cfg.get("mode", "")).strip().lower() == "visual_diverse":
            indices = self.visual_diverse_pool.select_indices(
                num_frames=n,
                current_index=step_index,
                include_current=bool(cfg.get("include_current", True)),
                include_start=bool(cfg.get("include_start", False)),
            )
            self.visual_diverse_last_debug = self.visual_diverse_pool.debug(selected_indices=indices)
            return indices
        return sample_history_indices(
            current_index=step_index,
            max_length=len(self.understander_raw_frames),
            states=states,
            config=self.understander_sampling,
            num_frames=n,
        ).astype(np.int64)

    def get_current_frame_index(self) -> int:
        """Return the episode-scoped identity of the latest stored observation."""
        if not self.understander_raw_frames:
            raise RuntimeError("understander history has no current frame")
        return len(self.understander_raw_frames) - 1

    def get_understander_frame_gaps(
        self,
        indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """video_vit P1: signed frame-index gaps from each sampled understander
        frame to the current understander frame. Last entry is always 0; older frames
        are negative integers. Shape ``[N]``, dtype int64.
        """
        selected = (
            self.get_understander_indices() if indices is None else np.asarray(indices, dtype=np.int64).reshape(-1)
        )
        if selected.size == 0:
            return selected.astype(np.int64)
        return (selected.astype(np.int64) - int(selected[-1])).astype(np.int64)

    def get_understander_states_xyzyaw(
        self,
        indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return sampled world poses aligned with the understander frames."""

        if len(self.understander_state_buf) != len(self.understander_raw_frames):
            raise RuntimeError(
                "understander state/frame history is misaligned: "
                f"states={len(self.understander_state_buf)} "
                f"frames={len(self.understander_raw_frames)}"
            )
        selected = (
            self.get_understander_indices() if indices is None else np.asarray(indices, dtype=np.int64).reshape(-1)
        )
        if selected.size == 0:
            return np.zeros((0, 4), dtype=np.float32)
        if np.any(selected < 0) or np.any(selected >= len(self.understander_state_buf)):
            raise IndexError(
                "understander history indices are outside the aligned state buffer: "
                f"indices={selected.tolist()} size={len(self.understander_state_buf)}"
            )
        return np.stack(
            [np.asarray(self.understander_state_buf[int(index)], dtype=np.float32)[:4] for index in selected],
            axis=0,
        )

    def get_understander_pose_deltas(
        self,
        indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """video_vit P1: per-understander-frame ego-motion pose delta in the **current**
        frame's body coordinates, normalized into roughly ``[-1, 1]``.

        Output shape ``[N, 4]`` with each row ``(dx, dy, dz, dyaw)``:
          * ``dx, dy, dz`` are world-frame translation from the past frame to
            the current frame, rotated into the **current** frame's heading,
            then divided by ``POSE_XYZ_SCALE`` (5 m).
          * ``dyaw`` is the wrapped signed yaw delta divided by
            ``POSE_YAW_SCALE`` (180 deg).
        The last row corresponds to the current frame and is exactly zero.

        The normalization scales (5 m / 180 deg) and the body-frame rotation
        convention exactly match :func:`compute_understander_pose_delta_local` in
        ``enactive/core/common/trajectory_ops.py`` so train and inference see
        the same statistics.
        """
        from enactive.core.common.trajectory_ops import (
            compute_understander_pose_delta_local,
        )

        states = self.get_understander_states_xyzyaw(indices)
        return compute_understander_pose_delta_local(states)

    def get_vlm_input(self):
        return self.get_understander_input()

    def get_vlm_indices(self):
        return self.get_understander_indices()

    def get_vlm_frame_gaps(self) -> np.ndarray:
        return self.get_understander_frame_gaps()

    def get_vlm_pose_deltas(self) -> np.ndarray:
        return self.get_understander_pose_deltas()

import os
import torch


def _parse_bool_like(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        raw = value.strip().lower()
        if raw in ("true", "1", "yes", "y", "on"):
            return True
        if raw in ("false", "0", "no", "n", "off"):
            return False
    return None


def resolve_inject_rel_pose_generator(
    default: bool = False,
    model_config=None,
    prefer_env: bool = True,
    env_name: str = "INJECT_REL_POSE_GENERATOR",
) -> bool:
    if prefer_env:
        env_raw = os.getenv(env_name)
        env_parsed = _parse_bool_like(env_raw)
        if env_parsed is not None:
            return env_parsed

    if model_config is not None:
        cfg_raw = getattr(model_config, "inject_rel_pose_generator", None)
        cfg_parsed = _parse_bool_like(cfg_raw)
        if cfg_parsed is not None:
            return cfg_parsed
        if cfg_raw is not None:
            return bool(cfg_raw)

    return bool(default)


def get_model_inject_rel_pose_generator(model_config, default: bool = False) -> bool:
    if model_config is None:
        return bool(default)
    cfg_raw = getattr(model_config, "inject_rel_pose_generator", None)
    cfg_parsed = _parse_bool_like(cfg_raw)
    if cfg_parsed is not None:
        return cfg_parsed
    if cfg_raw is not None:
        return bool(cfg_raw)
    return bool(default)


def ensure_inject_rel_pose_generator_consistency(
    runtime_enabled: bool,
    model_config=None,
    source: str = "runtime",
):
    model_enabled = get_model_inject_rel_pose_generator(model_config=model_config, default=False)
    runtime_enabled = bool(runtime_enabled)
    if model_config is None:
        return runtime_enabled
    if runtime_enabled != model_enabled:
        raise ValueError(
            "inject_rel_pose_generator mismatch: "
            f"model.config={model_enabled}, {source}={runtime_enabled}. "
            "Please align runtime switch with model config.json."
        )
    return runtime_enabled


def _relative_pose_local_4d(generator_pose: torch.Tensor, understander_pose: torch.Tensor) -> torch.Tensor:
    """
    计算 understander 在 generator 坐标系下的 4D 相对位姿: [dx_local, dy_local, dz_local, dyaw_deg_wrapped]
    输入/输出单位约定：xyz 与原状态一致，yaw 为角度制。
    """
    src = generator_pose[..., :4]
    tgt = understander_pose[..., :4]

    dx = tgt[..., 0] - src[..., 0]
    dy = tgt[..., 1] - src[..., 1]
    dz = tgt[..., 2] - src[..., 2]

    yaw_src_deg = src[..., 3]
    yaw_src_rad = torch.deg2rad(yaw_src_deg)
    cos_a = torch.cos(-yaw_src_rad)
    sin_a = torch.sin(-yaw_src_rad)

    dx_local = dx * cos_a - dy * sin_a
    dy_local = dx * sin_a + dy * cos_a

    dyaw = tgt[..., 3] - src[..., 3]
    dyaw = torch.remainder(dyaw + 180.0, 360.0) - 180.0

    return torch.stack([dx_local, dy_local, dz, dyaw], dim=-1)


def _normalize_with_state_minmax(delta_pose: torch.Tensor, state_min, state_max) -> torch.Tensor:
    """
    使用 state.drone 的 min-max 统计将后四维相对位姿映射到 [-1, 1]。
    仅对前4维进行归一化；统计缺失或维度不足时返回原值。
    """
    if state_min is None or state_max is None:
        return delta_pose

    min_t = torch.as_tensor(state_min, device=delta_pose.device, dtype=delta_pose.dtype)
    max_t = torch.as_tensor(state_max, device=delta_pose.device, dtype=delta_pose.dtype)
    if min_t.numel() < 4 or max_t.numel() < 4:
        return delta_pose

    min_t = min_t[:4]
    max_t = max_t[:4]
    diff = max_t - min_t
    mask = diff.abs() > 1e-6
    safe_diff = torch.where(mask, diff, torch.ones_like(diff))

    normalized = (delta_pose - min_t) / safe_diff * 2.0 - 1.0
    normalized = torch.where(mask, normalized, torch.zeros_like(normalized))
    return normalized


def maybe_inject_relative_pose_into_action_input(
    action_input,
    generator_state,
    understander_state,
    enabled: bool,
    logger=None,
    preserve_state_dim: bool = True,
    inplace: bool = False,
    state_min=None,
    state_max=None,
):
    if not enabled:
        return action_input
    if action_input is None:
        return action_input

    state = action_input.get("state")
    if state is None or generator_state is None or understander_state is None:
        return action_input

    try:
        if state.ndim not in (2, 3):
            return action_input

        batch_size = int(state.shape[0])

        # Fast path: common training case with state=(B,T,D), pose=(B,d)
        if preserve_state_dim and state.ndim == 3:
            generator_fast = torch.as_tensor(generator_state, device=state.device, dtype=state.dtype)
            understander_fast = torch.as_tensor(understander_state, device=state.device, dtype=state.dtype)
            if (
                generator_fast.ndim == 2
                and understander_fast.ndim == 2
                and generator_fast.shape[0] == batch_size
                and understander_fast.shape[0] == batch_size
            ):
                if generator_fast.shape[-1] < 4 or understander_fast.shape[-1] < 4:
                    return action_input
                delta_fast = _relative_pose_local_4d(generator_fast, understander_fast)
                delta_fast = _normalize_with_state_minmax(delta_fast, state_min, state_max)
                target_state = state if inplace else state.clone()
                start_idx = 4
                end_idx = min(start_idx + 4, target_state.shape[-1])
                inject_dim = max(0, end_idx - start_idx)
                if inject_dim > 0:
                    target_state[..., start_idx:end_idx] = delta_fast[:, None, :inject_dim].expand(-1, target_state.shape[1], -1)
                action_input["state"] = target_state
                return action_input

        def _to_batch_matrix(tensor_like, batch: int):
            tensor = torch.as_tensor(tensor_like, device=state.device, dtype=state.dtype)
            if tensor.ndim == 1:
                if tensor.numel() % batch == 0:
                    return tensor.view(batch, -1)
                return None

            if tensor.ndim >= 2:
                if tensor.shape[0] == batch:
                    return tensor.reshape(batch, -1)
                if tensor.shape[0] == 1:
                    return tensor.reshape(1, -1).expand(batch, -1)

                flat = tensor.reshape(-1)
                if flat.numel() % batch == 0:
                    return flat.view(batch, -1)
                return None

            return None

        generator_mat = _to_batch_matrix(generator_state, batch_size)
        understander_mat = _to_batch_matrix(understander_state, batch_size)
        if generator_mat is None or understander_mat is None:
            raise ValueError(
                f"cannot align stream state to batch={batch_size}, "
                f"generator_shape={tuple(torch.as_tensor(generator_state).shape)}, "
                f"understander_shape={tuple(torch.as_tensor(understander_state).shape)}"
            )

        if generator_mat.shape[-1] < 4 or understander_mat.shape[-1] < 4:
            return action_input

        delta_pose = _relative_pose_local_4d(generator_mat, understander_mat)
        delta_pose = _normalize_with_state_minmax(delta_pose, state_min, state_max)

        if state.ndim == 3:
            delta_pose = delta_pose.unsqueeze(1).expand(-1, state.shape[1], -1)

        if preserve_state_dim:
            injected_state = state if inplace else state.clone()
            start_idx = 4
            end_idx = min(start_idx + 4, injected_state.shape[-1])
            inject_dim = max(0, end_idx - start_idx)
            if inject_dim > 0:
                injected_state[..., start_idx:end_idx] = delta_pose[..., :inject_dim]
            action_input["state"] = injected_state
        else:
            action_input["state"] = torch.cat([state, delta_pose], dim=-1)
    except Exception as exc:
        if logger is not None:
            logger.warning(f"Skip relative-pose injection due to shape/device mismatch: {exc}")
    return action_input

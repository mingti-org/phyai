#!/usr/bin/env python
"""训练/推理契约差分探针（盯炉第 0 层）。

Enactive 历史上最贵的事故不是 loss 爆炸，而是训练侧和在线推理侧对同一份
checkpoint 解析出不同口径（norm stats 归约、canonical history 窗口、
embodiment_id、prompt、horizon）。这类 bug 在任何训练曲线上都不可见，
只能用"两条路径算同一件事，断言结果一致"来拦。

本工具读取 checkpoint-local metadata 和显式外部 data config，复用真实的训练/推理代码路径做
数值对比，不需要 GPU、不读取数据样本。开训前 / 评估前各跑一次：

    uv run python tools/training_eval_diagnostics/check_train_infer_contract.py \
        output/<run>/checkpoint-XXXX \
        --data-config scripts/configs/data/<experiment>.yaml

任何 FAIL 都意味着闭环/开环会用错口径，必须先修再训/评。
退出码：0 = 全部 PASS（含 SKIP），1 = 存在 FAIL。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"
_RESULTS: list[tuple[str, str, str]] = []


def _report(name: str, status: str, detail: str = "") -> None:
    _RESULTS.append((name, status, detail))
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""), flush=True)


def _load_data_config(data_config_path: Path) -> dict:
    import yaml

    if not data_config_path.is_file():
        raise FileNotFoundError(f"Data config does not exist: {data_config_path}")
    payload = yaml.safe_load(data_config_path.read_text(encoding="utf-8")) or {}
    return payload if isinstance(payload, dict) else {}


def check_runtime_resolution(model_path: Path) -> dict:
    """Resolve the declared serving contract without loading model weights.

    Manipulation preprocessing belongs to the model. Navigation-only defaults
    (image size, history and embodiment tokens) are not its runtime contract.
    """
    from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint
    from enactive.modeling.models.common.registry import checkpoint_online_policy_contract

    manifest = validate_loadable_policy_checkpoint(model_path)
    contract = checkpoint_online_policy_contract(str(model_path))
    if contract == "manipulation":
        resolved = _resolve_manipulation_contract(model_path, manifest)
    else:
        resolved = _resolve_navigation_contract(model_path)
    resolved["online_policy_contract"] = contract
    for key, value in resolved.items():
        print(f"  resolved {key} = {value}")
    _report("runtime-resolution", PASS, "checkpoint-local 解析完成（人工核对上面各项）")
    return resolved


def _control_command_representation(control: dict, action_dim: int) -> str:
    """Read the reference frame of the physical commands passed through by the decoder."""
    from enactive.core.common.action_representation import (
        ABSOLUTE_TARGET,
        STEP_DELTA,
        normalize_action_representation,
    )
    from enactive.data.adapters import CONTROL_COMMAND_ACTION_CONTRACT

    try:
        action = control["modalities"]["action"]["actions"]
    except (KeyError, TypeError) as exc:
        raise ValueError("control_action metadata requires modalities.action.actions") from exc
    if not isinstance(action, dict) or action.get("action_contract") != CONTROL_COMMAND_ACTION_CONTRACT:
        raise ValueError("control_action.modalities.action.actions must declare action_contract='control_command'")
    shape = action.get("shape")
    if shape != [action_dim] or type(shape[0]) is not int:
        raise ValueError(f"control_action shape {shape!r} disagrees with normalization action_dim={action_dim}")
    representation = normalize_action_representation(action.get("representation"))
    if representation not in {STEP_DELTA, ABSOLUTE_TARGET}:
        raise ValueError(f"Unsupported control_command representation {representation!r}")
    expected_absolute = representation == ABSOLUTE_TARGET
    if action.get("absolute", expected_absolute) is not expected_absolute:
        raise ValueError(f"control_action absolute flag {action['absolute']!r} disagrees with {representation!r}")
    if (
        "control_mode" in control
        and "control_mode" in action
        and action["control_mode"] != control["control_mode"]
    ):
        raise ValueError("control_action control_mode disagrees with modalities.action.actions.control_mode")
    return representation


def _resolve_manipulation_contract(model_path: Path, manifest: dict) -> dict:
    from enactive.core.checkpoint.policy_normalization import PolicyNormalizer
    from enactive.core.checkpoint.schema import validate_checkpoint_manifest
    from enactive.core.common.action_representation import STEP_DELTA, normalize_action_representation
    from enactive.core.common.joint_action import joint_position_action_contract_from_metadata
    from enactive.core.checkpoint.loading import resolve_prompt_path
    from enactive.runtime.inference.common.checkpoint import resolve_state_input_mode

    runtime = manifest["runtime"]
    normalizer = PolicyNormalizer.from_checkpoint(model_path, manifest)
    declared_dim = runtime.get("valid_action_dim")
    if declared_dim is not None and int(declared_dim) != normalizer.action_dim:
        raise ValueError(
            f"runtime.valid_action_dim={declared_dim} differs from "
            f"normalization action_dim={normalizer.action_dim}"
        )
    horizon = runtime.get("action_horizon")
    if horizon is None:
        raise ValueError("Manipulation checkpoint must declare action_horizon")
    metadata_file = manifest.get("metadata_file")
    metadata = json.loads((model_path / metadata_file).read_text(encoding="utf-8")) if metadata_file else {}
    joint = joint_position_action_contract_from_metadata(metadata)
    if "control_action" in metadata:
        if joint is not None:
            raise ValueError("Manipulation metadata declares both control_action and joint_position actions")
        representation = _control_command_representation(metadata["control_action"], normalizer.action_dim)
    else:
        representation = joint.representation if joint is not None else STEP_DELTA
    declared_representation = runtime.get("trajectory_representation")
    if declared_representation is None:
        effective_runtime = {**runtime, "trajectory_representation": representation}
        validate_checkpoint_manifest(
            {**manifest, "runtime": effective_runtime},
            config_payload=json.loads((model_path / "config.json").read_text(encoding="utf-8")),
        )
    elif normalize_action_representation(declared_representation) != representation:
        raise ValueError(
            "runtime.trajectory_representation disagrees with manipulation action contract: "
            f"runtime={declared_representation!r}, action contract={representation!r}"
        )
    if joint is not None and joint.action_dim != normalizer.action_dim:
        raise ValueError("joint_position metadata disagrees with normalization action dimension")
    return {
        "prompt": resolve_prompt_path(str(model_path)),
        "state_input_mode": resolve_state_input_mode(str(model_path)),
        "action_horizon": int(horizon),
        "trajectory_representation": representation,
        "valid_action_dim": normalizer.action_dim,
        "normalization_type": normalizer.method,
        "action_space_kind": "joint_position" if joint is not None else "manipulation",
        "action_representation": representation,
    }


def _resolve_navigation_contract(model_path: Path) -> dict:
    from enactive.runtime.inference.navigation.checkpoint_runtime import (
        resolve_canonical_history_target_path_length_m,
        resolve_embodiment_id,
        resolve_hist_key_action_horizon,
        resolve_hist_token_horizon,
        resolve_reduce_action_horizon_stats,
        resolve_understander_image_size_from_checkpoint,
        resolve_trajectory_representation,
        resolve_valid_action_dim,
    )
    from enactive.core.checkpoint.loading import resolve_prompt_path
    from enactive.runtime.inference.common.checkpoint import resolve_state_input_mode
    from enactive.evaluation.open_loop.action_space import resolve_open_loop_action_space

    action_space = resolve_open_loop_action_space(
        model_path / "vla_metadata.json",
        fallback_action_dim=resolve_valid_action_dim(str(model_path)),
        online_policy_contract="navigation",
        trajectory_representation=resolve_trajectory_representation(str(model_path)),
    )

    resolved = {
        "prompt": resolve_prompt_path(str(model_path)),
        "embodiment_id": resolve_embodiment_id(str(model_path)),
        "hist_key_action_horizon": resolve_hist_key_action_horizon(str(model_path)),
        "hist_token_horizon": resolve_hist_token_horizon(str(model_path)),
        "action_horizon": resolve_hist_token_horizon(str(model_path)),
        "canonical_history_target_path_length_m": resolve_canonical_history_target_path_length_m(
            str(model_path)
        ),
        "state_input_mode": resolve_state_input_mode(str(model_path)),
        "understander_image_size": resolve_understander_image_size_from_checkpoint(str(model_path)),
        "trajectory_representation": resolve_trajectory_representation(str(model_path)),
        "valid_action_dim": resolve_valid_action_dim(str(model_path)),
        "reduce_action_horizon_stats": resolve_reduce_action_horizon_stats(str(model_path)),
        "action_space_kind": action_space.kind,
        "action_representation": action_space.representation,
    }
    return resolved


def check_horizon_consistency(model_path: Path, data_config_path: Path, resolved: dict) -> None:
    """action tokenizer H_fut、model config action_horizon、data config 三方一致。"""
    from enactive.data.vla import resolve_action_horizon_from_config

    data_cfg = _load_data_config(data_config_path)
    data_horizon = resolve_action_horizon_from_config(data_cfg)
    model_cfg = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    head_cfg = (model_cfg.get("dit_config") or {}).get("generator_cfg") or {}
    model_horizon = model_cfg.get("action_horizon", head_cfg.get("action_horizon"))
    tok_horizon = resolved["action_horizon"]

    values = {
        "data_config.action_horizon": data_horizon,
        "model_config.action_horizon": model_horizon,
        "runtime.action_horizon": tok_horizon,
    }
    present = {k: int(v) for k, v in values.items() if v is not None}
    if len(set(present.values())) <= 1:
        _report("horizon-consistency", PASS, str(present))
    else:
        _report("horizon-consistency", FAIL, f"horizon 不一致: {present}")


def check_action_contract_consistency(data_config_path: Path, resolved: dict) -> None:
    """训练数据的动作表示/有效维度必须与 checkpoint 推理解析一致。"""
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    from enactive.data.vla import (
        resolve_trajectory_representation_from_config,
        resolve_valid_action_dim_from_config,
    )

    data_cfg = _load_data_config(data_config_path)
    if resolved.get("action_space_kind") == "joint_position":
        expected_representation = resolve_trajectory_representation_from_config(data_cfg)
        expected_dim = int(resolve_valid_action_dim_from_config(data_cfg))
        actual_dim = int(resolved["valid_action_dim"])
        actual_representation = str(resolved.get("trajectory_representation"))
        action_space_representation = str(resolved.get("action_representation"))
        detail = (
            f"training=joint_position[{expected_dim}] {expected_representation}, "
            f"inference=joint_position[{actual_dim}] {actual_representation} "
            f"action_space={action_space_representation}"
        )
        if (
            expected_dim == actual_dim
            and actual_representation == expected_representation
            and action_space_representation == expected_representation
        ):
            _report(
                "action-contract-consistency",
                PASS,
                detail,
            )
        else:
            _report(
                "action-contract-consistency",
                FAIL,
                detail,
            )
        return
    expected = {
        "trajectory_representation": resolve_trajectory_representation_from_config(data_cfg),
        "valid_action_dim": int(resolve_valid_action_dim_from_config(data_cfg)),
    }
    actual = {
        "trajectory_representation": str(resolved["trajectory_representation"]),
        "valid_action_dim": int(resolved["valid_action_dim"]),
    }
    if actual == expected:
        _report("action-contract-consistency", PASS, f"training={expected}, inference={actual}")
    else:
        _report("action-contract-consistency", FAIL, f"training={expected}, inference={actual}")


def _training_reduce_flag_from_registry(data_config_path: Path) -> bool | None:
    """从 data_types 注册表推导训练侧实际使用的 action reduce flag。

    这是训练事实源（NormalizeTransform 在 transform 链里的真实配置），
    与推理侧 resolver 的探测结果相互独立——两者交叉断言才能抓住
    resolver 自身解析错误。非 sharded trajectory execution 返回 None。
    """
    data_cfg = _load_data_config(data_config_path)
    from enactive.data.adapters import get_dataset_adapter

    if not any(
        isinstance(item, dict)
        and item.get("adapter")
        and get_dataset_adapter(item["adapter"]).execution == "sharded"
        for item in data_cfg.get("datasets", [])
    ):
        return None
    dataset_types = {
        str(get_dataset_adapter(item["adapter"]).implementation_key or "")
        for item in (data_cfg.get("datasets") or [])
        if isinstance(item, dict) and item.get("adapter")
    }
    if not dataset_types:
        return None

    import enactive.data.trajectory.sharded.data_types  # noqa: F401  (trigger registration)
    from enactive.data.trajectory.sharded.registry import get_dataset_type
    from enactive.data.trajectory.sharded.transforms.base import NormalizeTransform

    flags = set()
    for name in dataset_types:
        try:
            cfg = get_dataset_type(name)
        except (KeyError, ValueError):
            return None
        for tf in cfg.train_transforms:
            if isinstance(tf, NormalizeTransform) and "action" in getattr(tf, "_reduce_horizon_stats", {}):
                flags.add(bool(tf._reduce_horizon_stats["action"]))
    if len(flags) != 1:
        return None  # 混合口径或未找到，调用方降级为单侧检查
    return flags.pop()


def check_norm_stats_roundtrip(model_path: Path, data_config_path: Path, resolved: dict) -> None:
    """训练侧归一化 → MetadataNormalizer 反归一化必须复原。

    训练侧 reduce flag 从 data_types 注册表独立推导并与推理 resolver 交叉
    断言；然后复用训练侧 NormalizeTransform 的 q99 公式（含 horizon 归约和
    eps）归一化，用推理侧 MetadataNormalizer 的真实逆变换做往返。reduce
    flag、clamp、stats 形状任何一个不一致都会在这里失败。
    """
    if resolved.get("online_policy_contract") == "manipulation" or resolved.get("action_space_kind") == "joint_position":
        from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint
        from enactive.core.checkpoint.policy_normalization import (
            PolicyNormalizer,
            load_policy_normalization_stats,
            resolve_policy_normalization_path,
        )
        from enactive.core.common.quantiles import normalize_quantiles

        manifest = validate_loadable_policy_checkpoint(model_path)
        stats_path = resolve_policy_normalization_path(model_path, manifest)
        stats = load_policy_normalization_stats(stats_path)
        normalizer = PolicyNormalizer(stats)
        action_stats = stats["actions"]
        action_dim = normalizer.action_dim
        q01 = np.asarray(action_stats["q01"], dtype=np.float32)[:action_dim]
        q99 = np.asarray(action_stats["q99"], dtype=np.float32)[:action_dim]
        rng = np.random.default_rng(0)
        actions = rng.uniform(
            q01,
            q99,
            size=(int(resolved["action_horizon"]), action_dim),
        ).astype(np.float32)
        normalized = (
            normalize_quantiles(actions, action_stats)
            if normalizer.method == "quantile"
            else normalizer.normalize_actions(actions)
        )
        denormed = normalizer.denormalize_actions(normalized)
        err = float(np.abs(denormed - actions).max())
        if err < 1e-3:
            _report(
                "norm-stats-roundtrip",
                PASS,
                f"max|roundtrip - x| = {err:.2e} "
                f"({resolved['action_space_kind']}, {normalizer.method}, action_dim={action_dim})",
            )
        else:
            _report(
                "norm-stats-roundtrip",
                FAIL,
                f"max|roundtrip - x| = {err:.2e}；物理动作归一化与部署解码不一致",
            )
        return

    from enactive.data.trajectory.sharded.transforms.base import NormalizeTransform
    from enactive.runtime.inference.navigation.normalization import MetadataNormalizer

    train_flag = _training_reduce_flag_from_registry(data_config_path)
    infer_flag = bool(resolved["reduce_action_horizon_stats"])
    if train_flag is not None and train_flag != infer_flag:
        _report(
            "norm-stats-roundtrip",
            FAIL,
            f"reduce flag 不一致：训练注册表={train_flag}，推理 resolver={infer_flag}",
        )
        return

    metadata_file = model_path / "vla_metadata.json"
    if not metadata_file.exists():
        _report("norm-stats-roundtrip", FAIL, "vla_metadata.json 不存在")
        return

    meta = json.loads(metadata_file.read_text(encoding="utf-8"))
    if not isinstance(meta, dict) or not meta:
        _report("norm-stats-roundtrip", FAIL, "导航合同需要非空 vla_metadata.json 动作统计")
        return
    emb_key = next(iter(meta))
    action_stats_all = meta[emb_key]["statistics"]["action"]
    if not isinstance(action_stats_all, dict) or not action_stats_all:
        _report("norm-stats-roundtrip", FAIL, "导航 metadata 缺少动作统计")
        return
    primary_key = "delta_pose" if "delta_pose" in action_stats_all else next(iter(action_stats_all))
    stats = {k: np.asarray(v, dtype=np.float32) for k, v in action_stats_all[primary_key].items()}

    reduce_flag = infer_flag if train_flag is None else train_flag
    horizon = int(resolved["hist_token_horizon"])
    dim = int(np.asarray(stats["q01"]).shape[-1])

    # 按维度在各自 q01..q99 内采样真实量级的动作；horizon 形状的 stats 先
    # 折叠到每维范围（与训练归约同口径），避免小尺度维拿到离谱值后把
    # eps 量级差异放大成假阳性。
    rng = np.random.default_rng(0)
    q01 = np.asarray(stats["q01"], dtype=np.float64).reshape(-1, dim).min(axis=0)
    q99 = np.asarray(stats["q99"], dtype=np.float64).reshape(-1, dim).max(axis=0)
    actions = rng.uniform(q01, q99, size=(horizon, dim)).astype(np.float32)

    train_tf = NormalizeTransform(["action"], mode={"action": "q99"})
    normalized = train_tf._normalize(actions, stats, "q99", reduce_horizon_stats=reduce_flag)

    normalizer = MetadataNormalizer(
        metadata_file,
        device="cpu",
        dtype=torch.float64,
        trajectory_representation=resolved["trajectory_representation"],
        reduce_action_horizon_stats=reduce_flag,
    )
    denormed = normalizer._q99_denorm(
        torch.as_tensor(normalized, dtype=torch.float64),
        normalizer.action_q01[: actions.shape[-1]],
        normalizer.action_q99[: actions.shape[-1]],
    ).numpy()

    err = float(np.abs(denormed - actions).max())
    if err < 1e-3:
        _report("norm-stats-roundtrip", PASS, f"max|roundtrip - x| = {err:.2e} (reduce={reduce_flag})")
    else:
        _report(
            "norm-stats-roundtrip",
            FAIL,
            f"max|roundtrip - x| = {err:.2e}；训练归一化与推理反归一化口径不一致 (reduce={reduce_flag})",
        )


def check_canonical_history_parity(resolved: dict) -> None:
    """在线 canonicalize_hist_actions_like_training 与训练 transform 数值等价。"""
    if resolved.get("online_policy_contract") == "manipulation":
        _report("canonical-history-parity", SKIP, "manipulation 使用模型自有输入合同，不消费导航历史窗口")
        return
    target = resolved["canonical_history_target_path_length_m"]
    if target is None:
        _report("canonical-history-parity", SKIP, "checkpoint 未启用 traj_align canonical history")
        return

    from enactive.data.trajectory.sharded.transforms.pose import CanonicalSpatialTrajectoryTransform
    from enactive.runtime.inference.navigation.action_history_tokens import canonicalize_hist_actions_like_training

    horizon = int(resolved["hist_token_horizon"])
    rng = np.random.default_rng(1)
    n = 48
    yaw = np.cumsum(rng.uniform(-10, 10, n))
    yaw[12:15] = yaw[12] + np.array([15.0, 30.0, 45.0])  # 原地旋转段
    step = np.where((np.arange(n) >= 12) & (np.arange(n) < 15), 0.0, 0.12)
    poses = np.zeros((n, 4))
    for i in range(1, n):
        r = np.deg2rad(yaw[i - 1])
        poses[i, 0] = poses[i - 1, 0] + step[i] * np.cos(r)
        poses[i, 1] = poses[i - 1, 1] + step[i] * np.sin(r)
        poses[i, 3] = yaw[i]

    tf = CanonicalSpatialTrajectoryTransform(action_horizon=horizon, target_path_length_m=float(target))
    train_actions = tf._keypoints_to_actions(tf._sample_history_keypoints(poses))

    deltas = []
    for p0, p1 in zip(poses[:-1], poses[1:]):
        dxw, dyw = p1[0] - p0[0], p1[1] - p0[1]
        r = np.deg2rad(p0[3])
        deltas.append(
            [
                dxw * np.cos(-r) - dyw * np.sin(-r),
                dxw * np.sin(-r) + dyw * np.cos(-r),
                0.0,
                p1[3] - p0[3],
            ]
        )
    online = canonicalize_hist_actions_like_training(
        torch.tensor(np.asarray(deltas), dtype=torch.float32), horizon, float(target)
    ).numpy()

    err = float(np.abs(train_actions - online).max())
    if err < 1e-4:
        _report("canonical-history-parity", PASS, f"max|train - online| = {err:.2e}")
    else:
        _report("canonical-history-parity", FAIL, f"max|train - online| = {err:.2e}；历史窗口口径漂移")


def check_embodiment(model_path: Path, resolved: dict) -> None:
    """embodiment_id 解析与 config.json 显式字段对齐；缺字段时提示回退。"""
    if resolved.get("online_policy_contract") == "manipulation":
        _report("embodiment-id", SKIP, "manipulation 使用模型自有输入合同，不推断导航 embodiment token")
        return
    model_cfg = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    explicit = model_cfg.get("embodiment_id", model_cfg.get("embodiment"))
    if explicit is None:
        contract = str(resolved.get("action_space_kind") or "navigation_pose")
        _report(
            "embodiment-id",
            PASS,
            f"config.json 无显式字段，使用回退值 {resolved['embodiment_id']} "
            f"(action_space={contract})；如任务依赖非默认 embodiment，请显式写入 config.json",
        )
    elif int(explicit) == int(resolved["embodiment_id"]):
        _report("embodiment-id", PASS, f"显式 {explicit} == 解析 {resolved['embodiment_id']}")
    else:
        _report("embodiment-id", FAIL, f"显式 {explicit} != 解析 {resolved['embodiment_id']}")


def check_prompt_loadable(resolved: dict) -> None:
    """prompt 模块能加载且具备推理需要的模板属性。"""
    from enactive.core.prompt.config import load_prompt_module

    prompt_path, source = resolved["prompt"]
    try:
        mod = load_prompt_module(prompt_path)
    except Exception as exc:  # noqa: BLE001
        _report("prompt-loadable", FAIL, f"{prompt_path} ({source}): {exc!r}")
        return
    missing = [
        attr
        for attr in ("SYSTEM_PROMPT",)
        if not hasattr(mod, attr)
    ]
    if missing:
        _report("prompt-loadable", FAIL, f"{prompt_path} 缺少属性: {missing}")
    else:
        _report("prompt-loadable", PASS, f"{prompt_path} (source={source})")


def main() -> int:
    _RESULTS.clear()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", help="checkpoint 目录（含 config.json / vla_metadata.json）")
    parser.add_argument(
        "--data-config",
        type=Path,
        required=True,
        help="训练时使用的外部 data config YAML；checkpoint 不保存该文件。",
    )
    args = parser.parse_args()

    model_path = Path(args.checkpoint).expanduser()
    data_config_path = args.data_config.expanduser()
    if not (model_path / "config.json").exists():
        print(f"error: {model_path} 下没有 config.json", file=sys.stderr)
        return 2

    print(f"== train/infer contract check: {model_path} ==")
    try:
        resolved = check_runtime_resolution(model_path)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        _report("runtime-resolution", FAIL, str(exc))
    else:
        checks = (
            ("horizon-consistency", check_horizon_consistency, (model_path, data_config_path, resolved)),
            ("action-contract-consistency", check_action_contract_consistency, (data_config_path, resolved)),
            ("norm-stats-roundtrip", check_norm_stats_roundtrip, (model_path, data_config_path, resolved)),
            ("canonical-history-parity", check_canonical_history_parity, (resolved,)),
            ("embodiment-id", check_embodiment, (model_path, resolved)),
            ("prompt-loadable", check_prompt_loadable, (resolved,)),
        )
        for name, check, check_args in checks:
            try:
                check(*check_args)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                _report(name, FAIL, str(exc))

    n_fail = sum(1 for _, status, _ in _RESULTS if status == FAIL)
    n_pass = sum(1 for _, status, _ in _RESULTS if status == PASS)
    n_skip = sum(1 for _, status, _ in _RESULTS if status == SKIP)
    print(f"\n== summary: {n_pass} PASS / {n_fail} FAIL / {n_skip} SKIP ==")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())

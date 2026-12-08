"""流式统计量计算：RunningStats。

基于 GigaBrain-0 的 RunningStats，泛化为支持任意 shape：
  - 输入: [T, ...] 的 batch（T 为样本数，... 为任意维度）
  - 输出: [...] 的统计量（mean, std, q01, q99, count）
  - 使用 Welford 在线算法计算 mean/std
  - 使用直方图近似 q01/q99

支持 state_dict / from_state_dict，可序列化、可断点续算。
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .norm_contract import (
    NORM_STATS_CONTRACT_KEY,
    validate_norm_stats_contract,
)


NORM_STATS_ARTIFACT_KEY = "__normalization_artifact__"
NORM_STATS_ARTIFACT_SCHEMA_VERSION = 1
NORM_STATS_CONTRACT_PREFIX_BYTES = 256 * 1024


class RunningStats:
    """流式统计量计算。支持任意 shape [...]。

    用法::

        stats = RunningStats()
        for batch in data:           # batch shape: [T, ...]
            stats.update(batch)
        result = stats.get_statistics()  # {mean, std, q01, q99, count}, shape [...]

    Args:
        num_bins: 直方图 bin 数，用于近似 quantile。越大越精确，内存越高。
    """

    def __init__(self, num_bins: int = 5000):
        self._num_bins = num_bins
        self._count: int = 0
        self._shape: tuple[int, ...] | None = None
        # Welford 状态，shape [...]
        self._mean: np.ndarray | None = None
        self._mean_of_squares: np.ndarray | None = None
        # 全局 min/max，shape [...]
        self._min: np.ndarray | None = None
        self._max: np.ndarray | None = None
        # 直方图，shape [..., num_bins]（展平后按元素维护）
        self._flat_histograms: np.ndarray | None = None  # [num_elements, num_bins]
        self._flat_bin_edges: np.ndarray | None = None    # [num_elements, num_bins+1]

    # -- public API ---------------------------------------------------------

    def update(self, batch: np.ndarray) -> None:
        """传入 [T, ...] 的 batch 更新统计量。

        T 为样本数（沿 axis=0 聚合），... 为数据 shape。
        """
        batch = np.asarray(batch, dtype=np.float64)
        if batch.ndim < 1:
            raise ValueError("batch must be at least 1-D")

        # 确保至少 2 维 [T, ...]
        if self._shape is None:
            if batch.ndim == 1:
                batch = batch[np.newaxis, :]
            self._shape = batch.shape[1:]
            # 首次调用：初始化并返回（_init_state 内部处理所有状态）
            self._init_state(batch)
            return
        else:
            if batch.ndim == len(self._shape):
                batch = batch[np.newaxis, ...]
            if batch.shape[1:] != self._shape:
                raise ValueError(
                    f"Shape mismatch: expected [T, {self._shape}], got {batch.shape}"
                )

        T = batch.shape[0]

        # 更新 min/max
        batch_min = batch[0] if T == 1 else batch.min(axis=0)
        batch_max = batch[0] if T == 1 else batch.max(axis=0)
        min_changed = np.any(batch_min < self._min)
        max_changed = np.any(batch_max > self._max)
        self._min = np.minimum(self._min, batch_min)
        self._max = np.maximum(self._max, batch_max)

        if min_changed or max_changed:
            self._adjust_histograms()

        # Welford 增量更新
        self._count += T
        # A singleton needs no reductions. Addition preserves np.mean's
        # positive-zero result for a negative-zero singleton.
        batch_mean = batch[0] + 0.0 if T == 1 else batch.mean(axis=0)
        batch_mean_sq = batch[0] ** 2 if T == 1 else (batch ** 2).mean(axis=0)
        alpha = T / self._count
        self._mean += (batch_mean - self._mean) * alpha
        self._mean_of_squares += (batch_mean_sq - self._mean_of_squares) * alpha

        self._update_histograms(batch)

    def get_statistics(self) -> dict[str, Any]:
        """返回统计量 dict，所有值 shape 为 [...]。

        Returns:
            {"mean", "std", "q01", "q99", "min", "max", "count"}
        """
        if self._count < 2:
            raise ValueError("Need at least 2 samples to compute statistics.")
        variance = self._mean_of_squares - self._mean ** 2
        std = np.sqrt(np.maximum(0.0, variance))
        q01, q99 = self._compute_quantiles([0.01, 0.99])
        return {
            "mean": self._mean.astype(np.float32),
            "std": std.astype(np.float32),
            "q01": q01.astype(np.float32),
            "q99": q99.astype(np.float32),
            "min": self._min.astype(np.float32),
            "max": self._max.astype(np.float32),
            "count": self._count,
        }

    def state_dict(self) -> dict[str, Any]:
        """导出完整内部状态，用于序列化/断点续算。"""
        return {
            "num_bins": self._num_bins,
            "count": self._count,
            "shape": list(self._shape) if self._shape else None,
            "mean": self._mean.tolist() if self._mean is not None else None,
            "mean_of_squares": (
                self._mean_of_squares.tolist()
                if self._mean_of_squares is not None
                else None
            ),
            "min": self._min.tolist() if self._min is not None else None,
            "max": self._max.tolist() if self._max is not None else None,
            "flat_histograms": (
                self._flat_histograms.tolist()
                if self._flat_histograms is not None
                else None
            ),
            "flat_bin_edges": (
                self._flat_bin_edges.tolist()
                if self._flat_bin_edges is not None
                else None
            ),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> RunningStats:
        """从 state_dict 恢复 RunningStats 实例。"""
        obj = cls(num_bins=state["num_bins"])
        obj._count = state["count"]
        if state["shape"] is not None:
            obj._shape = tuple(state["shape"])
            obj._mean = np.array(state["mean"], dtype=np.float64)
            obj._mean_of_squares = np.array(state["mean_of_squares"], dtype=np.float64)
            obj._min = np.array(state["min"], dtype=np.float64)
            obj._max = np.array(state["max"], dtype=np.float64)
            obj._flat_histograms = np.array(state["flat_histograms"], dtype=np.float64)
            obj._flat_bin_edges = np.array(state["flat_bin_edges"], dtype=np.float64)
        return obj

    @classmethod
    def merge(cls, *stats_list: RunningStats) -> RunningStats:
        """合并多个 RunningStats 实例，保留精确矩和近似分位数。

        合并逻辑：
          - count: 累加
          - mean / mean_of_squares: 按 count 加权平均
          - min / max: element-wise 取极值
          - 直方图: 统一 bin 范围后按旧 bin 中点重新分桶，近似合并 quantile
        """
        if not stats_list:
            raise ValueError("Need at least one RunningStats to merge")
        if len(stats_list) == 1:
            return stats_list[0]

        # 验证 shape 和 num_bins 一致
        shapes = {s._shape for s in stats_list}
        if len(shapes) != 1:
            raise ValueError(f"Cannot merge RunningStats with different shapes: {shapes}")
        bins = {s._num_bins for s in stats_list}
        if len(bins) != 1:
            raise ValueError(f"Cannot merge RunningStats with different num_bins: {bins}")

        first = stats_list[0]
        result = cls(num_bins=first._num_bins)
        result._shape = first._shape

        # count
        total = sum(s._count for s in stats_list)
        result._count = total

        # mean / mean_of_squares: 按 count 加权
        result._mean = sum(
            s._mean * (s._count / total) for s in stats_list
        )
        result._mean_of_squares = sum(
            s._mean_of_squares * (s._count / total) for s in stats_list
        )

        # min / max
        result._min = np.minimum.reduce([s._min for s in stats_list])
        result._max = np.maximum.reduce([s._max for s in stats_list])

        # 直方图: 统一 bin 范围后 rebin + 相加
        flat_min = result._min.ravel()
        flat_max = result._max.ravel()
        num_elements = len(flat_min)
        num_bins = result._num_bins

        result._flat_histograms = np.zeros(
            (num_elements, num_bins), dtype=np.float64
        )
        result._flat_bin_edges = np.zeros(
            (num_elements, num_bins + 1), dtype=np.float64
        )

        for i in range(num_elements):
            new_edges = np.linspace(
                flat_min[i] - 1e-10, flat_max[i] + 1e-10, num_bins + 1
            )
            result._flat_bin_edges[i] = new_edges

            for s in stats_list:
                old_midpoints = (
                    s._flat_bin_edges[i, :-1] + s._flat_bin_edges[i, 1:]
                ) * 0.5
                rebinned, _ = np.histogram(
                    old_midpoints, bins=new_edges,
                    weights=s._flat_histograms[i],
                )
                result._flat_histograms[i] += rebinned

        return result

    # -- internal -----------------------------------------------------------

    def _init_state(self, batch: np.ndarray) -> None:
        """首次 update 时初始化所有内部状态（含首批数据的统计）。"""
        T = batch.shape[0]
        self._count = T
        self._mean = batch.mean(axis=0)
        self._mean_of_squares = (batch ** 2).mean(axis=0)
        self._min = batch.min(axis=0)
        self._max = batch.max(axis=0)

        # 展平 [...] 为 [num_elements] 来维护直方图
        num_elements = int(np.prod(self._shape)) if self._shape else 1
        flat_min = self._min.ravel()
        flat_max = self._max.ravel()

        # 初始化直方图桶
        self._flat_histograms = np.zeros(
            (num_elements, self._num_bins), dtype=np.float64
        )
        self._flat_bin_edges = np.zeros(
            (num_elements, self._num_bins + 1), dtype=np.float64
        )
        for i in range(num_elements):
            lo = flat_min[i] - 1e-10
            hi = flat_max[i] + 1e-10
            self._flat_bin_edges[i] = np.linspace(lo, hi, self._num_bins + 1)

        # 用首批数据填充直方图
        self._update_histograms(batch)

    def _adjust_histograms(self) -> None:
        """min/max 变化后重新分桶。用旧桶中点作为代表值重新分配到新桶。"""
        flat_min = self._min.ravel()
        flat_max = self._max.ravel()
        num_elements = len(flat_min)

        for i in range(num_elements):
            old_edges = self._flat_bin_edges[i]
            new_edges = np.linspace(
                flat_min[i] - 1e-10, flat_max[i] + 1e-10, self._num_bins + 1
            )
            # 用旧桶中点（而非左边缘）作为代表值，避免系统性偏移
            old_midpoints = (old_edges[:-1] + old_edges[1:]) * 0.5
            new_hist, _ = np.histogram(
                old_midpoints, bins=new_edges, weights=self._flat_histograms[i]
            )
            self._flat_histograms[i] = new_hist
            self._flat_bin_edges[i] = new_edges

    def _update_histograms(self, batch: np.ndarray) -> None:
        """用新 batch 更新直方图。batch shape: [T, ...]。"""
        # 展平为 [T, num_elements]
        T = batch.shape[0]
        flat_batch = batch.reshape(T, -1)
        num_elements = flat_batch.shape[1]

        if T == 1:
            # Replay updates contain one value per dimension. Avoid allocating
            # a full histogram; preserve NumPy's half-open bins and closed last
            # bin, including repeated edges and values exactly on an edge.
            for i, value in enumerate(flat_batch[0]):
                edges = self._flat_bin_edges[i]
                if not edges[0] <= value <= edges[-1]:
                    continue
                index = int(np.searchsorted(edges, value, side="right")) - 1
                if index == self._num_bins:
                    index -= 1
                self._flat_histograms[i, index] += 1.0
            return

        for i in range(num_elements):
            hist, _ = np.histogram(flat_batch[:, i], bins=self._flat_bin_edges[i])
            self._flat_histograms[i] += hist

    def _compute_quantiles(self, quantiles: list[float]) -> list[np.ndarray]:
        """基于直方图近似计算 quantile，返回 shape [...] 的数组。"""
        results = []
        num_elements = self._flat_histograms.shape[0]
        for q in quantiles:
            target = q * self._count
            q_values = np.zeros(num_elements, dtype=np.float64)
            for i in range(num_elements):
                cumsum = np.cumsum(self._flat_histograms[i])
                idx = int(np.searchsorted(cumsum, target))
                idx = min(idx, self._num_bins - 1)
                q_values[i] = self._flat_bin_edges[i, idx]
            results.append(q_values.reshape(self._shape))
        return results


# ---------------------------------------------------------------------------
# 序列化工具
# ---------------------------------------------------------------------------


def save_norm_stats(
    stats: dict[str, dict[str, Any]],
    path: str | Path,
    *,
    contract: dict[str, Any] | None = None,
) -> None:
    """保存 per-embodiment 统计量到 JSON。

    Args:
        stats: {embodiment_name: {field_name: RunningStats.get_statistics() + "_running_state"}}
        path: 输出文件路径。
    """
    # Keep the small contract first so cache validation does not parse the large
    # running histogram payload.
    serializable = {}
    if contract is not None:
        valid, reason = validate_norm_stats_contract(contract)
        if not valid:
            raise ValueError(f"Refusing to save invalid norm-stats contract: {reason}")
        serializable[NORM_STATS_CONTRACT_KEY] = contract

    # 转为可序列化格式
    for emb_name, fields in stats.items():
        serializable[emb_name] = {}
        for field_name, field_stats in fields.items():
            entry = {}
            for k, v in field_stats.items():
                if isinstance(v, np.ndarray):
                    entry[k] = v.tolist()
                else:
                    entry[k] = v
            serializable[emb_name][field_name] = entry
    # Keep this marker last. Cache validation reads it from the file tail, so a
    # truncated JSON cannot pass merely because its leading contract survived.
    serializable[NORM_STATS_ARTIFACT_KEY] = _build_norm_stats_artifact(stats)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temp_path = Path(stream.name)
            json.dump(serializable, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def load_norm_stats(
    path: str | Path,
    *,
    include_running_state: bool = True,
) -> dict[str, dict[str, Any]]:
    """加载统计量 JSON；可跳过仅离线合并需要的 histogram state。"""
    path = Path(path)
    with open(path) as f:
        data = json.load(f)

    result = {}
    for emb_name, fields in data.items():
        if emb_name in {NORM_STATS_CONTRACT_KEY, NORM_STATS_ARTIFACT_KEY}:
            continue
        result[emb_name] = {}
        for field_name, field_stats in fields.items():
            entry = {}
            for k, v in field_stats.items():
                if k == "count":
                    entry[k] = v
                elif k == "_running_state" and include_running_state:
                    entry[k] = v  # keep as dict for from_state_dict
                elif k == "_running_state":
                    continue
                elif isinstance(v, list):
                    entry[k] = np.array(v, dtype=np.float32)
                else:
                    entry[k] = v
            result[emb_name][field_name] = entry

    return result


def merge_norm_stats_files(
    paths: list[str | Path],
    *,
    retain_running_state: bool,
) -> dict[str, dict[str, Any]]:
    """Merge contracted source stats while releasing each parsed JSON promptly."""
    if not paths:
        raise ValueError("Need at least one norm-stats file to merge")

    running_by_field: dict[str, dict[str, list[RunningStats]]] = {}
    for path in paths:
        source = load_norm_stats(path, include_running_state=True)
        for embodiment, fields in source.items():
            embodiment_running = running_by_field.setdefault(embodiment, {})
            for field_name, field_stats in fields.items():
                state = field_stats.get("_running_state")
                if not isinstance(state, dict):
                    raise ValueError(
                        "Cannot merge norm stats without _running_state: "
                        f"path={path}, embodiment={embodiment}, field={field_name}"
                    )
                embodiment_running.setdefault(field_name, []).append(
                    RunningStats.from_state_dict(state)
                )
        del source

    merged: dict[str, dict[str, Any]] = {}
    for embodiment, fields in running_by_field.items():
        merged[embodiment] = {}
        for field_name, states in fields.items():
            running = RunningStats.merge(*states)
            field_stats = running.get_statistics()
            if retain_running_state:
                field_stats["_running_state"] = running.state_dict()
            merged[embodiment][field_name] = field_stats
    return merged


def load_norm_stats_contract(path: str | Path) -> dict[str, Any] | None:
    """Load the optional cache contract without changing legacy stats loading."""
    marker = json.dumps(NORM_STATS_CONTRACT_KEY)
    decoder = json.JSONDecoder()
    with Path(path).open(encoding="utf-8") as stream:
        buffer = stream.read(NORM_STATS_CONTRACT_PREFIX_BYTES)
    marker_pos = buffer.find(marker)
    if marker_pos < 0:
        return None
    value_pos = buffer.find(":", marker_pos + len(marker))
    if value_pos < 0:
        return None
    value_pos += 1
    while value_pos < len(buffer) and buffer[value_pos].isspace():
        value_pos += 1
    try:
        contract, _ = decoder.raw_decode(buffer, value_pos)
    except json.JSONDecodeError:
        return None
    return contract if isinstance(contract, dict) else None


def _build_norm_stats_artifact(stats: dict[str, dict[str, Any]]) -> dict[str, Any]:
    fields: dict[str, dict[str, Any]] = {}
    for embodiment, embodiment_fields in stats.items():
        fields[embodiment] = {}
        for field_name, field_stats in embodiment_fields.items():
            statistic_shapes = {
                key: list(np.asarray(field_stats[key]).shape)
                for key in ("mean", "std", "min", "max", "q01", "q99")
                if field_stats.get(key) is not None
            }
            running = field_stats.get("_running_state")
            running_summary = None
            if isinstance(running, dict):
                running_summary = {
                    "shape": running.get("shape"),
                    "count": running.get("count"),
                    "num_bins": running.get("num_bins"),
                }
            fields[embodiment][field_name] = {
                "count": field_stats.get("count"),
                "statistic_shapes": statistic_shapes,
                "running_state": running_summary,
            }
    return {
        "schema_version": NORM_STATS_ARTIFACT_SCHEMA_VERSION,
        "complete": True,
        "fields": fields,
    }


def load_norm_stats_artifact(path: str | Path) -> dict[str, Any] | None:
    """Load the completion/schema marker stored at the end of a stats JSON."""
    marker = json.dumps(NORM_STATS_ARTIFACT_KEY)
    decoder = json.JSONDecoder()
    with Path(path).open("rb") as stream:
        size = stream.seek(0, os.SEEK_END)
        tail_size = min(size, 256 * 1024)
        stream.seek(-tail_size, os.SEEK_END)
        tail = stream.read().decode("utf-8", errors="ignore")
    marker_pos = tail.rfind(marker)
    if marker_pos < 0:
        return None
    value_pos = tail.find(":", marker_pos + len(marker))
    if value_pos < 0:
        return None
    value_pos += 1
    while value_pos < len(tail) and tail[value_pos].isspace():
        value_pos += 1
    try:
        artifact, end_pos = decoder.raw_decode(tail, value_pos)
    except json.JSONDecodeError:
        return None
    if tail[end_pos:].strip() != "}":
        return None
    return artifact if isinstance(artifact, dict) else None


def validate_norm_stats_artifact(
    artifact: Any,
    *,
    expected_action_shape: tuple[int, int],
    expected_count: int | None = None,
    require_running_state: bool = True,
    required_fields: tuple[str, ...] = ("action", "state"),
    require_uniform_field_count: bool = True,
) -> tuple[bool, str]:
    if not isinstance(artifact, dict):
        return False, "missing trailing artifact marker"
    if artifact.get("schema_version") != NORM_STATS_ARTIFACT_SCHEMA_VERSION:
        return False, f"unsupported artifact schema={artifact.get('schema_version')!r}"
    if artifact.get("complete") is not True:
        return False, "artifact is not marked complete"
    fields = (artifact.get("fields") or {}).get("DRONE") or {}
    action = fields.get("action")
    if not isinstance(action, dict):
        return False, "artifact has no DRONE.action schema"
    expected = list(expected_action_shape)
    action_count = action.get("count")
    if not isinstance(action_count, int) or action_count <= 0:
        return False, f"artifact action count is invalid: {action_count!r}"
    if expected_count is not None and action_count != int(expected_count):
        return False, (
            f"artifact action count={action_count}, expected={int(expected_count)}"
        )

    statistic_keys = ("mean", "std", "min", "max", "q01", "q99")
    for field_name, field in fields.items():
        if not isinstance(field, dict):
            return False, f"artifact DRONE.{field_name} schema is invalid"
        shapes = field.get("statistic_shapes") or {}
        field_shape = shapes.get("mean")
        if not isinstance(field_shape, list):
            return False, f"artifact {field_name}.mean shape is missing"
        for key in statistic_keys:
            if shapes.get(key) != field_shape:
                return False, (
                    f"artifact {field_name}.{key} shape={shapes.get(key)!r}, "
                    f"expected={field_shape}"
                )
        if field_name == "action" and field_shape != expected:
            return False, (
                f"artifact action shape={field_shape!r}, expected={expected}"
            )
        count = field.get("count")
        if require_uniform_field_count and count != action_count:
            return False, (
                f"artifact {field_name} count={count!r}, "
                f"action count={action_count!r}"
            )
        running = field.get("running_state")
        if running is None and not require_running_state:
            continue
        if not isinstance(running, dict):
            return False, f"artifact {field_name} running_state is missing"
        if running.get("shape") != field_shape:
            return False, (
                f"artifact {field_name} running_state shape={running.get('shape')!r}, "
                f"expected={field_shape}"
            )
        if running.get("count") != count:
            return False, (
                f"artifact {field_name} count differs from running_state count: "
                f"{count!r} != {running.get('count')!r}"
            )
    for field_name in required_fields:
        if not isinstance(fields.get(field_name), dict):
            return False, f"artifact has no DRONE.{field_name} schema"
    return True, "ok"


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== RunningStats smoke test ===\n")

    # 1D shape: [T, 7]
    rng = np.random.default_rng(42)
    data = rng.normal(loc=3.0, scale=2.0, size=(10000, 7))

    stats = RunningStats(num_bins=5000)
    # 分批 feed
    for i in range(0, len(data), 500):
        stats.update(data[i : i + 500])

    result = stats.get_statistics()
    print("1D shape test ([T, 7]):")
    print(f"  mean:  {result['mean'][:3]}... (expect ~3.0)")
    print(f"  std:   {result['std'][:3]}... (expect ~2.0)")
    print(f"  q01:   {result['q01'][:3]}...")
    print(f"  q99:   {result['q99'][:3]}...")
    print(f"  count: {result['count']}")

    assert result["mean"].shape == (7,)
    assert abs(result["mean"][0] - 3.0) < 0.1
    assert abs(result["std"][0] - 2.0) < 0.1
    print("  PASS\n")

    # 2D shape: [T, 4, 4]
    data2d = rng.normal(loc=0.0, scale=1.0, size=(5000, 4, 4))
    stats2d = RunningStats()
    stats2d.update(data2d[:2500])
    stats2d.update(data2d[2500:])
    result2d = stats2d.get_statistics()
    print("2D shape test ([T, 4, 4]):")
    print(f"  mean shape: {result2d['mean'].shape}")
    print(f"  std shape:  {result2d['std'].shape}")
    assert result2d["mean"].shape == (4, 4)
    assert abs(result2d["mean"][0, 0]) < 0.1
    print("  PASS\n")

    # state_dict round-trip
    sd = stats.state_dict()
    stats_restored = RunningStats.from_state_dict(sd)
    result_restored = stats_restored.get_statistics()
    assert np.allclose(result["mean"], result_restored["mean"])
    assert np.allclose(result["std"], result_restored["std"])
    print("state_dict round-trip: PASS\n")

    # 续算：restore 后继续 update
    new_data = rng.normal(loc=3.0, scale=2.0, size=(2000, 7))
    stats_restored.update(new_data)
    result_continued = stats_restored.get_statistics()
    assert result_continued["count"] == 12000
    print(f"Resume after restore: count={result_continued['count']} PASS\n")

    # save/load round-trip
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        tmp_path = f.name
    save_norm_stats({"DRONE": {"state": {**result, "_running_state": sd}}}, tmp_path)
    loaded = load_norm_stats(tmp_path)
    assert np.allclose(loaded["DRONE"]["state"]["mean"], result["mean"])
    print("save/load round-trip: PASS")

    print("\n=== All smoke tests passed ===")

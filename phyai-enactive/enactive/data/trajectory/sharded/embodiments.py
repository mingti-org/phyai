"""Embodiment ID 枚举与解析。

所有 embodiment 类型在此定义，其他模块统一从这里导入。
"""

from __future__ import annotations

import enum


class EmbodimentId(enum.IntEnum):
    """数据集对应的 embodiment 类型。每个 step dict 中会包含 embodiment_id 字段。"""
    DRONE = 0


def parse_embodiment(value: str | int | EmbodimentId) -> EmbodimentId:
    """将字符串、整数或 EmbodimentId 统一转换为 EmbodimentId。

    Args:
        value: ``"DRONE"``、``0``、或 ``EmbodimentId.DRONE`` 均可。

    Returns:
        对应的 EmbodimentId。

    Raises:
        KeyError: 字符串不匹配任何已知名称。
        ValueError: 整数不匹配任何已知 ID。
    """
    if isinstance(value, EmbodimentId):
        return value
    if isinstance(value, str):
        try:
            return EmbodimentId[value]
        except KeyError:
            valid = [e.name for e in EmbodimentId]
            raise KeyError(
                f"Unknown embodiment name {value!r}. Valid: {valid}"
            ) from None
    return EmbodimentId(int(value))


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    assert parse_embodiment("DRONE") == EmbodimentId.DRONE
    assert parse_embodiment(0) == EmbodimentId.DRONE
    assert parse_embodiment(EmbodimentId.DRONE) == EmbodimentId.DRONE

    try:
        parse_embodiment("UNKNOWN")
        assert False, "Should have raised"
    except KeyError:
        pass

    try:
        parse_embodiment(999)
        assert False, "Should have raised"
    except ValueError:
        pass

    print("EmbodimentId.DRONE:", EmbodimentId.DRONE, "=", int(EmbodimentId.DRONE))
    print("parse_embodiment('DRONE'):", parse_embodiment("DRONE"))
    print("parse_embodiment(0):", parse_embodiment(0))
    print("\n=== All smoke tests passed ===")

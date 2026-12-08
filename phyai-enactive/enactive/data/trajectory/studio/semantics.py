"""Composable Chinese labels for numeric robot channels."""

from __future__ import annotations

import re


_BODY_PARTS = (
    ("end effector", "末端执行器"),
    ("eef", "末端执行器"),
    ("gripper", "夹爪"),
    ("shoulder", "肩部"),
    ("elbow", "肘部"),
    ("wrist", "腕部"),
    ("ankle", "踝部"),
    ("knee", "膝部"),
    ("hip", "髋部"),
    ("arm", "臂"),
    ("hand", "手"),
    ("leg", "腿"),
    ("waist", "腰部"),
    ("torso", "躯干"),
    ("pelvis", "骨盆"),
    ("neck", "颈部"),
    ("head", "头部"),
    ("base", "基座"),
    ("root", "根部"),
)


def semantic_dimension_label(label: str, index: int) -> str:
    """Translate a field axis compositionally while retaining unknown identity."""

    raw = str(label or "").strip()
    if not raw or re.fullmatch(r"d\d+", raw.casefold()):
        return f"维度 {index + 1}"
    if re.search(r"[\u3400-\u9fff]", raw):
        return raw
    text = _words(raw)
    side = "左" if re.search(r"\bleft\b", text) else "右" if re.search(r"\bright\b", text) else ""
    body = next((translated for token, translated in _BODY_PARTS if re.search(rf"\b{re.escape(token)}\b", text)), "")
    joint_match = re.search(r"\bjoint\s*(\d+)\b", text)
    joint = f"关节 {joint_match.group(1)}" if joint_match else ""
    component = _component(text)
    quantity = _quantity(text)

    if component and not quantity and body == "末端执行器":
        quantity = "位置"
    if component and not quantity and re.search(r"\bdelta\b", text):
        quantity = "位移增量"

    if "gripper" in text:
        if "command" in text or "action" in text or "target" in text:
            quantity = "指令"
        elif "opening" in text or "open" in text or "width" in text:
            quantity = "开度"
    if "remote" in text:
        remote = _remote_control(text)
        if remote:
            return remote

    pieces: list[str] = []
    if side or body:
        pieces.append(f"{side}{body or '侧'}")
    if joint:
        pieces.append(joint)
    if quantity:
        pieces.append(f"{quantity}{f' {component}' if component else ''}")
    elif component:
        pieces.append(component)
    if pieces:
        return " · ".join(pieces)

    generic = _generic_tokens(text)
    return generic or f"维度 {index + 1}（{raw}）"


def semantic_dimension_labels(labels: list[str]) -> list[str]:
    return [semantic_dimension_label(label, index) for index, label in enumerate(labels)]


def _words(value: str) -> str:
    value = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", value)
    return re.sub(r"[^a-zA-Z0-9]+", " ", value).strip().casefold()


def _component(text: str) -> str:
    quaternion = re.search(r"\bq([xyzw])\b", text)
    if quaternion:
        return quaternion.group(1).upper()
    for component in ("roll", "pitch", "yaw"):
        if re.search(rf"\b{component}\b", text):
            return {"roll": "横滚", "pitch": "俯仰", "yaw": "偏航"}[component]
    for axis in "xyz":
        if re.search(rf"\b{axis}\b", text) or re.search(rf"\b(?:pos|rot|delta|translation|velocity){axis}\b", text):
            return axis.upper()
    return ""


def _quantity(text: str) -> str:
    checks = (
        (("axis angle", "rotation vector", "rotvec"), "旋转向量"),
        (("quaternion", "quat"), "四元数"),
        (("angular velocity", "omega"), "角速度"),
        (("linear velocity",), "线速度"),
        (("velocity", "vel"), "速度"),
        (("acceleration", "accel"), "加速度"),
        (("torque", "effort"), "力矩"),
        (("force",), "力"),
        (("position", "pos", "translation"), "位置"),
        (("rotation", "rot", "euler"), "姿态"),
        (("command", "cmd"), "指令"),
        (("target",), "目标"),
        (("opening", "width"), "开度"),
        (("delta",), "位移增量"),
    )
    for tokens, translated in checks:
        if any(re.search(rf"\b{re.escape(token)}\b", text) for token in tokens):
            return translated
    if re.search(r"\brad(?:ian|ians)?\b", text):
        return "角度"
    return ""


def _remote_control(text: str) -> str:
    match = re.search(r"\b([lr])([xy])\b", text)
    if match:
        side = "左" if match.group(1) == "l" else "右"
        return f"遥控器{side}摇杆 {match.group(2).upper()}"
    for token, translated in (("button", "按键"), ("trigger", "扳机"), ("grip", "握把")):
        if token in text:
            return f"遥控器{translated}"
    return "遥控器输入"


def _generic_tokens(text: str) -> str:
    translations = {
        "state": "状态",
        "action": "动作",
        "control": "控制",
        "mode": "模式",
        "time": "时间",
        "temperature": "温度",
        "current": "电流",
        "voltage": "电压",
        "contact": "接触",
        "pressure": "压力",
    }
    translated = [translations[token] for token in text.split() if token in translations]
    return " · ".join(dict.fromkeys(translated))


__all__ = ["semantic_dimension_label", "semantic_dimension_labels"]

"""Python-3.8-compatible RPC, quaternion, and argument helpers for isolated simulator workers.

Intentionally stdlib-only (NumPy passed explicitly) so isolated LIBERO,
RoboCasa, and RoboTwin worker subprocesses can import it before stripping
local directories from ``sys.path``.
"""

import math
from multiprocessing.connection import Connection
import sys
import traceback


def normalized_quat_xyzw(quat, np):
    value = np.asarray(quat, dtype=np.float64).reshape(-1)
    if value.size != 4 or not np.isfinite(value).all():
        raise ValueError("EEF quaternion must contain four finite xyzw values")
    norm = float(np.linalg.norm(value))
    if norm <= 1e-12:
        raise ValueError("EEF quaternion norm must be positive")
    return value / norm


def quat_matrix_xyzw(quat, np):
    x, y, z, w = normalized_quat_xyzw(quat, np).tolist()
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_angle_distance(first, second, np):
    first_q = normalized_quat_xyzw(first, np)
    second_q = normalized_quat_xyzw(second, np)
    dot = float(np.clip(abs(float(np.dot(first_q, second_q))), 0.0, 1.0))
    return float(2.0 * np.arccos(dot))


def float_argument(arguments, key, default, *, minimum=None, maximum=None):
    raw = arguments.get(key)
    value = float(default if raw is None else raw)
    if not math.isfinite(value):
        raise ValueError("%s must be finite" % key)
    if minimum is not None and value < float(minimum):
        raise ValueError("%s must be >= %s" % (key, minimum))
    if maximum is not None and value > float(maximum):
        raise ValueError("%s must be <= %s" % (key, maximum))
    return value


def int_argument(arguments, key, default, *, minimum=None, maximum=None):
    value = int(default if arguments.get(key) is None else arguments[key])
    if minimum is not None and value < int(minimum):
        raise ValueError("%s must be >= %s" % (key, minimum))
    if maximum is not None and value > int(maximum):
        raise ValueError("%s must be <= %s" % (key, maximum))
    return value


def finalize_execution_result(state, action, result):
    state["result_sequence"] = int(state.get("result_sequence", 0)) + 1
    return {
        **result,
        "action": action,
        "sequence": state["result_sequence"],
        "action_steps": state["action_steps"],
        "task_success": bool(state["success"]),
    }


def run_rpc_worker_main(parse_args_fn, serve_fn, set_connection_fn, receive_fn, send_fn):
    args = parse_args_fn()
    set_connection_fn(Connection(args.rpc_fd))
    try:
        if receive_fn().get("command") != "initialize":
            raise ValueError("Native worker requires initialize first")
        serve_fn(args)
    except EOFError:
        return 0
    except Exception as exc:  # noqa: BLE001 - preserve isolated runtime traceback over RPC
        try:
            send_fn({"ok": False, "error": str(exc), "traceback": traceback.format_exc()})
        except Exception:
            traceback.print_exc(file=sys.stderr)
        return 1
    return 0

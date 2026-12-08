"""Pure-stdlib CUDA GPU and EGL offscreen rendering probe (L1)."""

from __future__ import annotations

import ctypes
import subprocess
from typing import Callable, Dict, List, Optional


def ask_egl() -> Dict[int, int]:
    """Return mapping ``cuda_gpu_index -> egl_device_index`` via EGL_EXT_device_query."""
    try:
        egl = ctypes.CDLL("libEGL.so.1")
        egl.eglGetProcAddress.restype = ctypes.c_void_p
        egl.eglGetProcAddress.argtypes = [ctypes.c_char_p]
        query = ctypes.CFUNCTYPE(
            ctypes.c_uint,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_int),
        )(egl.eglGetProcAddress(b"eglQueryDevicesEXT"))
        attrib = ctypes.CFUNCTYPE(
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_ssize_t),
        )(egl.eglGetProcAddress(b"eglQueryDeviceAttribEXT"))
        count = ctypes.c_int()
        query(0, None, ctypes.byref(count))
        devices = (ctypes.c_void_p * count.value)()
        query(count.value, devices, ctypes.byref(count))
    except (OSError, TypeError, AttributeError):
        return {}
    table: Dict[int, int] = {}
    for idx in range(count.value):
        cuda = ctypes.c_ssize_t(-1)
        if attrib(devices[idx], 0x323A, ctypes.byref(cuda)) and cuda.value >= 0:
            table[int(cuda.value)] = idx
    return table


def render_env(gpu: int, table: Optional[Dict[int, int]] = None) -> Dict[str, str]:
    """Build MuJoCo EGL + CUDA environment variables for ``gpu``."""
    mapping = ask_egl() if table is None else table
    if gpu not in mapping:
        raise ValueError(f"EGL driver reports no device for GPU {gpu}")
    egl = mapping[gpu]
    visible = str(gpu) if egl == gpu else f"{gpu},{egl}"
    return {
        "MUJOCO_GL": "egl",
        "MUJOCO_EGL_DEVICE_ID": str(egl),
        "CUDA_VISIBLE_DEVICES": visible,
    }


def free_gpu_mb(gpu: int, runner: Optional[Callable[[List[str]], str]] = None) -> int:
    """Query free VRAM in megabytes via nvidia-smi, returning 0 if unavailable."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=memory.free",
        "--format=csv,noheader,nounits",
        "-i",
        str(gpu),
    ]
    exec_fn = runner or (lambda args: subprocess.check_output(args, text=True))
    try:
        output = exec_fn(cmd).strip().splitlines()[0]
        return int(output)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return 0

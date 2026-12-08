#!/usr/bin/env python
"""Is this machine ready to run storm? Checks, in order, what a sweep or a mission needs, and says
what to do about each thing that is not.

    python tools/doctor.py              # the simulator: packages, LIBERO assets, GPUs, servers
    python tools/doctor.py --no-gpu     # skip the GPU checks (a laptop driving remote servers)

Exits 1 if anything a run needs is missing.
"""

import argparse
import importlib.util
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

PACKAGES = ("numpy", "yaml", "cv2", "mujoco", "robosuite", "libero", "fastapi")
failures = []


def say(ok: bool, what: str, fix: str = "") -> None:
    print(
        "{} {}{}".format(
            "ok  " if ok else "FAIL", what, "" if ok else "\n     -> " + fix
        )
    )
    if not ok:
        failures.append(what)


def packages() -> None:
    missing = [name for name in PACKAGES if importlib.util.find_spec(name) is None]
    say(
        not missing,
        "python packages ({})".format(", ".join(PACKAGES)),
        "missing {}: conda env create -f environment.yml, then scripts/setup_third_party.sh".format(
            ", ".join(missing)
        ),
    )


def libero() -> None:
    from adapters.libero.adapter import LIBERO_DATA

    absent = [
        d
        for d in ("bddl_files", "init_files")
        if not os.path.isdir(os.path.join(LIBERO_DATA, d))
    ]
    say(
        not absent,
        "LIBERO scenes in adapters/libero/data",
        "missing {}".format(", ".join(absent)),
    )
    spec = importlib.util.find_spec("libero")
    package = next(iter(spec.submodule_search_locations)) if spec else ""
    say(
        os.path.isdir(os.path.join(LIBERO_DATA, "assets"))
        or os.path.isdir(os.path.join(package, "libero", "assets")),
        "LIBERO meshes and textures (adapters/libero/data/assets, else the LIBERO install's)",
        "install LIBERO: scripts/setup_third_party.sh",
    )
    if os.environ.get("LIBERO_CONFIG_PATH"):
        print(
            "note LIBERO_CONFIG_PATH={} overrides adapters/libero/data; scripts/sweep.sh unsets it".format(
                os.environ["LIBERO_CONFIG_PATH"]
            )
        )


def gpus() -> None:
    from src.gpu_probe import ask_egl

    egl_of_gpu = ask_egl()
    try:
        rows = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=20,
        )
    except Exception as exc:
        say(False, "nvidia-smi", "no NVIDIA driver answered: {}".format(exc))
        return
    for row in rows.strip().splitlines():
        index, free, total = (int(v) for v in row.split(","))
        egl = egl_of_gpu.get(index)
        print(
            "     GPU {}: {:>6} of {} MB free, EGL device {}".format(
                index, free, total, "none" if egl is None else egl
            )
        )
    say(
        bool(egl_of_gpu),
        "EGL reports a device for each GPU (offscreen MuJoCo rendering)",
        "libEGL.so.1 with EGL_EXT_device_query is needed: install the NVIDIA EGL driver libraries",
    )


def servers() -> None:
    from src.vlm.endpoints import ROLES, client_for

    for role in ROLES:
        try:
            ok, detail = client_for(role).health()
            say(
                ok,
                "{:8} {}".format(role, detail),
                ""
                if ok
                else "start it (scripts/serve_qwen.sh) or point the role elsewhere "
                "(configs/servers.yaml or QWEN_{}_URL)".format(role.upper()),
            )
        except Exception as exc:
            say(
                False,
                "{:8}".format(role),
                "health check failed ({}): check configs/servers.yaml or QWEN_{}_URL".format(
                    exc, role.upper()
                ),
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--no-gpu", action="store_true", help="skip the GPU and EGL checks"
    )
    args = parser.parse_args()
    packages()
    libero()
    if not args.no_gpu:
        gpus()
    servers()
    print(
        "\n{}".format(
            "ready" if not failures else "{} problem(s)".format(len(failures))
        )
    )
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()

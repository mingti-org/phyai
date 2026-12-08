#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from typing import Any

import requests


def wait_ready(base_url: str, timeout_s: float = 10.0) -> dict[str, Any]:
    deadline = time.time() + timeout_s
    last_exc = None
    while time.time() < deadline:
        try:
            resp = requests.get(f"{base_url}/state", timeout=1.0)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            time.sleep(0.2)
    raise RuntimeError(f"collector server not ready: {last_exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Drive the realworld collection web API with synthetic episodes.")
    parser.add_argument("--url", default="http://127.0.0.1:18181")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--duration-s", type=float, default=2.4)
    parser.add_argument("--instruction-prefix", default="Fake collect validation")
    args = parser.parse_args()
    base = args.url.rstrip("/")
    print(json.dumps({"ready": wait_ready(base)}, ensure_ascii=False))
    saved = []
    for idx in range(int(args.episodes)):
        instruction = f"{args.instruction_prefix} #{idx}: move forward, turn left, stop near the door"
        resp = requests.post(f"{base}/start", json={"instruction": instruction}, timeout=5.0)
        resp.raise_for_status()
        print(json.dumps({"start": resp.json()}, ensure_ascii=False))
        time.sleep(float(args.duration_s))
        resp = requests.post(f"{base}/stop", json={}, timeout=30.0)
        resp.raise_for_status()
        payload = resp.json()
        print(json.dumps({"stop": payload}, ensure_ascii=False))
        saved.append(payload.get("saved", {}))
        time.sleep(0.2)
    print(json.dumps({"saved": saved}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


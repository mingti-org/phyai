#!/usr/bin/env python3
"""Start the local NavBench-to-live-client UE relay bridge."""

from __future__ import annotations

import sys
from pathlib import Path


_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from enactive.runtime.simulator.ue_bridge import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())

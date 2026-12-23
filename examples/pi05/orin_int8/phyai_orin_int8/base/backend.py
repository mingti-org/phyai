"""Retained INT8 dispatch; candidate-only gate/DP4A branches are excluded."""

import json
from phyai_orin_int8.base.base import ROOT, previous


class Backend:
    def __init__(self, mode):
        if mode != "combined":
            raise ValueError("This package retains only the qualified combined backend")
        self.old = previous.Backend()
        self.mode = mode
        self.calls = {}
        self.config = json.loads(
            (ROOT / "results/configuration.json").read_text(encoding="utf-8")
        )
        if set(self.config.get("plain", {}).values()) != {"base"}:
            raise ValueError(
                "Candidate dispatch is outside this retained source package"
            )

    def register(self, name, module):
        """Keep the adapter protocol; no extra candidate packing is installed."""

    def gemm(self, q, w, sa, sw, y):
        self.old.gemm(q, w, sa, sw, y)
        self.calls[previous.key(q.shape[0], w.shape[0], q.shape[1])] = dict(
            backend="retained"
        )

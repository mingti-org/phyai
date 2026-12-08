"""PhyAI Tensor API and explicit scratch ownership for graph-safe GEMM."""

from pathlib import Path
import hashlib, importlib.util, json, os
import torch

ROOT = Path(__file__).resolve().parent
from phyai_orin_int8.producers import kernels as producer

write_json = producer.write_json
CONFIGS = [
    (128, 128, 64, 64, 64, 4),
    (64, 64, 64, 32, 32, 3),
    (32, 64, 64, 16, 32, 3),
    (32, 128, 64, 32, 64, 3),
    (64, 128, 64, 32, 64, 3),
    (128, 128, 64, 64, 64, 3),
    (128, 256, 64, 64, 64, 3),
    (64, 128, 64, 32, 64, 5),
    (128, 128, 128, 64, 64, 3),
    (16, 128, 64, 16, 64, 3),
]
_EXT = None


def load_gemm():
    from phyai_orin_int8._build import extension

    return extension("gemm")


def key(m, n, k):
    return f"M{m}_N{n}_K{k}"


class Backend:
    def __init__(self):
        self.ext = load_gemm()
        self.plan = json.loads((ROOT / "results/dispatch.json").read_text())
        self.cache = {}
        self.calls = {}

    def gemm(self, q, w, sa, sw, y):
        m, k = q.shape
        n = w.shape[0]
        label = key(m, n, k)
        if label in self.plan["choices"]:
            v = self.plan["choices"][label]
        else:
            v = self.plan["generic_choices"][
                f"{'small' if m <= 64 else 'prefix'}_N{n}_K{k}"
            ]
        cache_key = (y.data_ptr(), m, n, v)
        if cache_key not in self.cache:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("GEMM workspace must be warmed before capture")
            self.cache[cache_key] = torch.empty(
                ((1 << (v - 9)) * m * n if v >= 10 else 0,),
                device=q.device,
                dtype=torch.int32,
            )
        self.ext.gemm(q, w, sa, sw, y, self.cache[cache_key], v)
        self.calls[label] = dict(
            variant=v, scratch_elements=self.cache[cache_key].numel()
        )

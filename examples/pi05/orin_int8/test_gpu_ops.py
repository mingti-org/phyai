"""Small arithmetic and Graph tests independent of any model checkpoint."""

from pathlib import Path
import unittest


class GPUOperators(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            8,
            7,
        ):
            raise unittest.SkipTest("Requires AGX Orin SM87")
        cls.torch = torch
        from phyai_orin_int8._build import extension

        cls.quant = extension("weight_quant")
        cls.gemm = extension("expert_gemm")

    def test_rowwise_quantization_codes_and_scale_bits(self):
        t = self.torch
        x = (
            t.linspace(-127, 127, 4304, device="cuda", dtype=t.float32)
            .to(t.bfloat16)
            .repeat(3, 1)
        )
        x[0].zero_()
        x[2].mul_(0.25)
        q = t.empty_like(x, dtype=t.int8)
        s = t.empty(3, device="cuda", dtype=t.float32)
        self.quant.quantize_int8_rowwise_bf16(x, q, s)
        # CPU float32 reference has an independent reduction implementation.
        xc = x.cpu().float()
        expected_s = (xc.abs().amax(1) / 127).clamp_min(1e-10)
        expected_q = (
            (xc * (1 / expected_s)[:, None]).round().clamp(-127, 127).to(t.int8)
        )
        self.assertTrue(t.equal(s.cpu().view(t.int32), expected_s.view(t.int32)))
        self.assertTrue(t.equal(q.cpu(), expected_q))

    def test_expert_gemm_against_cpu_int64_reference(self):
        t = self.torch
        g = t.Generator(device="cuda").manual_seed(7)
        q = t.randint(-127, 128, (10, 2048), device="cuda", dtype=t.int8, generator=g)
        w = t.randint(-127, 128, (1024, 2048), device="cuda", dtype=t.int8, generator=g)
        sa = t.linspace(0.001, 0.01, 10, device="cuda")
        sw = t.linspace(0.002, 0.02, 1024, device="cuda")
        y = t.empty((10, 1024), device="cuda", dtype=t.bfloat16)
        self.gemm.gemm(q, w, sa, sw, y, 2)
        acc = q.cpu().to(t.int64) @ w.cpu().to(t.int64).t()
        expected = ((acc.float() * sa.cpu()[:, None]) * sw.cpu()[None, :]).to(
            t.bfloat16
        )
        self.assertTrue(t.equal(y.cpu().view(t.int16), expected.view(t.int16)))

    def test_quant_graph_replay_reads_updated_input(self):
        t = self.torch
        with t.inference_mode():
            x = t.zeros((3, 1152), device="cuda", dtype=t.bfloat16)
            q = t.empty_like(x, dtype=t.int8)
            s = t.empty(3, device="cuda")
            for _ in range(3):
                self.quant.quantize_int8_rowwise_bf16(x, q, s)
            t.cuda.synchronize()
            graph = t.cuda.CUDAGraph()
            with t.cuda.graph(graph):
                self.quant.quantize_int8_rowwise_bf16(x, q, s)
            for value in [1.0, -2.0, 1.0]:
                x.fill_(value)
                q.fill_(-128)
                s.fill_(float("nan"))
                graph.replay()
                t.cuda.synchronize()
                self.assertTrue(t.isfinite(s).all().item())
                self.assertTrue(t.equal(q, t.full_like(q, 127 if value > 0 else -127)))


if __name__ == "__main__":
    import argparse
    import sys
    from phyai_orin_int8 import configure

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutlass-include", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--build-jobs", type=int, choices=(1, 2), default=1)
    args, remaining = parser.parse_known_args()
    configure(
        cutlass_include=args.cutlass_include,
        cache_dir=args.cache_dir,
        build_jobs=args.build_jobs,
    )
    unittest.main(argv=[sys.argv[0], *remaining])

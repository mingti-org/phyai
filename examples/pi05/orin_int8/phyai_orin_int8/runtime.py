"""Install the retained PI0.5 path on an explicitly selected, isolated engine."""

from dataclasses import dataclass
from typing import Any


@dataclass
class OrinRuntime:
    state: dict[str, Any]
    vision_mlp_int8: bool

    def describe(self):
        return dict(
            backend="orin_int8",
            vision_mlp_int8=self.vision_mlp_int8,
            prefix_shapes=[528, 560],
            expert_rows=10,
            views=2,
            graph_shapes=sorted(self.state["scheduler"].llm_runner.graphs),
            quantized_text_expert_projections=144,
            quantized_visual_projections=54 if self.vision_mlp_int8 else 0,
            concurrent_calls_supported=False,
            changing_backend_requires_fresh_engine=True,
        )


def _validate(engine, requests):
    import torch, triton

    s = engine.entry.scheduler
    model = engine.entry.model
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 7):
        raise ValueError("Requires AGX Orin SM87")
    if (
        torch.version.cuda != "12.6"
        or torch.__version__.split(".")[:2] != ["2", "6"]
        or triton.__version__ != "3.0.0"
    ):
        raise ValueError("Qualified toolchain: PyTorch 2.6, CUDA12.6, Triton3.0.0")
    if torch.is_grad_enabled():
        raise RuntimeError("Call install() under torch.inference_mode()")
    if (
        s.max_batch_size != 1
        or s.expert_runner.chunk_size != 10
        or s.expert_runner._num_steps != 10
    ):
        raise ValueError("Requires batch1, chunk10 and denoising_steps10")
    if len(model.paligemma_lm.layers) != 18 or len(model.expert_stack.layers) != 18:
        raise ValueError("Unsupported text/expert architecture")
    if hasattr(model, "_phyai_orin_runtime") or hasattr(
        model, "_phyai_stage30_backend"
    ):
        raise RuntimeError("Install once on a fresh unquantized engine")
    seen = set()
    for req in requests:
        if req.pixel_values.shape != (1, 2, 3, 224, 224):
            raise ValueError("Warmup requests must have two 224x224 images")
        if req.noise is None or req.noise.shape != (1, 10, 32):
            raise ValueError("Provide fixed warmup noise[1,10,32]")
        if req.input_ids.dtype != torch.int64 or req.lang_lens.dtype != torch.int64:
            raise ValueError("Token IDs and language lengths must be int64")
        seen.add(s._bucket_n_per_sample(int(req.lang_lens.item())))
    if seen != {528, 560}:
        raise ValueError(
            "Provide warmup requests covering exactly prefix buckets M528 and M560"
        )
    for stack in [model.paligemma_lm, model.expert_stack]:
        for layer in stack.layers:
            for module in [
                layer.qkv_proj,
                layer.o_proj,
                layer.mlp.gate_up_proj,
                layer.mlp.down_proj,
            ]:
                if (
                    module.weight is None
                    or module.weight.dtype != torch.bfloat16
                    or module.bias is not None
                    or module.tp_size != 1
                    or getattr(module, "sp_axis", None) is not None
                ):
                    raise ValueError(
                        "Requires BF16 bias-free single-GPU text/expert projections"
                    )
    return s, model


def install(engine, warmup_requests, *, vision_mlp_int8=True):
    """Opt in after loading BF16 weights; warms and captures the supported graphs.

    Warmup requests and model buffers remain owned by this engine. Installation
    allocates/quantizes weights and is outside the timed inference region. The
    instance is single-threaded: callers must serialize engine.step(). Changing
    precision or restoring the baseline requires constructing a fresh engine.
    """
    from .compatibility import require_qualified_source

    require_qualified_source()
    import torch

    requests = list(warmup_requests)
    s, model = _validate(engine, requests)
    # Resolve every compiler/header dependency before changing the model.
    from ._build import prepare

    prepare()
    s.vision_runner.graph = None
    s.vision_runner.use_cuda_graph = False
    s.expert_runner.graph = None
    s.expert_runner.use_cuda_graph = False
    s.llm_runner.graphs = {}
    s.llm_runner.use_cuda_graph = False
    s._last_layout_key = None
    runner = s.llm_runner
    runner._capture_plan = runner.attn_backend.init_capture_metadata(
        runner._capture_seed_metadata(runner.n_per_sample)
    )
    state = dict(model=model, scheduler=s)

    def warm():
        for req in requests:
            engine.step(req)
        torch.cuda.synchronize()

    from .base.adapter import install as install_base

    details, audit = install_base(model, "combined")
    from .shape_fusion import install as install_shape

    install_shape(model, model._phyai_stage30_backend, (528, 560), "f0q2")
    warm()
    from .vision.vision_quant import VisionQuant

    vision = VisionQuant(model)
    modules = [name for name in vision.records if ".mlp." in name]
    if len(modules) != 54:
        raise ValueError("Expected 54 visual MLP projections")
    vision.set_policy(modules if vision_mlp_int8 else [], "rtn_own")
    state["vision_controller"] = vision
    warm()
    from .vision_fusion.vision_adapter import VisionMLPFusion

    vf = VisionMLPFusion(state) if vision_mlp_int8 else None
    if vf is not None:
        vf.set_mode("combined")
    state["stage39_handles"] = dict(vision=vf, kv=None)
    warm()
    s.vision_runner.use_cuda_graph = True
    s.vision_runner.setup()
    warm()
    from .prefix_graph import install as install_prefix_graph

    install_prefix_graph(s, (528, 560))
    from .dataflow.dataflow_adapter import PackedQKVFlow, capture_prefix_graphs

    flow = PackedQKVFlow(state, 0, shared_scratch=False)
    flow.set_mode("both")
    state["stage40_handles"] = dict(flow=flow, prefix_input=None)
    s.llm_runner.graphs = {}
    s.expert_runner.graph = None
    warm()
    capture_prefix_graphs(state)
    s.expert_runner.use_cuda_graph = True
    s.expert_runner._capture_graph()
    s._last_layout_key = None
    warm()
    from .expert_gemm.adapter import ExpertGemmChoice

    state["expert_backend"] = model._phyai_stage30_backend
    choice = ExpertGemmChoice(state, dict(qkv_proj=2, o_proj=2))
    choice.set_mode("mixed")
    state["stage41_adapter"] = choice
    s.expert_runner.graph = None
    warm()
    s.expert_runner._capture_graph()
    s._last_layout_key = None
    warm()
    from .expert_norm.adapter import ExpertNormQuant

    norm = ExpertNormQuant(state)
    norm.set_mode("post_residual_norm_quant")
    state["expert_norm"] = norm
    s.expert_runner.graph = None
    warm()
    s.expert_runner._capture_graph()
    s._last_layout_key = None
    warm()
    state["base_audit"] = audit
    handle = OrinRuntime(state, vision_mlp_int8)
    model._phyai_orin_runtime = handle
    return handle

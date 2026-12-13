"""Wan2.2 48-channel video VAE wrapper, weight remap, and runner."""

from __future__ import annotations

from pathlib import Path
from functools import partial
from contextlib import ExitStack
from collections.abc import Mapping

import torch
from torch import nn

from phyai.device import supports_graph
from phyai.weights import LoadReport, load_pretrained
from phyai.engine_config import DeviceConfig, get_engine_config, set_engine_config
from phyai.parallel.state import graph_capture
from phyai.weights.loader import checkpoint_format
from phyai.runtime.model_runner import ModelRunner
from phyai.models.cosmos3.vae_wan import Cosmos3WanVAE, cosmos3_vae_weight_remap
from phyai.runtime.cuda_graph_manager import CudaGraph
from phyai.models.wan22_wm.configuration_wan22_wm import Wan22WMVAEConfig


def build_wan22_wm_vae(
    config: Wan22WMVAEConfig | None = None,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> Cosmos3WanVAE:
    """Construct a :class:`Cosmos3WanVAE` on ``device`` with ``dtype``."""
    cfg = config or Wan22WMVAEConfig()
    prev_engine = get_engine_config()
    if device is None:
        device = prev_engine.device.target
    if dtype is None:
        dtype = prev_engine.device.params_dtype
    target_device = torch.device(device)
    prev_dtype = torch.get_default_dtype()
    with ExitStack() as stack:
        if target_device.type != "meta":
            set_engine_config(
                prev_engine.replace(
                    device=DeviceConfig(target=str(target_device), params_dtype=dtype)
                )
            )
            stack.callback(set_engine_config, prev_engine)
        stack.enter_context(torch.device(target_device))
        torch.set_default_dtype(dtype)
        stack.callback(torch.set_default_dtype, prev_dtype)
        vae = Cosmos3WanVAE(cfg)
    meta_attrs = {
        name: (
            getattr(p, "hf_keys", None),
            getattr(p, "weight_loader", None),
            getattr(p, "optional", False),
        )
        for name, p in vae.named_parameters()
    }
    vae = vae.to(device=target_device, dtype=dtype).eval()
    for name, p in vae.named_parameters():
        hf_keys, loader, optional = meta_attrs[name]
        if hf_keys is not None and not hasattr(p, "hf_keys"):
            p.hf_keys = hf_keys
        if loader is not None and not hasattr(p, "weight_loader"):
            p.weight_loader = loader
        if optional and not hasattr(p, "optional"):
            p.optional = True
    return vae


def _remap_native_resblock(suffix: str) -> str | None:
    if suffix == "residual.0.gamma":
        return "norm1.gamma"
    if suffix in ("residual.2.weight", "residual.2.bias"):
        leaf = suffix.rsplit(".", 1)[1]
        return f"conv1.conv.{leaf}"
    if suffix == "residual.3.gamma":
        return "norm2.gamma"
    if suffix in ("residual.6.weight", "residual.6.bias"):
        leaf = suffix.rsplit(".", 1)[1]
        return f"conv2.conv.{leaf}"
    if suffix in ("shortcut.weight", "shortcut.bias"):
        leaf = suffix.rsplit(".", 1)[1]
        return f"conv_shortcut.conv.{leaf}"
    return None


def _remap_native_resample(suffix: str) -> str | None:
    if suffix in ("resample.1.weight", "resample.1.bias"):
        return suffix
    if suffix in ("time_conv.weight", "time_conv.bias"):
        leaf = suffix.rsplit(".", 1)[1]
        return f"time_conv.conv.{leaf}"
    return None


def wan22_wm_vae_weight_remap(key: str, *, num_res_blocks: int = 2) -> str | None:
    """Map either native ``Wan2.2_VAE.pth`` or diffusers VAE keys to phyai."""
    for prefix in (
        "module.",
        "state_dict.",
        "model_state_dict.",
        "model_state.",
        "vae.",
        "model.",
    ):
        while key.startswith(prefix):
            key = key[len(prefix) :]

    # Already in diffusers AutoencoderKLWan naming.
    if (
        key.startswith("encoder.down_blocks.")
        or key.startswith("encoder.conv_in.")
        or key.startswith("encoder.mid_block.")
        or key.startswith("encoder.norm_out.")
        or key.startswith("encoder.conv_out.")
        or key.startswith("decoder.up_blocks.")
        or key.startswith("decoder.conv_in.")
        or key.startswith("decoder.mid_block.")
        or key.startswith("decoder.norm_out.")
        or key.startswith("decoder.conv_out.")
        or key.startswith("quant_conv.")
        or key.startswith("post_quant_conv.")
    ):
        return cosmos3_vae_weight_remap(key)

    # Native Wan2.2_VAE.pth (VideoVAE38_) naming.
    if key in ("conv1.weight", "conv1.bias"):
        return f"quant_conv.conv.{key.split('.', 1)[1]}"
    if key in ("conv2.weight", "conv2.bias"):
        return f"post_quant_conv.conv.{key.split('.', 1)[1]}"

    for branch, block_dir, stage_blocks, resampler_name in (
        ("encoder", "downsamples", num_res_blocks, "downsampler"),
        ("decoder", "upsamples", num_res_blocks + 1, "upsampler"),
    ):
        if not key.startswith(f"{branch}."):
            continue
        rest = key[len(branch) + 1 :]
        if rest in ("conv1.weight", "conv1.bias"):
            return f"{branch}.conv_in.conv.{rest.split('.', 1)[1]}"
        if rest == "head.0.gamma":
            return f"{branch}.norm_out.gamma"
        if rest in ("head.2.weight", "head.2.bias"):
            return f"{branch}.conv_out.conv.{rest.rsplit('.', 1)[1]}"
        if rest.startswith("middle."):
            mid_idx, mid_rest = rest[len("middle.") :].split(".", 1)
            if mid_idx == "0":
                mapped = _remap_native_resblock(mid_rest)
                return (
                    None if mapped is None else f"{branch}.mid_block.resnets.0.{mapped}"
                )
            if mid_idx == "1":
                return f"{branch}.mid_block.attentions.0.{mid_rest}"
            if mid_idx == "2":
                mapped = _remap_native_resblock(mid_rest)
                return (
                    None if mapped is None else f"{branch}.mid_block.resnets.1.{mapped}"
                )
            return None
        if rest.startswith(f"{block_dir}."):
            parts = rest.split(".", 4)
            # Expect: <block_dir>.<stage>.<block_dir>.<sub>.<leaf...>
            if len(parts) < 5 or parts[2] != block_dir:
                return None
            stage_idx, sub_idx, sub_rest = int(parts[1]), int(parts[3]), parts[4]
            target_group = "down_blocks" if branch == "encoder" else "up_blocks"
            if sub_idx < stage_blocks:
                mapped = _remap_native_resblock(sub_rest)
                if mapped is None:
                    return None
                return f"{branch}.{target_group}.{stage_idx}.resnets.{sub_idx}.{mapped}"
            if sub_idx == stage_blocks:
                mapped = _remap_native_resample(sub_rest)
                if mapped is None:
                    return None
                return f"{branch}.{target_group}.{stage_idx}.{resampler_name}.{mapped}"
            return None

    return None


def _load_wrapped_vae_mapping(
    vae: nn.Module,
    state: Mapping[str, object],
    *,
    remap_fn,
    strict: bool,
) -> LoadReport:
    """Dispatch an in-memory ``model_state`` tensor dict onto ``vae``."""
    dispatch: dict[str, list[tuple[nn.Parameter, object]]] = {}
    optional_keys: set[str] = set()
    for param in vae.parameters():
        hf_keys = getattr(param, "hf_keys", None)
        loader = getattr(param, "weight_loader", None)
        if not hf_keys or loader is None:
            continue
        for hf_key, shard_id in hf_keys:
            dispatch.setdefault(hf_key, []).append((param, shard_id))
            if getattr(param, "optional", False):
                optional_keys.add(hf_key)

    report = LoadReport()
    seen: set[str] = set()
    for raw_name, value in state.items():
        if not isinstance(raw_name, str) or not isinstance(value, torch.Tensor):
            continue
        mapped = remap_fn(raw_name)
        if mapped is None:
            continue
        targets = dispatch.get(mapped)
        if not targets:
            report.unexpected.append(mapped)
            continue
        seen.add(mapped)
        report.loaded.append(mapped)
        for param, shard_id in targets:
            if value.dtype != param.dtype:
                report.casts.append((mapped, value.dtype, param.dtype))
            param.weight_loader(param, value, shard_id)

    for hf_key in dispatch:
        if hf_key not in seen:
            if hf_key in optional_keys:
                report.optional_missing.append(hf_key)
            else:
                report.missing.append(hf_key)

    if strict and (report.missing or report.unexpected):
        raise RuntimeError(f"VAE weight load mismatch: {report.summary()}")

    for module in vae.modules():
        post_load = getattr(module, "post_load", None)
        if callable(post_load):
            post_load()
    return report


def load_wan22_wm_vae_weights(
    vae: Cosmos3WanVAE,
    source: str | Path,
    *,
    strict: bool = True,
    progress: bool = False,
) -> LoadReport:
    """Load ``Wan2.2_VAE.pth`` or a diffusers VAE folder into ``vae``."""
    remap_fn = partial(
        wan22_wm_vae_weight_remap, num_res_blocks=vae.config.num_res_blocks
    )
    path = Path(source)
    if path.is_file() and checkpoint_format(path) == "pytorch":
        try:
            ckpt = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        except RuntimeError:
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(ckpt, Mapping) and isinstance(ckpt.get("model_state"), Mapping):
            return _load_wrapped_vae_mapping(
                vae, ckpt["model_state"], remap_fn=remap_fn, strict=strict
            )
    return load_pretrained(
        vae, source, remap=remap_fn, strict=strict, progress=progress
    )


class Wan22WMVAERunner(ModelRunner):
    """Device/dtype-owning runner around :class:`Cosmos3WanVAE` with CUDA graphs."""

    def __init__(
        self,
        vae: Cosmos3WanVAE,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
        use_cuda_graph: bool = False,
        max_cached_graphs: int = 4,
        max_batch_size: int | None = 8,
        cudnn_benchmark: bool = False,
    ) -> None:
        self.vae = vae
        self._target_device = torch.device(device)
        self.device = self._target_device
        self.dtype = dtype
        self.use_cuda_graph = use_cuda_graph
        self.max_cached_graphs = max_cached_graphs
        self.max_batch_size = max_batch_size
        self.cudnn_benchmark = cudnn_benchmark
        self._encode_graphs: dict[tuple[object, ...], CudaGraph] = {}
        self._decode_graphs: dict[tuple[object, ...], CudaGraph] = {}

    def setup(self) -> None:
        return None

    def clear_cuda_graphs(self) -> None:
        for graph in self._encode_graphs.values():
            graph.reset()
        self._encode_graphs.clear()
        for graph in self._decode_graphs.values():
            graph.reset()
        self._decode_graphs.clear()

    @staticmethod
    def _decode_parallel_size() -> int:
        import phyai.parallel as P

        try:
            return P.default_mesh().group_size("world")
        except (KeyError, RuntimeError):
            return 1

    def _run_graphed_unary(
        self,
        cache: dict[tuple[object, ...], CudaGraph],
        arg_name: str,
        tensor: torch.Tensor,
        fn,
    ) -> torch.Tensor:
        x = tensor.contiguous()
        key = (tuple(x.shape), tuple(x.stride()), x.dtype, x.device)
        graph = cache.get(key)
        if graph is None:
            if len(cache) >= self.max_cached_graphs:
                oldest = next(iter(cache))
                cache.pop(oldest).reset()
            inputs = {arg_name: x}

            def graph_fn(**buffers: torch.Tensor) -> torch.Tensor:
                return fn(buffers[arg_name])

            prev_bench = torch.backends.cudnn.benchmark
            if self.cudnn_benchmark:
                torch.backends.cudnn.benchmark = True
            try:
                with graph_capture():
                    graph_fn(**inputs)
                graph = CudaGraph(num_warmup_iters=1)
                graph.capture(graph_fn, inputs)
            finally:
                if self.cudnn_benchmark:
                    torch.backends.cudnn.benchmark = prev_bench
            cache[key] = graph
            torch.cuda.empty_cache()
        return graph.replay({arg_name: x}).clone()

    def _encode_chunk(
        self,
        x: torch.Tensor,
        *,
        sample: bool,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        if not sample and self.use_cuda_graph and supports_graph(x.device):
            return self._run_graphed_unary(
                self._encode_graphs,
                "pixels",
                x,
                lambda pix: self.vae.encode(pix, sample=False),
            )
        return self.vae.encode(x, sample=sample, generator=generator)

    def _decode_chunk(self, x: torch.Tensor) -> torch.Tensor:
        if self._decode_parallel_size() > 1:
            return self.vae.decode_parallel(x)
        if self.use_cuda_graph and supports_graph(x.device):
            return self._run_graphed_unary(
                self._decode_graphs,
                "latents",
                x,
                self.vae.decode,
            )
        return self.vae.decode(x)

    @torch.no_grad()
    def encode(
        self,
        pixels: torch.Tensor,
        *,
        sample: bool = False,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Pixels ``[B, 3, T, H, W]`` in ``[-1, 1]`` -> latents ``[B, 48, t, h, w]``."""
        x = pixels.to(device=self.device, dtype=self.dtype)
        bsz = x.shape[0]
        if (
            self.max_batch_size is not None
            and self.max_batch_size > 0
            and bsz > self.max_batch_size
            and not sample
        ):
            outs = [
                self._encode_chunk(
                    x[start : start + self.max_batch_size],
                    sample=False,
                    generator=None,
                )
                for start in range(0, bsz, self.max_batch_size)
            ]
            return torch.cat(outs, dim=0)
        return self._encode_chunk(x, sample=sample, generator=generator)

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Latents ``[B, 48, t, h, w]`` -> pixels ``[B, 3, T, H, W]`` in ``[-1, 1]``."""
        x = latents.to(device=self.device, dtype=self.dtype)
        bsz = x.shape[0]
        if (
            self.max_batch_size is not None
            and self.max_batch_size > 0
            and bsz > self.max_batch_size
            and self._decode_parallel_size() == 1
        ):
            outs = [
                self._decode_chunk(x[start : start + self.max_batch_size])
                for start in range(0, bsz, self.max_batch_size)
            ]
            return torch.cat(outs, dim=0)
        return self._decode_chunk(x)

    @torch.no_grad()
    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        return self.decode(latents)

    def offload(self) -> None:
        self.clear_cuda_graphs()
        self.vae.to("cpu")
        self.device = torch.device("cpu")

    def onload(self) -> None:
        self.vae.to(self._target_device)
        self.device = self._target_device

    def close(self) -> None:
        self.clear_cuda_graphs()


__all__ = [
    "Wan22WMVAERunner",
    "build_wan22_wm_vae",
    "load_wan22_wm_vae_weights",
    "wan22_wm_vae_weight_remap",
]

"""First-frame specializations of the Wan2.2 TI2V and Cosmos Wan encoders."""

import json
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from phyai.layers import SiLU
from phyai.layers.conv import Conv2d
from phyai.weights.loader import LoadReport, WeightLoadSession, load_pretrained
from phyai.weights.shards import replicated
from phyai.layers.channel_l2_norm import ChannelL2Norm
from phyai.layers.attention.nocache import Attention

LATENT_MEAN = (
    -0.2289,
    -0.0052,
    -0.1323,
    -0.2339,
    -0.2799,
    0.0174,
    0.1838,
    0.1557,
    -0.1382,
    0.0542,
    0.2813,
    0.0891,
    0.1570,
    -0.0098,
    0.0375,
    -0.1825,
    -0.2246,
    -0.1207,
    -0.0698,
    0.5109,
    0.2665,
    -0.2108,
    -0.2158,
    0.2502,
    -0.2055,
    -0.0322,
    0.1109,
    0.1567,
    -0.0729,
    0.0899,
    -0.2799,
    -0.1230,
    -0.0313,
    -0.1649,
    0.0117,
    0.0723,
    -0.2839,
    -0.2083,
    -0.0520,
    0.3748,
    0.0152,
    0.1957,
    0.1433,
    -0.2944,
    0.3573,
    -0.0548,
    -0.1681,
    -0.0667,
)
LATENT_STD = (
    0.4765,
    1.0364,
    0.4514,
    1.1677,
    0.5313,
    0.4990,
    0.4818,
    0.5013,
    0.8158,
    1.0344,
    0.5894,
    1.0901,
    0.6885,
    0.6165,
    0.8454,
    0.4978,
    0.5759,
    0.3523,
    0.7135,
    0.6804,
    0.5833,
    1.4146,
    0.8986,
    0.5659,
    0.7069,
    0.5338,
    0.4889,
    0.4917,
    0.4069,
    0.4999,
    0.6866,
    0.4093,
    0.5709,
    0.6065,
    0.6415,
    0.4944,
    0.5726,
    1.2042,
    0.5458,
    1.6887,
    0.3971,
    1.0600,
    0.3943,
    0.5537,
    0.5444,
    0.4089,
    0.7468,
    0.7744,
)


def load_frame_weight(parameter: nn.Parameter, tensor: Tensor, shard_id=None) -> None:
    """Earlier temporal taps multiply padding, so only the last tap contributes."""
    if tensor.ndim == 5:
        tensor = tensor[:, :, -1]
    elif tensor.ndim == 4 and parameter.ndim == 3:
        tensor = tensor.squeeze(1)
    replicated()(parameter, tensor, shard_id)


def frame_norm(channels, prefix, *, dtype, device):
    layer = ChannelL2Norm(
        channels, dtype=dtype, device=device, compute_dtype=None, prefix=prefix
    )
    layer.gamma.weight_loader = load_frame_weight
    return layer


def frame_conv(inputs, outputs, size, prefix, *, dtype, device):
    layer = Conv2d(
        inputs,
        outputs,
        size,
        padding=size // 2,
        dtype=dtype,
        device=device,
        prefix=prefix,
    )
    layer.weight.weight_loader = load_frame_weight
    return layer


class FrameResidual(nn.Module):
    def __init__(self, inputs, outputs, prefix, *, dtype, device):
        super().__init__()
        common = dict(dtype=dtype, device=device)
        self.skip = (
            nn.Identity()
            if inputs == outputs
            else frame_conv(inputs, outputs, 1, f"{prefix}.shortcut", **common)
        )
        self.residual = nn.Sequential(
            frame_norm(inputs, f"{prefix}.residual.0", **common),
            SiLU(),
            frame_conv(inputs, outputs, 3, f"{prefix}.residual.2", **common),
            frame_norm(outputs, f"{prefix}.residual.3", **common),
            SiLU(),
            frame_conv(outputs, outputs, 3, f"{prefix}.residual.6", **common),
        )

    def forward(self, image: Tensor) -> Tensor:
        return self.skip(image) + self.residual(image)


class FrameDownsample(nn.Module):
    def __init__(self, inputs, outputs, stage, *, residual, dtype, device):
        super().__init__()
        prefix = f"encoder.downsamples.{stage}.downsamples"
        common = dict(dtype=dtype, device=device)
        self.blocks = nn.Sequential(
            FrameResidual(inputs, outputs, f"{prefix}.0", **common),
            FrameResidual(outputs, outputs, f"{prefix}.1", **common),
        )
        self.spatial = None
        if stage < 3:
            self.spatial = Conv2d(
                outputs, outputs, 3, stride=2, prefix=f"{prefix}.2.resample.1", **common
            )
        self.temporal = stage in (1, 2)
        self.residual = residual

    def forward(self, image: Tensor) -> Tensor:
        hidden = self.blocks(image)
        if self.spatial is None:
            return hidden + image if self.residual else hidden
        hidden = self.spatial(F.pad(hidden, (0, 1, 0, 1)))
        if not self.residual:
            return hidden
        skip = F.avg_pool2d(image, 2)
        if self.temporal:
            skip = torch.stack((torch.zeros_like(skip), skip), dim=2).flatten(1, 2)
        return hidden + skip


class FrameAttention(nn.Module):
    def __init__(self, width, *, dtype, device, backend):
        super().__init__()
        self.norm = frame_norm(
            width, "encoder.middle.1.norm", dtype=dtype, device=device
        )
        self.qkv = Conv2d(
            width,
            3 * width,
            1,
            prefix="encoder.middle.1.to_qkv",
            dtype=dtype,
            device=device,
        )
        self.attn = Attention(1, width, causal=False, backend=backend)
        self.out = Conv2d(
            width, width, 1, prefix="encoder.middle.1.proj", dtype=dtype, device=device
        )

    def forward(self, image: Tensor) -> Tensor:
        projected = (
            self.qkv(self.norm(image))
            .flatten(2)
            .transpose(1, 2)
            .contiguous()
            .unsqueeze(2)
        )
        attended = self.attn(*projected.chunk(3, dim=-1))
        return image + self.out(attended.squeeze(2).transpose(1, 2).reshape_as(image))


def frame_network(width, latent_dim, *, residual, dtype, device, backend):
    common = dict(dtype=dtype, device=device)
    channels = (width, width, 2 * width, 4 * width, 4 * width)
    return nn.Sequential(
        frame_conv(12 if residual else 3, width, 3, "encoder.conv1", **common),
        *(
            FrameDownsample(
                channels[index], channels[index + 1], index, residual=residual, **common
            )
            for index in range(4)
        ),
        FrameResidual(4 * width, 4 * width, "encoder.middle.0", **common),
        FrameAttention(4 * width, backend=backend, **common),
        FrameResidual(4 * width, 4 * width, "encoder.middle.2", **common),
        frame_norm(4 * width, "encoder.head.0", **common),
        SiLU(),
        frame_conv(4 * width, 2 * latent_dim, 3, "encoder.head.2", **common),
        frame_conv(2 * latent_dim, 2 * latent_dim, 1, "conv1", **common),
    )


class WanFrameEncoder(nn.Module):
    def __init__(
        self,
        *,
        width: int = 160,
        dtype=torch.bfloat16,
        device=None,
        backend="flashinfer",
    ):
        super().__init__()
        self.encoder = frame_network(
            width, 48, residual=True, dtype=dtype, device=device, backend=backend
        )
        mean = torch.tensor(LATENT_MEAN, device=device, dtype=torch.float32)
        std = torch.tensor(LATENT_STD, device=device, dtype=torch.float32)
        self.register_buffer("mean", mean.to(dtype).view(1, -1, 1, 1), persistent=False)
        self.register_buffer(
            "inv_std", std.reciprocal().to(dtype).view(1, -1, 1, 1), persistent=False
        )

    def forward(self, image: Tensor) -> Tensor:
        if (
            image.ndim != 4
            or image.shape[1] != 3
            or any(size <= 0 or size % 16 for size in image.shape[-2:])
        ):
            raise ValueError("Wan input must be [B,3,H,W] with H and W divisible by 16")
        batch, _, height, width = image.shape
        pixels = image.to(self.mean.dtype).reshape(
            batch, 3, height // 2, 2, width // 2, 2
        )
        pixels = pixels.permute(0, 1, 5, 3, 2, 4).flatten(1, 3)
        latent = self.encoder(pixels)[:, :48]
        return ((latent - self.mean) * self.inv_std).unsqueeze(2).to(image.dtype)


class CosmosFrameEncoder(nn.Module):
    def __init__(self, path: str | Path, channels: int, *, dtype, device, backend):
        super().__init__()
        folder = Path(path)
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if (
            config.get("is_residual")
            or config.get("patch_size")
            or config.get("attn_scales")
            or config.get("dim_mult", [1, 2, 4, 4]) != [1, 2, 4, 4]
            or config.get("num_res_blocks", 2) != 2
            or config.get("z_dim", 16) != channels
        ):
            raise ValueError("Expected the Cosmos Video2World Wan VAE configuration")
        self.encoder = frame_network(
            config.get("base_dim", 96),
            channels,
            residual=False,
            dtype=dtype,
            device=device,
            backend=backend,
        )
        self.sigma_data = 1.0
        stats = folder.parent / "scheduler" / "scheduler_config.json"
        if stats.is_file() and config.get("latents_mean") is not None:
            self.sigma_data = float(
                json.loads(stats.read_text(encoding="utf-8")).get("sigma_data", 1.0)
            )
        for key, default in (("latents_mean", 0.0), ("latents_std", 1.0)):
            values = config.get(key) or [default] * channels
            tensor = torch.tensor(values, device=device, dtype=dtype).view(
                1, channels, 1, 1
            )
            self.register_buffer(key, tensor, persistent=False)

    def forward(self, image: Tensor, seed: int | None = None) -> Tensor:
        if (
            image.ndim != 4
            or image.shape[1] != 3
            or any(size <= 0 or size % 8 for size in image.shape[-2:])
        ):
            raise ValueError(
                "Cosmos images must be [B,3,H,W] with H and W divisible by 8"
            )
        mean, logvar = self.encoder(image).chunk(2, dim=1)
        generator = (
            torch.Generator(device=image.device).manual_seed(seed)
            if seed is not None
            else None
        )
        noise = torch.randn(
            mean.shape, dtype=mean.dtype, device=mean.device, generator=generator
        )
        sample = mean + (0.5 * logvar.clamp(-30, 20)).exp() * noise
        return (
            (sample - self.latents_mean) / self.latents_std * self.sigma_data
        ).unsqueeze(2)


def cosmos_vae_remap(name: str) -> str | None:
    if name.startswith(("decoder.", "post_quant_conv.")) or ".time_conv." in name:
        return None
    if name.startswith("encoder.down_blocks."):
        index, suffix = name.removeprefix("encoder.down_blocks.").split(".", 1)
        stage, block = divmod(int(index), 3)
        name = f"encoder.downsamples.{stage}.downsamples.{block}.{suffix}"
    for original, target in (
        ("encoder.conv_in.", "encoder.conv1."),
        ("encoder.norm_out.", "encoder.head.0."),
        ("encoder.conv_out.", "encoder.head.2."),
        ("quant_conv.", "conv1."),
    ):
        if name.startswith(original):
            return target + name.removeprefix(original)
    name = name.replace("mid_block.resnets.0.", "middle.0.").replace(
        "mid_block.resnets.1.", "middle.2."
    )
    name = name.replace("mid_block.attentions.0.", "middle.1.")
    for original, target in (
        ("norm1", "residual.0"),
        ("conv1", "residual.2"),
        ("norm2", "residual.3"),
        ("conv2", "residual.6"),
        ("conv_shortcut", "shortcut"),
    ):
        name = name.replace(f".{original}.", f".{target}.")
    return name


def vae_weight_remap(name: str) -> str | None:
    name = name.removeprefix("model.")
    if name.startswith(("decoder.", "conv2.")) or ".time_conv." in name:
        return None
    return name


def load_frame_encoder(encoder: WanFrameEncoder, path: str | Path) -> LoadReport:
    path = Path(path)
    if path.suffix not in {".pt", ".pth", ".bin"}:
        return load_pretrained(encoder, path, remap=vae_weight_remap, strict=True)
    state = torch.load(path, map_location="cpu", weights_only=True)
    session = WeightLoadSession(encoder, remap=vae_weight_remap, source_label=path.name)
    session.load(state.get("model_state", state))
    return session.finish(strict=True)

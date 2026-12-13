"""Action-conditioned Wan2.2 world-model DiT.

Mirrors the execution path that RLinf actually runs, which lives in
``diffsynth.pipelines.wan_video_new.model_fn_wan_video`` rather than in
``WanModel.forward``. The distinguishing features are:

* cross-attention context is ``action_mlp1(action)``; the checkpoint carries no
  text or image embedding;
* ``action_mlp2`` maps groups of ``action_group`` frames to one embedding that is
  added to the timestep embedding, making modulation per token;
* the leading ``condition_latent_frames`` latent frames carry timestep zero.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

import phyai.parallel as parallel
from phyai.layers.mlp import DenseMLP
from phyai.layers.conv import Conv3d
from phyai.engine_config import get_engine_config
from phyai.layers.linear import (
    ReplicatedLinear,
    QKVParallelLinear,
    RowParallelLinear,
    ColumnParallelLinear,
    MergedColumnParallelLinear,
)
from phyai.weights.shards import replicated
from phyai.layers.activation import SiLU
from phyai.layers.layer_norm import RMSNorm, LayerNorm
from phyai.layers.attention.nocache.base import AttnCtx
from phyai.layers.axial_rotary_embedding import AxialRotaryEmbedding
from phyai.layers.attention.nocache.layer import Attention
from phyai.models.wan22_wm.configuration_wan22_wm import Wan22WMConfig


def join_prefix(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


def wan22_wm_weight_remap(name: str) -> str | None:
    """Map release key names onto this module tree.

    Only the feed-forward needs renaming: the checkpoint stores it as an
    ``nn.Sequential`` (``ffn.0`` / ``ffn.2``) while :class:`DenseMLP` names its
    projections ``fc1`` / ``fc2``.
    """
    for prefix in ("module.", "model_state_dict.", "state_dict.", "dit.", "model."):
        if name.startswith(prefix):
            name = name[len(prefix) :]
    name = name.replace(".ffn.0.", ".ffn.fc1.")
    return name.replace(".ffn.2.", ".ffn.fc2.")


def modulation_parameter(shape, *, dtype, device, prefix: str) -> nn.Parameter:
    value = nn.Parameter(
        torch.zeros(shape, dtype=dtype, device=device), requires_grad=False
    )
    value.hf_keys = [(prefix, None)]
    value.weight_loader = replicated()
    return value


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``x * (1 + scale) + shift`` with per-token shift and scale.

    The fused :class:`phyai.layers.modulation.AffineModulation` only broadcasts
    per-sample ``(batch, hidden)`` parameters, so this model keeps the unfused
    expression; the reference rounds the same way.
    """
    return x * (1 + scale) + shift


class Wan22WMFeedForward(nn.ModuleList):
    """``Linear -> activation -> Linear`` stored as ``.0`` / ``.2``."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        *,
        activation: str,
        dtype,
        device,
        prefix: str,
    ) -> None:
        if activation == "silu":
            act: nn.Module = SiLU()
        elif activation == "gelu":
            # The reference uses the exact (erf) GELU here, not the tanh
            # approximation it uses inside the transformer feed-forward.
            act = nn.GELU()
        else:
            raise ValueError(f"unsupported activation {activation!r}")
        super().__init__(
            [
                ReplicatedLinear(
                    in_dim,
                    hidden_dim,
                    bias=True,
                    params_dtype=dtype,
                    device=device,
                    prefix=f"{prefix}.0",
                ),
                act,
                ReplicatedLinear(
                    hidden_dim,
                    out_dim,
                    bias=True,
                    params_dtype=dtype,
                    device=device,
                    prefix=f"{prefix}.2",
                ),
            ]
        )

    @staticmethod
    def _apply_linear(layer: ReplicatedLinear, x: torch.Tensor) -> torch.Tensor:
        # cuDNN's BF16 GEMM graph in flashinfer rejects unaligned K (such as
        # action_dim=7, where 7 * 16 bits is not 32-bit aligned); fall back to
        # cuBLAS F.linear for unquantized odd/narrow projections.
        if x.shape[-1] % 8 != 0 and layer.spec.physical_signature.format in {
            "bf16",
            "fp16",
        }:
            return F.linear(x, layer.weight, layer.bias)
        return layer(x)[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._apply_linear(self[2], self[1](self._apply_linear(self[0], x)))


class Wan22WMAttentionBase(nn.Module):
    """Shared Q/K normalization, output projection and attention kernel."""

    def __init__(self, config: Wan22WMConfig, *, dtype, device, prefix, attn_backend):
        super().__init__()
        self.mesh = parallel.default_mesh()
        self.tp_size = self.mesh.group_size("attention_tp")
        self.tp_rank = self.mesh.group_rank("attention_tp")
        config.validate_tp_size(self.tp_size)
        self.local_dim = config.attn_hidden_dim // self.tp_size
        self.num_local_heads = config.num_heads // self.tp_size
        self.head_dim = config.attn_head_dim
        self.qk_norm = config.qk_norm
        self.norm_q = (
            RMSNorm(
                config.attn_hidden_dim,
                eps=config.eps,
                dtype=dtype,
                device=device,
                prefix=f"{prefix}.norm_q",
                kernel_role="wan22_wm.qk_norm",
                cast_before_affine=True,
            )
            if config.qk_norm
            else nn.Identity()
        )
        self.norm_k = (
            RMSNorm(
                config.attn_hidden_dim,
                eps=config.eps,
                dtype=dtype,
                device=device,
                prefix=f"{prefix}.norm_k",
                kernel_role="wan22_wm.qk_norm",
                cast_before_affine=True,
            )
            if config.qk_norm
            else nn.Identity()
        )
        self.o = RowParallelLinear(
            config.attn_hidden_dim,
            config.hidden_dim,
            group="attention_tp",
            bias=True,
            input_is_parallel=True,
            params_dtype=dtype,
            device=device,
            prefix=f"{prefix}.o",
        )
        self.attn = Attention(
            self.num_local_heads,
            self.head_dim,
            causal=False,
            backend=attn_backend,
            kernel_role="wan22_wm.attention",
        )

    def normalize(self, x: torch.Tensor, norm: nn.Module) -> torch.Tensor:
        # Wan normalizes the whole projection before splitting it into heads, so
        # under TP the shards have to be gathered first.
        if self.tp_size > 1 and self.qk_norm:
            x = parallel.all_gather(x, group="attention_tp", dim=-1, mesh=self.mesh)
            x = norm(x)
            x = x.narrow(-1, self.tp_rank * self.local_dim, self.local_dim)
        else:
            x = norm(x)
        return x.unflatten(-1, (self.num_local_heads, self.head_dim))


class Wan22WMSelfAttention(Wan22WMAttentionBase):
    def __init__(self, config, *, dtype, device, prefix, attn_backend):
        super().__init__(
            config, dtype=dtype, device=device, prefix=prefix, attn_backend=attn_backend
        )
        self.qkv = QKVParallelLinear(
            config.hidden_dim,
            config.attn_head_dim,
            config.num_heads,
            bias=True,
            params_dtype=dtype,
            device=device,
            prefix=f"{prefix}.qkv",
            hf_legs={"q": "q", "k": "k", "v": "v"},
        )

    def project(self, x, rope, frequencies):
        q, k, v = self.qkv(x)[0].split(self.local_dim, dim=-1)
        if self.tp_size > 1 and self.qk_norm:
            gathered = parallel.all_gather(
                torch.stack((q, k), dim=0), group="attention_tp", dim=-1, mesh=self.mesh
            )
            offset = self.tp_rank * self.local_dim
            q = self.norm_q(gathered[0]).narrow(-1, offset, self.local_dim)
            k = self.norm_k(gathered[1]).narrow(-1, offset, self.local_dim)
            q = q.unflatten(-1, (self.num_local_heads, self.head_dim))
            k = k.unflatten(-1, (self.num_local_heads, self.head_dim))
        else:
            q, k = self.normalize(q, self.norm_q), self.normalize(k, self.norm_k)
        q, k = rope.apply(q, k, *frequencies)
        return q, k, v.unflatten(-1, (self.num_local_heads, self.head_dim))


@dataclass(frozen=True)
class Wan22WMCondition:
    """Step-invariant action conditioning and RoPE tables for one rollout."""

    context: torch.Tensor
    action_modulation: torch.Tensor
    cross_kv: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    grid: tuple[int, int, int]
    frequencies: tuple[torch.Tensor, torch.Tensor]


class Wan22WMCrossAttention(Wan22WMAttentionBase):
    """Cross-attention over the action context; no image branch."""

    def __init__(self, config, *, dtype, device, prefix, attn_backend):
        super().__init__(
            config, dtype=dtype, device=device, prefix=prefix, attn_backend=attn_backend
        )
        self.q = ColumnParallelLinear(
            config.hidden_dim,
            config.attn_hidden_dim,
            group="attention_tp",
            bias=True,
            params_dtype=dtype,
            device=device,
            prefix=f"{prefix}.q",
        )
        self.kv = MergedColumnParallelLinear(
            config.hidden_dim,
            [config.attn_hidden_dim] * 2,
            group="attention_tp",
            bias=True,
            params_dtype=dtype,
            device=device,
            prefix=f"{prefix}.kv",
            hf_legs=("k", "v"),
        )

    def encode(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        k, v = self.kv(context)[0].split(self.local_dim, dim=-1)
        return (
            self.normalize(k, self.norm_k),
            v.unflatten(-1, (self.num_local_heads, self.head_dim)),
        )

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        *,
        kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_context: AttnCtx | None = None,
    ) -> torch.Tensor:
        key, value = self.encode(context) if kv is None else kv
        query = self.normalize(self.q(x)[0], self.norm_q)
        return self.o(self.attn(query, key, value, attention_context).flatten(-2))[0]


class Wan22WMDiTBlock(nn.Module):
    def __init__(self, config, *, dtype, device, prefix, attn_backend):
        super().__init__()
        self.self_attn = Wan22WMSelfAttention(
            config,
            dtype=dtype,
            device=device,
            prefix=f"{prefix}.self_attn",
            attn_backend=attn_backend,
        )
        self.cross_attn = Wan22WMCrossAttention(
            config,
            dtype=dtype,
            device=device,
            prefix=f"{prefix}.cross_attn",
            attn_backend=attn_backend,
        )
        self.norm1 = LayerNorm(
            config.hidden_dim,
            eps=config.eps,
            elementwise_affine=False,
            dtype=dtype,
            device=device,
        )
        self.norm2 = LayerNorm(
            config.hidden_dim,
            eps=config.eps,
            elementwise_affine=False,
            dtype=dtype,
            device=device,
        )
        self.norm3 = LayerNorm(
            config.hidden_dim,
            eps=config.eps,
            elementwise_affine=config.cross_attn_norm,
            dtype=dtype,
            device=device,
            prefix=f"{prefix}.norm3",
            kernel_role="wan22_wm.residual_norm",
        )
        self.ffn = DenseMLP(
            config.hidden_dim,
            config.ffn_dim,
            activation="gelu_tanh",
            gated=False,
            bias=True,
            params_dtype=dtype,
            device=device,
            sequence_parallel=False,
            prefix=f"{prefix}.ffn",
        )
        self.modulation = modulation_parameter(
            (1, 6, config.hidden_dim),
            dtype=dtype,
            device=device,
            prefix=f"{prefix}.modulation",
        )

    def prepare(self, x, time_modulation, rope, frequencies):
        """Split the per-token modulation and project self-attention inputs.

        ``time_modulation`` is ``[B, S, 6, H]``; ``self.modulation`` is
        ``[1, 6, H]`` and broadcasts over the token axis.
        """
        shift, scale, gate, mlp_shift, mlp_scale, mlp_gate = (
            self.modulation + time_modulation
        ).unbind(dim=2)
        normalized = modulate(self.norm1(x), shift, scale)
        q, k, v = self.self_attn.project(normalized, rope, frequencies)
        return q, k, v, (gate, mlp_shift, mlp_scale, mlp_gate)

    def finish(
        self,
        x,
        attended,
        modulation,
        context,
        *,
        kv=None,
        attention_context: AttnCtx | None = None,
    ):
        gate, shift, scale, mlp_gate = modulation
        x = x + gate * self.self_attn.o(attended.flatten(-2))[0]
        x = x + self.cross_attn(
            self.norm3(x), context, kv=kv, attention_context=attention_context
        )
        normalized = modulate(self.norm2(x), shift, scale)
        return x + mlp_gate * self.ffn(normalized)


class Wan22WMHead(nn.Module):
    """Final modulated projection back to patch space."""

    def __init__(self, config, *, dtype, device, prefix):
        super().__init__()
        self.norm = LayerNorm(
            config.hidden_dim,
            eps=config.eps,
            elementwise_affine=False,
            dtype=dtype,
            device=device,
        )
        self.head = ReplicatedLinear(
            config.hidden_dim,
            config.out_dim * math.prod(config.patch_size),
            bias=True,
            params_dtype=dtype,
            device=device,
            prefix=f"{prefix}.head",
        )
        self.modulation = modulation_parameter(
            (1, 2, config.hidden_dim),
            dtype=dtype,
            device=device,
            prefix=f"{prefix}.modulation",
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # ``t`` is the per-token time embedding ``[B, S, H]``; the reference
        # inserts a parameter axis so the two modulation rows broadcast over it.
        shift, scale = (self.modulation.unsqueeze(0) + t.unsqueeze(2)).unbind(dim=2)
        return self.head(modulate(self.norm(x), shift, scale))[0]


class Wan22WMDiT(nn.Module):
    """Wan2.2 TI2V-5B denoiser conditioned on an action sequence."""

    def __init__(
        self,
        config: Wan22WMConfig,
        *,
        params_dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
        prefix: str = "",
        attn_backend: str | None = None,
    ) -> None:
        super().__init__()
        if device is None:
            device = get_engine_config().device.target
        self.config = config
        self.params_dtype = params_dtype
        self.hidden_dim = config.hidden_dim
        self.num_layers = config.num_layers
        config.validate_tp_size(parallel.default_mesh().group_size("dense_tp"))

        self.patch_embedding = Conv3d(
            config.in_dim,
            config.hidden_dim,
            config.patch_size,
            stride=config.patch_size,
            bias=True,
            dtype=params_dtype,
            device=device,
            prefix=join_prefix(prefix, "patch_embedding"),
        )
        self.time_embedding = Wan22WMFeedForward(
            config.freq_dim,
            config.hidden_dim,
            config.hidden_dim,
            activation="silu",
            dtype=params_dtype,
            device=device,
            prefix=join_prefix(prefix, "time_embedding"),
        )
        self.time_projection = nn.ModuleList(
            [
                SiLU(),
                ReplicatedLinear(
                    config.hidden_dim,
                    config.hidden_dim * 6,
                    bias=True,
                    params_dtype=params_dtype,
                    device=device,
                    prefix=join_prefix(prefix, "time_projection.1"),
                ),
            ]
        )
        # Cross-attention context.
        self.action_mlp1 = Wan22WMFeedForward(
            config.action_dim,
            config.hidden_dim,
            config.hidden_dim,
            activation="gelu",
            dtype=params_dtype,
            device=device,
            prefix=join_prefix(prefix, "action_mlp1"),
        )
        # Per-latent-frame modulation offset.
        self.action_mlp2 = Wan22WMFeedForward(
            config.action_dim * config.action_group,
            config.hidden_dim * config.action_mlp2_ratio,
            config.hidden_dim,
            activation="silu",
            dtype=params_dtype,
            device=device,
            prefix=join_prefix(prefix, "action_mlp2"),
        )
        self.blocks = nn.ModuleList(
            Wan22WMDiTBlock(
                config,
                dtype=params_dtype,
                device=device,
                prefix=join_prefix(prefix, f"blocks.{i}"),
                attn_backend=attn_backend,
            )
            for i in range(config.num_layers)
        )
        self.head = Wan22WMHead(
            config,
            dtype=params_dtype,
            device=device,
            prefix=join_prefix(prefix, "head"),
        )
        self.rope = AxialRotaryEmbedding(config.rope_axes, device=device)
        self.register_buffer(
            "time_frequencies",
            10000
            ** (
                -torch.arange(config.freq_dim // 2, dtype=torch.float64, device=device)
                / (config.freq_dim // 2)
            ),
            persistent=False,
        )

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        half = self.config.freq_dim // 2
        self.time_frequencies = 10000 ** (
            -torch.arange(
                half, dtype=torch.float64, device=self.time_frequencies.device
            )
            / half
        )
        return self

    def post_load(self) -> None:
        """Promote LayerNorm affine values the way the reference cast does."""
        for module in self.modules():
            if isinstance(module, LayerNorm) and module.elementwise_affine:
                for parameter in module.parameters(recurse=False):
                    parameter.data.copy_(parameter.data.to(self.params_dtype))

    def encode_action(self, action: torch.Tensor) -> torch.Tensor:
        """Action sequence ``[B, T, action_dim]`` to cross-attention context."""
        config = self.config
        if action.ndim != 3 or action.shape[-1] != config.action_dim:
            raise ValueError("action must have shape [B, T, action_dim]")
        return self.action_mlp1(action.to(self.action_mlp1[0].weight.dtype))

    def action_modulation(self, action: torch.Tensor, frames: int) -> torch.Tensor:
        """Group actions into one embedding per latent frame.

        The reference left-pads by repeating the first action ``group - 1``
        times, so ``T + group - 1`` must be ``frames * group``.
        """
        config = self.config
        group = config.action_group
        padded = torch.cat((action[:, :1].expand(-1, group - 1, -1), action), dim=1)
        if padded.shape[1] != frames * group:
            raise ValueError(
                f"action length {action.shape[1]} with group {group} gives "
                f"{padded.shape[1] // group} modulation tokens, but the latent has "
                f"{frames} frames"
            )
        grouped = padded.reshape(padded.shape[0], frames, group * config.action_dim)
        return self.action_mlp2(grouped.to(self.action_mlp2[0].weight.dtype))

    def rope_frequencies(
        self, grid: tuple[int, int, int], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if max(grid) > self.config.max_position_embeddings:
            raise ValueError("latent grid exceeds the configured RoPE limit")
        axes = torch.meshgrid(
            *(torch.arange(size, device=device) for size in grid), indexing="ij"
        )
        positions = torch.stack(axes, dim=-1).reshape(-1, 3)
        return self.rope.get_cos_sin(positions)

    def prepare_condition(
        self, action: torch.Tensor, grid: tuple[int, int, int]
    ) -> Wan22WMCondition:
        """Precompute action embeddings, per-layer cross-attn K/V, and RoPE tables."""
        context = self.encode_action(action)
        action_mod = self.action_modulation(action, grid[0])
        cross_kv = tuple(block.cross_attn.encode(context) for block in self.blocks)
        frequencies = self.rope_frequencies(grid, context.device)
        return Wan22WMCondition(
            context=context,
            action_modulation=action_mod,
            cross_kv=cross_kv,
            grid=grid,
            frequencies=frequencies,
        )

    def embed_time(
        self,
        timestep: torch.Tensor,
        *,
        grid: tuple[int, int, int],
        batch_size: int,
        action_modulation: torch.Tensor,
        latent_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build the per-token time embedding and its six modulation rows.

        The leading ``condition_latent_frames`` frames stay at timestep zero so
        the clean condition window is not denoised.
        """
        frames, height, width = grid
        tokens_per_frame = height * width
        clean = min(self.config.condition_latent_frames, frames)
        if timestep.ndim > 1 or timestep.numel() != 1:
            raise ValueError("timestep must be a scalar or a one-element tensor")
        target_dtype = self.params_dtype if latent_dtype is None else latent_dtype
        # Match diffsynth's ``timestep.to(dtype=self.torch_dtype)`` before the
        # float64 sinusoidal phase multiply; skipping the BF16 round shifts
        # cos/sin on non-integer shifted-flow timesteps.
        scalar = timestep.reshape(()).to(dtype=target_dtype)
        per_token = torch.cat(
            (
                scalar.new_zeros((clean, tokens_per_frame)),
                scalar.new_ones((frames - clean, tokens_per_frame)) * scalar,
            )
        ).flatten()

        phases = per_token.double().reshape(-1, 1) * self.time_frequencies
        embedding = torch.cat((phases.cos(), phases.sin()), dim=-1)
        if per_token.is_floating_point():
            embedding = embedding.to(per_token.dtype)
        t = self.time_embedding(
            embedding.to(self.time_embedding[0].weight.dtype).unsqueeze(0)
        )
        if t.shape[0] == 1 and batch_size > 1:
            t = t.expand(batch_size, -1, -1)
        # One modulation embedding per latent frame, repeated across its tokens.
        t = t + action_modulation.repeat_interleave(tokens_per_frame, dim=1)
        t_mod = self.time_projection[1](self.time_projection[0](t))[0].unflatten(
            -1, (6, self.hidden_dim)
        )
        return t, t_mod

    def forward(
        self,
        latents: torch.Tensor,
        timestep: torch.Tensor,
        action: torch.Tensor | None = None,
        *,
        condition: Wan22WMCondition | None = None,
        attention_contexts: tuple[tuple[AttnCtx | None, AttnCtx | None], ...]
        | None = None,
    ) -> torch.Tensor:
        """Predict flow velocity for ``latents`` ``[B, C, T, H, W]``."""
        config = self.config
        if latents.ndim != 5:
            raise ValueError("latents must have shape [B, C, T, H, W]")
        if latents.shape[1] != config.in_dim:
            raise ValueError(
                f"expected {config.in_dim} latent channels, got {latents.shape[1]}"
            )
        if any(
            size % patch for size, patch in zip(latents.shape[2:], config.patch_size)
        ):
            raise ValueError("latent dimensions must be divisible by patch_size")

        patches = self.patch_embedding(latents)
        grid = tuple(patches.shape[2:])
        if condition is None:
            if action is None:
                raise ValueError("either action or a prepared condition is required")
            condition = self.prepare_condition(action, grid)
        elif condition.grid != grid:
            raise ValueError(
                f"prepared condition grid {condition.grid} does not match "
                f"latent grid {grid}"
            )
        if attention_contexts is not None and len(attention_contexts) != len(
            self.blocks
        ):
            raise ValueError("attention_contexts must have one pair per DiT block")

        hidden = patches.flatten(2).transpose(1, 2).contiguous()
        t, t_mod = self.embed_time(
            timestep,
            grid=grid,
            batch_size=latents.shape[0],
            action_modulation=condition.action_modulation,
            latent_dtype=latents.dtype,
        )

        for idx, (block, kv) in enumerate(zip(self.blocks, condition.cross_kv)):
            self_ctx, cross_ctx = (
                (None, None) if attention_contexts is None else attention_contexts[idx]
            )
            q, k, v, modulation = block.prepare(
                hidden, t_mod, self.rope, condition.frequencies
            )
            attended = block.self_attn.attn(q, k, v, self_ctx)
            hidden = block.finish(
                hidden,
                attended,
                modulation,
                condition.context,
                kv=kv,
                attention_context=cross_ctx,
            )

        prediction = self.head(hidden, t)
        f, h, w = grid
        pt, ph, pw = config.patch_size
        return (
            prediction.reshape(prediction.shape[0], f, h, w, pt, ph, pw, config.out_dim)
            .permute(0, 7, 1, 4, 2, 5, 3, 6)
            .reshape(prediction.shape[0], config.out_dim, f * pt, h * ph, w * pw)
        )


__all__ = [
    "Wan22WMCondition",
    "Wan22WMConfig",
    "Wan22WMDiT",
    "Wan22WMDiTBlock",
    "Wan22WMHead",
    "wan22_wm_weight_remap",
]

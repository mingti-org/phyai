import torch
from torch.nn import functional as F
import torch.nn as nn

import numpy as np

from enactive.modeling.models.conditioned.encoder.depth_anything_v2.dinov2 import DINOv2
from enactive.modeling.models.conditioned.q_former import QFormerProjector


class DinoV2Encoder(nn.Module):
    """
    DINOv2 Vision Encoder
    """

    DIM_MAP = {
        "vits": 384,
        "vitb": 768,
        "vitl": 1024,
        "vitg": 1536,
    }
    mean: torch.Tensor = torch.tensor([0.485, 0.456, 0.406]).float().view(1, 3, 1, 1)
    std: torch.Tensor = torch.tensor([0.229, 0.224, 0.225]).float().view(1, 3, 1, 1)

    emb_dim: int

    def __init__(
        self,
        encoder: str = "vits",
    ):
        super().__init__()

        self.encoder = encoder
        self.pretrained = DINOv2(model_name=encoder)
        # mask_token is not used in standard forward pass without masks, so we freeze it to avoid DDP errors
        # in DDP training, grad will be reduced across all processes when marked ready
        # if some parameters whose requires_grad = True are not used, it will not be marked ready and cause errors (deadlock)
        if hasattr(self.pretrained, "mask_token"):
            self.pretrained.mask_token.requires_grad = False
        self.emb_dim = self.DIM_MAP[encoder]

    def forward(
        self,
        images: torch.Tensor,
    ) -> torch.Tensor:
        """
        embed a batch of raw images.

        args:
        - images: A batch of images to be processed, with the shape of (..., C, H, W)

        returns:
        - The embedded image tokens with the shape of (..., N, D), where N is the number of tokens and D is the token dimension. N depends on the encoder architecture, often number of patches.
        """

        # Normalize in the input dtype, preserving BF16 preprocessing.
        parameter = next(self.pretrained.parameters(), None)
        if parameter is not None:
            images = images.to(device=parameter.device)
        dtype = images.dtype
        device = images.device

        mean = self.mean.to(device=device, dtype=dtype)
        std = self.std.to(device=device, dtype=dtype)

        images = images / 255.0
        images = (images - mean) / std

        # reshape to (N, C, H, W)
        ori_shape = images.shape
        images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        out = self.pretrained.get_intermediate_layers(images)[
            0
        ]  # get the last layer features, shape (N, num_patches, D)
        out = out.reshape(ori_shape[:-3] + out.shape[1:])

        if out.dtype != images.dtype:
            out = out.to(dtype=images.dtype)

        return out


class ImageGoalEncoder(nn.Module):
    """
    This encoder encodes goal images into vision tokens using a DINOv2 encoder and a Q-Former projector.
    """

    def __init__(
        self,
        encoder: str = "vits",
        num_tokens: int = 32,
        emb_dim: int = 2048,
        q_former_layers: int = 2,
        q_former_heads: int = 32,
        dropout: float = 0.2,
    ):
        """
        Initialize the ImageGoalEncoder.

        Args:
        - encoder: The encoder type to use (e.g., 'vits').
        - num_tokens: The number of tokens to generate.
        - emb_dim: The embedding dimension.
        """
        super().__init__()
        self.dinov2 = DinoV2Encoder(encoder=encoder)
        self.projector = QFormerProjector(
            d_model=emb_dim,
            num_queries=num_tokens,
            num_heads=q_former_heads,
            num_layers=q_former_layers,
            dropout=dropout,
            input_dim=self.dinov2.emb_dim,
            output_dim=emb_dim,
        )

    def forward(
        self,
        images: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Embed a batch of goal images.

        Args:
        - images: A batch of goal images to be processed, with the shape of (..., T, C, H, W)
          these images are sampled from a trajectory, T is the number of goal images.
          T >= 1.
        - mask: An optional boolean mask with the shape of (..., T).
                True indicates a valid image, and False indicates a padded image (to be ignored).
                If None, all images are considered valid.

        Returns:
        - The embedded goal image tokens with the shape of (..., N, D), where N is the number of tokens and D is the token dimension.
        """
        dinov2_tokens = self.dinov2(images)  # (..., T, num_patches, D)

        key_padding_mask = None
        if mask is not None:
            # mask is (..., T), True for valid
            # We need key_padding_mask for QFormer: (..., L), True for padding (ignore)

            # Expand mask to patches: (..., T, 1) -> (..., T, num_patches)
            num_patches = dinov2_tokens.shape[-2]
            mask_expanded = mask.unsqueeze(-1).expand(*mask.shape, num_patches)

            # Flatten: (..., T * num_patches)
            mask_flat = mask_expanded.flatten(-2, -1)

            # Invert for key_padding_mask (True means ignore)
            key_padding_mask = ~mask_flat

        dinov2_tokens = dinov2_tokens.flatten(-3, -2)  # (..., T * num_patches, D)
        goal_tokens = self.projector(dinov2_tokens, key_padding_mask=key_padding_mask)  # (..., N, D)
        return goal_tokens


def grid_pooling(vision_tokens: torch.Tensor, H: int, W: int, kernel_size: int, stride: int):
    """
    Pool vision tokens arranged in a grid back to a smaller grid.

    Args:
    - vision_tokens: Tensor with shape (..., L, D), where L = H * W
    - H: Height of the original grid
    - W: Width of the original grid
    - kernel_size: Pooling kernel size
    - stride: Pooling stride

    Returns:
    - pooled_tokens: Tensor with shape (..., L_new, D), where L_new = H_new * W_new
    """
    *batch_dims, L, D = vision_tokens.shape
    assert L == H * W, "L must be equal to H * W"

    B = np.prod(batch_dims).item() if len(batch_dims) > 0 else 1
    # Reshape to (B, H, W, D) and permute to (B, D, H, W)
    vision_tokens = vision_tokens.reshape(B, H, W, D).permute(0, 3, 1, 2)  # (B, D, H, W)

    x = vision_tokens
    # (B, D, H, W) -> (B, D, H_new, W_new)
    x_pooled = F.avg_pool2d(x, kernel_size=kernel_size, stride=stride, ceil_mode=True, count_include_pad=False)

    # (B, D, H_new, W_new) -> (B, H_new * W_new, D)
    pooled_tokens = x_pooled.permute(0, 2, 3, 1).reshape(B, -1, D)

    # back to (..., L_new, D)
    pooled_tokens = pooled_tokens.reshape(batch_dims + list(pooled_tokens.shape[1:]))
    pooled_tokens = pooled_tokens.contiguous()

    return pooled_tokens

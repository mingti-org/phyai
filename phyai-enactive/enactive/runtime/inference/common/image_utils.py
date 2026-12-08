from __future__ import annotations

import numpy as np
import torch
import torchvision.transforms.functional as TF


def to_pil_safe(image_like):
    if isinstance(image_like, np.ndarray):
        t = torch.from_numpy(image_like)
        if t.ndim == 3 and t.shape[-1] in (1, 3, 4):
            t = t.permute(2, 0, 1)
    elif isinstance(image_like, torch.Tensor):
        t = image_like.detach().cpu()
        if t.ndim == 3 and t.shape[-1] in (1, 3, 4):
            t = t.permute(2, 0, 1)
    else:
        raise TypeError(f"Unsupported image type: {type(image_like)}")

    if torch.is_floating_point(t):
        t = t.float()
        t_min = float(t.min().item())
        t_max = float(t.max().item())
        if t_max > 1.0 or t_min < 0.0:
            t = (t / 255.0).clamp(0.0, 1.0)
        else:
            t = t.clamp(0.0, 1.0)
    else:
        t = t.clamp(0, 255).to(torch.uint8)

    return TF.to_pil_image(t)

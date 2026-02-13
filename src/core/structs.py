"""Unified data containers used across model adapters and IO writers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class ModelOutputContainer:
    """Container that normalizes heterogeneous model outputs.

    Attributes:
        image_name: Input image file name without parent path.
        original_shape: Original image shape as ``(height, width)``.
        depth: Depth map tensor shaped ``[H, W]``.
        confidence: Confidence map tensor shaped ``[H, W]``.
        points_3d: 3D points tensor shaped ``[N, 3]`` or ``[H, W, 3]``.
        rays: Ray direction tensor shaped ``[H, W, 3]``.
        pose: Camera extrinsic matrix shaped ``[4, 4]``.
        intrinsics: Camera intrinsic matrix shaped ``[3, 3]``.
        input_rgb: Input RGB tensor for visualization/export.
    """

    image_name: str
    original_shape: tuple[int, int]
    depth: Optional[torch.Tensor] = None
    confidence: Optional[torch.Tensor] = None
    points_3d: Optional[torch.Tensor] = None
    rays: Optional[torch.Tensor] = None
    pose: Optional[torch.Tensor] = None
    intrinsics: Optional[torch.Tensor] = None
    input_rgb: Optional[torch.Tensor] = None

    def to_cpu(self) -> "ModelOutputContainer":
        """Move all tensor attributes to CPU in-place and return self."""
        for attr_name in (
            "depth",
            "confidence",
            "points_3d",
            "rays",
            "pose",
            "intrinsics",
            "input_rgb",
        ):
            value = getattr(self, attr_name)
            if value is not None:
                setattr(self, attr_name, value.detach().cpu())
        return self

"""Adapter implementation for VGGT model."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
import logging
from pathlib import Path
import sys
from typing import Any

import torch

from src.core.structs import ModelOutputContainer
from src.models.base import BaseAdapter


CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent.parent
LIB_PATH = PROJECT_ROOT / "third_party" / "vggt-main"

if str(LIB_PATH) not in sys.path:
    sys.path.append(str(LIB_PATH))


LOGGER = logging.getLogger(__name__)


class VGGTAdapter(BaseAdapter):
    """Adapter for VGGT.

    Expected input shape:
        ``[B, T, C, H, W]`` where ``T`` is usually 1 or 2.

    Raw output fields:
        - intrinsics: ``[B, T, 3, 3]``
        - extrinsics: ``[B, T, 4, 4]``
        - depth: ``[B, T, H, W]``
        - points: ``[B, N, 3]``
    """

    name = "vggt"
    supported_targets = (
        "depth_map",
        "point_cloud_ply",
        "camera_pose",
        "intrinsics",
    )

    def __init__(self, weights_path: str, device: str) -> None:
        """Initialize adapter state."""
        super().__init__(weights_path=weights_path, device=device)
        self.model: Any | None = None
        self.runtime_device = self._resolve_runtime_device(device)
        self._pose_to_extri_intri = None

    @staticmethod
    def _resolve_runtime_device(device: str) -> torch.device:
        """Resolve requested runtime device with CUDA fallback to CPU."""
        if device.startswith("cuda") and not torch.cuda.is_available():
            LOGGER.warning("CUDA is unavailable. Falling back to CPU for VGGT.")
            return torch.device("cpu")
        return torch.device(device)

    @staticmethod
    def _looks_like_local_path(path: str) -> bool:
        """Check whether a string likely represents a local path."""
        path_obj = Path(path)
        return (
            path_obj.suffix in {".pt", ".pth", ".bin", ".safetensors"}
            or "/" in path
            or "\\" in path
            or path.startswith(".")
        )

    def _load_state_dict(self, checkpoint_path: Path) -> dict[str, torch.Tensor]:
        """Load state-dict from torch or safetensors checkpoint."""
        if checkpoint_path.suffix == ".safetensors":
            try:
                from safetensors.torch import load_file  # type: ignore
            except ImportError as exc:
                raise ImportError(
                    "Loading .safetensors requires package 'safetensors'."
                ) from exc
            return load_file(str(checkpoint_path))

        loaded = torch.load(
            checkpoint_path,
            map_location=self.runtime_device,
            weights_only=False,
        )
        if isinstance(loaded, dict) and "state_dict" in loaded:
            candidate = loaded["state_dict"]
            if isinstance(candidate, dict):
                loaded = candidate
        if not isinstance(loaded, dict):
            raise TypeError(
                f"Unsupported VGGT checkpoint type: {type(loaded)!r}."
            )
        return loaded

    @staticmethod
    def _prepare_input(image_tensor: torch.Tensor) -> torch.Tensor:
        """Normalize input tensor shape to ``[B, T, C, H, W]``."""
        if image_tensor.ndim == 3:
            return image_tensor.unsqueeze(0).unsqueeze(0)
        if image_tensor.ndim == 4:
            return image_tensor.unsqueeze(1)
        if image_tensor.ndim == 5:
            return image_tensor
        raise ValueError(
            "VGGT input must have shape [C,H,W], [B,C,H,W], or [B,T,C,H,W]."
        )

    @staticmethod
    def _resolve_name_and_shape(
        meta_info: Mapping[str, Any],
        image_tensor: torch.Tensor,
    ) -> tuple[str, tuple[int, int]]:
        """Resolve image name and original shape from metadata."""
        image_name = str(
            meta_info.get("name")
            or meta_info.get("image_name")
            or meta_info.get("file_name")
            or "unknown"
        )
        original_shape = meta_info.get("shape") or meta_info.get("original_shape")
        if original_shape is None:
            original_shape = (int(image_tensor.shape[-2]), int(image_tensor.shape[-1]))
        if len(original_shape) < 2:
            raise ValueError("meta_info shape/original_shape must contain at least 2 dims.")
        return image_name, (int(original_shape[0]), int(original_shape[1]))

    @staticmethod
    def _resolve_indices(
        meta_info: Mapping[str, Any],
        batch_size: int,
        view_size: int,
    ) -> tuple[int, int]:
        """Resolve batch/view index with safe clamping."""
        batch_index = int(meta_info.get("batch_index", 0))
        view_index = int(meta_info.get("view_index", meta_info.get("frame_index", 0)))
        batch_index = min(max(batch_index, 0), batch_size - 1)
        view_index = min(max(view_index, 0), view_size - 1)
        return batch_index, view_index

    def load_model(self) -> None:
        """Load VGGT model from local checkpoint or HF repository."""
        if not LIB_PATH.exists():
            raise FileNotFoundError(
                f"VGGT library path does not exist: {LIB_PATH}"
            )

        try:
            from vggt.models.vggt import VGGT
            from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        except ImportError as exc:
            raise ImportError(
                f"Failed to import VGGT modules from {LIB_PATH}."
            ) from exc

        checkpoint_path = Path(self.weights_path).expanduser()
        if checkpoint_path.is_file():
            model = VGGT()
            state_dict = self._load_state_dict(checkpoint_path)
            model.load_state_dict(state_dict, strict=False)
        else:
            if self.weights_path and self._looks_like_local_path(self.weights_path):
                raise FileNotFoundError(
                    f"VGGT checkpoint file not found: {checkpoint_path}"
                )
            repo_id = self.weights_path or "facebook/VGGT-1B"
            model = VGGT.from_pretrained(repo_id)

        self.model = model.to(self.runtime_device).eval()
        self._pose_to_extri_intri = pose_encoding_to_extri_intri

    def forward(
        self,
        image_tensor: torch.Tensor,
        meta_info: Mapping[str, Any],
    ) -> ModelOutputContainer:
        """Run VGGT inference and convert outputs to unified container."""
        if self.model is None or self._pose_to_extri_intri is None:
            raise RuntimeError("VGGT model is not loaded. Call load_model() first.")

        image_name, original_shape = self._resolve_name_and_shape(meta_info, image_tensor)
        inputs = self._prepare_input(image_tensor).to(self.runtime_device)

        autocast_ctx = nullcontext()
        if self.runtime_device.type == "cuda":
            major_cap = torch.cuda.get_device_capability(self.runtime_device)[0]
            autocast_dtype = torch.bfloat16 if major_cap >= 8 else torch.float16
            autocast_ctx = torch.amp.autocast("cuda", dtype=autocast_dtype)

        with torch.no_grad():
            with autocast_ctx:
                outputs = self.model(inputs)

        if "pose_enc" in outputs:
            extrinsics, intrinsics = self._pose_to_extri_intri(
                outputs["pose_enc"], inputs.shape[-2:]
            )
        else:
            extrinsics = outputs.get("extrinsic")
            intrinsics = outputs.get("intrinsic")

        batch_size, view_size = int(inputs.shape[0]), int(inputs.shape[1])
        batch_index, view_index = self._resolve_indices(meta_info, batch_size, view_size)

        depth = outputs.get("depth")
        depth_map: torch.Tensor | None = None
        if depth is not None:
            depth_map = depth[batch_index, view_index]
            if depth_map.ndim == 3 and depth_map.shape[-1] == 1:
                depth_map = depth_map[..., 0]

        depth_conf = outputs.get("depth_conf")
        confidence: torch.Tensor | None = None
        if depth_conf is not None:
            confidence = depth_conf[batch_index, view_index]

        points_3d = outputs.get("world_points")
        point_map: torch.Tensor | None = None
        if points_3d is not None:
            point_map = points_3d[batch_index, view_index]

        pose: torch.Tensor | None = None
        if extrinsics is not None:
            pose = extrinsics[batch_index, view_index]

        intrinsic: torch.Tensor | None = None
        if intrinsics is not None:
            intrinsic = intrinsics[batch_index, view_index]

        return ModelOutputContainer(
            image_name=image_name,
            original_shape=original_shape,
            depth=depth_map,
            confidence=confidence,
            points_3d=point_map,
            rays=None,
            pose=pose,
            intrinsics=intrinsic,
            input_rgb=image_tensor,
        )

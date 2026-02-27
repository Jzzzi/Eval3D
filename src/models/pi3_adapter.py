"""Adapter implementation for Pi3 model."""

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
LIB_PATH = PROJECT_ROOT / "third_party" / "Pi3-main"

if str(LIB_PATH) not in sys.path:
    sys.path.append(str(LIB_PATH))


LOGGER = logging.getLogger(__name__)


class Pi3Adapter(BaseAdapter):
    """Adapter for Pi3.

    Expected input shape:
        ``[B, N, C, H, W]`` where inputs are treated as an unordered set.

    Raw output fields:
        - poses: ``[B, N, 4, 4]`` (affine-invariant)
        - local_points: ``[B, N, H, W, 3]`` (scale-invariant)
    """

    name = "pi3"
    supported_targets = (
        "depth_map",
        "point_cloud_ply",
        "camera_pose",
    )

    def __init__(self, weights_path: str, device: str) -> None:
        """Initialize adapter state."""
        super().__init__(weights_path=weights_path, device=device)
        self.model: Any | None = None
        self.runtime_device = self._resolve_runtime_device(device)

    @staticmethod
    def _resolve_runtime_device(device: str) -> torch.device:
        """Resolve requested runtime device with CUDA fallback to CPU."""
        if device.startswith("cuda") and not torch.cuda.is_available():
            LOGGER.warning("CUDA is unavailable. Falling back to CPU for Pi3.")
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
                f"Unsupported Pi3 checkpoint type: {type(loaded)!r}."
            )
        return loaded

    @staticmethod
    def _prepare_input(image_tensor: torch.Tensor) -> torch.Tensor:
        """Normalize input tensor shape to ``[B, N, C, H, W]``."""
        if image_tensor.ndim == 3:
            return image_tensor.unsqueeze(0).unsqueeze(0)
        if image_tensor.ndim == 4:
            return image_tensor.unsqueeze(1)
        if image_tensor.ndim == 5:
            return image_tensor
        raise ValueError(
            "Pi3 input must have shape [C,H,W], [B,C,H,W], or [B,N,C,H,W]."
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

    @staticmethod
    def _depth_from_points_and_pose(
        points_3d: torch.Tensor | None,
        pose: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Derive depth map from world-space points and camera pose.

        Pi3 camera poses are camera-to-world transforms. Depth is recovered by
        transforming world points into camera coordinates and taking z.
        """
        if points_3d is None or pose is None:
            return None
        if points_3d.ndim != 3 or points_3d.shape[-1] != 3:
            return None
        if tuple(pose.shape) != (4, 4):
            return None

        points = points_3d.to(dtype=torch.float32)
        pose_c2w = pose.to(dtype=torch.float32)
        try:
            world_to_camera = torch.linalg.inv(pose_c2w)
        except RuntimeError:
            return None

        ones = torch.ones_like(points[..., :1])
        points_h = torch.cat((points, ones), dim=-1)
        points_cam = torch.einsum("ij,hwj->hwi", world_to_camera, points_h)[..., :3]
        return points_cam[..., 2]

    @staticmethod
    def _build_pi3_model_from_state_dict(
        state_dict: dict[str, torch.Tensor],
        runtime_device: torch.device,
    ) -> Any:
        """Build Pi3X/Pi3 model instance from local checkpoint."""
        from pi3.models.pi3 import Pi3
        from pi3.models.pi3x import Pi3X

        for model_cls in (Pi3, Pi3X):
            model = model_cls()
            try:
                model.load_state_dict(state_dict, strict=True)
                model = model.to(runtime_device).eval()
                return model
            except RuntimeError:
                continue
        raise ValueError("State dict does not match Pi3 or Pi3X model architecture.")

    def load_model(self) -> None:
        """Load Pi3 model from local checkpoint or HF repository."""
        if not LIB_PATH.exists():
            raise FileNotFoundError(
                f"Pi3 library path does not exist: {LIB_PATH}"
            )

        try:
            from pi3.models.pi3 import Pi3
            from pi3.models.pi3x import Pi3X
        except ImportError as exc:
            raise ImportError(
                f"Failed to import Pi3 modules from {LIB_PATH}."
            ) from exc

        checkpoint_path = Path(self.weights_path).expanduser()
        if checkpoint_path.is_file():
            state_dict = self._load_state_dict(checkpoint_path)

            model = self._build_pi3_model_from_state_dict(
                state_dict=state_dict,
                runtime_device=self.runtime_device,
            )
        else:
            repo_id = self.weights_path or "yyfz233/Pi3X"
            try:
                model = Pi3X.from_pretrained(repo_id)
            except Exception:
                fallback_repo_id = self.weights_path or "yyfz233/Pi3"
                model = Pi3.from_pretrained(fallback_repo_id)

            model = model.to(self.runtime_device).eval()

        self.model = model

    def forward(
        self,
        image_tensor: torch.Tensor,
        meta_info: Mapping[str, Any],
    ) -> ModelOutputContainer:
        """Run Pi3 inference and convert outputs to unified container."""
        if self.model is None:
            raise RuntimeError("Pi3 model is not loaded. Call load_model() first.")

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

        batch_size, view_size = int(inputs.shape[0]), int(inputs.shape[1])
        batch_index, view_index = self._resolve_indices(meta_info, batch_size, view_size)

        points = outputs.get("points")
        local_points = outputs.get("local_points")
        conf = outputs.get("conf")
        poses = outputs.get("camera_poses")

        world_points_3d: torch.Tensor | None = None
        points_3d: torch.Tensor | None = None
        if points is not None:
            world_points_3d = points[batch_index, view_index]
            points_3d = world_points_3d
        elif local_points is not None:
            points_3d = local_points[batch_index, view_index]

        confidence: torch.Tensor | None = None
        if conf is not None:
            confidence = conf[batch_index, view_index]
            if confidence.ndim == 3 and confidence.shape[-1] == 1:
                confidence = confidence[..., 0]

        pose: torch.Tensor | None = None
        if poses is not None:
            pose = poses[batch_index, view_index]

        depth_map = local_points[batch_index, view_index, ..., 2]
        if depth_map is None and world_points_3d is not None:
            depth_map = self._depth_from_points_and_pose(
                points_3d=world_points_3d,
                pose=pose,
            )


        return ModelOutputContainer(
            image_name=image_name,
            original_shape=original_shape,
            depth=depth_map,
            confidence=confidence,
            points_3d=points_3d,
            rays=None,
            pose=pose,
            intrinsics=None,
            input_rgb=image_tensor,
        )

"""Adapter implementation for DA3 model."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
import logging
from pathlib import Path
import sys
from typing import Any

import torch
import torch.nn.functional as F

from src.core.structs import ModelOutputContainer
from src.models.base import BaseAdapter


CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent.parent
LIB_PATH = PROJECT_ROOT / "third_party" / "Depth-Anything-3-main" / "src"

if str(LIB_PATH) not in sys.path:
    sys.path.append(str(LIB_PATH))


LOGGER = logging.getLogger(__name__)

DA3_PRETRAINED_ALIAS = {
    "da3-small": "depth-anything/DA3-SMALL",
    "da3-base": "depth-anything/DA3-BASE",
    "da3-large": "depth-anything/DA3-LARGE",
    "da3-large-1.1": "depth-anything/DA3-LARGE-1.1",
    "da3-giant": "depth-anything/DA3-GIANT",
    "da3-giant-1.1": "depth-anything/DA3-GIANT-1.1",
    "da3nested-giant-large": "depth-anything/DA3NESTED-GIANT-LARGE",
    "da3nested-giant-large-1.1": "depth-anything/DA3NESTED-GIANT-LARGE-1.1",
}


class DA3Adapter(BaseAdapter):
    """Adapter for DA3.

    Expected input shape:
        ``[B, C, H, W]``.

    Raw output fields:
        - depth: ``[B, H, W]``
        - ray_map: ``[B, H, W, 3]``

    Notes:
        DA3 does not directly output pose. Point cloud should be computed as
        ``depth * ray``.
    """

    name = "da3"
    supported_targets = (
        "depth_map",
        "point_cloud_ply",
        "ray_map",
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
            LOGGER.warning("CUDA is unavailable. Falling back to CPU for DA3.")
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
                f"Unsupported DA3 checkpoint type: {type(loaded)!r}."
            )
        return loaded

    @staticmethod
    def _prepare_input(image_tensor: torch.Tensor) -> torch.Tensor:
        """Normalize input tensor shape to ``[B, C, H, W]``."""
        if image_tensor.ndim == 3:
            return image_tensor.unsqueeze(0)
        if image_tensor.ndim == 4:
            return image_tensor
        if image_tensor.ndim == 5:
            return image_tensor[:, 0]
        raise ValueError(
            "DA3 input must have shape [C,H,W], [B,C,H,W], or [B,N,C,H,W]."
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
    def _convert_general_state_dict_if_needed(
        state_dict: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Convert DA3 checkpoint format if legacy keys are detected."""
        if not state_dict:
            return state_dict
        any_key = next(iter(state_dict.keys()))
        if any_key.startswith("model.") or any_key.startswith("da3.") or any_key.startswith("da3_metric."):
            return state_dict

        try:
            from depth_anything_3.utils.model_loading import convert_general_state_dict
        except Exception:
            return state_dict
        return convert_general_state_dict(state_dict)

    @staticmethod
    def _infer_model_name_from_weights(weights_path: str) -> str:
        """Infer DA3 model name from checkpoint path string."""
        lower = weights_path.lower()
        for alias in DA3_PRETRAINED_ALIAS:
            if alias in lower:
                return alias
        return "da3-large"

    @staticmethod
    def _extract_depth(
        output: Mapping[str, Any],
        batch_index: int,
        view_index: int,
    ) -> torch.Tensor | None:
        """Extract depth map tensor in shape ``[H, W]``."""
        depth = output.get("depth")
        if depth is None:
            return None
        if depth.ndim == 5 and depth.shape[-1] == 1:
            return depth[batch_index, view_index, :, :, 0]
        if depth.ndim == 5 and depth.shape[2] == 1:
            return depth[batch_index, view_index, 0, :, :]
        if depth.ndim == 4:
            return depth[batch_index, view_index]
        if depth.ndim == 3:
            return depth[batch_index]
        if depth.ndim == 2:
            return depth
        raise ValueError(f"Unsupported DA3 depth shape: {tuple(depth.shape)}")

    @staticmethod
    def _extract_confidence(
        output: Mapping[str, Any],
        batch_index: int,
        view_index: int,
    ) -> torch.Tensor | None:
        """Extract confidence map tensor in shape ``[H, W]``."""
        conf = output.get("depth_conf")
        if conf is None:
            return None
        if conf.ndim == 5 and conf.shape[-1] == 1:
            return conf[batch_index, view_index, :, :, 0]
        if conf.ndim == 4:
            return conf[batch_index, view_index]
        if conf.ndim == 3:
            return conf[batch_index]
        if conf.ndim == 2:
            return conf
        raise ValueError(f"Unsupported DA3 confidence shape: {tuple(conf.shape)}")

    @staticmethod
    def _extract_intrinsics(
        output: Mapping[str, Any],
        batch_index: int,
        view_index: int,
    ) -> torch.Tensor | None:
        """Extract intrinsics tensor in shape ``[3, 3]``."""
        intrinsics = output.get("intrinsics")
        if intrinsics is None:
            return None
        if intrinsics.ndim == 4:
            return intrinsics[batch_index, view_index]
        if intrinsics.ndim == 3:
            if batch_index > 0 and intrinsics.shape[0] > batch_index:
                return intrinsics[batch_index]
            if intrinsics.shape[0] > view_index:
                return intrinsics[view_index]
            if intrinsics.shape[0] > batch_index:
                return intrinsics[batch_index]
            return intrinsics[0]
        if intrinsics.ndim == 2:
            return intrinsics
        raise ValueError(f"Unsupported DA3 intrinsics shape: {tuple(intrinsics.shape)}")

    @staticmethod
    def _extract_rays(
        output: Mapping[str, Any],
        batch_index: int,
        view_index: int,
    ) -> torch.Tensor | None:
        """Extract ray map tensor in shape ``[H, W, 3]`` when available."""
        rays = output.get("ray")
        if rays is None:
            rays = output.get("rays")
        if rays is None:
            return None
        if rays.ndim == 5:
            return rays[batch_index, view_index]
        if rays.ndim == 4:
            if batch_index > 0 and rays.shape[0] > batch_index:
                return rays[batch_index]
            if rays.shape[0] > view_index:
                return rays[view_index]
            return rays[0]
        if rays.ndim == 3:
            return rays
        raise ValueError(f"Unsupported DA3 ray shape: {tuple(rays.shape)}")

    @staticmethod
    def _build_camera_rays(
        height: int,
        width: int,
        intrinsics: torch.Tensor | None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Build normalized camera-space rays from intrinsics."""
        if intrinsics is None:
            intrinsics = torch.tensor(
                [
                    [max(width, height), 0.0, (width - 1) * 0.5],
                    [0.0, max(width, height), (height - 1) * 0.5],
                    [0.0, 0.0, 1.0],
                ],
                device=device,
                dtype=dtype,
            )
        else:
            intrinsics = intrinsics.to(device=device, dtype=dtype)

        fy = torch.clamp(intrinsics[1, 1], min=1e-6)
        fx = torch.clamp(intrinsics[0, 0], min=1e-6)
        cx = intrinsics[0, 2]
        cy = intrinsics[1, 2]

        v_coords, u_coords = torch.meshgrid(
            torch.arange(height, device=device, dtype=dtype),
            torch.arange(width, device=device, dtype=dtype),
            indexing="ij",
        )
        x = (u_coords - cx) / fx
        y = (v_coords - cy) / fy
        z = torch.ones_like(x)
        rays = torch.stack((x, y, z), dim=-1)
        return F.normalize(rays, p=2, dim=-1, eps=1e-8)

    def load_model(self) -> None:
        """Load DA3 model from local checkpoint, local directory, or HF repo."""
        if not LIB_PATH.exists():
            raise FileNotFoundError(
                f"DA3 library path does not exist: {LIB_PATH}"
            )

        try:
            from depth_anything_3.api import DepthAnything3
        except ImportError as exc:
            raise ImportError(
                f"Failed to import DA3 modules from {LIB_PATH}."
            ) from exc

        checkpoint_path = Path(self.weights_path).expanduser()
        if checkpoint_path.is_dir():
            model = DepthAnything3.from_pretrained(str(checkpoint_path))
        elif checkpoint_path.is_file():
            model_name = self._infer_model_name_from_weights(str(checkpoint_path))
            model = DepthAnything3(model_name=model_name)
            state_dict = self._load_state_dict(checkpoint_path)
            state_dict = self._convert_general_state_dict_if_needed(state_dict)
            model.load_state_dict(state_dict, strict=False)
        else:
            if self.weights_path and self._looks_like_local_path(self.weights_path):
                raise FileNotFoundError(
                    f"DA3 checkpoint path not found: {checkpoint_path}"
                )

            alias_key = self.weights_path.lower() if self.weights_path else "da3-large"
            repo_id = DA3_PRETRAINED_ALIAS.get(alias_key, self.weights_path)
            if not repo_id:
                repo_id = DA3_PRETRAINED_ALIAS["da3-large"]
            model = DepthAnything3.from_pretrained(repo_id)

        self.model = model.to(self.runtime_device).eval()

    def forward(
        self,
        image_tensor: torch.Tensor,
        meta_info: Mapping[str, Any],
    ) -> ModelOutputContainer:
        """Run DA3 inference and convert outputs to unified container."""
        if self.model is None:
            raise RuntimeError("DA3 model is not loaded. Call load_model() first.")

        image_name, original_shape = self._resolve_name_and_shape(meta_info, image_tensor)
        inputs = self._prepare_input(image_tensor).to(self.runtime_device)
        model_input = inputs.unsqueeze(1)

        autocast_ctx = nullcontext()
        if self.runtime_device.type == "cuda":
            major_cap = torch.cuda.get_device_capability(self.runtime_device)[0]
            autocast_dtype = torch.bfloat16 if major_cap >= 8 else torch.float16
            autocast_ctx = torch.amp.autocast("cuda", dtype=autocast_dtype)

        with torch.no_grad():
            with autocast_ctx:
                output = self.model(
                    model_input,
                    export_feat_layers=[],
                )

        batch_size, view_size = int(model_input.shape[0]), int(model_input.shape[1])
        batch_index, view_index = self._resolve_indices(meta_info, batch_size, view_size)

        depth = self._extract_depth(output, batch_index=batch_index, view_index=view_index)
        if depth is None:
            raise ValueError("DA3 output does not contain 'depth'.")
        depth = depth.to(device=self.runtime_device)

        confidence = self._extract_confidence(
            output,
            batch_index=batch_index,
            view_index=view_index,
        )
        if confidence is not None:
            confidence = confidence.to(device=self.runtime_device)

        intrinsics = self._extract_intrinsics(
            output,
            batch_index=batch_index,
            view_index=view_index,
        )
        if intrinsics is not None:
            intrinsics = intrinsics.to(device=self.runtime_device)

        rays = self._extract_rays(output, batch_index=batch_index, view_index=view_index)
        if rays is None:
            rays = self._build_camera_rays(
                height=int(depth.shape[-2]),
                width=int(depth.shape[-1]),
                intrinsics=intrinsics,
                device=self.runtime_device,
                dtype=depth.dtype,
            )
        else:
            rays = rays.to(device=self.runtime_device, dtype=depth.dtype)

        points_3d = depth.unsqueeze(-1) * rays

        return ModelOutputContainer(
            image_name=image_name,
            original_shape=original_shape,
            depth=depth,
            confidence=confidence,
            points_3d=points_3d,
            rays=rays,
            pose=None,
            intrinsics=intrinsics,
            input_rgb=image_tensor,
        )

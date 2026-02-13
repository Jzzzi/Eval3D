"""Output writer with list-driven saving behavior."""

from __future__ import annotations

import logging
from pathlib import Path
from collections.abc import Sequence
import re
from typing import Final

import numpy as np
from PIL import Image
import torch

from src.core.structs import ModelOutputContainer


LOGGER = logging.getLogger(__name__)
PNG_U16_MAX: Final[int] = 65535


class ResultWriter:
    """Persist model outputs based on configured target list."""

    def __init__(self, output_dir: str, target_list: Sequence[str]) -> None:
        """Initialize result writer.

        Args:
            output_dir: Root directory for exported files.
            target_list: Output targets requested by config.
        """
        self.output_dir = Path(output_dir)
        self.target_list = list(target_list)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._target_dirs: dict[str, Path] = {}

    def _get_target_dir(self, target: str) -> Path:
        """Get or create output sub-directory for one target."""
        if target not in self._target_dirs:
            target_dir = self.output_dir / target
            target_dir.mkdir(parents=True, exist_ok=True)
            self._target_dirs[target] = target_dir
        return self._target_dirs[target]

    @staticmethod
    def _safe_stem(image_name: str) -> str:
        """Build a filesystem-safe stem from an input image name."""
        stem = Path(image_name).stem.strip()
        if not stem:
            stem = "sample"
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem)
        return stem

    @staticmethod
    def _to_numpy(tensor: torch.Tensor) -> np.ndarray:
        """Convert tensor to detached float32 numpy array."""
        return tensor.detach().cpu().float().numpy()

    @staticmethod
    def _iter_points(points_3d: np.ndarray) -> np.ndarray:
        """Flatten point map to ``[N, 3]`` and filter invalid rows."""
        if points_3d.ndim == 3 and points_3d.shape[-1] == 3:
            points_flat = points_3d.reshape(-1, 3)
        elif points_3d.ndim == 2 and points_3d.shape[-1] == 3:
            points_flat = points_3d
        else:
            raise ValueError(
                "Point cloud must have shape [H, W, 3] or [N, 3], "
                f"got {tuple(points_3d.shape)}."
            )

        valid_mask = np.isfinite(points_flat).all(axis=1)
        return points_flat[valid_mask]

    def save(self, container: ModelOutputContainer) -> None:
        """Persist outputs for one sample according to target list.

        Args:
            container: Unified output container produced by adapters.
        """
        name = container.image_name
        container.to_cpu()

        for target in self.target_list:
            if target == "depth_map":
                if container.depth is not None:
                    self._save_depth(container.depth, name)
                else:
                    LOGGER.warning("Image %s: Model did not produce depth.", name)

            elif target == "point_cloud_ply":
                if container.points_3d is not None:
                    self._save_ply(container.points_3d, name)
                else:
                    LOGGER.warning("Image %s: No 3D points available for PLY.", name)

            elif target == "camera_pose":
                if container.pose is not None:
                    self._save_pose(container.pose, name)
                else:
                    LOGGER.warning("Image %s: Model did not produce camera pose.", name)

            elif target == "ray_map":
                if container.rays is not None:
                    self._save_ray_map(container.rays, name)
                else:
                    LOGGER.warning("Image %s: Model did not produce ray map.", name)

            elif target == "intrinsics":
                if container.intrinsics is not None:
                    self._save_intrinsics(container.intrinsics, name)
                else:
                    LOGGER.warning("Image %s: Model did not produce intrinsics.", name)

            else:
                LOGGER.warning("Image %s: Unknown output target '%s'.", name, target)

    def _save_depth(self, depth: torch.Tensor, image_name: str) -> None:
        """Save depth map as 16-bit PNG and raw float32 NPY."""
        depth_np = self._to_numpy(depth)
        if depth_np.ndim == 3 and depth_np.shape[-1] == 1:
            depth_np = depth_np[..., 0]
        if depth_np.ndim != 2:
            raise ValueError(
                f"Depth map must be 2D [H, W], got shape {tuple(depth_np.shape)}."
            )

        safe_name = self._safe_stem(image_name)
        target_dir = self._get_target_dir("depth_map")

        npy_path = target_dir / f"{safe_name}.npy"
        np.save(npy_path, depth_np.astype(np.float32))

        finite_mask = np.isfinite(depth_np)
        if np.any(finite_mask):
            valid_values = depth_np[finite_mask]
            d_min = float(np.percentile(valid_values, 1.0))
            d_max = float(np.percentile(valid_values, 99.0))
            if d_max <= d_min:
                d_max = d_min + 1e-6
            depth_norm = np.clip((depth_np - d_min) / (d_max - d_min), 0.0, 1.0)
            depth_png = (depth_norm * PNG_U16_MAX).astype(np.uint16)
        else:
            depth_png = np.zeros_like(depth_np, dtype=np.uint16)

        png_path = target_dir / f"{safe_name}.png"
        Image.fromarray(depth_png, mode="I;16").save(png_path)

    def _save_ply(self, points_3d: torch.Tensor, image_name: str) -> None:
        """Save point cloud in ASCII PLY format."""
        safe_name = self._safe_stem(image_name)
        target_dir = self._get_target_dir("point_cloud_ply")
        ply_path = target_dir / f"{safe_name}.ply"

        points_np = self._to_numpy(points_3d)
        points_flat = self._iter_points(points_np)

        with ply_path.open("w", encoding="utf-8") as file:
            file.write("ply\n")
            file.write("format ascii 1.0\n")
            file.write(f"element vertex {points_flat.shape[0]}\n")
            file.write("property float x\n")
            file.write("property float y\n")
            file.write("property float z\n")
            file.write("end_header\n")
            for point in points_flat:
                file.write(f"{point[0]} {point[1]} {point[2]}\n")

    def _save_pose(self, pose: torch.Tensor, image_name: str) -> None:
        """Save camera pose matrix to text file."""
        pose_np = self._to_numpy(pose)
        if pose_np.shape != (4, 4):
            raise ValueError(
                f"Camera pose must be [4, 4], got shape {tuple(pose_np.shape)}."
            )

        safe_name = self._safe_stem(image_name)
        target_dir = self._get_target_dir("camera_pose")
        pose_path = target_dir / f"{safe_name}.txt"
        np.savetxt(pose_path, pose_np, fmt="%.8f")

    def _save_ray_map(self, rays: torch.Tensor, image_name: str) -> None:
        """Save ray map to NPY and optionally EXR if backend is available."""
        rays_np = self._to_numpy(rays)
        safe_name = self._safe_stem(image_name)
        target_dir = self._get_target_dir("ray_map")

        npy_path = target_dir / f"{safe_name}.npy"
        np.save(npy_path, rays_np.astype(np.float32))

        if rays_np.ndim == 3 and rays_np.shape[-1] == 3:
            exr_path = target_dir / f"{safe_name}.exr"
            try:
                import imageio.v3 as iio  # type: ignore
                iio.imwrite(exr_path, rays_np.astype(np.float32))
            except Exception as exc:  # pragma: no cover
                LOGGER.warning(
                    "Ray EXR export failed for %s (%s). Saved .npy fallback.",
                    image_name,
                    exc,
                )
        else:
            LOGGER.warning(
                "Ray tensor for %s is not [H, W, 3], skip EXR export.",
                image_name,
            )

    def _save_intrinsics(self, intrinsics: torch.Tensor, image_name: str) -> None:
        """Save camera intrinsics matrix to text file."""
        intrinsics_np = self._to_numpy(intrinsics)
        if intrinsics_np.shape != (3, 3):
            raise ValueError(
                f"Intrinsics must be [3, 3], got shape {tuple(intrinsics_np.shape)}."
            )

        safe_name = self._safe_stem(image_name)
        target_dir = self._get_target_dir("intrinsics")
        intrinsics_path = target_dir / f"{safe_name}.txt"
        np.savetxt(intrinsics_path, intrinsics_np, fmt="%.8f")

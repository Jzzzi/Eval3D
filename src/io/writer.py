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

    def _get_sample_dir(self, image_name: str) -> Path:
        """Get or create output directory for one sample."""
        sample_dir = self.output_dir / self._safe_stem(image_name)
        sample_dir.mkdir(parents=True, exist_ok=True)
        return sample_dir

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
    def _resize_rgb(rgb: np.ndarray, target_height: int, target_width: int) -> np.ndarray:
        """Resize HWC RGB uint8 image to target size."""
        if rgb.shape[0] == target_height and rgb.shape[1] == target_width:
            return rgb

        resample_mode = (
            Image.Resampling.BILINEAR
            if hasattr(Image, "Resampling")
            else Image.BILINEAR
        )
        resized = Image.fromarray(rgb, mode="RGB").resize(
            (target_width, target_height),
            resample=resample_mode,
        )
        return np.asarray(resized, dtype=np.uint8)

    def _flatten_points_with_colors(
        self,
        points_3d: np.ndarray,
        input_rgb: np.ndarray | None,
        image_name: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Flatten points and align RGB colors to each point."""
        if points_3d.ndim == 3 and points_3d.shape[-1] == 3:
            height, width = int(points_3d.shape[0]), int(points_3d.shape[1])
            points_flat = points_3d.reshape(-1, 3)
            if input_rgb is None:
                colors_flat = np.full((points_flat.shape[0], 3), 255, dtype=np.uint8)
            else:
                rgb_resized = self._resize_rgb(input_rgb, target_height=height, target_width=width)
                colors_flat = rgb_resized.reshape(-1, 3)

        elif points_3d.ndim == 2 and points_3d.shape[-1] == 3:
            points_flat = points_3d
            num_points = points_flat.shape[0]
            if input_rgb is None:
                colors_flat = np.full((num_points, 3), 255, dtype=np.uint8)
            else:
                rgb_flat = input_rgb.reshape(-1, 3)
                if rgb_flat.shape[0] == num_points:
                    colors_flat = rgb_flat
                else:
                    LOGGER.warning(
                        "Image %s: Cannot align RGB (%d pixels) with point cloud (%d points). "
                        "Fallback to white colors.",
                        image_name,
                        rgb_flat.shape[0],
                        num_points,
                    )
                    colors_flat = np.full((num_points, 3), 255, dtype=np.uint8)

        else:
            raise ValueError(
                "Point cloud must have shape [H, W, 3] or [N, 3], "
                f"got {tuple(points_3d.shape)}."
            )

        valid_mask = np.isfinite(points_flat).all(axis=1)
        return points_flat[valid_mask], colors_flat[valid_mask]

    def save(self, container: ModelOutputContainer) -> None:
        """Persist outputs for one sample according to target list.

        Args:
            container: Unified output container produced by adapters.
        """
        name = container.image_name
        container.to_cpu()
        sample_dir = self._get_sample_dir(name)
        input_rgb_np: np.ndarray | None = None

        if container.input_rgb is not None:
            input_rgb_np = self._to_rgb_uint8(container.input_rgb)
            self._save_input_rgb(input_rgb_np, sample_dir)
        else:
            LOGGER.warning("Image %s: Input RGB is unavailable.", name)

        for target in self.target_list:
            if target == "depth_map":
                if container.depth is not None:
                    self._save_depth(container.depth, sample_dir)
                else:
                    LOGGER.warning("Image %s: Model did not produce depth.", name)

            elif target == "point_cloud_ply":
                if container.points_3d is not None:
                    self._save_ply(
                        container.points_3d,
                        sample_dir,
                        image_name=name,
                        input_rgb=input_rgb_np,
                    )
                else:
                    LOGGER.warning("Image %s: No 3D points available for PLY.", name)

            elif target == "camera_pose":
                if container.pose is not None:
                    self._save_pose(container.pose, sample_dir)
                else:
                    LOGGER.warning("Image %s: Model did not produce camera pose.", name)

            elif target == "ray_map":
                if container.rays is not None:
                    self._save_ray_map(container.rays, sample_dir, name)
                else:
                    LOGGER.warning("Image %s: Model did not produce ray map.", name)

            elif target == "intrinsics":
                if container.intrinsics is not None:
                    self._save_intrinsics(container.intrinsics, sample_dir)
                else:
                    LOGGER.warning("Image %s: Model did not produce intrinsics.", name)

            else:
                LOGGER.warning("Image %s: Unknown output target '%s'.", name, target)

    @staticmethod
    def _to_rgb_uint8(image: torch.Tensor) -> np.ndarray:
        """Convert an image tensor to HWC uint8 RGB image."""
        image_np = image.detach().cpu().float().numpy()

        if image_np.ndim == 5:
            image_np = image_np[0, 0]
        elif image_np.ndim == 4:
            image_np = image_np[0]

        if image_np.ndim == 2:
            image_np = image_np[..., None]
        elif image_np.ndim == 3 and image_np.shape[0] in {1, 3, 4}:
            image_np = np.transpose(image_np, (1, 2, 0))

        if image_np.ndim != 3:
            raise ValueError(
                f"Input RGB tensor must be image-like, got shape {tuple(image_np.shape)}."
            )

        if image_np.shape[-1] == 1:
            image_np = np.repeat(image_np, 3, axis=2)
        elif image_np.shape[-1] == 4:
            image_np = image_np[..., :3]
        elif image_np.shape[-1] != 3:
            raise ValueError(
                f"Input RGB tensor channel count must be 1/3/4, got {image_np.shape[-1]}."
            )

        image_np = np.nan_to_num(image_np, nan=0.0, posinf=255.0, neginf=0.0)
        vmin = float(np.min(image_np))
        vmax = float(np.max(image_np))

        if 0.0 <= vmin and vmax <= 1.0:
            image_01 = image_np
        elif 0.0 <= vmin and vmax <= 255.0:
            image_01 = image_np / 255.0
        else:
            imagenet_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            imagenet_std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            restored = image_np * imagenet_std + imagenet_mean
            if float(np.min(restored)) >= -0.25 and float(np.max(restored)) <= 1.25:
                image_01 = restored
            else:
                denom = max(vmax - vmin, 1e-6)
                image_01 = (image_np - vmin) / denom

        image_01 = np.clip(image_01, 0.0, 1.0)
        return (image_01 * 255.0).astype(np.uint8)

    def _save_input_rgb(self, input_rgb: np.ndarray, sample_dir: Path) -> None:
        """Save input RGB visualization for current sample."""
        input_rgb_path = sample_dir / "input_rgb.png"
        Image.fromarray(input_rgb, mode="RGB").save(input_rgb_path)

    def _save_depth(self, depth: torch.Tensor, sample_dir: Path) -> None:
        """Save depth map as 16-bit PNG and raw float32 NPY."""
        depth_np = self._to_numpy(depth)
        if depth_np.ndim == 3 and depth_np.shape[-1] == 1:
            depth_np = depth_np[..., 0]
        if depth_np.ndim != 2:
            raise ValueError(
                f"Depth map must be 2D [H, W], got shape {tuple(depth_np.shape)}."
            )

        npy_path = sample_dir / "depth_map.npy"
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

        png_path = sample_dir / "depth_map.png"
        Image.fromarray(depth_png, mode="I;16").save(png_path)

    def _save_ply(
        self,
        points_3d: torch.Tensor,
        sample_dir: Path,
        image_name: str,
        input_rgb: np.ndarray | None,
    ) -> None:
        """Save colored point cloud in ASCII PLY format."""
        ply_path = sample_dir / "point_cloud.ply"

        points_np = self._to_numpy(points_3d)
        points_flat, colors_flat = self._flatten_points_with_colors(
            points_np,
            input_rgb=input_rgb,
            image_name=image_name,
        )

        with ply_path.open("w", encoding="utf-8") as file:
            file.write("ply\n")
            file.write("format ascii 1.0\n")
            file.write(f"element vertex {points_flat.shape[0]}\n")
            file.write("property float x\n")
            file.write("property float y\n")
            file.write("property float z\n")
            file.write("property uchar red\n")
            file.write("property uchar green\n")
            file.write("property uchar blue\n")
            file.write("end_header\n")
            for point, color in zip(points_flat, colors_flat):
                file.write(
                    f"{point[0]} {point[1]} {point[2]} "
                    f"{int(color[0])} {int(color[1])} {int(color[2])}\n"
                )

    def _save_pose(self, pose: torch.Tensor, sample_dir: Path) -> None:
        """Save camera pose matrix to text file."""
        pose_np = self._to_numpy(pose)
        if pose_np.shape != (4, 4):
            raise ValueError(
                f"Camera pose must be [4, 4], got shape {tuple(pose_np.shape)}."
            )

        pose_path = sample_dir / "camera_pose.txt"
        np.savetxt(pose_path, pose_np, fmt="%.8f")

    def _save_ray_map(self, rays: torch.Tensor, sample_dir: Path, image_name: str) -> None:
        """Save ray map to NPY and optionally EXR if backend is available."""
        rays_np = self._to_numpy(rays)

        npy_path = sample_dir / "ray_map.npy"
        np.save(npy_path, rays_np.astype(np.float32))

        if rays_np.ndim == 3 and rays_np.shape[-1] == 3:
            exr_path = sample_dir / "ray_map.exr"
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

    def _save_intrinsics(self, intrinsics: torch.Tensor, sample_dir: Path) -> None:
        """Save camera intrinsics matrix to text file."""
        intrinsics_np = self._to_numpy(intrinsics)
        if intrinsics_np.shape != (3, 3):
            raise ValueError(
                f"Intrinsics must be [3, 3], got shape {tuple(intrinsics_np.shape)}."
            )

        intrinsics_path = sample_dir / "intrinsics.txt"
        np.savetxt(intrinsics_path, intrinsics_np, fmt="%.8f")

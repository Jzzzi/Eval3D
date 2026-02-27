"""Simplified Vitra dataset implementation based on PKL clip files."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
import logging
from pathlib import Path
import pickle
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable: Any, *args: Any, **kwargs: Any) -> Any:
        """Fallback tqdm shim when tqdm is unavailable."""
        return iterable

from src.data.dataset import ImageDataset


LOGGER = logging.getLogger(__name__)


class VitraDatasetS(ImageDataset):
    """Dataset that reads one frame per PKL file under ``root_dir``.

    Data contract:
        - Root directory contains one or more ``.pkl`` files.
        - Each PKL payload contains clip list in one of these forms:
          1) ``{"clips": [...]}``
          2) ``{"data": [...]}``
          3) ``[...]``
        - This dataset exposes exactly one sample per PKL file:
          clip index ``0`` and frame index ``0``.

    Returned sample format:
        {
            "image_tensor": Tensor[C, H, W],
            "meta_info": {
                "name": str,
                "shape": (orig_h, orig_w),
                "pkl_path": str,
                "clip_index": int,
                "frame_index": int,
                ...
            }
        }
    """

    _INDEX_CACHE_VERSION = 3
    _INDEX_CACHE_FILENAME = ".vitra_index_cache_s.pkl"
    _MAX_PKL_FILES = 10000

    def __init__(
        self,
        root_dir: str,
        preprocess_cfg: dict[str, Any],
        **kwargs: Any,
    ) -> None:
        """Initialize PKL-backed Vitra dataset.

        Args:
            root_dir: Directory (or single file path) that stores PKL files.
            preprocess_cfg: Preprocess settings from YAML.
            **kwargs: Extra options:
                - pkl_pattern (str, default: "*.pkl")
                - strict (bool, default: False)
                - show_progress (bool, default: True)
                - recache_index (bool, default: False)
        """
        super().__init__(
            root_dir=root_dir,
            preprocess_cfg=preprocess_cfg,
            **kwargs,
        )

        self.pkl_pattern = str(self.extra_cfg.get("pkl_pattern", "*.pkl"))
        self.strict = bool(self.extra_cfg.get("strict", False))
        self.show_progress = bool(self.extra_cfg.get("show_progress", True))
        self.recache_index = bool(self.extra_cfg.get("recache_index", False))
        self.index_cache_path = self._resolve_index_cache_path()

        self.resize_hw = self._parse_resize(self.preprocess_cfg.get("resize"))
        self.normalize = bool(self.preprocess_cfg.get("normalize", False))
        mean = self.preprocess_cfg.get("mean", (0.485, 0.456, 0.406))
        std = self.preprocess_cfg.get("std", (0.229, 0.224, 0.225))
        self._norm_mean = self._parse_norm_vector(mean, "mean")
        self._norm_std = self._parse_norm_vector(std, "std")

        self._pkl_paths: list[Path] = []
        self._build_index()

    def __len__(self) -> int:
        """Return number of PKL files currently indexed."""
        return len(self._pkl_paths)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Load one sample by PKL index.

        Each sample is defined as clip ``0`` frame ``0`` from one PKL file.
        """
        dataset_size = len(self)
        if index < 0 or index >= dataset_size:
            raise IndexError(
                f"Index {index} out of range for dataset size {dataset_size}."
            )

        pkl_path = self._pkl_paths[index]
        clip, clip_index = self._load_first_clip(pkl_path)
        frame = self._load_first_frame(clip, pkl_path)
        frame_index = 0

        image_rgb = self._image_to_rgb_uint8(frame.get("image"))
        original_h, original_w = int(image_rgb.shape[0]), int(image_rgb.shape[1])
        image_tensor = self._preprocess_image(image_rgb)

        clip_id = clip.get("clip_idx", clip_index)
        image_name = f"{pkl_path.stem}_clip{clip_id}_frame{frame_index:06d}.png"

        meta_info: dict[str, Any] = {
            "name": image_name,
            "shape": (original_h, original_w),
            "pkl_path": str(pkl_path),
            "clip_index": int(clip_index),
            "frame_index": int(frame_index),
        }
        if "task" in frame:
            meta_info["task"] = frame["task"]

        return {
            "image_tensor": image_tensor,
            "meta_info": meta_info,
        }

    @staticmethod
    def _parse_resize(resize_value: Any) -> tuple[int, int] | None:
        """Parse resize value from preprocess config.

        Expected format is ``[height, width]``.
        """
        if resize_value is None:
            return None
        if (
            not isinstance(resize_value, Sequence)
            or isinstance(resize_value, (str, bytes))
            or len(resize_value) != 2
        ):
            raise ValueError("preprocess.resize must be a sequence with 2 elements.")

        height = int(resize_value[0])
        width = int(resize_value[1])
        if height <= 0 or width <= 0:
            raise ValueError("preprocess.resize values must be positive integers.")
        return height, width

    @staticmethod
    def _parse_norm_vector(values: Any, field_name: str) -> torch.Tensor:
        """Parse normalization vector from config and return ``[3, 1, 1]`` tensor."""
        if (
            not isinstance(values, Sequence)
            or isinstance(values, (str, bytes))
            or len(values) != 3
        ):
            raise ValueError(f"preprocess.{field_name} must contain 3 numeric values.")

        vector = torch.tensor([float(values[0]), float(values[1]), float(values[2])])
        if torch.any(vector == 0.0) and field_name == "std":
            raise ValueError("preprocess.std values must be non-zero.")
        return vector.view(3, 1, 1)

    def _discover_pkl_paths(self) -> list[Path]:
        """Discover all PKL files under root path recursively."""
        if not self.root_dir.exists():
            raise FileNotFoundError(f"Dataset root not found: {self.root_dir}")

        if self.root_dir.is_file():
            if self.root_dir.suffix.lower() != ".pkl":
                raise ValueError(
                    f"root_dir points to non-PKL file: {self.root_dir}"
                )
            return [self.root_dir.resolve()]

        pkl_paths: list[Path] = []
        truncated = False
        pkl_path_iterator = tqdm(
            self.root_dir.rglob(self.pkl_pattern),
            desc="Discovering VITRA PKL",
            unit="path",
            disable=not self.show_progress,
        )
        for path in pkl_path_iterator:
            if path.is_file() and path.suffix.lower() == ".pkl":
                pkl_paths.append(path.resolve())
                if len(pkl_paths) >= self._MAX_PKL_FILES:
                    truncated = True
                    break

        if truncated:
            LOGGER.warning(
                "Discovered more than %d PKL files under %s. "
                "Only the first %d discovered files will be used.",
                self._MAX_PKL_FILES,
                self.root_dir,
                self._MAX_PKL_FILES,
            )

        pkl_paths.sort()
        if not pkl_paths:
            raise FileNotFoundError(
                f"No PKL files found under {self.root_dir} with pattern '{self.pkl_pattern}'."
            )

        return pkl_paths

    def _resolve_index_cache_path(self) -> Path:
        """Resolve fixed cache file path under dataset root directory."""
        if self.root_dir.is_dir():
            return self.root_dir / self._INDEX_CACHE_FILENAME
        return self.root_dir.parent / self._INDEX_CACHE_FILENAME

    @staticmethod
    def _serialize_pkl_paths(pkl_paths: Sequence[Path]) -> list[str]:
        """Serialize discovered PKL paths for cache payload."""
        return [str(path.resolve()) for path in pkl_paths]

    @staticmethod
    def _deserialize_pkl_paths(payload: Any) -> list[Path] | None:
        """Deserialize PKL path list from cache payload."""
        if not isinstance(payload, list):
            return None

        pkl_paths: list[Path] = []
        for item in payload:
            if not isinstance(item, str) or not item:
                return None
            pkl_paths.append(Path(item))
        return pkl_paths

    def _try_load_index_cache(self) -> bool:
        """Try loading persisted PKL-path index cache."""
        if not self.index_cache_path.is_file():
            return False

        try:
            with self.index_cache_path.open("rb") as file:
                payload = pickle.load(file)
        except Exception as exc:  # pragma: no cover - defensive fallback
            LOGGER.warning(
                "Failed to load index cache at %s: %s. Rebuilding index.",
                self.index_cache_path,
                exc,
            )
            return False

        if not isinstance(payload, Mapping):
            LOGGER.warning(
                "Index cache at %s has invalid format. Rebuilding index.",
                self.index_cache_path,
            )
            return False

        if payload.get("version") != self._INDEX_CACHE_VERSION:
            LOGGER.info(
                "Index cache version mismatch at %s. Rebuilding index.",
                self.index_cache_path,
            )
            return False

        if payload.get("root_dir") != str(self.root_dir.resolve()):
            LOGGER.info(
                "Index cache root_dir mismatch at %s. Rebuilding index.",
                self.index_cache_path,
            )
            return False

        if payload.get("pkl_pattern") != self.pkl_pattern:
            LOGGER.info(
                "Index cache pkl_pattern mismatch at %s. Rebuilding index.",
                self.index_cache_path,
            )
            return False

        pkl_paths = self._deserialize_pkl_paths(payload.get("pkl_paths"))
        if not pkl_paths:
            LOGGER.warning(
                "Index cache at %s contains empty/invalid pkl paths. Rebuilding index.",
                self.index_cache_path,
            )
            return False
        if len(pkl_paths) > self._MAX_PKL_FILES:
            LOGGER.warning(
                "Index cache at %s has %d PKL files, truncating to %d.",
                self.index_cache_path,
                len(pkl_paths),
                self._MAX_PKL_FILES,
            )
            pkl_paths = pkl_paths[: self._MAX_PKL_FILES]

        self._pkl_paths = pkl_paths
        LOGGER.info(
            "Loaded VITRA-S PKL-path cache from %s with %d PKL files.",
            self.index_cache_path,
            len(self._pkl_paths),
        )
        return True

    def _save_index_cache(self, pkl_paths: Sequence[Path]) -> None:
        """Persist PKL-path index cache."""
        try:
            payload = {
                "version": self._INDEX_CACHE_VERSION,
                "root_dir": str(self.root_dir.resolve()),
                "pkl_pattern": self.pkl_pattern,
                "pkl_paths": self._serialize_pkl_paths(pkl_paths),
            }

            self.index_cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.index_cache_path.with_name(
                f"{self.index_cache_path.name}.tmp"
            )
            with tmp_path.open("wb") as file:
                pickle.dump(payload, file, protocol=pickle.HIGHEST_PROTOCOL)
            tmp_path.replace(self.index_cache_path)
        except Exception as exc:  # pragma: no cover - defensive fallback
            LOGGER.warning(
                "Failed to save index cache to %s: %s.",
                self.index_cache_path,
                exc,
            )

    @staticmethod
    @lru_cache(maxsize=256)
    def _load_pickle(path_str: str) -> Any:
        """Load one PKL payload with LRU cache by path string."""
        with Path(path_str).open("rb") as file:
            return pickle.load(file)

    @staticmethod
    def _extract_clips(payload: Any) -> list[Any]:
        """Extract clip list from supported PKL payload structures."""
        if isinstance(payload, Mapping):
            clips = payload.get("clips")
            if isinstance(clips, list):
                return clips
            data = payload.get("data")
            if isinstance(data, list):
                return data
            return []

        if isinstance(payload, list):
            return payload
        return []

    @staticmethod
    def _is_valid_frame_image(image: Any) -> bool:
        """Check whether a frame image is convertible to RGB."""
        if image is None:
            return False

        shape = getattr(image, "shape", None)
        if shape is None:
            try:
                shape = np.asarray(image).shape
            except Exception:
                return False

        if len(shape) == 2:
            return True
        if len(shape) != 3:
            return False

        c_first = shape[0]
        c_last = shape[-1]
        return c_first in {1, 3, 4} or c_last in {1, 3, 4}

    @staticmethod
    def _image_to_rgb_uint8(image: Any) -> np.ndarray:
        """Convert a frame image object to RGB uint8 ndarray in ``[H, W, 3]``."""
        if isinstance(image, torch.Tensor):
            image = image.detach().cpu().numpy()

        array = np.asarray(image)
        if array.ndim == 2:
            array = np.repeat(array[..., None], 3, axis=2)
        elif array.ndim == 3:
            if array.shape[-1] in {1, 3, 4}:
                if array.shape[-1] == 1:
                    array = np.repeat(array, 3, axis=2)
                elif array.shape[-1] == 4:
                    array = array[..., :3]
            elif array.shape[0] in {1, 3, 4}:
                array = np.transpose(array, (1, 2, 0))
                if array.shape[-1] == 1:
                    array = np.repeat(array, 3, axis=2)
                elif array.shape[-1] == 4:
                    array = array[..., :3]
            else:
                raise ValueError(
                    f"Unsupported image shape for RGB conversion: {array.shape}."
                )
        else:
            raise ValueError(
                f"Unsupported image rank for RGB conversion: {array.ndim}."
            )

        if array.dtype == np.uint8:
            return array

        array_float = array.astype(np.float32)
        if np.max(array_float) <= 1.0:
            array_float = array_float * 255.0
        array_float = np.clip(array_float, 0.0, 255.0)
        return array_float.astype(np.uint8)

    def _build_index(self) -> None:
        """Build PKL-level index (one sample per PKL file)."""
        self._load_pickle.cache_clear()
        self._pkl_paths = []

        if not self.recache_index and self._try_load_index_cache():
            return

        self._pkl_paths = self._discover_pkl_paths()
        self._save_index_cache(self._pkl_paths)
        LOGGER.info(
            "Indexed %d PKL files for VITRA-S (one sample per PKL: clip 0, frame 0).",
            len(self._pkl_paths),
        )

    def _load_first_clip(self, pkl_path: Path) -> tuple[Mapping[str, Any], int]:
        """Load the first clip (index 0) from one PKL file."""
        payload = self._load_pickle(str(pkl_path))
        clips = self._extract_clips(payload)
        if not clips:
            raise ValueError(f"No clips found in PKL file: {pkl_path}.")

        clip_index = 0
        clip = clips[clip_index]
        if not isinstance(clip, Mapping):
            raise TypeError(
                f"Clip at index {clip_index} in {pkl_path} is not a mapping."
            )
        return clip, clip_index

    def _load_first_frame(
        self,
        clip: Mapping[str, Any],
        pkl_path: Path,
    ) -> Mapping[str, Any]:
        """Load the first frame (index 0) from one clip."""
        frames = clip.get("clip_frames")
        if (
            not isinstance(frames, Sequence)
            or isinstance(frames, (str, bytes))
            or len(frames) == 0
        ):
            raise ValueError(
                f"Clip in {pkl_path} has no valid 'clip_frames' sequence."
            )

        frame_index = 0
        frame = frames[frame_index]
        if not isinstance(frame, Mapping):
            raise TypeError(
                f"Frame at index {frame_index} in {pkl_path} is not a mapping."
            )

        if not self._is_valid_frame_image(frame.get("image")):
            raise ValueError(
                f"Frame at index {frame_index} in {pkl_path} has invalid image."
            )
        return frame

    def _preprocess_image(self, image_rgb: np.ndarray) -> torch.Tensor:
        """Convert RGB uint8 image to tensor and apply resize/normalization."""
        image_tensor = torch.from_numpy(image_rgb).permute(2, 0, 1).contiguous()
        image_tensor = image_tensor.to(dtype=torch.float32) / 255.0

        if self.resize_hw is not None:
            target_h, target_w = self.resize_hw
            image_tensor = F.interpolate(
                image_tensor.unsqueeze(0),
                size=(target_h, target_w),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)

        if self.normalize:
            image_tensor = (image_tensor - self._norm_mean) / self._norm_std

        return image_tensor

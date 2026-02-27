"""Vitra dataset implementation based on PKL clip files (full indexing)."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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


@dataclass(frozen=True)
class _ClipEntry:
    """Index entry for one clip in one PKL file.

    Attributes:
        pkl_path: PKL file path.
        clip_index: Index of clip inside current PKL payload.
        frame_count: Number of valid frames exposed by this clip.
        frame_indices: Optional explicit frame indices for sparse valid frames.
            When ``None``, valid frames are assumed contiguous from ``0``.
    """

    pkl_path: Path
    clip_index: int
    frame_count: int
    frame_indices: tuple[int, ...] | None = None


class VitraDataset(ImageDataset):
    """Dataset that reads RGB frames from all PKL files under ``root_dir``.

    Data contract:
        - Root directory contains one or more ``.pkl`` files.
        - Each PKL payload contains clip list in one of these forms:
          1) ``{"clips": [...]}``
          2) ``{"data": [...]}``
          3) ``[...]``
        - Each clip has a ``clip_frames`` list; each frame should include an
          ``image`` field that is convertible to an RGB image.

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

    _INDEX_CACHE_VERSION = 4
    _INDEX_CACHE_FILENAME = ".vitra_index_cache.pkl"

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

        self._indexed_pkl_paths: list[Path] = []
        self._clip_entries: list[_ClipEntry] = []
        self._cumulative_counts: list[int] = []
        self._build_index()

    def __len__(self) -> int:
        """Return total number of valid RGB frames across all PKL files."""
        if not self._cumulative_counts:
            return 0
        return self._cumulative_counts[-1]

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Load one frame sample by global frame index.

        Args:
            index: Global dataset index.

        Returns:
            Standardized sample dictionary with image tensor and metadata.

        Raises:
            IndexError: If index is out of valid range.
            TypeError: If decoded frame structure is not a mapping.
            ValueError: If frame image cannot be converted to RGB.
        """
        dataset_size = len(self)
        if index < 0 or index >= dataset_size:
            raise IndexError(
                f"Index {index} out of range for dataset size {dataset_size}."
            )

        clip_pos = bisect_right(self._cumulative_counts, index)
        clip_entry = self._clip_entries[clip_pos]
        prev_total = 0 if clip_pos == 0 else self._cumulative_counts[clip_pos - 1]
        local_index = index - prev_total
        frame_index = self._resolve_frame_index(clip_entry, local_index)

        clip = self._load_clip(clip_entry.pkl_path, clip_entry.clip_index)
        frames = clip.get("clip_frames")
        if (
            not isinstance(frames, Sequence)
            or isinstance(frames, (str, bytes))
            or len(frames) == 0
        ):
            raise TypeError("Clip field 'clip_frames' must be a non-empty sequence.")

        frame = frames[frame_index]
        if not isinstance(frame, Mapping):
            raise TypeError(
                "Each frame item must be a mapping with an 'image' field."
            )

        image_rgb = self._image_to_rgb_uint8(frame.get("image"))
        original_h, original_w = int(image_rgb.shape[0]), int(image_rgb.shape[1])
        image_tensor = self._preprocess_image(image_rgb)

        clip_id = clip.get("clip_idx", clip_entry.clip_index)
        image_name = f"{clip_entry.pkl_path.stem}_clip{clip_id}_frame{frame_index:06d}.png"

        meta_info: dict[str, Any] = {
            "name": image_name,
            "shape": (original_h, original_w),
            "pkl_path": str(clip_entry.pkl_path),
            "clip_index": int(clip_entry.clip_index),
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
        pkl_path_iterator = tqdm(
            self.root_dir.rglob(self.pkl_pattern),
            desc="Discovering VITRA PKL",
            unit="path",
            disable=not self.show_progress,
        )
        for path in pkl_path_iterator:
            if path.is_file() and path.suffix.lower() == ".pkl":
                pkl_paths.append(path.resolve())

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

    def _serialize_clip_entries(
        self,
    ) -> list[tuple[str, int, int, tuple[int, ...] | None]]:
        """Serialize clip entries to primitive cache format."""
        return [
            (
                str(entry.pkl_path.resolve()),
                int(entry.clip_index),
                int(entry.frame_count),
                entry.frame_indices,
            )
            for entry in self._clip_entries
        ]

    @staticmethod
    def _deserialize_clip_entries(payload: Any) -> list[_ClipEntry] | None:
        """Deserialize clip entries from cache payload."""
        if not isinstance(payload, list):
            return None

        clip_entries: list[_ClipEntry] = []
        for item in payload:
            if (
                not isinstance(item, Sequence)
                or isinstance(item, (str, bytes))
                or len(item) != 4
            ):
                return None

            pkl_path_raw, clip_index_raw, frame_count_raw, frame_indices_raw = item
            try:
                clip_index = int(clip_index_raw)
                frame_count = int(frame_count_raw)
                if frame_count <= 0:
                    return None

                frame_indices: tuple[int, ...] | None = None
                if frame_indices_raw is not None:
                    if (
                        not isinstance(frame_indices_raw, Sequence)
                        or isinstance(frame_indices_raw, (str, bytes))
                    ):
                        return None
                    frame_indices = tuple(int(value) for value in frame_indices_raw)
                    if len(frame_indices) != frame_count:
                        return None
            except (TypeError, ValueError):
                return None

            clip_entries.append(
                _ClipEntry(
                    pkl_path=Path(str(pkl_path_raw)),
                    clip_index=clip_index,
                    frame_count=frame_count,
                    frame_indices=frame_indices,
                )
            )

        return clip_entries

    @staticmethod
    def _deserialize_cumulative_counts(payload: Any) -> list[int] | None:
        """Deserialize cumulative counts from cache payload."""
        if not isinstance(payload, list):
            return None

        counts: list[int] = []
        previous = 0
        for value in payload:
            try:
                current = int(value)
            except (TypeError, ValueError):
                return None
            if current <= previous:
                return None
            counts.append(current)
            previous = current

        return counts

    def _try_load_index_cache(self) -> bool:
        """Try loading persisted index cache."""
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
        clip_entries = self._deserialize_clip_entries(payload.get("clip_entries"))
        cumulative_counts = self._deserialize_cumulative_counts(
            payload.get("cumulative_counts")
        )
        if pkl_paths is None or clip_entries is None or cumulative_counts is None:
            LOGGER.warning(
                "Index cache at %s contains invalid index payload. Rebuilding index.",
                self.index_cache_path,
            )
            return False

        expected_counts: list[int] = []
        running_total = 0
        for entry in clip_entries:
            running_total += entry.frame_count
            expected_counts.append(running_total)

        if not clip_entries or cumulative_counts != expected_counts:
            LOGGER.warning(
                "Index cache at %s failed consistency checks. Rebuilding index.",
                self.index_cache_path,
            )
            return False

        self._indexed_pkl_paths = pkl_paths
        self._clip_entries = clip_entries
        self._cumulative_counts = cumulative_counts
        LOGGER.info(
            "Loaded VITRA full index cache from %s with %d frames and %d PKL files.",
            self.index_cache_path,
            len(self),
            len(self._indexed_pkl_paths),
        )
        return True

    def _save_index_cache(self, pkl_paths: Sequence[Path]) -> None:
        """Persist current full index to cache file."""
        try:
            payload = {
                "version": self._INDEX_CACHE_VERSION,
                "root_dir": str(self.root_dir.resolve()),
                "pkl_pattern": self.pkl_pattern,
                "pkl_paths": self._serialize_pkl_paths(pkl_paths),
                "clip_entries": self._serialize_clip_entries(),
                "cumulative_counts": list(self._cumulative_counts),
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
        """Build clip-level frame index across all PKL files."""
        self._load_pickle.cache_clear()
        self._indexed_pkl_paths = []
        self._clip_entries = []
        self._cumulative_counts = []

        if not self.recache_index and self._try_load_index_cache():
            return

        pkl_paths = self._discover_pkl_paths()
        self._indexed_pkl_paths = pkl_paths

        skipped_clips = 0
        skipped_frames = 0
        total_clips = 0
        total_frames = 0

        pkl_iterator = tqdm(
            pkl_paths,
            total=len(pkl_paths),
            desc="Indexing VITRA PKL",
            unit="file",
            disable=not self.show_progress,
        )

        for pkl_path in pkl_iterator:
            payload = self._load_pickle(str(pkl_path))
            clips = self._extract_clips(payload)
            total_clips += len(clips)

            for clip_index, clip in enumerate(clips):
                if not isinstance(clip, Mapping):
                    skipped_clips += 1
                    continue

                frames = clip.get("clip_frames")
                if (
                    not isinstance(frames, Sequence)
                    or isinstance(frames, (str, bytes))
                ):
                    skipped_clips += 1
                    continue

                valid_indices = [
                    frame_idx
                    for frame_idx, frame in enumerate(frames)
                    if isinstance(frame, Mapping)
                    and self._is_valid_frame_image(frame.get("image"))
                ]

                if not valid_indices:
                    skipped_clips += 1
                    skipped_frames += len(frames)
                    continue

                if len(valid_indices) != len(frames):
                    frame_indices: tuple[int, ...] | None = tuple(valid_indices)
                    skipped_frames += len(frames) - len(valid_indices)
                else:
                    frame_indices = None

                frame_count = len(valid_indices)
                total_frames += frame_count
                self._clip_entries.append(
                    _ClipEntry(
                        pkl_path=pkl_path,
                        clip_index=clip_index,
                        frame_count=frame_count,
                        frame_indices=frame_indices,
                    )
                )

                cumulative = frame_count
                if self._cumulative_counts:
                    cumulative += self._cumulative_counts[-1]
                self._cumulative_counts.append(cumulative)

        if not self._clip_entries:
            raise ValueError(f"No valid frame data found under {self.root_dir}.")

        LOGGER.info(
            "Indexed %d frames from %d clips across %d PKL files.",
            total_frames,
            len(self._clip_entries),
            len(pkl_paths),
        )
        if skipped_clips > 0 or skipped_frames > 0:
            log_message = (
                "Skipped %d clips and %d frames during indexing."
                " Total discovered clips: %d."
            )
            if self.strict:
                raise ValueError(log_message % (skipped_clips, skipped_frames, total_clips))
            LOGGER.warning(
                log_message,
                skipped_clips,
                skipped_frames,
                total_clips,
            )

        self._save_index_cache(pkl_paths)

    @staticmethod
    def _resolve_frame_index(clip_entry: _ClipEntry, local_index: int) -> int:
        """Resolve local valid-frame index to actual frame index in the clip."""
        if clip_entry.frame_indices is None:
            return local_index
        return clip_entry.frame_indices[local_index]

    def _load_clip(self, pkl_path: Path, clip_index: int) -> Mapping[str, Any]:
        """Load one clip mapping from cached PKL payload."""
        payload = self._load_pickle(str(pkl_path))
        clips = self._extract_clips(payload)
        if clip_index < 0 or clip_index >= len(clips):
            raise IndexError(
                f"clip_index {clip_index} out of range for PKL {pkl_path}."
            )
        clip = clips[clip_index]
        if not isinstance(clip, Mapping):
            raise TypeError(
                f"Clip at index {clip_index} in {pkl_path} is not a mapping."
            )
        return clip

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

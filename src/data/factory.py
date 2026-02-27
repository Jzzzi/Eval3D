"""Dataset factory that builds dataset instances from configuration."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from src.data.base import BaseDataset
from src.data.dataset import ImageDataset
from src.data.vitra_dataset import VitraDataset
from src.data.vitra_dataset_s import VitraDatasetS


class DatasetFactory:
    """Factory class that maps dataset names to dataset classes."""

    _REGISTRY: dict[str, type[BaseDataset]] = {
        "vitra": VitraDatasetS,
        "vitra_s": VitraDatasetS,
        "vitra_full": VitraDataset,
        "image": ImageDataset,
    }

    @classmethod
    def create(cls, dataset_cfg: Mapping[str, Any]) -> BaseDataset:
        """Instantiate dataset from dataset config block.

        Args:
            dataset_cfg: Dataset block parsed from YAML configuration.

        Returns:
            Instantiated dataset object.

        Raises:
            KeyError: If required fields are missing.
            ValueError: If dataset name is unsupported.
        """
        dataset_name = str(dataset_cfg.get("name", "vitra")).lower()
        if dataset_name not in cls._REGISTRY:
            raise ValueError(f"Unsupported dataset name: {dataset_name}")

        root_dir = str(dataset_cfg["root_dir"])
        preprocess_cfg = dict(dataset_cfg.get("preprocess", {}))

        extra_kwargs = {
            key: value
            for key, value in dataset_cfg.items()
            if key not in {"name", "root_dir", "preprocess", "sampling"}
        }

        dataset_cls = cls._REGISTRY[dataset_name]
        return dataset_cls(
            root_dir=root_dir,
            preprocess_cfg=preprocess_cfg,
            **extra_kwargs,
        )

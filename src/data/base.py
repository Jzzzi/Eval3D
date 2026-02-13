"""Base dataset abstractions for heterogeneous data sources."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from torch.utils.data import Dataset


class BaseDataset(Dataset, ABC):
    """Abstract base class for all framework datasets."""

    def __init__(
        self,
        root_dir: str,
        preprocess_cfg: dict[str, Any],
        **kwargs: Any,
    ) -> None:
        """Initialize shared dataset fields.

        Args:
            root_dir: Root directory that stores data files.
            preprocess_cfg: Preprocess settings from configuration.
            **kwargs: Dataset-specific extra arguments.
        """
        self.root_dir = Path(root_dir)
        self.preprocess_cfg = preprocess_cfg
        self.extra_cfg = kwargs

    @abstractmethod
    def __len__(self) -> int:
        """Return number of samples in this dataset."""
        raise NotImplementedError

    @abstractmethod
    def __getitem__(self, index: int) -> dict[str, Any]:
        """Load a sample and return standardized dictionary output."""
        raise NotImplementedError


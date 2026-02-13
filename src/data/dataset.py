"""Dataset abstractions for image loading and preprocessing."""

from __future__ import annotations

from typing import Any

from src.data.base import BaseDataset


class ImageDataset(BaseDataset):
    """Generic image dataset base implementation placeholder.

    Notes:
        This class is intentionally left with TODO methods. Concrete datasets
        should subclass this class and implement source-specific indexing and
        sample decoding behavior.
    """

    def __init__(
        self,
        root_dir: str,
        preprocess_cfg: dict[str, Any],
        **kwargs: Any,
    ) -> None:
        """Initialize dataset from root path and preprocess configuration.

        Args:
            root_dir: Root directory that stores input images.
            preprocess_cfg: Preprocess settings from YAML config.
            **kwargs: Extra dataset-specific settings.
        """
        super().__init__(
            root_dir=root_dir,
            preprocess_cfg=preprocess_cfg,
            **kwargs,
        )

    def __len__(self) -> int:
        """Return number of available samples.

        Raises:
            NotImplementedError: Placeholder until file indexing logic is implemented.
        """
        raise NotImplementedError("TODO: Implement dataset indexing and length.")

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Load one sample and return a standardized dictionary.

        Args:
            index: Dataset sample index.

        Returns:
            A dictionary that includes input tensor and metadata.

        Raises:
            NotImplementedError: Placeholder until loading logic is implemented.
        """
        raise NotImplementedError(
            "TODO: Implement image loading, preprocessing, and metadata packaging."
        )

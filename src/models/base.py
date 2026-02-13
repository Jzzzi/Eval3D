"""Base adapter abstraction for heterogeneous 3D models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from src.core.structs import ModelOutputContainer


class BaseAdapter(ABC):
    """Abstract interface for model-specific adapters."""

    name: str = "base"
    supported_targets: Sequence[str] = ()

    def __init__(self, weights_path: str, device: str) -> None:
        """Initialize adapter runtime parameters.

        Args:
            weights_path: Path to pretrained model weights.
            device: Runtime device, for example ``cuda:0`` or ``cpu``.
        """
        self.weights_path = weights_path
        self.device = device

    @abstractmethod
    def load_model(self) -> None:
        """Load model weights and allocate runtime resources.

        Raises:
            NotImplementedError: Must be implemented by concrete adapters.
        """
        raise NotImplementedError

    @abstractmethod
    def forward(
        self,
        image_tensor: torch.Tensor,
        meta_info: Mapping[str, Any],
    ) -> ModelOutputContainer:
        """Run model inference and normalize output.

        Args:
            image_tensor: Preprocessed image tensor expected by this model.
            meta_info: Metadata for naming and shape recovery.

        Returns:
            Unified output container.

        Raises:
            NotImplementedError: Must be implemented by concrete adapters.
        """
        raise NotImplementedError

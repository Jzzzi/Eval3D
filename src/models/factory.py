"""Model factory that builds adapters from configuration."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from src.models.base import BaseAdapter
from src.models.da3_adapter import DA3Adapter
from src.models.pi3_adapter import Pi3Adapter
from src.models.vggt_adapter import VGGTAdapter
import logging
LOGGER = logging.getLogger(__name__)


class ModelFactory:
    """Factory class that maps config names to adapter classes."""

    _REGISTRY: dict[str, type[BaseAdapter]] = {
        "vggt": VGGTAdapter,
        "pi3": Pi3Adapter,
        "da3": DA3Adapter,
    }

    @classmethod
    def create(cls, model_cfg: Mapping[str, Any]) -> BaseAdapter:
        """Instantiate a model adapter from config dictionary.

        Args:
            model_cfg: Model block parsed from YAML configuration.

        Returns:
            Initialized adapter instance.

        Raises:
            KeyError: If required fields are missing.
            ValueError: If model name is unsupported.
        """
        model_name = str(model_cfg["name"]).lower()
        weights = str(model_cfg["weights"])
        device = str(model_cfg["device"])

        if model_name not in cls._REGISTRY:
            raise ValueError(f"Unsupported model name: {model_name}")

        adapter_cls = cls._REGISTRY[model_name]
        LOGGER.info(f"Creating model adapter: {model_name} with weights: {weights} on device: {device}")
        return adapter_cls(weights_path=weights, device=device)

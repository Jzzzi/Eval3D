"""Inference engine that orchestrates data loading, model forward, and saving."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import logging
from typing import Any

import torch

from src.core.structs import ModelOutputContainer
from src.io.writer import ResultWriter
from src.models.base import BaseAdapter


LOGGER = logging.getLogger(__name__)


class InferenceEngine:
    """Main evaluation loop controller.

    This class wires together data iteration, model adapter inference, and
    output persistence.
    """

    def __init__(
        self,
        model_adapter: BaseAdapter,
        dataloader: Iterable[Any],
        writer: ResultWriter,
        output_targets: Sequence[str],
    ) -> None:
        """Initialize engine dependencies.

        Args:
            model_adapter: Model adapter instance from the factory.
            dataloader: Iterable that yields model input samples.
            writer: Writer used for persisting outputs.
            output_targets: Requested output targets from config.
        """
        self.model_adapter = model_adapter
        self.dataloader = dataloader
        self.writer = writer
        self.output_targets = list(output_targets)

    def validate_targets(self) -> None:
        """Validate that the selected outputs are supported by the adapter.

        Raises:
            ValueError: If unsupported targets are requested.
        """
        unsupported = set(self.output_targets) - set(self.model_adapter.supported_targets)
        if unsupported:
            raise ValueError(
                f"Unsupported targets for model '{self.model_adapter.name}': "
                f"{sorted(unsupported)}"
            )

    def run(self) -> None:
        """Execute the end-to-end inference loop."""
        self.validate_targets()

        processed = 0
        for sample in self.dataloader:
            container = self.run_single(sample)
            self.writer.save(container)
            processed += 1

        LOGGER.info("Inference finished. Processed %d samples.", processed)

    def _parse_sample(
        self,
        sample: Any,
    ) -> tuple[torch.Tensor, Mapping[str, Any]]:
        """Parse one dataloader sample into image tensor and metadata.

        Args:
            sample: Raw sample returned by dataloader.

        Returns:
            A tuple ``(image_tensor, meta_info)``.

        Raises:
            TypeError: If sample format is unsupported.
            KeyError: If no image tensor can be found.
        """
        if isinstance(sample, Mapping):
            image_tensor = None
            for key in ("image_tensor", "image", "input_tensor", "inputs"):
                if key in sample and sample[key] is not None:
                    image_tensor = sample[key]
                    break
            if image_tensor is None:
                raise KeyError(
                    "Sample dictionary must include one of "
                    "['image_tensor', 'image', 'input_tensor', 'inputs']."
                )

            meta_info = sample.get("meta_info") or sample.get("meta") or {}
            if not isinstance(meta_info, Mapping):
                raise TypeError("Sample metadata must be a mapping type.")
            return image_tensor, meta_info

        if isinstance(sample, (tuple, list)):
            if len(sample) != 2:
                raise TypeError(
                    "Tuple/list sample must contain exactly 2 items: "
                    "(image_tensor, meta_info)."
                )
            image_tensor, meta_info = sample
            if not isinstance(meta_info, Mapping):
                raise TypeError("Sample metadata must be a mapping type.")
            return image_tensor, meta_info

        if torch.is_tensor(sample):
            return sample, {}

        raise TypeError(f"Unsupported sample type: {type(sample)!r}")

    def run_single(self, sample: Any) -> ModelOutputContainer:
        """Run inference for a single sample.

        Args:
            sample: One sample item from dataloader.

        Returns:
            Standardized model output container.
        """
        image_tensor, meta_info = self._parse_sample(sample)
        return self.model_adapter.forward(image_tensor=image_tensor, meta_info=meta_info)

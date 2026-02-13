"""Entry point for the 3D evaluation framework."""

from __future__ import annotations

import argparse
import logging
import random
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.core.engine import InferenceEngine
from src.data.base import BaseDataset
from src.data.factory import DatasetFactory
from src.data.sampler import SamplingConfig, build_sample_indices
from src.io.writer import ResultWriter
from src.models.factory import ModelFactory


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="3D model evaluation framework.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/base.yaml",
        help="Path to YAML config file.",
    )
    return parser.parse_args()


def load_config(config_path: str) -> dict[str, Any]:
    """Load YAML configuration file into a dictionary.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Parsed configuration dictionary.
    """
    with Path(config_path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def setup_logging() -> None:
    """Configure project-level logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def setup_seed(seed: int) -> None:
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
    except ImportError:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SampledDatasetLoader(Iterable[Any]):
    """Iterable dataloader based on pre-sampled dataset indices."""

    def __init__(self, dataset: BaseDataset, indices: list[int]) -> None:
        """Initialize iterable over a subset of dataset indices.

        Args:
            dataset: Dataset instance.
            indices: Selected index list for iteration.
        """
        self.dataset = dataset
        self.indices = indices

    def __len__(self) -> int:
        """Return number of sampled items."""
        return len(self.indices)

    def __iter__(self) -> Iterator[Any]:
        """Yield normalized sample dictionaries for engine consumption."""
        for dataset_index in self.indices:
            sample = self.dataset[dataset_index]

            if isinstance(sample, Mapping):
                sample_dict = dict(sample)
                meta_info = sample_dict.get("meta_info") or sample_dict.get("meta") or {}
                if not isinstance(meta_info, Mapping):
                    raise TypeError(
                        "Dataset metadata must be mapping type for keys "
                        "'meta_info' or 'meta'."
                    )
                meta_info_dict = dict(meta_info)
                meta_info_dict.setdefault("dataset_index", dataset_index)
                sample_dict["meta_info"] = meta_info_dict
                yield sample_dict
                continue

            if isinstance(sample, (tuple, list)) and len(sample) == 2:
                image_tensor, meta_info = sample
                if isinstance(meta_info, Mapping):
                    meta_info_dict = dict(meta_info)
                    meta_info_dict.setdefault("dataset_index", dataset_index)
                    yield image_tensor, meta_info_dict
                    continue

            yield {
                "image_tensor": sample,
                "meta_info": {"dataset_index": dataset_index},
            }


def build_dataloader(
    dataset: BaseDataset,
    sampling: SamplingConfig,
) -> Iterable[Any]:
    """Build dataloader from dataset and sampling strategy.

    Args:
        dataset: Prepared dataset object.
        sampling: Sampling policy for selecting subset indices.

    Returns:
        Iterable dataloader yielding model inputs and metadata.

    Raises:
        RuntimeError: If dataset indexing logic is unavailable.
    """
    try:
        dataset_size = len(dataset)
    except NotImplementedError as exc:
        raise RuntimeError(
            "Dataset length is not implemented. "
            "Framework components are complete, but dataset.py still needs implementation."
        ) from exc

    sampled_indices = build_sample_indices(dataset_size=dataset_size, cfg=sampling)
    return SampledDatasetLoader(dataset=dataset, indices=sampled_indices)


def build_engine(config: dict[str, Any]) -> InferenceEngine:
    """Build engine and dependencies from configuration.

    Args:
        config: Framework configuration dictionary.

    Returns:
        Initialized ``InferenceEngine`` instance.
    """
    dataset_cfg = config["dataset"]
    sampling_cfg = dataset_cfg["sampling"]
    model_cfg = config["model"]

    dataset = DatasetFactory.create(dataset_cfg=dataset_cfg)

    sampling = SamplingConfig(
        mode=sampling_cfg["mode"],
        count=int(sampling_cfg["count"]),
        seed=int(config["random_seed"]),
    )

    dataloader = build_dataloader(dataset=dataset, sampling=sampling)
    adapter = ModelFactory.create(model_cfg)
    adapter.load_model()

    writer = ResultWriter(
        output_dir=config["save_dir"],
        target_list=config["output_targets"],
    )

    return InferenceEngine(
        model_adapter=adapter,
        dataloader=dataloader,
        writer=writer,
        output_targets=config["output_targets"],
    )


def main() -> None:
    """Program entry function."""
    setup_logging()
    args = parse_args()
    config = load_config(args.config)
    setup_seed(int(config["random_seed"]))
    engine = build_engine(config)
    engine.validate_targets()
    engine.run()


if __name__ == "__main__":
    main()

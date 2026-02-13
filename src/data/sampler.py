"""Sampling helpers for random or sequential large-scale evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import random


@dataclass(frozen=True)
class SamplingConfig:
    """Configuration of dataset sampling strategy.

    Attributes:
        mode: Sampling mode. Supported values: ``random`` and ``sequential``.
        count: Number of samples to evaluate.
        seed: Random seed used for reproducibility in random mode.
    """

    mode: str
    count: int
    seed: int


def build_sample_indices(dataset_size: int, cfg: SamplingConfig) -> list[int]:
    """Build sampled indices for a dataset.

    Args:
        dataset_size: Total dataset length.
        cfg: Sampling configuration.

    Returns:
        A list of selected dataset indices.

    Raises:
        ValueError: If the mode is unknown or arguments are invalid.
    """
    if dataset_size <= 0:
        raise ValueError("dataset_size must be greater than 0.")
    if cfg.count <= 0:
        raise ValueError("sampling count must be greater than 0.")

    sample_count = min(cfg.count, dataset_size)
    all_indices = list(range(dataset_size))

    if cfg.mode == "sequential":
        return all_indices[:sample_count]
    if cfg.mode == "random":
        rng = random.Random(cfg.seed)
        return rng.sample(all_indices, k=sample_count)

    raise ValueError(f"Unknown sampling mode: {cfg.mode}")

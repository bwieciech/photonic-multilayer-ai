from typing import Dict

import numpy as np
from numpy.typing import NDArray

from multilayerai.configuration.dataset_configuration import DatasetConfiguration
from multilayerai.dataset.dataset_type import DatasetType


def build_layer_quotas(
    config: DatasetConfiguration, rng: np.random.Generator
) -> Dict[DatasetType, Dict[int, int]]:
    totals = {
        DatasetType.TRAIN: config.num_training_structures,
        DatasetType.VALIDATION: config.num_validation_structures,
        DatasetType.TEST: config.num_test_structures,
    }
    if any(type(total) is not int or total < 0 for total in totals.values()):
        raise ValueError("Split sizes must be non-negative integers.")
    if (
        any(
            type(value) is not int
            for value in (
                config.max_chunk_size,
                config.num_layers_lo,
                config.num_layers_hi,
            )
        )
        or config.max_chunk_size < 1
        or not 1 <= config.num_layers_lo <= config.num_layers_hi
    ):
        raise ValueError(
            "Chunk size and the inclusive layer range must be positive and valid."
        )
    explicit = (
        config.layer_counts_by_split if config.layer_counts_by_split is not None else {}
    )
    if not isinstance(explicit, dict) or set(explicit) - {
        split.name for split in totals
    }:
        raise ValueError(
            "layer_counts_by_split must map known split names to layer counts."
        )
    layers = range(config.num_layers_lo, config.num_layers_hi + 1)
    layer_keys = {str(layer) for layer in layers}
    quotas = {}
    for split, total in totals.items():
        if split.name in explicit:
            raw = explicit[split.name]
            if not isinstance(raw, dict) or any(
                str(key) not in layer_keys or type(count) is not int or count < 0
                for key, count in raw.items()
            ):
                raise ValueError(f"Invalid layer counts for {split.name}.")
            counts = {int(key): count for key, count in raw.items()}
            if len(counts) != len(raw) or sum(counts.values()) != total:
                raise ValueError(f"Layer counts for {split.name} must sum to {total}.")
        else:
            sizes = rng.multinomial(total, np.full(len(layers), 1.0 / len(layers)))
            counts = {layer: int(size) for layer, size in zip(layers, sizes)}
        quotas[split] = {layer: count for layer, count in counts.items() if count}
    return quotas


def shuffle_split_labels(
    quotas: Dict[DatasetType, Dict[int, int]], rng: np.random.Generator
) -> Dict[int, NDArray[np.int8]]:
    layers = sorted({layer for counts in quotas.values() for layer in counts})
    labels = {}
    for layer in layers:
        values = np.repeat(
            np.array([split.value for split in quotas], dtype=np.int8),
            [counts.get(layer, 0) for counts in quotas.values()],
        )
        rng.shuffle(values)
        labels[layer] = values
    return labels

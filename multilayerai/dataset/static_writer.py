import json
from collections import Counter
from typing import Collection, Dict
from uuid import uuid4

import h5py
import numpy as np
from numpy.typing import NDArray

from multilayerai.configuration.dataset_configuration import DatasetConfiguration
from multilayerai.dataset.dataset_type import DatasetType


def create_dataset_file_if_missing(
    file: h5py.File,
    wavelengths_um: Collection[float],
    config: DatasetConfiguration,
    materials_to_indices: Dict[str, int],
) -> None:
    if file.attrs.get("initialized"):
        return
    file.attrs["wavelengths_um"] = wavelengths_um
    file.attrs["materials_to_indices"] = json.dumps(materials_to_indices)
    file.attrs["indices_to_materials"] = json.dumps(
        {v: k for k, v in materials_to_indices.items()}
    )
    file.attrs["dataset_type_to_index"] = json.dumps(
        {s.name: s.value for s in DatasetType}
    )
    file.attrs["dataset_id"] = uuid4().hex
    file.attrs["max_layers"] = config.num_layers_hi
    file.attrs["num_rows"] = 0
    for split in DatasetType:
        file.create_group(split.name).attrs["num_rows"] = 0
    file.attrs["initialized"] = True


def write_data(
    file: h5py.File,
    num_layers: int,
    chunk_idx: int,
    num_wavelengths: int,
    dataset_type: DatasetType,
    structures_materials: NDArray[int],
    structures_thicknesses: NDArray[float],
    RTA: NDArray[float],
    *,
    offset: int = 0,
    capacity: int | None = None,
) -> None:
    rows = len(RTA)
    if (
        structures_materials.shape != (rows, num_layers + 2)
        or structures_thicknesses.shape != structures_materials.shape
        or RTA.shape != (rows, num_wavelengths, 3)
    ):
        raise ValueError(
            "Static structures and R/T/A columns must have matching shapes."
        )
    if capacity is None:
        capacity = rows
    split_group = file[dataset_type.name]
    layers_group = split_group.require_group(f"num_layers={num_layers}")
    chunk_key = f"chunk_idx={chunk_idx}"
    if offset == 0:
        chunk = layers_group.create_group(chunk_key)
        chunk.create_dataset(
            "structures_materials", (capacity, num_layers + 2), dtype="int32"
        )
        chunk.create_dataset(
            "structures_thicknesses", (capacity, num_layers + 2), dtype="float32"
        )
        chunk.create_dataset("RTA", (capacity, num_wavelengths, 3), dtype="float32")
        chunk.create_dataset("num_layers", (capacity,), dtype="int32")
        chunk.create_dataset("dataset_type", (capacity,), dtype="int8")
    else:
        chunk = layers_group[chunk_key]

    destination = slice(offset, offset + rows)
    chunk["structures_materials"][destination] = structures_materials
    chunk["structures_thicknesses"][destination] = structures_thicknesses
    chunk["RTA"][destination] = RTA
    chunk["num_layers"][destination] = num_layers
    chunk["dataset_type"][destination] = dataset_type.value
    chunk.attrs["num_rows"] = offset + rows
    split_group.attrs["num_rows"] += rows
    file.attrs["num_rows"] += rows


class StaticSplitWriter:
    def __init__(
        self,
        file: h5py.File,
        quotas: Dict[DatasetType, Dict[int, int]],
        chunk_size: int,
    ) -> None:
        self.file = file
        self.quotas = quotas
        self.chunk_size = chunk_size
        self.written: Counter[tuple[DatasetType, int]] = Counter()

    def append(
        self,
        layer: int,
        labels: NDArray[np.int8],
        materials: NDArray[int],
        thicknesses: NDArray[float],
        spectra: NDArray[float],
    ) -> None:
        for split in self.quotas:
            positions = np.flatnonzero(labels == split.value)
            key = (split, layer)
            if self.written[key] + len(positions) > self.quotas[split].get(layer, 0):
                raise ValueError(
                    f"More {split.name} rows with {layer} layers than requested."
                )
            while len(positions):
                chunk, offset = divmod(self.written[key], self.chunk_size)
                capacity = min(
                    self.chunk_size, self.quotas[split][layer] - chunk * self.chunk_size
                )
                selected = positions[: capacity - offset]
                write_data(
                    self.file,
                    layer,
                    chunk,
                    spectra.shape[1],
                    split,
                    materials[selected],
                    thicknesses[selected],
                    spectra[selected],
                    offset=offset,
                    capacity=capacity,
                )
                self.written[key] += len(selected)
                positions = positions[len(selected) :]

    def verify_counts(self) -> None:
        expected = {
            (split, layer): count
            for split, strata in self.quotas.items()
            for layer, count in strata.items()
        }
        if self.written != expected:
            raise RuntimeError(
                "Generated static rows differ from the requested split and layer counts."
            )

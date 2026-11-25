import glob
import json
import os
from dataclasses import dataclass
from typing import Dict, List

import h5py
import numpy as np
from numpy.typing import NDArray

from multilayerai.targets.generation_configuration import (
    StandaloneDatasetMetadata,
    TargetDatasetGenerationConfig,
)


@dataclass(frozen=True)
class SourceDatasetMetadata:
    wavelengths_um: NDArray[np.float32]
    materials_to_indices: Dict[str, int]
    max_layers: int


def read_source_dataset_metadata(input_dataset_path: str) -> SourceDatasetMetadata:
    with h5py.File(input_dataset_path, "r") as reader:
        if "wavelengths_um" not in reader.attrs:
            raise ValueError("Input dataset is missing root attribute wavelengths_um.")
        if "materials_to_indices" not in reader.attrs:
            raise ValueError(
                "Input dataset is missing root attribute materials_to_indices."
            )
        if "max_layers" not in reader.attrs:
            raise ValueError("Input dataset is missing root attribute max_layers.")

        wavelengths_um = np.asarray(reader.attrs["wavelengths_um"], dtype=np.float32)
        if wavelengths_um.ndim != 1 or int(wavelengths_um.shape[0]) == 0:
            raise ValueError(
                "Input dataset attribute wavelengths_um must be a non-empty 1D array. "
                f"Received shape={wavelengths_um.shape}."
            )

        raw_materials_to_indices = json.loads(reader.attrs["materials_to_indices"])
        materials_to_indices = {
            str(material_alias): int(index)
            for material_alias, index in raw_materials_to_indices.items()
        }
        max_layers = int(reader.attrs["max_layers"])

    return SourceDatasetMetadata(
        wavelengths_um=wavelengths_um,
        materials_to_indices=materials_to_indices,
        max_layers=max_layers,
    )


def resolve_dataset_metadata(
    config: TargetDatasetGenerationConfig,
) -> SourceDatasetMetadata:
    if config.input_dataset_path is not None:
        return read_source_dataset_metadata(config.input_dataset_path)
    if config.standalone_dataset_metadata is None:
        raise RuntimeError("Standalone dataset metadata was not validated.")
    return build_standalone_dataset_metadata(
        standalone_metadata=config.standalone_dataset_metadata,
        refractive_indices_dir=config.refractive_indices_dir,
    )


def build_standalone_dataset_metadata(
    standalone_metadata: StandaloneDatasetMetadata,
    refractive_indices_dir: str,
) -> SourceDatasetMetadata:
    wavelengths_um = np.linspace(
        float(standalone_metadata.wavelength_um_lo),
        float(standalone_metadata.wavelength_um_hi),
        int(standalone_metadata.wavelength_points),
        dtype=np.float32,
    )
    return SourceDatasetMetadata(
        wavelengths_um=wavelengths_um,
        materials_to_indices=resolve_materials_to_indices(refractive_indices_dir),
        max_layers=0,
    )


def resolve_materials_to_indices(refractive_indices_dir: str) -> Dict[str, int]:
    aliases: List[str] = []
    for file_path in sorted(glob.glob(os.path.join(refractive_indices_dir, "*.csv"))):
        alias = os.path.basename(file_path).split("_", 1)[0]
        if alias not in aliases:
            aliases.append(alias)
    if "Air" not in aliases:
        aliases.append("Air")
    return {alias: index for index, alias in enumerate(aliases)}

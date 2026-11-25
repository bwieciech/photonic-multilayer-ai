from typing import Any, Dict, Mapping, Tuple

import numpy as np

from multilayerai.dataset import DatasetType, RTADataset, RTADatasetMode

DATASET_METADATA_KEYS: Tuple[str, ...] = (
    "materials_to_indices",
    "indices_to_materials",
    "padding_idx",
    "start_of_structure_idx",
    "end_of_structure_idx",
    "num_tokens",
    "max_layers",
    "wavelengths_um",
    "wavelengths_dtype",
)


def build_dataset_metadata(dataset: RTADataset) -> Dict[str, Any]:
    wavelengths_um = np.asarray(dataset.wavelengths_um)
    return {
        "materials_to_indices": dataset.materials_to_indices,
        "indices_to_materials": dataset.indices_to_materials,
        "padding_idx": int(dataset.padding_idx),
        "start_of_structure_idx": int(dataset.start_of_structure_idx),
        "end_of_structure_idx": int(dataset.end_of_structure_idx),
        "num_tokens": int(dataset.num_tokens),
        "max_layers": int(dataset.max_layers),
        "wavelengths_um": wavelengths_um.tolist(),
        "wavelengths_dtype": str(wavelengths_um.dtype),
    }


def load_checkpoint_dataset_metadata(
    checkpoint: Mapping[str, Any], source_dataset_path: str
) -> Dict[str, Any]:
    if "dataset_metadata" in checkpoint:
        checkpoint_metadata = checkpoint["dataset_metadata"]
        if not isinstance(checkpoint_metadata, Mapping):
            raise ValueError("Checkpoint dataset_metadata must be a mapping.")
        return dict(checkpoint_metadata)
    try:
        with RTADataset(
            source_dataset_path,
            cache_data=False,
            dataset_type=DatasetType.TRAIN,
            mode=RTADatasetMode.TARGETS,
        ) as source_dataset:
            return build_dataset_metadata(source_dataset)
    except OSError as error:
        raise ValueError(
            "Checkpoint dataset identity is unavailable: the checkpoint has no "
            "dataset_metadata and its configured source dataset cannot be opened."
        ) from error


def validate_dataset_metadata(
    current_metadata: Mapping[str, Any], expected_metadata: Mapping[str, Any]
) -> None:
    missing_keys = [
        key for key in DATASET_METADATA_KEYS if key not in expected_metadata
    ]
    if len(missing_keys) > 0:
        raise ValueError(
            f"Checkpoint dataset_metadata is missing required keys: {missing_keys}."
        )
    mismatched_keys = [
        key
        for key in DATASET_METADATA_KEYS
        if key not in {"wavelengths_um", "wavelengths_dtype", "max_layers"}
        and current_metadata[key] != expected_metadata[key]
    ]
    # Standalone target datasets have spectra only and record max_layers=0.
    layer_limits = (current_metadata["max_layers"], expected_metadata["max_layers"])
    if 0 not in layer_limits and layer_limits[0] != layer_limits[1]:
        mismatched_keys.append("max_layers")

    current_grid = np.asarray(current_metadata["wavelengths_um"])
    expected_grid = np.asarray(expected_metadata["wavelengths_um"])
    dtypes = {
        current_metadata["wavelengths_dtype"],
        expected_metadata["wavelengths_dtype"],
    }
    if dtypes == {"float32", "float64"}:
        # Target files store source grid coordinates at float32 precision.
        current_grid = current_grid.astype(np.float32)
        expected_grid = expected_grid.astype(np.float32)
    elif len(dtypes) != 1:
        mismatched_keys.append("wavelengths_dtype")
    if not np.array_equal(current_grid, expected_grid):
        mismatched_keys.append("wavelengths_um")
    if len(mismatched_keys) > 0:
        raise ValueError(
            "The supplied dataset is incompatible with the checkpoint for: "
            f"{mismatched_keys}."
        )

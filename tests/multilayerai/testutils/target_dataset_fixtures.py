import json
from typing import Dict, List, Optional

import h5py
import numpy as np

DEFAULT_MATERIALS = ["Ge", "Si", "Air"]


def write_minimal_target_dataset(
    path: str,
    num_wavelengths: int = 6,
    train_chunk_rows: Optional[List[int]] = None,
    validation_chunk_rows: Optional[List[int]] = None,
    train_family_ids: Optional[List[int]] = None,
    materials: Optional[List[str]] = None,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    train_chunk_rows = train_chunk_rows if train_chunk_rows is not None else [8, 8]
    validation_chunk_rows = (
        validation_chunk_rows if validation_chunk_rows is not None else [8]
    )
    materials = materials if materials is not None else list(DEFAULT_MATERIALS)
    rng = np.random.default_rng(seed)
    materials_to_indices = {alias: index for index, alias in enumerate(materials)}
    wavelengths_um = np.linspace(3.0, 14.0, num_wavelengths)

    written_rta: Dict[str, np.ndarray] = {}
    with h5py.File(path, "w") as file:
        file.attrs["max_layers"] = 4
        file.attrs["materials_to_indices"] = json.dumps(materials_to_indices)
        file.attrs["indices_to_materials"] = json.dumps(
            {str(index): alias for alias, index in materials_to_indices.items()}
        )
        file.attrs["wavelengths_um"] = wavelengths_um
        file.attrs["targets_schema_version"] = 1
        total_rows = 0
        for split_name, chunk_rows in (
            ("TRAIN", train_chunk_rows),
            ("VALIDATION", validation_chunk_rows),
        ):
            split_group = file.create_group(split_name)
            layers_group = split_group.create_group("num_layers=None")
            split_rta_parts = []
            row_cursor = 0
            for chunk_index, num_rows in enumerate(chunk_rows):
                chunk_group = layers_group.create_group(f"chunk_idx={chunk_index}")
                rta = rng.random((num_rows, num_wavelengths, 3)).astype(np.float32)
                rta /= rta.sum(axis=-1, keepdims=True)
                chunk_group.create_dataset("RTA", data=rta)
                chunk_group.create_dataset(
                    "dataset_type",
                    data=np.zeros(num_rows, dtype=np.int8),
                )
                metadata_group = chunk_group.create_group("metadata")
                if split_name == "TRAIN" and train_family_ids is not None:
                    family_column = np.asarray(
                        train_family_ids[row_cursor : row_cursor + num_rows],
                        dtype=np.int16,
                    )
                else:
                    family_column = np.full(num_rows, chunk_index, dtype=np.int16)
                metadata_group.create_dataset("family_id", data=family_column)
                metadata_group.create_dataset(
                    "pair_id", data=np.arange(num_rows, dtype=np.int64)
                )
                chunk_group.attrs["num_rows"] = num_rows
                split_rta_parts.append(rta)
                row_cursor += num_rows
            split_group.attrs["num_rows"] = int(sum(chunk_rows))
            total_rows += int(sum(chunk_rows))
            written_rta[split_name] = np.concatenate(split_rta_parts)
        file.attrs["num_rows"] = total_rows
    return written_rta


def float32_cutoff_pair() -> np.ndarray:
    # The stored rows exceed 0.995, whereas a second float32 rounding to unit length puts them below it.
    return np.array(
        [
            [[0.33742523, 0.32787895, 0.33469582], [0.15382676, 0.047522, 0.7986512]],
            [[0.33241886, 0.38285217, 0.28472897], [0.20427765, 0.04506812, 0.7506542]],
        ],
        dtype=np.float32,
    )

import json
import uuid
from typing import Any, Dict

import h5py
import numpy as np
from numpy.typing import NDArray

from multilayerai.dataset.dataset_type import DatasetType
from multilayerai.schema.hdf5_keys import NUM_LAYERS_NONE_GROUP_KEY
from multilayerai.targets.metadata_schema import (
    BOXY_FAMILY_IDS,
    FAMILY_ALLOWED_FLOAT_COLUMNS,
    FAMILY_REQUIRED_FLOAT_COLUMNS,
    KNOWN_METADATA_DTYPES_BY_COLUMN,
    PAIR_ID_NONE,
    REQUIRED_METADATA_DTYPES_BY_COLUMN,
    FamilyId,
    Origin,
    Variant,
)
from multilayerai.targets.rendered_motifs.metadata import validate_f7_metadata

TARGETS_SCHEMA_VERSION: int = 1


def create_targets_dataset_file(
    file: h5py.File,
    wavelengths_um: NDArray[float],
    materials_to_indices: Dict[str, int],
    max_layers: int,
    generator_config: Dict[str, Any],
) -> None:
    if bool(file.attrs.get("initialized", False)):
        return

    wavelengths_array = np.asarray(wavelengths_um, dtype=np.float32)
    if wavelengths_array.ndim != 1 or int(wavelengths_array.shape[0]) == 0:
        raise ValueError(
            "wavelengths_um must be a non-empty 1D array. "
            f"Received shape={wavelengths_array.shape}."
        )
    if len(materials_to_indices) == 0:
        raise ValueError("materials_to_indices must be non-empty.")
    if "Air" not in materials_to_indices:
        raise ValueError('materials_to_indices must include the key "Air".')
    if max_layers < 0:
        raise ValueError(
            f"max_layers must be non-negative. Received max_layers={max_layers}."
        )

    normalized_materials_to_indices = {
        str(material_alias): int(index)
        for material_alias, index in materials_to_indices.items()
    }
    material_indices = [
        int(material_index)
        for material_index in normalized_materials_to_indices.values()
    ]
    if len(set(material_indices)) != len(material_indices):
        raise ValueError("materials_to_indices must map to unique indices.")
    unique_sorted_indices = sorted(set(material_indices))
    if min(unique_sorted_indices) != 0 or set(unique_sorted_indices) != set(
        range(len(unique_sorted_indices))
    ):
        raise ValueError(
            "materials_to_indices indices must be contiguous starting at 0. "
            f"Received sorted indices={unique_sorted_indices}."
        )

    file.attrs["wavelengths_um"] = wavelengths_array
    file.attrs["materials_to_indices"] = json.dumps(normalized_materials_to_indices)
    file.attrs["indices_to_materials"] = json.dumps(
        {
            int(index): material_alias
            for material_alias, index in normalized_materials_to_indices.items()
        }
    )
    file.attrs["dataset_type_to_index"] = json.dumps(
        {dataset_type.name: int(dataset_type.value) for dataset_type in DatasetType}
    )
    file.attrs["max_layers"] = int(max_layers)
    file.attrs["num_rows"] = 0
    file.attrs["dataset_id"] = uuid.uuid4().hex
    file.attrs["targets_schema_version"] = TARGETS_SCHEMA_VERSION
    file.attrs["generator_config_json"] = json.dumps(generator_config, sort_keys=True)

    for dataset_type in DatasetType:
        split_group = file.create_group(dataset_type.name)
        split_group.attrs["num_rows"] = 0
        split_group.create_group(NUM_LAYERS_NONE_GROUP_KEY)

    file.attrs["initialized"] = True


def write_targets_chunk(
    file: h5py.File,
    dataset_type: DatasetType,
    chunk_idx: int,
    target_rta: NDArray[float],
    metadata: Dict[str, NDArray[Any]],
) -> None:
    if not bool(file.attrs.get("initialized", False)):
        raise ValueError(
            "Output file is not initialized. Call create_targets_dataset_file(...) first."
        )
    if chunk_idx < 0:
        raise ValueError(
            f"chunk_idx must be non-negative. Received chunk_idx={chunk_idx}."
        )

    target_rta_array = np.asarray(target_rta, dtype=np.float32)
    _validate_target_rta(target_rta=target_rta_array, file=file)
    num_rows = int(target_rta_array.shape[0])

    normalized_metadata = _normalize_metadata(metadata=metadata, num_rows=num_rows)
    _validate_metadata_semantics(
        metadata=normalized_metadata,
        output_dataset_type=dataset_type,
        generator_config=json.loads(file.attrs["generator_config_json"]),
    )

    split_name = dataset_type.name
    if split_name not in file:
        raise ValueError(f"Split {split_name} is missing in output dataset.")

    split_group = file[split_name]
    if NUM_LAYERS_NONE_GROUP_KEY not in split_group:
        raise ValueError(
            f"Split {split_name} is missing {NUM_LAYERS_NONE_GROUP_KEY} group."
        )

    num_layers_group = split_group[NUM_LAYERS_NONE_GROUP_KEY]
    chunk_key = f"chunk_idx={chunk_idx}"
    if chunk_key in num_layers_group:
        raise ValueError(
            f"Chunk group {split_name}/{NUM_LAYERS_NONE_GROUP_KEY}/{chunk_key} "
            "already exists."
        )

    chunk_group = num_layers_group.create_group(chunk_key)
    chunk_group.create_dataset("RTA", data=target_rta_array, dtype=np.float32)
    chunk_group.create_dataset(
        "dataset_type",
        data=np.full(num_rows, int(dataset_type.value), dtype=np.int8),
        dtype=np.int8,
    )

    metadata_group = chunk_group.create_group("metadata")
    for column_name, column_values in normalized_metadata.items():
        metadata_group.create_dataset(
            column_name,
            data=column_values,
            dtype=column_values.dtype,
        )

    chunk_group.attrs["num_rows"] = num_rows
    split_group.attrs["num_rows"] = int(split_group.attrs["num_rows"]) + num_rows
    file.attrs["num_rows"] = int(file.attrs["num_rows"]) + num_rows


def _validate_target_rta(target_rta: NDArray[np.float32], file: h5py.File) -> None:
    if target_rta.ndim != 3 or int(target_rta.shape[2]) != 3:
        raise ValueError(
            "target_rta must have shape [N, W, 3]. "
            f"Received shape={target_rta.shape}."
        )
    if not np.all(np.isfinite(target_rta)):
        raise ValueError("target_rta contains non-finite values.")

    wavelengths_um = np.asarray(file.attrs.get("wavelengths_um"))
    if wavelengths_um.ndim != 1:
        raise ValueError("File attribute wavelengths_um is missing or invalid.")
    expected_num_wavelengths = int(wavelengths_um.shape[0])
    if int(target_rta.shape[1]) != expected_num_wavelengths:
        raise ValueError(
            "target_rta wavelength dimension does not match file wavelengths. "
            f"Received W={target_rta.shape[1]}, expected W={expected_num_wavelengths}."
        )

    bounds_tolerance = 1e-6
    if np.any(target_rta < -bounds_tolerance) or np.any(
        target_rta > 1.0 + bounds_tolerance
    ):
        raise ValueError("target_rta values must be within [0, 1] with tolerance=1e-6.")

    rta_sum = target_rta.sum(axis=2)
    if not np.allclose(rta_sum, 1.0, atol=1e-6, rtol=0.0):
        max_error = float(np.max(np.abs(rta_sum - 1.0)))
        raise ValueError(
            "target_rta must satisfy R+T+A≈1 with atol=1e-6. "
            f"Observed max absolute error={max_error}."
        )


def _normalize_metadata(
    metadata: Dict[str, NDArray[Any]],
    num_rows: int,
) -> Dict[str, NDArray[Any]]:
    missing_required_columns = [
        column_name
        for column_name in REQUIRED_METADATA_DTYPES_BY_COLUMN
        if column_name not in metadata
    ]
    if len(missing_required_columns) > 0:
        raise ValueError(
            "Missing required metadata columns: " f"{missing_required_columns}."
        )

    normalized_metadata: Dict[str, NDArray[Any]] = {}
    for column_name, column_dtype in REQUIRED_METADATA_DTYPES_BY_COLUMN.items():
        column_array = np.asarray(metadata[column_name])
        _validate_metadata_column_shape(
            column_name=column_name, column_values=column_array, num_rows=num_rows
        )
        normalized_metadata[column_name] = _cast_signed_int_column_strict(
            column_name=column_name,
            values=column_array,
            dtype=column_dtype,
        )

    known_float_columns = [
        column_name
        for column_name, column_dtype in KNOWN_METADATA_DTYPES_BY_COLUMN.items()
        if column_dtype == np.float32
    ]
    for column_name in known_float_columns:
        if column_name in metadata:
            column_array = np.asarray(metadata[column_name])
            _validate_metadata_column_shape(
                column_name=column_name, column_values=column_array, num_rows=num_rows
            )
            normalized_metadata[column_name] = column_array.astype(
                np.float32, copy=False
            )
            continue
        normalized_metadata[column_name] = np.full(
            (num_rows,), np.nan, dtype=np.float32
        )

    for column_name, column_values in metadata.items():
        if column_name in normalized_metadata:
            continue
        column_array = np.asarray(column_values)
        _validate_metadata_column_shape(
            column_name=column_name, column_values=column_array, num_rows=num_rows
        )
        if column_array.dtype.kind in ("O", "U", "S"):
            raise ValueError(
                "Unsupported dtype for metadata column. "
                f"Column={column_name}, dtype={column_array.dtype}."
            )
        normalized_metadata[column_name] = column_array

    return normalized_metadata


def _validate_metadata_column_shape(
    column_name: str, column_values: NDArray[Any], num_rows: int
) -> None:
    if column_values.ndim != 1:
        raise ValueError(
            "Metadata columns must be 1D arrays. "
            f"Received shape={column_values.shape} for column={column_name}."
        )
    if int(column_values.shape[0]) != num_rows:
        raise ValueError(
            "Metadata row count must match target_rta rows. "
            f"Received {column_values.shape[0]} rows for column={column_name}, "
            f"expected {num_rows}."
        )


def _cast_signed_int_column_strict(
    column_name: str, values: NDArray[Any], dtype: Any
) -> NDArray[Any]:
    if values.dtype.kind != "i":
        raise ValueError(
            "Metadata required integer columns must be signed integer arrays. "
            f"Column={column_name}, dtype={values.dtype}."
        )

    values_int64 = values.astype(np.int64, copy=False)
    dtype_info = np.iinfo(np.dtype(dtype))

    out_of_range = (values_int64 < dtype_info.min) | (values_int64 > dtype_info.max)
    if np.any(out_of_range):
        first_failing_index = int(np.flatnonzero(out_of_range)[0])
        raise ValueError(
            "Metadata integer column out of range for storage dtype. "
            f"Column={column_name}, dtype={np.dtype(dtype)}, "
            f"value={int(values_int64[first_failing_index])}. "
            f"First failing row index: {first_failing_index}."
        )

    return values_int64.astype(dtype, copy=False)


def _raise_first(mask: NDArray[np.bool_], message: str) -> None:
    if not np.any(mask):
        return
    first_failing_index = int(np.flatnonzero(mask)[0])
    raise ValueError(f"{message} First failing row index: {first_failing_index}.")


def _validate_metadata_semantics(
    metadata: Dict[str, NDArray[Any]],
    output_dataset_type: DatasetType,
    generator_config: Any,
) -> None:
    origin = metadata["origin"].astype(np.int8, copy=False)
    family_id = metadata["family_id"].astype(np.int16, copy=False)
    variant = metadata["variant"].astype(np.int8, copy=False)
    pair_id = metadata["pair_id"].astype(np.int64, copy=False)
    retention_source_dataset_type = metadata["retention_source_dataset_type"].astype(
        np.int8, copy=False
    )
    retention_source_index = metadata["retention_source_index"].astype(
        np.int64, copy=False
    )

    synthetic_mask = origin == Origin.SYNTHETIC.value
    retention_mask = origin == Origin.RETENTION.value

    _raise_first(
        ~np.isin(
            origin,
            np.array(
                [origin_identifier.value for origin_identifier in Origin], dtype=np.int8
            ),
        ),
        "Invalid origin value.",
    )
    _raise_first(
        ~np.isin(
            variant,
            np.array(
                [variant_identifier.value for variant_identifier in Variant],
                dtype=np.int8,
            ),
        ),
        "Invalid variant value.",
    )
    _raise_first(
        ~np.isin(
            family_id,
            np.array(
                [
                    family_identifier.value
                    for family_identifier in FAMILY_REQUIRED_FLOAT_COLUMNS.keys()
                ],
                dtype=np.int16,
            ),
        ),
        "Invalid family_id value.",
    )
    _raise_first(
        ~np.isin(
            retention_source_dataset_type, [-1, *(split.value for split in DatasetType)]
        ),
        "Invalid retention_source_dataset_type value.",
    )
    _raise_first(
        (pair_id != PAIR_ID_NONE) & (pair_id < 0),
        f"pair_id must be {PAIR_ID_NONE} (unpaired) or a non-negative value.",
    )

    _raise_first(
        synthetic_mask & (retention_source_dataset_type != -1),
        "Synthetic rows must set retention_source_dataset_type to -1.",
    )
    _raise_first(
        synthetic_mask & (retention_source_index != -1),
        "Synthetic rows must set retention_source_index to -1.",
    )
    _raise_first(
        retention_mask & (family_id != FamilyId.NONE.value),
        "Retention rows must set family_id to 0.",
    )
    _raise_first(
        retention_mask
        & ~np.isin(
            retention_source_dataset_type, [split.value for split in DatasetType]
        ),
        "Retention rows must set retention_source_dataset_type to a valid split ID.",
    )
    _raise_first(
        retention_mask & (retention_source_index < 0),
        "Retention rows must set retention_source_index to a non-negative value.",
    )
    _raise_first(
        synthetic_mask & (family_id == FamilyId.NONE.value),
        "Synthetic rows must not set family_id to 0.",
    )
    _raise_first(
        retention_mask & (pair_id != PAIR_ID_NONE),
        f"Retention rows must set pair_id to {PAIR_ID_NONE}.",
    )
    _raise_first(
        retention_mask & (variant != Variant.SMOOTH.value),
        "Retention rows must set variant to SMOOTH.",
    )
    expected_source_type = np.int8(int(output_dataset_type.value))
    _raise_first(
        retention_mask & (retention_source_dataset_type != expected_source_type),
        "Retention rows must set retention_source_dataset_type equal to the split "
        "they are stored in.",
    )

    f0_mask = synthetic_mask & (family_id == FamilyId.F0.value)
    _raise_first(
        f0_mask & (variant != Variant.SMOOTH.value),
        "F0 rows must set variant to SMOOTH.",
    )
    _raise_first(
        f0_mask & (pair_id != PAIR_ID_NONE),
        f"F0 rows must set pair_id to {PAIR_ID_NONE}.",
    )

    paired_mask = synthetic_mask & (pair_id != PAIR_ID_NONE)
    _raise_first(
        paired_mask
        & ~np.isin(
            family_id,
            np.array(
                [family_identifier.value for family_identifier in BOXY_FAMILY_IDS],
                dtype=np.int16,
            ),
        ),
        f"Paired rows (pair_id != {PAIR_ID_NONE}) must belong to a boxy family_id.",
    )

    synthetic_hard_mask = synthetic_mask & (variant == Variant.HARD.value)
    _raise_first(
        synthetic_hard_mask
        & ~np.isin(
            family_id,
            np.array(
                [family_identifier.value for family_identifier in BOXY_FAMILY_IDS],
                dtype=np.int16,
            ),
        ),
        "Hard variant rows must belong to a boxy family_id.",
    )
    _raise_first(
        synthetic_hard_mask & (pair_id < 0),
        "Hard variant rows must set pair_id to a non-negative value.",
    )

    edge_width = metadata["w"].astype(np.float32, copy=False)
    boxy_smooth_mask = (
        synthetic_mask
        & (variant == Variant.SMOOTH.value)
        & np.isin(
            family_id,
            np.array(
                [family_identifier.value for family_identifier in BOXY_FAMILY_IDS],
                dtype=np.int16,
            ),
        )
    )
    _raise_first(
        boxy_smooth_mask & ~np.isfinite(edge_width),
        "Boxy smooth rows must have a finite w value.",
    )
    _raise_first(
        ~boxy_smooth_mask & ~np.isnan(edge_width),
        "Rows that do not use w must set w to NaN.",
    )

    float_parameter_columns = [
        column_name
        for column_name, column_dtype in KNOWN_METADATA_DTYPES_BY_COLUMN.items()
        if column_dtype == np.float32 and column_name != "w"
    ]
    for family_identifier, required_columns in FAMILY_REQUIRED_FLOAT_COLUMNS.items():
        if family_identifier == FamilyId.NONE:
            family_mask = retention_mask & (family_id == FamilyId.NONE.value)
        else:
            family_mask = synthetic_mask & (family_id == family_identifier.value)
        for required_column in required_columns:
            values = metadata[required_column].astype(np.float32, copy=False)
            _raise_first(
                family_mask & ~np.isfinite(values),
                f"Family {family_identifier.value} requires finite {required_column}.",
            )
        allowed_columns = FAMILY_ALLOWED_FLOAT_COLUMNS[family_identifier]
        disallowed_columns = [
            column_name
            for column_name in float_parameter_columns
            if column_name not in allowed_columns
        ]
        for disallowed_column in disallowed_columns:
            values = metadata[disallowed_column].astype(np.float32, copy=False)
            _raise_first(
                family_mask & ~np.isnan(values),
                f"Family {family_identifier.value} requires {disallowed_column}=NaN.",
            )

    for family_identifier, flag_columns in (
        (FamilyId.F5, ("submode", "snap")),
        (FamilyId.F6, ("snap",)),
    ):
        family_mask = synthetic_mask & (family_id == family_identifier.value)
        for flag_column in flag_columns:
            values = metadata[flag_column].astype(np.float32, copy=False)
            _raise_first(
                family_mask & ~np.isin(values, np.array([0.0, 1.0], dtype=np.float32)),
                f"Family {family_identifier.value} requires binary {flag_column}.",
            )

    f7_mask = synthetic_mask & (family_id == FamilyId.F7.value)
    validate_f7_metadata(
        metadata=metadata,
        family_mask=f7_mask,
        generator_config=generator_config,
    )

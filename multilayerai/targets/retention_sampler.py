import re
from functools import partial
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

import h5py
import numpy as np
from numpy.typing import NDArray

from multilayerai.dataset.dataset_type import DatasetType
from multilayerai.dataset.spectrum_similarity_filter import SpectrumSimilarityFilter
from multilayerai.targets.metadata_schema import PAIR_ID_NONE, FamilyId, Origin, Variant

NUM_LAYERS_GROUP_PATTERN = re.compile(r"^num_layers=(\d+)$")
CHUNK_IDX_GROUP_PATTERN = re.compile(r"^chunk_idx=(\d+)$")


class RetentionSamplingResult(NamedTuple):
    target_rta: NDArray[np.float32]
    metadata: Dict[str, NDArray[Any]]


class _RetentionRowReference(NamedTuple):
    num_layers: int
    source_index: int
    chunk_path: str
    relative_index: int


class _ChunkReference(NamedTuple):
    chunk_path: str
    num_rows: int
    source_start_index: int


class _LayerReference(NamedTuple):
    chunk_references: List[_ChunkReference]
    num_rows: int


def sample_retention_targets(
    input_dataset_path: str,
    train_num_rows: int,
    validation_num_rows: int,
    seed: int,
    test_num_rows: int = 0,
    similarity_filter: Optional[SpectrumSimilarityFilter] = None,
) -> Dict[DatasetType, RetentionSamplingResult]:
    split_counts = {
        DatasetType.TRAIN: train_num_rows,
        DatasetType.VALIDATION: validation_num_rows,
        DatasetType.TEST: test_num_rows,
    }
    seeds = np.random.SeedSequence(seed).spawn(len(split_counts))
    results = {
        split: sample_retention_split(
            input_dataset_path,
            split,
            count,
            int(split_seed.generate_state(1)[0]),
            similarity_filter=similarity_filter,
        )
        for (split, count), split_seed in zip(split_counts.items(), seeds, strict=True)
        if split != DatasetType.TEST or count != 0
    }
    if test_num_rows == 0:
        results[DatasetType.TEST] = RetentionSamplingResult(
            results[DatasetType.TRAIN].target_rta[:0],
            _build_retention_metadata([], DatasetType.TEST),
        )
    return results


def sample_retention_split(
    input_dataset_path: str,
    dataset_type: DatasetType,
    num_rows: int,
    seed: int,
    similarity_filter: Optional[SpectrumSimilarityFilter] = None,
) -> RetentionSamplingResult:
    if num_rows < 0:
        raise ValueError(
            f"num_rows must be non-negative. Received num_rows={num_rows}."
        )
    with h5py.File(input_dataset_path, "r") as reader:
        (
            row_references_by_layer,
            num_wavelengths,
        ) = _build_row_references_by_layer(
            reader=reader,
            dataset_type=dataset_type,
        )
        rng = np.random.default_rng(seed)
        selected_row_references = _sample_row_references(
            row_references_by_layer=row_references_by_layer,
            requested_num_rows=num_rows,
            rng=rng,
            sample_filtered_layer=(
                partial(
                    _sample_filtered_layer,
                    reader,
                    dataset_type,
                    num_wavelengths,
                    similarity_filter,
                )
                if similarity_filter is not None
                else None
            ),
        )
        target_rta = _read_target_rta(
            reader=reader,
            selected_row_references=selected_row_references,
            num_wavelengths=num_wavelengths,
        )
    metadata = _build_retention_metadata(
        selected_row_references=selected_row_references,
        dataset_type=dataset_type,
    )
    return RetentionSamplingResult(target_rta=target_rta, metadata=metadata)


def _build_row_references_by_layer(
    reader: h5py.File, dataset_type: DatasetType
) -> Tuple[Dict[int, _LayerReference], int]:
    split_name = dataset_type.name
    if split_name not in reader:
        raise ValueError(
            f"Split {split_name} is missing in source dataset for retention sampling."
        )

    layer_references_by_layer: Dict[int, _LayerReference] = {}
    num_wavelengths = -1
    running_source_index = 0
    split_group = reader[split_name]
    if (
        len(split_group) == 0
        and split_group.attrs.get("num_rows") == 0
        and "wavelengths_um" in reader.attrs
    ):
        return {}, len(reader.attrs["wavelengths_um"])
    numeric_layer_values_and_keys = []
    for num_layers_key in split_group.keys():
        parsed_num_layers = _parse_numeric_num_layers_key(num_layers_key=num_layers_key)
        if parsed_num_layers is None:
            continue
        numeric_layer_values_and_keys.append((parsed_num_layers, num_layers_key))
    numeric_layer_values_and_keys.sort(key=lambda pair: pair[0])

    for parsed_num_layers, num_layers_key in numeric_layer_values_and_keys:
        num_layers_group = split_group[num_layers_key]
        if not isinstance(num_layers_group, h5py.Group):
            raise ValueError(f"Expected {split_name}/{num_layers_key} to be a group.")
        chunk_idx_values_and_keys = []
        for chunk_idx_key in num_layers_group.keys():
            parsed_chunk_idx = _parse_numeric_chunk_idx_key(chunk_idx_key=chunk_idx_key)
            if parsed_chunk_idx is None:
                continue
            chunk_idx_values_and_keys.append((parsed_chunk_idx, chunk_idx_key))
        chunk_idx_values_and_keys.sort(key=lambda pair: pair[0])

        chunk_references: List[_ChunkReference] = []
        num_rows_for_layer = 0
        for _, chunk_idx_key in chunk_idx_values_and_keys:
            chunk_path = f"{split_name}/{num_layers_key}/{chunk_idx_key}"
            chunk_group = num_layers_group[chunk_idx_key]
            if not isinstance(chunk_group, h5py.Group):
                raise ValueError(f"Expected {chunk_path} to be a group.")
            if "RTA" not in chunk_group:
                raise ValueError(
                    f"Missing RTA dataset in source chunk path={chunk_path}."
                )
            rta_dataset = chunk_group["RTA"]
            if rta_dataset.ndim != 3 or int(rta_dataset.shape[2]) != 3:
                raise ValueError(
                    "Expected source RTA dataset shape [N, W, 3]. "
                    f"Received shape={rta_dataset.shape} in path={chunk_path}."
                )
            if num_wavelengths < 0:
                num_wavelengths = int(rta_dataset.shape[1])
            if num_wavelengths != int(rta_dataset.shape[1]):
                raise ValueError(
                    "All source chunks must share the same wavelength dimension. "
                    f"Received {rta_dataset.shape[1]} in path={chunk_path}, "
                    f"expected {num_wavelengths}."
                )

            chunk_num_rows = _resolve_chunk_num_rows(
                chunk_group=chunk_group,
                rta_dataset=rta_dataset,
                chunk_path=chunk_path,
            )
            chunk_references.append(
                _ChunkReference(
                    chunk_path=chunk_path,
                    num_rows=chunk_num_rows,
                    source_start_index=running_source_index,
                )
            )
            num_rows_for_layer += chunk_num_rows
            running_source_index += chunk_num_rows
        layer_references_by_layer[parsed_num_layers] = _LayerReference(
            chunk_references=chunk_references, num_rows=num_rows_for_layer
        )

    if len(layer_references_by_layer) == 0:
        raise ValueError(
            f"Split {split_name} does not contain numeric num_layers=<int> groups."
        )
    if num_wavelengths < 0:
        raise ValueError(
            f"Split {split_name} does not contain any chunk data for retention sampling."
        )
    return layer_references_by_layer, num_wavelengths


def _resolve_chunk_num_rows(
    chunk_group: h5py.Group, rta_dataset: h5py.Dataset, chunk_path: str
) -> int:
    if "num_rows" in chunk_group.attrs:
        chunk_num_rows = int(chunk_group.attrs["num_rows"])
    else:
        chunk_num_rows = int(rta_dataset.shape[0])
    if chunk_num_rows < 0:
        raise ValueError(
            f"Chunk num_rows must be non-negative. Received num_rows={chunk_num_rows} "
            f"in path={chunk_path}."
        )
    if chunk_num_rows > int(rta_dataset.shape[0]):
        raise ValueError(
            f"Chunk num_rows={chunk_num_rows} exceeds RTA rows={rta_dataset.shape[0]} "
            f"in path={chunk_path}."
        )
    return chunk_num_rows


def _parse_numeric_num_layers_key(num_layers_key: str) -> Optional[int]:
    match = NUM_LAYERS_GROUP_PATTERN.match(num_layers_key)
    if match is None:
        return None
    return int(match.group(1))


def _parse_numeric_chunk_idx_key(chunk_idx_key: str) -> Optional[int]:
    match = CHUNK_IDX_GROUP_PATTERN.match(chunk_idx_key)
    if match is None:
        return None
    return int(match.group(1))


def _sample_filtered_layer(
    reader: h5py.File,
    dataset_type: DatasetType,
    num_wavelengths: int,
    similarity_filter: SpectrumSimilarityFilter,
    num_layers: int,
    layer_reference: _LayerReference,
    requested: int,
    rng: np.random.Generator,
) -> List[_RetentionRowReference]:
    positions = rng.permutation(layer_reference.num_rows)
    selected: List[_RetentionRowReference] = []
    offset = 0
    while len(selected) < requested and offset < len(positions):
        count = min(512, requested - len(selected), len(positions) - offset)
        candidates = _resolve_sampled_positions_to_row_references(
            num_layers, positions[offset : offset + count], layer_reference
        )
        spectra = _read_target_rta(reader, candidates, num_wavelengths)
        mask = similarity_filter.accept(spectra)
        selected.extend(
            row for row, accepted in zip(candidates, mask, strict=True) if accepted
        )
        offset += count
    if len(selected) != requested:
        raise ValueError(
            f"Insufficient distinct retention spectra for {dataset_type.name}, {num_layers} layers: "
            f"requested {requested}, accepted {len(selected)}, attempted {offset}."
        )
    return selected


def _sample_row_references(
    row_references_by_layer: Dict[int, _LayerReference],
    requested_num_rows: int,
    rng: np.random.Generator,
    sample_filtered_layer: Optional[
        Callable[
            [int, _LayerReference, int, np.random.Generator],
            List[_RetentionRowReference],
        ]
    ] = None,
) -> List[_RetentionRowReference]:
    available_counts_by_layer = {
        num_layers: layer_reference.num_rows
        for num_layers, layer_reference in row_references_by_layer.items()
    }
    total_available_rows = int(sum(available_counts_by_layer.values()))
    if requested_num_rows > total_available_rows:
        raise ValueError(
            "Requested retention rows exceed available rows. "
            f"requested_num_rows={requested_num_rows}, "
            f"total_available_rows={total_available_rows}."
        )
    if requested_num_rows == 0:
        return []

    layer_values = sorted(row_references_by_layer.keys())
    allocation_by_layer = _compute_layer_allocation(
        layer_values=layer_values,
        available_counts_by_layer=available_counts_by_layer,
        requested_num_rows=requested_num_rows,
    )
    selected_row_references: List[_RetentionRowReference] = []
    for num_layers in layer_values:
        rows_to_sample = allocation_by_layer[num_layers]
        if rows_to_sample == 0:
            continue
        layer_reference = row_references_by_layer[num_layers]
        if sample_filtered_layer is not None:
            selected_row_references.extend(
                sample_filtered_layer(num_layers, layer_reference, rows_to_sample, rng)
            )
            continue
        sampled_positions = np.sort(
            rng.choice(layer_reference.num_rows, size=rows_to_sample, replace=False)
        )
        selected_row_references.extend(
            _resolve_sampled_positions_to_row_references(
                num_layers=num_layers,
                sampled_positions=sampled_positions,
                layer_reference=layer_reference,
            )
        )
    selected_row_references.sort(key=lambda row_reference: row_reference.source_index)
    _validate_no_duplicate_source_indices(
        selected_row_references=selected_row_references
    )
    return selected_row_references


def _resolve_sampled_positions_to_row_references(
    num_layers: int,
    sampled_positions: NDArray[np.int64],
    layer_reference: _LayerReference,
) -> List[_RetentionRowReference]:
    chunk_cumulative_counts = np.cumsum(
        [
            chunk_reference.num_rows
            for chunk_reference in layer_reference.chunk_references
        ]
    )
    chunk_indices = np.searchsorted(
        chunk_cumulative_counts, sampled_positions, side="right"
    )
    sampled_row_references: List[_RetentionRowReference] = []
    for sampled_position, chunk_index in zip(sampled_positions, chunk_indices):
        chunk_reference = layer_reference.chunk_references[int(chunk_index)]
        previous_chunk_cumulative_count = (
            0
            if int(chunk_index) == 0
            else int(chunk_cumulative_counts[int(chunk_index) - 1])
        )
        relative_index = int(sampled_position - previous_chunk_cumulative_count)
        sampled_row_references.append(
            _RetentionRowReference(
                num_layers=num_layers,
                source_index=chunk_reference.source_start_index + relative_index,
                chunk_path=chunk_reference.chunk_path,
                relative_index=relative_index,
            )
        )
    return sampled_row_references


def _compute_layer_allocation(
    layer_values: List[int],
    available_counts_by_layer: Dict[int, int],
    requested_num_rows: int,
) -> Dict[int, int]:
    if len(layer_values) == 0:
        raise ValueError("Cannot compute layer allocations without numeric layer bins.")
    if requested_num_rows < 0:
        raise ValueError(f"requested_num_rows must be >= 0. Got {requested_num_rows}.")
    total_available = sum(
        int(available_counts_by_layer[num_layers]) for num_layers in layer_values
    )
    if requested_num_rows > total_available:
        raise ValueError(
            "requested_num_rows exceeds total availability for provided layers. "
            f"requested_num_rows={requested_num_rows}, "
            f"total_available={total_available}."
        )

    base_quota = requested_num_rows // len(layer_values)
    remainder = requested_num_rows % len(layer_values)
    layer_values_desc = sorted(layer_values, reverse=True)
    allocation_by_layer: Dict[int, int] = {}
    shortfall = 0
    for index, num_layers in enumerate(layer_values_desc):
        desired_count = base_quota + (1 if index < remainder else 0)
        available_count = int(available_counts_by_layer[num_layers])
        allocation_by_layer[num_layers] = min(desired_count, available_count)
        shortfall += desired_count - allocation_by_layer[num_layers]

    for _ in range(requested_num_rows):
        if shortfall == 0:
            break
        for num_layers in layer_values_desc:
            if shortfall == 0:
                break
            if allocation_by_layer[num_layers] >= int(
                available_counts_by_layer[num_layers]
            ):
                continue
            allocation_by_layer[num_layers] += 1
            shortfall -= 1
    if shortfall > 0:
        raise RuntimeError(
            "Internal error: could not redistribute shortfall despite verified "
            "total availability. "
            f"requested_num_rows={requested_num_rows}, "
            f"total_available={total_available}."
        )
    return allocation_by_layer


def _validate_no_duplicate_source_indices(
    selected_row_references: List[_RetentionRowReference],
) -> None:
    source_indices = [
        row_reference.source_index for row_reference in selected_row_references
    ]
    if len(source_indices) != len(set(source_indices)):
        raise RuntimeError(
            "Retention sampler selected duplicate source indices in one split."
        )


def _read_target_rta(
    reader: h5py.File,
    selected_row_references: List[_RetentionRowReference],
    num_wavelengths: int,
) -> NDArray[np.float32]:
    target_rta = np.zeros(
        (len(selected_row_references), num_wavelengths, 3), dtype=np.float32
    )
    rows_by_chunk_path: Dict[str, List[Tuple[int, int]]] = {}
    for output_index, row_reference in enumerate(selected_row_references):
        if row_reference.chunk_path not in rows_by_chunk_path:
            rows_by_chunk_path[row_reference.chunk_path] = []
        rows_by_chunk_path[row_reference.chunk_path].append(
            (output_index, row_reference.relative_index)
        )

    for chunk_path, output_and_relative_indices in rows_by_chunk_path.items():
        output_and_relative_indices = sorted(
            output_and_relative_indices, key=lambda item: item[1]
        )
        output_indices = np.array(
            [item[0] for item in output_and_relative_indices], dtype=np.int64
        )
        relative_indices = np.array(
            [item[1] for item in output_and_relative_indices], dtype=np.int64
        )
        chunk_rta = reader[chunk_path]["RTA"][relative_indices].astype(
            np.float32, copy=False
        )
        target_rta[output_indices] = chunk_rta
    return target_rta


def _build_retention_metadata(
    selected_row_references: List[_RetentionRowReference], dataset_type: DatasetType
) -> Dict[str, NDArray[Any]]:
    num_rows = len(selected_row_references)
    source_indices = np.array(
        [row_reference.source_index for row_reference in selected_row_references],
        dtype=np.int64,
    )
    source_num_layers = np.array(
        [row_reference.num_layers for row_reference in selected_row_references],
        dtype=np.int16,
    )
    return {
        "origin": np.full(num_rows, Origin.RETENTION.value, dtype=np.int8),
        "family_id": np.full(num_rows, FamilyId.NONE.value, dtype=np.int16),
        "variant": np.full(num_rows, Variant.SMOOTH.value, dtype=np.int8),
        "pair_id": np.full(num_rows, PAIR_ID_NONE, dtype=np.int64),
        "retention_source_dataset_type": np.full(
            num_rows, int(dataset_type.value), dtype=np.int8
        ),
        "retention_source_index": source_indices,
        "retention_source_num_layers": source_num_layers,
    }

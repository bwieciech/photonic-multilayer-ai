import bisect
import copy
import json
import mmap
import os
import re
from enum import Enum
from functools import cached_property
from types import TracebackType
from typing import Optional, Tuple, Dict, Any, List, NamedTuple, Type, Union

import h5py
import numpy as np
from numpy.typing import NDArray
from torch.utils.data import Dataset

from multilayerai.dataset.dataset_type import DatasetType
from multilayerai.dataset.split_metadata import file_splits, legacy_dataset_identity
from multilayerai.schema.hdf5_keys import NUM_LAYERS_NONE_GROUP_KEY
from multilayerai.utils.padding import pad_with

NUM_LAYERS_GROUP_PATTERN = re.compile(r"^num_layers=(\d+|None)$")
NUMERIC_NUM_LAYERS_GROUP_PATTERN = re.compile(r"^num_layers=(\d+)$")
CHUNK_IDX_GROUP_PATTERN = re.compile(r"^chunk_idx=(\d+)$")
_H5Obj = Union[h5py.File, h5py.Group]


def _require_scalar_int_attr(obj: _H5Obj, attr: str, context: str) -> int:
    if attr not in obj.attrs:
        raise ValueError(f"Missing required {attr} attribute in {context}.")

    raw_value: Any = obj.attrs[attr]
    if isinstance(raw_value, np.ndarray):
        if raw_value.size != 1:
            raise ValueError(
                f"{context} attribute {attr} must be a scalar. "
                f"Received shape={raw_value.shape}."
            )
        raw_value = raw_value.reshape(()).item()

    if not isinstance(raw_value, (int, np.integer)):
        raise ValueError(
            f"{context} attribute {attr} must be an integer. "
            f"Received type={type(raw_value).__name__}, value={raw_value!r}."
        )

    value = int(raw_value)
    if value < 0:
        raise ValueError(
            f"{context} attribute {attr} must be non-negative. Received {value}."
        )
    return value


def _require_ndim_at_least(ds: h5py.Dataset, ndim: int, context: str) -> None:
    if ds.ndim < ndim:
        raise ValueError(
            f"{context} must have at least {ndim} dimension(s). "
            f"Received shape={ds.shape}."
        )


class NormalizationStats(NamedTuple):
    rta_mean: NDArray[float]
    rta_std: NDArray[float]
    thickness_mean: float
    thickness_std: float


class RTADatasetMode(Enum):
    FULL = "FULL"
    TARGETS = "TARGETS"


class RTASample(NamedTuple):
    materials: NDArray[int]
    thicknesses: NDArray[float]
    num_layers: int
    target_rta: NDArray[float]


class RTATargetSample(NamedTuple):
    target_rta: NDArray[float]


class RTADataset(Dataset):
    def __init__(
        self,
        dataset_path: str,
        cache_data: bool,
        dataset_type: Optional[DatasetType] = None,
        mode: RTADatasetMode = RTADatasetMode.FULL,
    ):
        self._dataset_path = dataset_path
        self._reader = self._open_reader()
        self._max_layers = self._reader.attrs["max_layers"]  # +2 for the inf layers
        self._materials_to_indices = {
            k: int(v)
            for k, v in json.loads(self._reader.attrs["materials_to_indices"]).items()
        }
        self._indices_to_materials = {
            int(k): str(v)
            for k, v in json.loads(self._reader.attrs["indices_to_materials"]).items()
        }
        self._padding_idx = len(self._materials_to_indices)
        self._start_of_structure_idx = len(self._materials_to_indices) + 1
        self._end_of_structure_idx = len(self._materials_to_indices) + 2
        self._dataset_type = dataset_type
        self._mode = mode
        self._dataset_keys = self._resolve_dataset_keys()
        self._validate_num_layers_schema()
        self._validate_dataset_metadata_targets_mode()
        (
            self._index_mapping_keys,
            self._index_mapping_values,
        ) = self._create_index_mapping_sorted()
        if dataset_type is not None:
            self._num_rows = _require_scalar_int_attr(
                self._reader[dataset_type.name],
                "num_rows",
                context=f"split {dataset_type.name}",
            )
        else:
            self._num_rows = _require_scalar_int_attr(
                self._reader, "num_rows", context="dataset root"
            )
        self._cache_data = cache_data
        self._cache = {} if cache_data else None
        if cache_data:
            self._prepopulate_cache()

    def __getitem__(self, index: int) -> Union[RTASample, RTATargetSample]:
        if index < 0:
            index += self._num_rows
        if not 0 <= index < self._num_rows:
            raise IndexError("Dataset index out of range.")
        if self._cache_data:
            return self._cache[index]

        (
            dataset_type_key,
            num_layers_key,
            chunk_idx_key,
        ), relative_index = self._get_key_and_relative_index(index)
        group_reader = self._reader[dataset_type_key][num_layers_key][chunk_idx_key]
        target_rta = group_reader["RTA"][relative_index]
        if self._mode == RTADatasetMode.TARGETS:
            return RTATargetSample(target_rta=target_rta)

        num_layers = self._parse_numeric_num_layers_key(num_layers_key=num_layers_key)
        materials = np.concatenate(
            (
                pad_with(
                    group_reader["structures_materials"][
                        relative_index, : num_layers + 2
                    ],
                    l_element=self._start_of_structure_idx,
                    r_element=self._end_of_structure_idx,
                ),
                np.full(self._max_layers - num_layers, self.padding_idx),
            )
        )
        thicknesses = np.concatenate(
            (
                pad_with(
                    np.nan_to_num(
                        group_reader["structures_thicknesses"][
                            relative_index, : num_layers + 2
                        ],
                        posinf=0,
                    ),
                    l_element=0,
                    r_element=0,
                ),
                np.zeros(self._max_layers - num_layers),
            )
        )
        return RTASample(
            materials=materials,
            thicknesses=thicknesses,
            num_layers=num_layers,
            target_rta=target_rta,
        )

    def compute_normalization_stats(self) -> NormalizationStats:
        if self._dataset_type != DatasetType.TRAIN:
            raise ValueError(
                "Normalization stats require a dataset instance for the training split."
            )
        dataset_key = self._dataset_type.name
        if dataset_key not in self._reader:
            raise RuntimeError(f"Missing split {dataset_key} in dataset.")

        # Initialize after the first chunk to match the observed RTA shape without extra reads.
        rta_sum = None
        rta_sum_squared = None
        rta_count = None

        thickness_sum = 0.0
        thickness_sum_squared = 0.0
        thickness_count = 0

        for num_layers_key in self._reader[dataset_key]:
            for chunk_idx_key in self._reader[dataset_key][num_layers_key]:
                group_reader = self._reader[dataset_key][num_layers_key][chunk_idx_key]
                chunk_path = f"{dataset_key}/{num_layers_key}/{chunk_idx_key}"
                num_rows = _require_scalar_int_attr(
                    group_reader,
                    "num_rows",
                    context=f"chunk {chunk_path}",
                )
                rta = group_reader["RTA"][:num_rows]
                rta_finite = np.isfinite(rta)
                rta_values = np.where(rta_finite, rta, 0.0).astype(np.float64)
                if rta_values.ndim == 3:
                    if rta_values.shape[-1] != 3:
                        raise RuntimeError(
                            f"Invalid RTA shape in dataset: {rta_values.shape}"
                        )
                    rta_flat = rta_values.reshape(-1, 3)
                    rta_finite_flat = rta_finite.reshape(-1, 3)
                elif rta_values.ndim == 2:
                    if rta_values.shape[-1] % 3 != 0:
                        raise RuntimeError(
                            f"Invalid RTA shape in dataset: {rta_values.shape}"
                        )
                    rta_flat = rta_values.reshape(-1, 3)
                    rta_finite_flat = rta_finite.reshape(-1, 3)
                else:
                    raise RuntimeError(
                        f"Invalid RTA shape in dataset: {rta_values.shape}"
                    )

                if rta_sum is None:
                    rta_sum = rta_flat.sum(axis=0)
                    rta_sum_squared = (rta_flat**2).sum(axis=0)
                    rta_count = rta_finite_flat.sum(axis=0)
                else:
                    rta_sum += rta_flat.sum(axis=0)
                    rta_sum_squared += (rta_flat**2).sum(axis=0)
                    rta_count += rta_finite_flat.sum(axis=0)

                if "structures_thicknesses" in group_reader:
                    thicknesses = group_reader["structures_thicknesses"][:num_rows]
                    finite_thicknesses = thicknesses[np.isfinite(thicknesses)]
                    if finite_thicknesses.size > 0:
                        thickness_sum += float(finite_thicknesses.sum())
                        thickness_sum_squared += float((finite_thicknesses**2).sum())
                        thickness_count += int(finite_thicknesses.size)

        if rta_sum is None or rta_count is None:
            raise RuntimeError(f"No data found for split {dataset_key}.")

        rta_count_safe = np.where(rta_count == 0, 1, rta_count)
        rta_mean = rta_sum / rta_count_safe
        rta_var = (
            rta_sum_squared / rta_count_safe
        ) - rta_mean**2  # Var(X) = E[X^2] - (E[X])^2
        rta_std = np.sqrt(
            np.maximum(rta_var, 0.0)
        )  # To avoid tiny negative values from floating‑point error
        rta_std = np.where(rta_std == 0, 1.0, rta_std)

        if thickness_count == 0:
            thickness_mean = 0.0
            thickness_std = 1.0
        else:
            thickness_mean = thickness_sum / thickness_count
            thickness_var = (
                thickness_sum_squared / thickness_count
            ) - thickness_mean**2
            thickness_std = np.sqrt(max(thickness_var, 0.0))
            if thickness_std == 0:
                thickness_std = 1.0

        return NormalizationStats(
            rta_mean=rta_mean,
            rta_std=rta_std,
            thickness_mean=thickness_mean,
            thickness_std=thickness_std,
        )

    @cached_property
    def dataset_id(self) -> str:
        if "dataset_id" in self._reader.attrs:
            return str(self._reader.attrs["dataset_id"])
        return legacy_dataset_identity(self._legacy_image)

    @property
    def wavelengths_um(self):
        return self._reader.attrs["wavelengths_um"]

    @property
    def num_wavelengths(self) -> int:
        return int(len(self._reader.attrs["wavelengths_um"]))

    @property
    def num_tokens(self):
        return len(self._materials_to_indices) + 3

    @property
    def padding_idx(self):
        return self._padding_idx

    @property
    def start_of_structure_idx(self):
        return self._start_of_structure_idx

    @property
    def end_of_structure_idx(self):
        return self._end_of_structure_idx

    @property
    def max_layers(self) -> int:
        return int(self._max_layers)

    @property
    def materials_to_indices(self):
        return copy.deepcopy(self._materials_to_indices)

    @property
    def indices_to_materials(self) -> Dict[int, str]:
        return copy.deepcopy(self._indices_to_materials)

    @property
    def cache_data(self) -> bool:
        return self._cache_data

    def __len__(self) -> int:
        return self._num_rows

    def close(self) -> None:
        if self._reader is not None:
            self._reader.close()
            self._reader = None
        if self._legacy_image is not None:
            self._legacy_image.close()

    def __enter__(self) -> "RTADataset":
        return self

    def __exit__(
        self,
        exception_type: Optional[Type[BaseException]],
        exception_value: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        _ = exception_type
        _ = exception_value
        _ = traceback
        self.close()

    def __getstate__(self) -> Dict[str, Any]:
        # Spawned workers open independent HDF5 readers in __setstate__.
        return {**self.__dict__, "_reader": None, "_legacy_image": None}

    def __setstate__(self, state: Dict[str, Any]):
        expected_snapshot = state.get("_snapshot")
        self.__dict__ = state
        self._reader = self._open_reader()
        if expected_snapshot is not None and self._snapshot != expected_snapshot:
            self.close()
            raise ValueError("The dataset changed before its reader could be reopened.")

    def _open_reader(self) -> h5py.File:
        self._legacy_image = None
        reader = h5py.File(self._dataset_path, "r")
        if "dataset_id" in reader.attrs:
            self._snapshot = str(reader.attrs["dataset_id"])
            return reader
        reader.close()
        # Pin the legacy bytes so a later atomic replacement cannot change their hash.
        with open(self._dataset_path, "rb") as data:
            stat = os.fstat(data.fileno())
            self._snapshot = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
            self._legacy_image = mmap.mmap(data.fileno(), 0, access=mmap.ACCESS_READ)
        return h5py.File(self._legacy_image, "r")

    def _create_index_mapping_sorted(
        self,
    ) -> Tuple[List[int], List[Tuple[str, str, str]]]:
        start_indices = []
        keys = []
        running_mapping_start = 0
        rows_by_split: Dict[str, int] = {
            dataset_key: 0 for dataset_key in self._dataset_keys
        }
        split_num_rows_by_key: Dict[str, int] = {}

        for dataset_key in self._dataset_keys:
            split_group = self._reader[dataset_key]
            split_num_rows_by_key[dataset_key] = _require_scalar_int_attr(
                split_group, "num_rows", context=f"split {dataset_key}"
            )
            for num_layers_key in self._sorted_num_layers_keys(split_group=split_group):
                num_layers_group = split_group[num_layers_key]
                for chunk_idx_key in self._sorted_chunk_idx_keys(
                    num_layers_group=num_layers_group
                ):
                    chunk_group = num_layers_group[chunk_idx_key]
                    chunk_path = f"{dataset_key}/{num_layers_key}/{chunk_idx_key}"
                    num_rows = _require_scalar_int_attr(
                        chunk_group,
                        "num_rows",
                        context=f"chunk {chunk_path}",
                    )
                    if "RTA" not in chunk_group:
                        raise ValueError(
                            "Missing required RTA dataset in chunk path "
                            f"{chunk_path}."
                        )
                    if "dataset_type" not in chunk_group:
                        raise ValueError(
                            "Missing required dataset_type dataset in chunk path "
                            f"{chunk_path}."
                        )
                    rta_ds = chunk_group["RTA"]
                    _require_ndim_at_least(
                        rta_ds,
                        ndim=1,
                        context=f"RTA dataset in chunk {chunk_path}",
                    )
                    rta_rows = int(rta_ds.shape[0])
                    if rta_rows < num_rows:
                        raise ValueError(
                            "Chunk num_rows exceeds RTA rows in chunk path "
                            f"{chunk_path}: "
                            f"num_rows_attr={num_rows}, rta_rows={rta_rows}."
                        )
                    dataset_type_ds = chunk_group["dataset_type"]
                    _require_ndim_at_least(
                        dataset_type_ds,
                        ndim=1,
                        context=f"dataset_type dataset in chunk {chunk_path}",
                    )
                    dataset_type_rows = int(dataset_type_ds.shape[0])
                    if dataset_type_rows < num_rows:
                        raise ValueError(
                            "Chunk num_rows exceeds dataset_type rows in chunk path "
                            f"{chunk_path}: "
                            f"num_rows_attr={num_rows}, "
                            f"dataset_type_rows={dataset_type_rows}."
                        )
                    if self._mode == RTADatasetMode.FULL:
                        for dataset_name in (
                            "structures_materials",
                            "structures_thicknesses",
                        ):
                            if dataset_name not in chunk_group:
                                raise ValueError(
                                    f"Missing required {dataset_name} dataset in chunk "
                                    f"path {chunk_path}."
                                )
                            structure_ds = chunk_group[dataset_name]
                            _require_ndim_at_least(
                                structure_ds,
                                ndim=1,
                                context=f"{dataset_name} dataset in chunk {chunk_path}",
                            )
                            if int(structure_ds.shape[0]) < num_rows:
                                raise ValueError(
                                    f"Chunk num_rows exceeds {dataset_name} rows in "
                                    f"chunk path {chunk_path}."
                                )

                    rows_by_split[dataset_key] += num_rows
                    start_indices.append(running_mapping_start)
                    keys.append((dataset_key, num_layers_key, chunk_idx_key))
                    running_mapping_start += num_rows

        for dataset_key, counted_num_rows in rows_by_split.items():
            expected_num_rows = split_num_rows_by_key[dataset_key]
            if expected_num_rows != counted_num_rows:
                raise ValueError(
                    "Split num_rows attribute mismatch. "
                    f"Split={dataset_key}, attrs_num_rows={expected_num_rows}, "
                    f"sum_chunk_num_rows={counted_num_rows}."
                )

        if self._dataset_type is None:
            expected_total_num_rows = _require_scalar_int_attr(
                self._reader, "num_rows", context="dataset root"
            )
            counted_total_num_rows = int(sum(rows_by_split.values()))
            if expected_total_num_rows != counted_total_num_rows:
                raise ValueError(
                    "Root num_rows attribute mismatch. "
                    f"attrs_num_rows={expected_total_num_rows}, "
                    f"sum_split_num_rows={counted_total_num_rows}."
                )

        return start_indices, keys

    def _get_key_and_relative_index(
        self, index: int
    ) -> Tuple[Tuple[str, str, str], int]:
        pos = bisect.bisect_right(self._index_mapping_keys, index) - 1
        return self._index_mapping_values[pos], index - self._index_mapping_keys[pos]

    def _prepopulate_cache(self) -> None:
        for offset, (dataset_key, num_layers_key, chunk_idx_key) in zip(
            self._index_mapping_keys, self._index_mapping_values
        ):
            group_reader = self._reader[dataset_key][num_layers_key][chunk_idx_key]
            chunk_path = f"{dataset_key}/{num_layers_key}/{chunk_idx_key}"
            num_rows = _require_scalar_int_attr(
                group_reader,
                "num_rows",
                context=f"chunk {chunk_path}",
            )
            RTA = group_reader["RTA"][:num_rows]
            if self._mode == RTADatasetMode.TARGETS:
                for relative_index in range(num_rows):
                    self._cache[offset + relative_index] = RTATargetSample(
                        target_rta=RTA[relative_index]
                    )
                continue

            num_layers = self._parse_numeric_num_layers_key(
                num_layers_key=num_layers_key
            )
            materials = np.concatenate(
                (
                    pad_with(
                        group_reader["structures_materials"][
                            :num_rows, : num_layers + 2
                        ],
                        l_element=self._start_of_structure_idx,
                        r_element=self._end_of_structure_idx,
                    ),
                    np.full(
                        (num_rows, self._max_layers - num_layers), self.padding_idx
                    ),
                ),
                axis=1,
            )
            thicknesses = np.concatenate(
                (
                    pad_with(
                        np.nan_to_num(
                            group_reader["structures_thicknesses"][
                                :num_rows, : num_layers + 2
                            ],
                            posinf=0,
                        ),
                        l_element=0,
                        r_element=0,
                    ),
                    np.zeros((num_rows, self._max_layers - num_layers)),
                ),
                axis=1,
            )
            for relative_index in range(num_rows):
                self._cache[offset + relative_index] = RTASample(
                    materials=materials[relative_index],
                    thicknesses=thicknesses[relative_index],
                    num_layers=num_layers,
                    target_rta=RTA[relative_index],
                )

    @staticmethod
    def available_splits(dataset_path: str) -> Tuple[DatasetType, ...]:
        with h5py.File(dataset_path, "r") as reader:
            return file_splits(reader)

    def _resolve_dataset_keys(self) -> List[str]:
        if self._dataset_type is None:
            return [split.name for split in file_splits(self._reader)]
        key = self._dataset_type.name
        if key not in self._reader:
            raise ValueError(f"Missing split {key} in dataset.")
        return [key]

    def _validate_num_layers_schema(self) -> None:
        for dataset_key in self._dataset_keys:
            num_layers_keys = list(self._reader[dataset_key].keys())
            invalid_num_layers_keys = [
                key
                for key in num_layers_keys
                if NUM_LAYERS_GROUP_PATTERN.match(key) is None
            ]
            if len(invalid_num_layers_keys) > 0:
                raise ValueError(
                    f"Invalid num_layers group keys in split {dataset_key}: "
                    f"{invalid_num_layers_keys}."
                )

            has_none_groups = NUM_LAYERS_NONE_GROUP_KEY in num_layers_keys
            has_numeric_groups = any(
                self._is_numeric_num_layers_key(num_layers_key=key)
                for key in num_layers_keys
            )

            if self._mode == RTADatasetMode.FULL and has_none_groups:
                raise ValueError(
                    f"RTADatasetMode.FULL does not support {NUM_LAYERS_NONE_GROUP_KEY} "
                    f"in split {dataset_key}."
                )

            if (
                self._mode == RTADatasetMode.TARGETS
                and has_none_groups
                and has_numeric_groups
            ):
                raise ValueError(
                    f"RTADatasetMode.TARGETS does not support mixed num_layers schema "
                    f"in split {dataset_key}: both {NUM_LAYERS_NONE_GROUP_KEY} and "
                    "numeric num_layers groups are present."
                )

    def _validate_dataset_metadata_targets_mode(self) -> None:
        if self._mode != RTADatasetMode.TARGETS:
            return
        has_none_only_schema = any(
            NUM_LAYERS_NONE_GROUP_KEY in self._reader[dataset_key]
            for dataset_key in self._dataset_keys
        )
        if not has_none_only_schema:
            return
        schema_version = int(self._reader.attrs.get("targets_schema_version", 0))
        if schema_version != 1:
            raise ValueError(
                "Unsupported targets schema version. "
                f"Expected 1, got {schema_version}."
            )

    def _sorted_num_layers_keys(self, split_group: h5py.Group) -> List[str]:
        num_layers_keys = list(split_group.keys())
        if NUM_LAYERS_NONE_GROUP_KEY in num_layers_keys:
            if len(num_layers_keys) != 1:
                raise ValueError(
                    "Mixed num_layers schema is not allowed when "
                    f"{NUM_LAYERS_NONE_GROUP_KEY} is present."
                )
            return [NUM_LAYERS_NONE_GROUP_KEY]

        numeric_num_layers_values_and_keys = [
            (
                self._parse_numeric_num_layers_key(num_layers_key=num_layers_key),
                num_layers_key,
            )
            for num_layers_key in num_layers_keys
        ]
        numeric_num_layers_values_and_keys.sort(key=lambda item: item[0])
        return [key for _, key in numeric_num_layers_values_and_keys]

    def _sorted_chunk_idx_keys(self, num_layers_group: h5py.Group) -> List[str]:
        chunk_idx_values_and_keys = []
        for chunk_idx_key in num_layers_group.keys():
            match = CHUNK_IDX_GROUP_PATTERN.match(chunk_idx_key)
            if match is None:
                raise ValueError(
                    f"Unexpected chunk group key under num_layers group: {chunk_idx_key}."
                )
            chunk_idx_values_and_keys.append((int(match.group(1)), chunk_idx_key))
        chunk_idx_values_and_keys.sort(key=lambda item: item[0])
        return [key for _, key in chunk_idx_values_and_keys]

    @staticmethod
    def _is_numeric_num_layers_key(num_layers_key: str) -> bool:
        return NUMERIC_NUM_LAYERS_GROUP_PATTERN.match(num_layers_key) is not None

    @staticmethod
    def _parse_numeric_num_layers_key(num_layers_key: str) -> int:
        match = NUMERIC_NUM_LAYERS_GROUP_PATTERN.match(num_layers_key)
        if match is None:
            raise ValueError(f"Invalid numeric num_layers group key: {num_layers_key}")
        return int(match.group(1))

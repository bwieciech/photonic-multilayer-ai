import json
import os
import tempfile
import unittest

import h5py
import numpy as np

from multilayerai.dataset import RTADataset, RTADatasetMode, RTATargetSample
from multilayerai.dataset.dataset_type import DatasetType


def _build_target_rta(num_rows: int) -> np.ndarray:
    reflectivity = np.full((num_rows, 3), 0.7, dtype=np.float32)
    transmissivity = np.zeros((num_rows, 3), dtype=np.float32)
    absorptivity = 1.0 - reflectivity
    return np.stack((reflectivity, transmissivity, absorptivity), axis=-1)


def _write_root_attrs(
    writer: h5py.File, num_rows: int, targets_schema_version: int = 1
) -> None:
    writer.attrs["max_layers"] = 4
    writer.attrs["num_rows"] = int(num_rows)
    writer.attrs["wavelengths_um"] = np.array([3.0, 4.0, 5.0], dtype=np.float32)
    writer.attrs["materials_to_indices"] = json.dumps({"Air": 0, "Ge": 1})
    writer.attrs["indices_to_materials"] = json.dumps({"0": "Air", "1": "Ge"})
    writer.attrs["dataset_type_to_index"] = json.dumps({"TRAIN": 0, "VALIDATION": 1})
    writer.attrs["targets_schema_version"] = int(targets_schema_version)


def _write_targets_chunk(
    split_group: h5py.Group,
    num_layers_key: str,
    dataset_type: DatasetType,
    chunk_idx: int,
    num_rows: int,
) -> None:
    num_layers_group = split_group.create_group(num_layers_key)
    chunk_group = num_layers_group.create_group(f"chunk_idx={chunk_idx}")
    chunk_group.attrs["num_rows"] = int(num_rows)
    chunk_group.create_dataset(
        "RTA", data=_build_target_rta(num_rows), dtype=np.float32
    )
    chunk_group.create_dataset(
        "dataset_type",
        data=np.full((num_rows,), int(dataset_type.value), dtype=np.int8),
        dtype=np.int8,
    )


class TestNumLayersGroupValidation(unittest.TestCase):
    def test_full_mode_rejects_num_layers_none_schema(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "none_schema.hdf5")
            with h5py.File(dataset_path, "w") as writer:
                _write_root_attrs(writer=writer, num_rows=2)
                train_group = writer.create_group(DatasetType.TRAIN.name)
                train_group.attrs["num_rows"] = 2
                _write_targets_chunk(
                    split_group=train_group,
                    num_layers_key="num_layers=None",
                    dataset_type=DatasetType.TRAIN,
                    chunk_idx=0,
                    num_rows=2,
                )

            # when / then
            with self.assertRaises(ValueError):
                _ = RTADataset(
                    dataset_path=dataset_path,
                    cache_data=False,
                    dataset_type=DatasetType.TRAIN,
                    mode=RTADatasetMode.FULL,
                )

    def test_targets_mode_rejects_mixed_numeric_and_none_num_layers_groups(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "mixed_schema.hdf5")
            with h5py.File(dataset_path, "w") as writer:
                _write_root_attrs(writer=writer, num_rows=4)
                train_group = writer.create_group(DatasetType.TRAIN.name)
                train_group.attrs["num_rows"] = 4
                _write_targets_chunk(
                    split_group=train_group,
                    num_layers_key="num_layers=None",
                    dataset_type=DatasetType.TRAIN,
                    chunk_idx=0,
                    num_rows=2,
                )
                _write_targets_chunk(
                    split_group=train_group,
                    num_layers_key="num_layers=3",
                    dataset_type=DatasetType.TRAIN,
                    chunk_idx=1,
                    num_rows=2,
                )

            # when / then
            with self.assertRaises(ValueError):
                _ = RTADataset(
                    dataset_path=dataset_path,
                    cache_data=False,
                    dataset_type=DatasetType.TRAIN,
                    mode=RTADatasetMode.TARGETS,
                )

    def test_targets_mode_accepts_none_only_schema(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "targets_only.hdf5")
            with h5py.File(dataset_path, "w") as writer:
                _write_root_attrs(writer=writer, num_rows=3)
                train_group = writer.create_group(DatasetType.TRAIN.name)
                train_group.attrs["num_rows"] = 3
                _write_targets_chunk(
                    split_group=train_group,
                    num_layers_key="num_layers=None",
                    dataset_type=DatasetType.TRAIN,
                    chunk_idx=0,
                    num_rows=3,
                )

            dataset = RTADataset(
                dataset_path=dataset_path,
                cache_data=False,
                dataset_type=DatasetType.TRAIN,
                mode=RTADatasetMode.TARGETS,
            )

            # when
            sample = dataset[0]

            # then
            self.assertIsInstance(sample, RTATargetSample)
            self.assertEqual(sample.target_rta.shape, (3, 3))

    def test_targets_mode_rejects_unsupported_targets_schema_version(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "unsupported_schema.hdf5")
            with h5py.File(dataset_path, "w") as writer:
                _write_root_attrs(writer=writer, num_rows=2, targets_schema_version=999)
                train_group = writer.create_group(DatasetType.TRAIN.name)
                train_group.attrs["num_rows"] = 2
                _write_targets_chunk(
                    split_group=train_group,
                    num_layers_key="num_layers=None",
                    dataset_type=DatasetType.TRAIN,
                    chunk_idx=0,
                    num_rows=2,
                )

            # when / then
            with self.assertRaisesRegex(
                ValueError,
                "Unsupported targets schema version. Expected 1, got 999.",
            ):
                _ = RTADataset(
                    dataset_path=dataset_path,
                    cache_data=False,
                    dataset_type=DatasetType.TRAIN,
                    mode=RTADatasetMode.TARGETS,
                )


if __name__ == "__main__":
    unittest.main()

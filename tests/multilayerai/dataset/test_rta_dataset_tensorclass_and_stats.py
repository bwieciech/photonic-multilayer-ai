import json
import os
import pickle
import shutil
import tempfile
import unittest
from typing import List

import h5py
import numpy as np
from numpy.typing import NDArray
import torch

from multilayerai.dataset import (
    RTADataset,
    RTADatasetMode,
    RTASample,
    RTATargetSample,
    DatasetType,
)
from tests.multilayerai.testutils.target_dataset_fixtures import (
    write_minimal_target_dataset,
)


class TestRTADatasetTensorclassAndStats(unittest.TestCase):

    def test_indexing_respects_logical_rows_in_cached_and_uncached_chunks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "dataset.hdf5")
            rows = write_minimal_target_dataset(path)
            with h5py.File(path, "r+") as file:
                file["TRAIN/num_layers=None/chunk_idx=1"].attrs["num_rows"] = 7
                file["TRAIN"].attrs["num_rows"] = 15
                file.attrs["num_rows"] = 23
            for cached in (True, False):
                with (
                    self.subTest(cached=cached),
                    RTADataset(
                        path,
                        cache_data=cached,
                        dataset_type=DatasetType.TRAIN,
                        mode=RTADatasetMode.TARGETS,
                    ) as dataset,
                ):
                    self.assertEqual(len(list(dataset)), 15)
                    np.testing.assert_array_equal(
                        dataset[-1].target_rta, rows["TRAIN"][14]
                    )
                    for invalid_index in (-16, 15):
                        with self.assertRaises(IndexError):
                            _ = dataset[invalid_index]

    @staticmethod
    def _dataset_path() -> str:
        test_dir = os.path.dirname(os.path.abspath(__file__))
        tests_root = os.path.abspath(os.path.join(test_dir, "..", ".."))
        return os.path.join(tests_root, "assets", "dataset.hdf5")

    def test_get_item_numpy_sample_matches_manual_tensor_conversion(self):
        # given
        dataset = RTADataset(
            self._dataset_path(), cache_data=False, dataset_type=DatasetType.TRAIN
        )
        index = 0

        # when
        sample = dataset[index]
        materials_tensor = torch.as_tensor(sample.materials, dtype=torch.int64)
        thicknesses_tensor = torch.as_tensor(sample.thicknesses, dtype=torch.float32)
        num_layers_tensor = torch.tensor(sample.num_layers, dtype=torch.int64)
        target_rta_tensor = torch.as_tensor(sample.target_rta, dtype=torch.float32)

        # then
        self.assertIsInstance(sample, RTASample)
        np.testing.assert_array_equal(
            materials_tensor.detach().cpu().numpy(), sample.materials
        )
        np.testing.assert_array_equal(
            target_rta_tensor.detach().cpu().numpy(), sample.target_rta
        )
        self.assertEqual(int(num_layers_tensor.item()), sample.num_layers)

        np.testing.assert_allclose(
            thicknesses_tensor.detach().cpu().numpy(),
            sample.thicknesses.astype(np.float32, copy=False),
        )

    def test_get_item_returns_rta_sample_in_full_mode(self):
        # given
        dataset = RTADataset(
            self._dataset_path(),
            cache_data=False,
            dataset_type=DatasetType.TRAIN,
            mode=RTADatasetMode.FULL,
        )

        # when
        sample = dataset[0]

        # then
        self.assertIsInstance(sample, RTASample)
        self.assertEqual(sample.target_rta.shape[-1], 3)
        self.assertGreaterEqual(sample.num_layers, 1)

    def test_get_item_returns_target_sample_in_targets_mode(self):
        # given
        dataset = RTADataset(
            self._dataset_path(),
            cache_data=False,
            dataset_type=DatasetType.TRAIN,
            mode=RTADatasetMode.TARGETS,
        )

        # when
        sample = dataset[0]

        # then
        self.assertIsInstance(sample, RTATargetSample)
        self.assertEqual(sample.target_rta.shape[-1], 3)

    def test_targets_mode_reads_only_rta_when_structures_are_absent(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                train_group = reader[DatasetType.TRAIN.name]
                for num_layers_key in train_group:
                    for chunk_idx_key in train_group[num_layers_key]:
                        chunk_group = train_group[num_layers_key][chunk_idx_key]
                        if "structures_materials" in chunk_group:
                            del chunk_group["structures_materials"]
                        if "structures_thicknesses" in chunk_group:
                            del chunk_group["structures_thicknesses"]

            dataset = RTADataset(
                temp_path,
                cache_data=False,
                dataset_type=DatasetType.TRAIN,
                mode=RTADatasetMode.TARGETS,
            )

            # when
            sample = dataset[0]

            # then
            self.assertIsInstance(sample, RTATargetSample)
            self.assertEqual(sample.target_rta.shape[-1], 3)

    def test_full_mode_rejects_num_layers_none_groups(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                train_group = reader[DatasetType.TRAIN.name]
                first_num_layers_key = next(iter(train_group.keys()))
                train_group.move(first_num_layers_key, "num_layers=None")

            # when & then
            with self.assertRaises(ValueError):
                _ = RTADataset(
                    temp_path,
                    cache_data=False,
                    dataset_type=DatasetType.TRAIN,
                    mode=RTADatasetMode.FULL,
                )

    def test_targets_mode_rejects_mixed_num_layers_groups(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                train_group = reader[DatasetType.TRAIN.name]
                first_num_layers_key = next(iter(train_group.keys()))
                train_group.move(first_num_layers_key, "num_layers=None")

            # when & then
            with self.assertRaises(ValueError):
                _ = RTADataset(
                    temp_path,
                    cache_data=False,
                    dataset_type=DatasetType.TRAIN,
                    mode=RTADatasetMode.TARGETS,
                )

    def test_targets_mode_accepts_none_only_schema(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                for dataset_type in (DatasetType.TRAIN, DatasetType.VALIDATION):
                    split_group = reader[dataset_type.name]
                    split_keys = list(split_group.keys())
                    first_key = split_keys[0]
                    if first_key != "num_layers=None":
                        split_group.move(first_key, "num_layers=None")
                    for num_layers_key in list(split_group.keys()):
                        if num_layers_key != "num_layers=None":
                            del split_group[num_layers_key]
                    chunk_rows = 0
                    none_group = split_group["num_layers=None"]
                    for chunk_key in none_group:
                        chunk_rows += int(none_group[chunk_key].attrs["num_rows"])
                    split_group.attrs["num_rows"] = chunk_rows
                reader.attrs["targets_schema_version"] = 1

            dataset = RTADataset(
                temp_path,
                cache_data=False,
                dataset_type=DatasetType.TRAIN,
                mode=RTADatasetMode.TARGETS,
            )

            # when
            sample = dataset[0]

            # then
            self.assertIsInstance(sample, RTATargetSample)
            self.assertEqual(sample.target_rta.shape[-1], 3)

    def test_targets_mode_enumerates_numeric_num_layers_and_chunk_keys_in_numeric_order(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "ordering_fixture.hdf5")
            with h5py.File(dataset_path, "w") as writer:
                writer.attrs["max_layers"] = 12
                writer.attrs["wavelengths_um"] = np.array([3.0, 4.0], dtype=np.float32)
                writer.attrs["materials_to_indices"] = json.dumps({"Air": 0})
                writer.attrs["indices_to_materials"] = json.dumps({"0": "Air"})
                writer.attrs["dataset_type_to_index"] = json.dumps(
                    {"TRAIN": 0, "VALIDATION": 1}
                )
                writer.attrs["num_rows"] = 3

                train_group = writer.create_group(DatasetType.TRAIN.name)
                train_group.attrs["num_rows"] = 3

                num_layers_ten_group = train_group.create_group("num_layers=10")
                chunk_zero_group = num_layers_ten_group.create_group("chunk_idx=0")
                chunk_zero_group.attrs["num_rows"] = 1
                chunk_zero_group.create_dataset(
                    "RTA",
                    data=np.array(
                        [[[0.10, 0.00, 0.90], [0.10, 0.00, 0.90]]], dtype=np.float32
                    ),
                )
                chunk_zero_group.create_dataset(
                    "dataset_type",
                    data=np.array([DatasetType.TRAIN.value], dtype=np.int8),
                )

                num_layers_two_group = train_group.create_group("num_layers=2")
                chunk_ten_group = num_layers_two_group.create_group("chunk_idx=10")
                chunk_ten_group.attrs["num_rows"] = 1
                chunk_ten_group.create_dataset(
                    "RTA",
                    data=np.array(
                        [[[0.30, 0.00, 0.70], [0.30, 0.00, 0.70]]], dtype=np.float32
                    ),
                )
                chunk_ten_group.create_dataset(
                    "dataset_type",
                    data=np.array([DatasetType.TRAIN.value], dtype=np.int8),
                )
                chunk_two_group = num_layers_two_group.create_group("chunk_idx=2")
                chunk_two_group.attrs["num_rows"] = 1
                chunk_two_group.create_dataset(
                    "RTA",
                    data=np.array(
                        [[[0.20, 0.00, 0.80], [0.20, 0.00, 0.80]]], dtype=np.float32
                    ),
                )
                chunk_two_group.create_dataset(
                    "dataset_type",
                    data=np.array([DatasetType.TRAIN.value], dtype=np.int8),
                )

            dataset = RTADataset(
                dataset_path=dataset_path,
                cache_data=False,
                dataset_type=DatasetType.TRAIN,
                mode=RTADatasetMode.TARGETS,
            )

            # when
            sample_0 = dataset[0]
            sample_1 = dataset[1]
            sample_2 = dataset[2]

            # then
            np.testing.assert_allclose(sample_0.target_rta[:, 0], np.array([0.2, 0.2]))
            np.testing.assert_allclose(sample_1.target_rta[:, 0], np.array([0.3, 0.3]))
            np.testing.assert_allclose(sample_2.target_rta[:, 0], np.array([0.1, 0.1]))

    def test_compute_normalization_stats_matches_training_split_stats(self):
        # given
        dataset_path = self._dataset_path()
        dataset = RTADataset(
            dataset_path, cache_data=False, dataset_type=DatasetType.TRAIN
        )
        rta_blocks: List[NDArray[float]] = []
        thickness_blocks: List[NDArray[float]] = []

        with h5py.File(dataset_path, "r") as reader:
            training_group = reader[DatasetType.TRAIN.name]
            for num_layers_key in training_group:
                for chunk_idx_key in training_group[num_layers_key]:
                    group_reader = training_group[num_layers_key][chunk_idx_key]
                    num_rows = group_reader.attrs["num_rows"]
                    rta_blocks.append(group_reader["RTA"][:num_rows])
                    thicknesses = group_reader["structures_thicknesses"][:num_rows]
                    finite_thicknesses = thicknesses[np.isfinite(thicknesses)]
                    if finite_thicknesses.size > 0:
                        thickness_blocks.append(finite_thicknesses.reshape(-1))

        rta_data = np.concatenate(rta_blocks, axis=0)
        thickness_data = np.concatenate(thickness_blocks, axis=0)
        rta_flat = rta_data.reshape(-1, 3).astype(np.float64)
        expected_rta_mean = rta_flat.mean(axis=0)
        expected_rta_std = rta_flat.std(axis=0)
        expected_thickness_mean = float(thickness_data.mean())
        expected_thickness_std = float(thickness_data.std())

        # when
        stats = dataset.compute_normalization_stats()

        # then
        np.testing.assert_allclose(
            stats.rta_mean, expected_rta_mean, rtol=1e-6, atol=1e-6
        )
        np.testing.assert_allclose(
            stats.rta_std, expected_rta_std, rtol=1e-6, atol=1e-6
        )
        self.assertAlmostEqual(stats.thickness_mean, expected_thickness_mean, places=6)
        self.assertAlmostEqual(stats.thickness_std, expected_thickness_std, places=6)

    def test_compute_normalization_stats_raises_for_non_training_dataset(self):
        # given
        dataset = RTADataset(
            self._dataset_path(), cache_data=False, dataset_type=DatasetType.VALIDATION
        )

        # when & then
        with self.assertRaises(ValueError):
            _ = dataset.compute_normalization_stats()

    def test_compute_normalization_stats_raises_for_missing_training_split(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                del reader[DatasetType.TRAIN.name]
            with h5py.File(temp_path, "r") as reader:
                dataset = RTADataset.__new__(RTADataset)
                dataset._dataset_type = DatasetType.TRAIN
                dataset._reader = reader

                # when & then
                with self.assertRaises(RuntimeError):
                    _ = dataset.compute_normalization_stats()

    def test_compute_normalization_stats_raises_for_invalid_rta_last_dim(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                training_group = reader[DatasetType.TRAIN.name]
                num_layers_key = next(iter(training_group))
                chunk_idx_key = next(iter(training_group[num_layers_key]))
                group_reader = training_group[num_layers_key][chunk_idx_key]
                num_rows = group_reader.attrs["num_rows"]
                rta_data = group_reader["RTA"][:num_rows]
                bad_rta = rta_data[..., :2]
                del group_reader["RTA"]
                group_reader.create_dataset("RTA", data=bad_rta)

            dataset = RTADataset(
                temp_path, cache_data=False, dataset_type=DatasetType.TRAIN
            )

            # when & then
            with self.assertRaises(RuntimeError):
                _ = dataset.compute_normalization_stats()

    def test_compute_normalization_stats_raises_for_invalid_rta_flattened(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                training_group = reader[DatasetType.TRAIN.name]
                num_layers_key = next(iter(training_group))
                chunk_idx_key = next(iter(training_group[num_layers_key]))
                group_reader = training_group[num_layers_key][chunk_idx_key]
                num_rows = group_reader.attrs["num_rows"]
                rta_data = group_reader["RTA"][:num_rows]
                flattened = rta_data.reshape(num_rows, -1)
                bad_rta = flattened[:, :-1]
                del group_reader["RTA"]
                group_reader.create_dataset("RTA", data=bad_rta)

            dataset = RTADataset(
                temp_path, cache_data=False, dataset_type=DatasetType.TRAIN
            )

            # when & then
            with self.assertRaises(RuntimeError):
                _ = dataset.compute_normalization_stats()

    def test_compute_normalization_stats_raises_for_invalid_rta_rank(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                training_group = reader[DatasetType.TRAIN.name]
                num_layers_key = next(iter(training_group))
                chunk_idx_key = next(iter(training_group[num_layers_key]))
                group_reader = training_group[num_layers_key][chunk_idx_key]
                num_rows = group_reader.attrs["num_rows"]
                rta_data = group_reader["RTA"][:num_rows]
                bad_rta = rta_data.reshape(-1)
                del group_reader["RTA"]
                group_reader.create_dataset("RTA", data=bad_rta)

            dataset = RTADataset(
                temp_path, cache_data=False, dataset_type=DatasetType.TRAIN
            )

            # when & then
            with self.assertRaises(RuntimeError):
                _ = dataset.compute_normalization_stats()

    def test_compute_normalization_stats_raises_for_empty_split(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                training_group = reader[DatasetType.TRAIN.name]
                for num_layers_key in list(training_group.keys()):
                    del training_group[num_layers_key]
                training_group.attrs["num_rows"] = 0

            dataset = RTADataset(
                temp_path, cache_data=False, dataset_type=DatasetType.TRAIN
            )

            # when & then
            with self.assertRaises(RuntimeError):
                _ = dataset.compute_normalization_stats()

    def test_compute_normalization_stats_handles_no_finite_thicknesses(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                training_group = reader[DatasetType.TRAIN.name]
                for num_layers_key in training_group:
                    for chunk_idx_key in training_group[num_layers_key]:
                        group_reader = training_group[num_layers_key][chunk_idx_key]
                        thicknesses = group_reader["structures_thicknesses"]
                        thicknesses[...] = np.inf

            dataset = RTADataset(
                temp_path, cache_data=False, dataset_type=DatasetType.TRAIN
            )

            # when
            stats = dataset.compute_normalization_stats()

            # then
            self.assertEqual(stats.thickness_mean, 0.0)
            self.assertEqual(stats.thickness_std, 1.0)

    def test_compute_normalization_stats_handles_zero_thickness_std(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                training_group = reader[DatasetType.TRAIN.name]
                for num_layers_key in training_group:
                    for chunk_idx_key in training_group[num_layers_key]:
                        group_reader = training_group[num_layers_key][chunk_idx_key]
                        thicknesses = group_reader["structures_thicknesses"]
                        thicknesses[...] = 0.5

            dataset = RTADataset(
                temp_path, cache_data=False, dataset_type=DatasetType.TRAIN
            )

            # when
            stats = dataset.compute_normalization_stats()

            # then
            self.assertAlmostEqual(stats.thickness_mean, 0.5, places=6)
            self.assertEqual(stats.thickness_std, 1.0)

    def test_compute_normalization_stats_supports_flattened_rta(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                training_group = reader[DatasetType.TRAIN.name]
                for num_layers_key in training_group:
                    for chunk_idx_key in training_group[num_layers_key]:
                        group_reader = training_group[num_layers_key][chunk_idx_key]
                        num_rows = group_reader.attrs["num_rows"]
                        rta_data = group_reader["RTA"][:num_rows]
                        flattened = rta_data.reshape(num_rows, -1)
                        del group_reader["RTA"]
                        group_reader.create_dataset("RTA", data=flattened)

            rta_blocks: List[NDArray[float]] = []
            with h5py.File(temp_path, "r") as reader:
                training_group = reader[DatasetType.TRAIN.name]
                for num_layers_key in training_group:
                    for chunk_idx_key in training_group[num_layers_key]:
                        group_reader = training_group[num_layers_key][chunk_idx_key]
                        num_rows = group_reader.attrs["num_rows"]
                        rta_blocks.append(group_reader["RTA"][:num_rows])
            rta_flat = (
                np.concatenate(rta_blocks, axis=0).reshape(-1, 3).astype(np.float64)
            )
            expected_rta_mean = rta_flat.mean(axis=0)
            expected_rta_std = rta_flat.std(axis=0)

            dataset = RTADataset(
                temp_path, cache_data=False, dataset_type=DatasetType.TRAIN
            )

            # when
            stats = dataset.compute_normalization_stats()

            # then
            np.testing.assert_allclose(
                stats.rta_mean, expected_rta_mean, rtol=1e-6, atol=1e-6
            )
            np.testing.assert_allclose(
                stats.rta_std, expected_rta_std, rtol=1e-6, atol=1e-6
            )

    def test_cache_data_prepopulates_cache(self):
        # given
        dataset = RTADataset(
            self._dataset_path(), cache_data=True, dataset_type=DatasetType.TRAIN
        )

        # when
        _ = dataset[0]
        cache_len = len(dataset._cache)

        # then
        self.assertTrue(dataset.cache_data)
        self.assertEqual(cache_len, len(dataset))

    def test_cache_data_prepopulates_cache_in_targets_mode(self):
        # given
        dataset = RTADataset(
            self._dataset_path(),
            cache_data=True,
            dataset_type=DatasetType.TRAIN,
            mode=RTADatasetMode.TARGETS,
        )

        # when
        sample = dataset[0]
        cache_len = len(dataset._cache)

        # then
        self.assertIsInstance(sample, RTATargetSample)
        self.assertTrue(dataset.cache_data)
        self.assertEqual(cache_len, len(dataset))

    def test_constructor_raises_for_missing_requested_split(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                del reader[DatasetType.TRAIN.name]

            # when & then
            with self.assertRaises(ValueError):
                _ = RTADataset(
                    temp_path,
                    cache_data=False,
                    dataset_type=DatasetType.TRAIN,
                )

    def test_constructor_raises_for_invalid_num_layers_group_name(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                train_group = reader[DatasetType.TRAIN.name]
                train_group.move(next(iter(train_group.keys())), "invalid_group_name")

            # when & then
            with self.assertRaises(ValueError):
                _ = RTADataset(
                    temp_path,
                    cache_data=False,
                    dataset_type=DatasetType.TRAIN,
                    mode=RTADatasetMode.TARGETS,
                )

    def test_constructor_raises_when_chunk_num_rows_attribute_is_missing(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                training_group = reader[DatasetType.TRAIN.name]
                num_layers_key = next(iter(training_group))
                chunk_idx_key = next(iter(training_group[num_layers_key]))
                chunk_group = training_group[num_layers_key][chunk_idx_key]
                chunk_path = (
                    f"{DatasetType.TRAIN.name}/{num_layers_key}/{chunk_idx_key}"
                )
                del chunk_group.attrs["num_rows"]

            # when & then
            with self.assertRaises(ValueError) as context:
                _ = RTADataset(
                    temp_path,
                    cache_data=False,
                    dataset_type=DatasetType.TRAIN,
                    mode=RTADatasetMode.TARGETS,
                )
            self.assertEqual(
                str(context.exception),
                f"Missing required num_rows attribute in chunk {chunk_path}.",
            )

    def test_constructor_raises_when_chunk_num_rows_attribute_and_rta_are_missing(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                training_group = reader[DatasetType.TRAIN.name]
                num_layers_key = next(iter(training_group))
                chunk_idx_key = next(iter(training_group[num_layers_key]))
                chunk_group = training_group[num_layers_key][chunk_idx_key]
                chunk_path = (
                    f"{DatasetType.TRAIN.name}/{num_layers_key}/{chunk_idx_key}"
                )
                del chunk_group.attrs["num_rows"]
                del chunk_group["RTA"]

            # when & then
            with self.assertRaises(ValueError) as context:
                _ = RTADataset(
                    temp_path,
                    cache_data=False,
                    dataset_type=DatasetType.TRAIN,
                    mode=RTADatasetMode.TARGETS,
                )
            self.assertEqual(
                str(context.exception),
                f"Missing required num_rows attribute in chunk {chunk_path}.",
            )

    def test_constructor_raises_when_chunk_num_rows_is_negative(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                training_group = reader[DatasetType.TRAIN.name]
                num_layers_key = next(iter(training_group))
                chunk_idx_key = next(iter(training_group[num_layers_key]))
                chunk_group = training_group[num_layers_key][chunk_idx_key]
                chunk_path = (
                    f"{DatasetType.TRAIN.name}/{num_layers_key}/{chunk_idx_key}"
                )
                chunk_group.attrs["num_rows"] = -1

            # when & then
            with self.assertRaises(ValueError) as context:
                _ = RTADataset(
                    temp_path,
                    cache_data=False,
                    dataset_type=DatasetType.TRAIN,
                    mode=RTADatasetMode.TARGETS,
                )
            self.assertEqual(
                str(context.exception),
                f"chunk {chunk_path} attribute num_rows must be non-negative. "
                "Received -1.",
            )

    def test_constructor_with_cache_data_accepts_chunk_num_rows_attribute_as_size_one_array(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)

            with h5py.File(temp_path, "r+") as reader:
                training_group = reader[DatasetType.TRAIN.name]
                num_layers_key = next(iter(training_group))
                chunk_idx_key = next(iter(training_group[num_layers_key]))
                chunk_group = training_group[num_layers_key][chunk_idx_key]

                chunk_group.attrs["num_rows"] = np.array(
                    [int(chunk_group.attrs["num_rows"])], dtype=np.int64
                )

            # when
            dataset = RTADataset(
                temp_path,
                cache_data=True,
                dataset_type=DatasetType.TRAIN,
                mode=RTADatasetMode.TARGETS,
            )

            # then
            self.assertGreater(len(dataset), 0)
            sample = dataset[0]
            self.assertIsInstance(sample, RTATargetSample)

    def test_constructor_raises_when_split_num_rows_is_negative(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                reader[DatasetType.TRAIN.name].attrs["num_rows"] = -1

            # when & then
            with self.assertRaises(ValueError) as context:
                _ = RTADataset(
                    temp_path,
                    cache_data=False,
                    dataset_type=DatasetType.TRAIN,
                    mode=RTADatasetMode.TARGETS,
                )
            self.assertEqual(
                str(context.exception),
                "split TRAIN attribute num_rows must be non-negative. Received -1.",
            )

    def test_constructor_accepts_split_num_rows_attribute_as_size_one_array(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                train_group = reader[DatasetType.TRAIN.name]
                train_group.attrs["num_rows"] = np.array(
                    [int(train_group.attrs["num_rows"])], dtype=np.int64
                )

            # when
            dataset = RTADataset(
                temp_path,
                cache_data=False,
                dataset_type=DatasetType.TRAIN,
                mode=RTADatasetMode.TARGETS,
            )

            # then
            self.assertGreater(len(dataset), 0)

    def test_constructor_raises_when_split_num_rows_attribute_is_non_scalar_array(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                reader[DatasetType.TRAIN.name].attrs["num_rows"] = np.array(
                    [1, 2], dtype=np.int64
                )

            # when & then
            with self.assertRaises(ValueError) as context:
                _ = RTADataset(
                    temp_path,
                    cache_data=False,
                    dataset_type=DatasetType.TRAIN,
                    mode=RTADatasetMode.TARGETS,
                )
            self.assertEqual(
                str(context.exception),
                "split TRAIN attribute num_rows must be a scalar. "
                "Received shape=(2,).",
            )

    def test_constructor_raises_when_split_num_rows_attribute_is_not_integer(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                reader[DatasetType.TRAIN.name].attrs["num_rows"] = "invalid"

            # when & then
            with self.assertRaises(ValueError) as context:
                _ = RTADataset(
                    temp_path,
                    cache_data=False,
                    dataset_type=DatasetType.TRAIN,
                    mode=RTADatasetMode.TARGETS,
                )
            self.assertEqual(
                str(context.exception),
                "split TRAIN attribute num_rows must be an integer. "
                "Received type=str, value='invalid'.",
            )

    def test_constructor_raises_when_root_num_rows_is_negative(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                reader.attrs["num_rows"] = -1

            # when & then
            with self.assertRaises(ValueError) as context:
                _ = RTADataset(
                    temp_path,
                    cache_data=False,
                    dataset_type=None,
                    mode=RTADatasetMode.TARGETS,
                )
            self.assertEqual(
                str(context.exception),
                "dataset root attribute num_rows must be non-negative. Received -1.",
            )

    def test_constructor_raises_when_chunk_rta_dataset_is_scalar(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                training_group = reader[DatasetType.TRAIN.name]
                num_layers_key = next(iter(training_group))
                chunk_idx_key = next(iter(training_group[num_layers_key]))
                chunk_group = training_group[num_layers_key][chunk_idx_key]
                chunk_path = (
                    f"{DatasetType.TRAIN.name}/{num_layers_key}/{chunk_idx_key}"
                )
                del chunk_group["RTA"]
                chunk_group.create_dataset("RTA", data=np.float32(0.0))

            # when & then
            with self.assertRaises(ValueError) as context:
                _ = RTADataset(
                    temp_path,
                    cache_data=False,
                    dataset_type=DatasetType.TRAIN,
                    mode=RTADatasetMode.TARGETS,
                )
            self.assertEqual(
                str(context.exception),
                f"RTA dataset in chunk {chunk_path} must have at least 1 "
                "dimension(s). Received shape=().",
            )

    def test_constructor_raises_when_split_num_rows_attribute_is_missing(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                del reader[DatasetType.TRAIN.name].attrs["num_rows"]

            # when & then
            with self.assertRaises(ValueError) as context:
                _ = RTADataset(
                    temp_path,
                    cache_data=False,
                    dataset_type=DatasetType.TRAIN,
                    mode=RTADatasetMode.TARGETS,
                )
            self.assertEqual(
                str(context.exception),
                "Missing required num_rows attribute in split TRAIN.",
            )

    def test_constructor_raises_when_chunk_rta_dataset_is_missing(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                training_group = reader[DatasetType.TRAIN.name]
                num_layers_key = next(iter(training_group))
                chunk_idx_key = next(iter(training_group[num_layers_key]))
                chunk_group = training_group[num_layers_key][chunk_idx_key]
                chunk_path = (
                    f"{DatasetType.TRAIN.name}/{num_layers_key}/{chunk_idx_key}"
                )
                del chunk_group["RTA"]

            # when & then
            with self.assertRaises(ValueError) as context:
                _ = RTADataset(
                    temp_path,
                    cache_data=False,
                    dataset_type=DatasetType.TRAIN,
                    mode=RTADatasetMode.TARGETS,
                )
            self.assertEqual(
                str(context.exception),
                f"Missing required RTA dataset in chunk path {chunk_path}.",
            )

    def test_constructor_raises_when_chunk_dataset_type_dataset_is_missing(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                training_group = reader[DatasetType.TRAIN.name]
                num_layers_key = next(iter(training_group))
                chunk_idx_key = next(iter(training_group[num_layers_key]))
                chunk_group = training_group[num_layers_key][chunk_idx_key]
                chunk_path = (
                    f"{DatasetType.TRAIN.name}/{num_layers_key}/{chunk_idx_key}"
                )
                del chunk_group["dataset_type"]

            # when & then
            with self.assertRaises(ValueError) as context:
                _ = RTADataset(
                    temp_path,
                    cache_data=False,
                    dataset_type=DatasetType.TRAIN,
                    mode=RTADatasetMode.TARGETS,
                )
            self.assertEqual(
                str(context.exception),
                f"Missing required dataset_type dataset in chunk path {chunk_path}.",
            )

    def test_constructor_raises_when_chunk_dataset_type_dataset_is_scalar(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                training_group = reader[DatasetType.TRAIN.name]
                num_layers_key = next(iter(training_group))
                chunk_idx_key = next(iter(training_group[num_layers_key]))
                chunk_group = training_group[num_layers_key][chunk_idx_key]
                chunk_path = (
                    f"{DatasetType.TRAIN.name}/{num_layers_key}/{chunk_idx_key}"
                )
                del chunk_group["dataset_type"]
                chunk_group.create_dataset("dataset_type", data=np.int64(0))

            # when & then
            with self.assertRaises(ValueError) as context:
                _ = RTADataset(
                    temp_path,
                    cache_data=False,
                    dataset_type=DatasetType.TRAIN,
                    mode=RTADatasetMode.TARGETS,
                )
            self.assertEqual(
                str(context.exception),
                f"dataset_type dataset in chunk {chunk_path} must have at least 1 "
                "dimension(s). Received shape=().",
            )

    def test_constructor_raises_when_chunk_num_rows_exceeds_rta_rows(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                training_group = reader[DatasetType.TRAIN.name]
                num_layers_key = next(iter(training_group))
                chunk_idx_key = next(iter(training_group[num_layers_key]))
                chunk_group = training_group[num_layers_key][chunk_idx_key]
                chunk_path = (
                    f"{DatasetType.TRAIN.name}/{num_layers_key}/{chunk_idx_key}"
                )
                rta_rows = int(chunk_group["RTA"].shape[0])
                num_rows = rta_rows + 1
                chunk_group.attrs["num_rows"] = num_rows

            # when & then
            with self.assertRaises(ValueError) as context:
                _ = RTADataset(
                    temp_path,
                    cache_data=False,
                    dataset_type=DatasetType.TRAIN,
                    mode=RTADatasetMode.TARGETS,
                )
            self.assertEqual(
                str(context.exception),
                f"Chunk num_rows exceeds RTA rows in chunk path {chunk_path}: "
                f"num_rows_attr={num_rows}, rta_rows={rta_rows}.",
            )

    def test_constructor_raises_when_chunk_num_rows_exceeds_dataset_type_rows(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                training_group = reader[DatasetType.TRAIN.name]
                num_layers_key = next(iter(training_group))
                chunk_idx_key = next(iter(training_group[num_layers_key]))
                chunk_group = training_group[num_layers_key][chunk_idx_key]
                chunk_path = (
                    f"{DatasetType.TRAIN.name}/{num_layers_key}/{chunk_idx_key}"
                )
                num_rows = int(chunk_group.attrs["num_rows"])
                dataset_type_values = chunk_group["dataset_type"][: num_rows - 1]
                del chunk_group["dataset_type"]
                chunk_group.create_dataset("dataset_type", data=dataset_type_values)
                dataset_type_rows = int(dataset_type_values.shape[0])

            # when & then
            with self.assertRaises(ValueError) as context:
                _ = RTADataset(
                    temp_path,
                    cache_data=False,
                    dataset_type=DatasetType.TRAIN,
                    mode=RTADatasetMode.TARGETS,
                )
            self.assertEqual(
                str(context.exception),
                f"Chunk num_rows exceeds dataset_type rows in chunk path "
                f"{chunk_path}: num_rows_attr={num_rows}, "
                f"dataset_type_rows={dataset_type_rows}.",
            )

    def test_full_mode_constructor_raises_when_structures_materials_is_missing(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                training_group = reader[DatasetType.TRAIN.name]
                num_layers_key = next(iter(training_group))
                chunk_idx_key = next(iter(training_group[num_layers_key]))
                chunk_group = training_group[num_layers_key][chunk_idx_key]
                chunk_path = (
                    f"{DatasetType.TRAIN.name}/{num_layers_key}/{chunk_idx_key}"
                )
                del chunk_group["structures_materials"]

            # when & then
            with self.assertRaises(ValueError) as context:
                _ = RTADataset(
                    temp_path,
                    cache_data=False,
                    dataset_type=DatasetType.TRAIN,
                    mode=RTADatasetMode.FULL,
                )
            self.assertEqual(
                str(context.exception),
                f"Missing required structures_materials dataset in chunk path "
                f"{chunk_path}.",
            )

    def test_full_mode_constructor_raises_when_structures_materials_rows_are_too_few(
        self,
    ):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                training_group = reader[DatasetType.TRAIN.name]
                num_layers_key = next(iter(training_group))
                chunk_idx_key = next(iter(training_group[num_layers_key]))
                chunk_group = training_group[num_layers_key][chunk_idx_key]
                chunk_path = (
                    f"{DatasetType.TRAIN.name}/{num_layers_key}/{chunk_idx_key}"
                )
                num_rows = int(chunk_group.attrs["num_rows"])
                materials = chunk_group["structures_materials"][: num_rows - 1]
                del chunk_group["structures_materials"]
                chunk_group.create_dataset("structures_materials", data=materials)

            # when & then
            with self.assertRaises(ValueError) as context:
                _ = RTADataset(
                    temp_path,
                    cache_data=False,
                    dataset_type=DatasetType.TRAIN,
                    mode=RTADatasetMode.FULL,
                )
            self.assertEqual(
                str(context.exception),
                f"Chunk num_rows exceeds structures_materials rows in chunk path "
                f"{chunk_path}.",
            )

    def test_full_mode_constructor_raises_when_structures_materials_is_scalar(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                training_group = reader[DatasetType.TRAIN.name]
                num_layers_key = next(iter(training_group))
                chunk_idx_key = next(iter(training_group[num_layers_key]))
                chunk_group = training_group[num_layers_key][chunk_idx_key]
                chunk_path = (
                    f"{DatasetType.TRAIN.name}/{num_layers_key}/{chunk_idx_key}"
                )
                del chunk_group["structures_materials"]
                chunk_group.create_dataset("structures_materials", data=np.int64(0))

            # when & then
            with self.assertRaises(ValueError) as context:
                _ = RTADataset(
                    temp_path,
                    cache_data=False,
                    dataset_type=DatasetType.TRAIN,
                    mode=RTADatasetMode.FULL,
                )
            self.assertEqual(
                str(context.exception),
                f"structures_materials dataset in chunk {chunk_path} must have at "
                "least 1 dimension(s). Received shape=().",
            )

    def test_full_mode_constructor_raises_when_structures_thicknesses_is_missing(
        self,
    ):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                training_group = reader[DatasetType.TRAIN.name]
                num_layers_key = next(iter(training_group))
                chunk_idx_key = next(iter(training_group[num_layers_key]))
                chunk_group = training_group[num_layers_key][chunk_idx_key]
                chunk_path = (
                    f"{DatasetType.TRAIN.name}/{num_layers_key}/{chunk_idx_key}"
                )
                del chunk_group["structures_thicknesses"]

            # when & then
            with self.assertRaises(ValueError) as context:
                _ = RTADataset(
                    temp_path,
                    cache_data=False,
                    dataset_type=DatasetType.TRAIN,
                    mode=RTADatasetMode.FULL,
                )
            self.assertEqual(
                str(context.exception),
                f"Missing required structures_thicknesses dataset in chunk path "
                f"{chunk_path}.",
            )

    def test_full_mode_constructor_raises_when_structures_thicknesses_is_scalar(
        self,
    ):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                training_group = reader[DatasetType.TRAIN.name]
                num_layers_key = next(iter(training_group))
                chunk_idx_key = next(iter(training_group[num_layers_key]))
                chunk_group = training_group[num_layers_key][chunk_idx_key]
                chunk_path = (
                    f"{DatasetType.TRAIN.name}/{num_layers_key}/{chunk_idx_key}"
                )
                del chunk_group["structures_thicknesses"]
                chunk_group.create_dataset(
                    "structures_thicknesses", data=np.float32(0.0)
                )

            # when & then
            with self.assertRaises(ValueError) as context:
                _ = RTADataset(
                    temp_path,
                    cache_data=False,
                    dataset_type=DatasetType.TRAIN,
                    mode=RTADatasetMode.FULL,
                )
            self.assertEqual(
                str(context.exception),
                f"structures_thicknesses dataset in chunk {chunk_path} must have at "
                "least 1 dimension(s). Received shape=().",
            )

    def test_full_mode_constructor_raises_when_structures_thicknesses_rows_are_too_few(
        self,
    ):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                training_group = reader[DatasetType.TRAIN.name]
                num_layers_key = next(iter(training_group))
                chunk_idx_key = next(iter(training_group[num_layers_key]))
                chunk_group = training_group[num_layers_key][chunk_idx_key]
                chunk_path = (
                    f"{DatasetType.TRAIN.name}/{num_layers_key}/{chunk_idx_key}"
                )
                num_rows = int(chunk_group.attrs["num_rows"])
                thicknesses = chunk_group["structures_thicknesses"][: num_rows - 1]
                del chunk_group["structures_thicknesses"]
                chunk_group.create_dataset("structures_thicknesses", data=thicknesses)

            # when & then
            with self.assertRaises(ValueError) as context:
                _ = RTADataset(
                    temp_path,
                    cache_data=False,
                    dataset_type=DatasetType.TRAIN,
                    mode=RTADatasetMode.FULL,
                )
            self.assertEqual(
                str(context.exception),
                f"Chunk num_rows exceeds structures_thicknesses rows in chunk path "
                f"{chunk_path}.",
            )

    def test_constructor_raises_when_split_num_rows_attr_mismatches_chunk_sum(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                train_group = reader[DatasetType.TRAIN.name]
                counted_num_rows = int(train_group.attrs["num_rows"])
                expected_num_rows = counted_num_rows + 1
                train_group.attrs["num_rows"] = expected_num_rows

            # when & then
            with self.assertRaises(ValueError) as context:
                _ = RTADataset(
                    temp_path,
                    cache_data=False,
                    dataset_type=DatasetType.TRAIN,
                    mode=RTADatasetMode.TARGETS,
                )
            self.assertEqual(
                str(context.exception),
                "Split num_rows attribute mismatch. Split=TRAIN, "
                f"attrs_num_rows={expected_num_rows}, "
                f"sum_chunk_num_rows={counted_num_rows}.",
            )

    def test_constructor_raises_when_root_num_rows_attribute_is_missing(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                del reader.attrs["num_rows"]

            # when & then
            with self.assertRaises(ValueError) as context:
                _ = RTADataset(
                    temp_path,
                    cache_data=False,
                    dataset_type=None,
                    mode=RTADatasetMode.TARGETS,
                )
            self.assertEqual(
                str(context.exception),
                "Missing required num_rows attribute in dataset root.",
            )

    def test_constructor_raises_when_root_num_rows_attr_mismatches_split_sum(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = os.path.join(temp_dir, "dataset.hdf5")
            shutil.copy(self._dataset_path(), temp_path)
            with h5py.File(temp_path, "r+") as reader:
                counted_num_rows = int(reader.attrs["num_rows"])
                expected_num_rows = counted_num_rows + 1
                reader.attrs["num_rows"] = expected_num_rows

            # when & then
            with self.assertRaises(ValueError) as context:
                _ = RTADataset(
                    temp_path,
                    cache_data=False,
                    dataset_type=None,
                    mode=RTADatasetMode.TARGETS,
                )
            self.assertEqual(
                str(context.exception),
                "Root num_rows attribute mismatch. "
                f"attrs_num_rows={expected_num_rows}, "
                f"sum_split_num_rows={counted_num_rows}.",
            )

    def test_sorted_num_layers_keys_raises_when_none_and_numeric_groups_are_mixed(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "fixture.hdf5")
            with h5py.File(dataset_path, "w") as writer:
                split_group = writer.create_group(DatasetType.TRAIN.name)
                split_group.create_group("num_layers=None")
                split_group.create_group("num_layers=2")

                dataset = RTADataset.__new__(RTADataset)

                # when & then
                with self.assertRaises(ValueError):
                    _ = dataset._sorted_num_layers_keys(split_group=split_group)

    def test_sorted_chunk_idx_keys_raises_when_non_chunk_key_is_present(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "fixture.hdf5")
            with h5py.File(dataset_path, "w") as writer:
                num_layers_group = writer.create_group("num_layers=2")
                num_layers_group.create_group("metadata")

                dataset = RTADataset.__new__(RTADataset)

                # when & then
                with self.assertRaises(ValueError):
                    _ = dataset._sorted_chunk_idx_keys(
                        num_layers_group=num_layers_group
                    )

    def test_parse_numeric_num_layers_key_raises_for_invalid_key(self):
        # when & then
        with self.assertRaises(ValueError):
            _ = RTADataset._parse_numeric_num_layers_key("num_layers=None")

    def test_dataset_properties_and_state_roundtrip(self):
        # given
        dataset = RTADataset(
            self._dataset_path(), cache_data=False, dataset_type=DatasetType.TRAIN
        )

        # when
        wavelengths_um = dataset.wavelengths_um
        num_wavelengths = dataset.num_wavelengths
        num_tokens = dataset.num_tokens
        padding_idx = dataset.padding_idx
        start_idx = dataset.start_of_structure_idx
        end_idx = dataset.end_of_structure_idx
        max_layers = dataset.max_layers
        materials_to_indices = dataset.materials_to_indices
        indices_to_materials = dataset.indices_to_materials
        self.addCleanup(dataset.close)
        expected_target = dataset[0].target_rta
        with pickle.loads(pickle.dumps(dataset)) as restored_dataset:
            np.testing.assert_array_equal(restored_dataset[0].target_rta, expected_target)
            self.assertEqual(restored_dataset.num_wavelengths, num_wavelengths)
            self.assertEqual(restored_dataset.max_layers, max_layers)

        # then
        self.assertEqual(num_wavelengths, len(wavelengths_um))
        self.assertEqual(num_tokens, len(materials_to_indices) + 3)
        self.assertNotEqual(padding_idx, start_idx)
        self.assertNotEqual(padding_idx, end_idx)
        self.assertEqual(indices_to_materials[materials_to_indices["Air"]], "Air")
        np.testing.assert_array_equal(dataset[0].target_rta, expected_target)

    def test_dataset_type_none_uses_root_num_rows(self):
        # given
        dataset_path = self._dataset_path()
        dataset = RTADataset(dataset_path, cache_data=False)
        with h5py.File(dataset_path, "r") as reader:
            expected_num_rows = int(reader.attrs["num_rows"])

        # when
        actual_num_rows = len(dataset)

        # then
        self.assertEqual(actual_num_rows, expected_num_rows)


if __name__ == "__main__":
    unittest.main()

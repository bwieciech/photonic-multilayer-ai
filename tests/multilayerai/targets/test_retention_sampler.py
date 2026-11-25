import os
import tempfile
import unittest
from typing import Dict, List, Optional

import h5py
import numpy as np

from multilayerai.dataset.dataset_type import DatasetType
from multilayerai.targets.retention_sampler import (
    _RetentionRowReference,
    _compute_layer_allocation,
    _validate_no_duplicate_source_indices,
    sample_retention_split,
    sample_retention_targets,
)


def _build_rta_block(num_rows: int, num_wavelengths: int) -> np.ndarray:
    if num_rows == 0:
        return np.zeros((0, num_wavelengths, 3), dtype=np.float32)
    reflectivity = np.linspace(0.1, 0.9, num_rows, dtype=np.float32).reshape(-1, 1)
    reflectivity = np.repeat(reflectivity, num_wavelengths, axis=1)
    transmissivity = np.zeros((num_rows, num_wavelengths), dtype=np.float32)
    absorptivity = 1.0 - reflectivity
    return np.stack((reflectivity, transmissivity, absorptivity), axis=-1)


def _write_split(
    writer: h5py.File,
    dataset_type: DatasetType,
    rows_by_num_layers: Dict[int, int],
    num_wavelengths: int,
) -> None:
    split_group = writer.create_group(dataset_type.name)
    split_group.attrs["num_rows"] = int(sum(rows_by_num_layers.values()))
    for num_layers in sorted(rows_by_num_layers.keys()):
        num_rows = rows_by_num_layers[num_layers]
        num_layers_group = split_group.create_group(f"num_layers={num_layers}")
        chunk_group = num_layers_group.create_group("chunk_idx=0")
        chunk_group.attrs["num_rows"] = int(num_rows)
        chunk_group.create_dataset(
            "RTA",
            data=_build_rta_block(num_rows=num_rows, num_wavelengths=num_wavelengths),
        )


def _create_fixture_dataset(
    dataset_path: str,
    train_rows_by_num_layers: Dict[int, int],
    validation_rows_by_num_layers: Optional[Dict[int, int]] = None,
    num_wavelengths: int = 5,
) -> None:
    with h5py.File(dataset_path, "w") as writer:
        writer.attrs["wavelengths_um"] = np.linspace(
            3.0, 14.0, num_wavelengths, dtype=np.float32
        )
        _write_split(
            writer=writer,
            dataset_type=DatasetType.TRAIN,
            rows_by_num_layers=train_rows_by_num_layers,
            num_wavelengths=num_wavelengths,
        )
        if validation_rows_by_num_layers is not None:
            _write_split(
                writer=writer,
                dataset_type=DatasetType.VALIDATION,
                rows_by_num_layers=validation_rows_by_num_layers,
                num_wavelengths=num_wavelengths,
            )


def _dataset_path() -> str:
    test_dir = os.path.dirname(os.path.abspath(__file__))
    tests_root = os.path.abspath(os.path.join(test_dir, "..", ".."))
    return os.path.join(tests_root, "assets", "dataset.hdf5")


class TestRetentionSampler(unittest.TestCase):

    def test_retention_allows_an_empty_validation_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "source.hdf5")
            _create_fixture_dataset(path, {2: 1}, {}, num_wavelengths=5)
            result = sample_retention_targets(path, 1, 0, seed=42)
            self.assertEqual(result[DatasetType.TRAIN].target_rta.shape, (1, 5, 3))
            self.assertEqual(result[DatasetType.VALIDATION].target_rta.shape, (0, 5, 3))
            self.assertEqual(
                len(result[DatasetType.VALIDATION].metadata["family_id"]), 0
            )

    def test_sample_retention_split_balances_across_available_num_layers_bins(
        self,
    ) -> None:
        # given
        source_dataset_path = _dataset_path()
        requested_num_rows = 70

        # when
        result = sample_retention_split(
            input_dataset_path=source_dataset_path,
            dataset_type=DatasetType.TRAIN,
            num_rows=requested_num_rows,
            seed=13,
        )
        sampled_num_layers = result.metadata["retention_source_num_layers"]

        # then
        self.assertEqual(result.target_rta.shape, (70, 111, 3))
        self.assertEqual(sampled_num_layers.shape[0], requested_num_rows)
        sampled_layer_values, sampled_layer_counts = np.unique(
            sampled_num_layers, return_counts=True
        )
        observed_counts = {
            int(layer_value): int(layer_count)
            for layer_value, layer_count in zip(
                sampled_layer_values, sampled_layer_counts
            )
        }
        self.assertEqual(
            observed_counts,
            {2: 10, 3: 10, 4: 10, 5: 10, 6: 10, 7: 10, 8: 10},
        )
        self.assertTrue(np.all(result.metadata["origin"] == 1))
        self.assertTrue(np.all(result.metadata["family_id"] == 0))
        self.assertTrue(np.all(result.metadata["variant"] == 0))
        self.assertTrue(np.all(result.metadata["pair_id"] == -1))
        self.assertTrue(np.all(result.metadata["retention_source_dataset_type"] == 0))
        self.assertEqual(
            int(np.unique(result.metadata["retention_source_index"]).shape[0]),
            requested_num_rows,
        )

    def test_sample_retention_split_redistributes_shortfall_to_bins_with_capacity(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "fixture.hdf5")
            _create_fixture_dataset(
                dataset_path=dataset_path,
                train_rows_by_num_layers={2: 1, 3: 4, 4: 4},
                num_wavelengths=7,
            )

            # when
            result = sample_retention_split(
                input_dataset_path=dataset_path,
                dataset_type=DatasetType.TRAIN,
                num_rows=6,
                seed=4,
            )

            # then
            sampled_layer_values, sampled_layer_counts = np.unique(
                result.metadata["retention_source_num_layers"], return_counts=True
            )
            observed_counts = {
                int(layer_value): int(layer_count)
                for layer_value, layer_count in zip(
                    sampled_layer_values, sampled_layer_counts
                )
            }
            self.assertEqual(observed_counts, {2: 1, 3: 2, 4: 3})
            self.assertEqual(result.target_rta.shape, (6, 7, 3))

    def test_sample_retention_split_raises_when_requested_rows_exceed_capacity(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "fixture.hdf5")
            _create_fixture_dataset(
                dataset_path=dataset_path,
                train_rows_by_num_layers={2: 1, 3: 4, 4: 4},
                num_wavelengths=9,
            )

            # when & then
            with self.assertRaises(ValueError):
                _ = sample_retention_split(
                    input_dataset_path=dataset_path,
                    dataset_type=DatasetType.TRAIN,
                    num_rows=10,
                    seed=11,
                )

    def test_sample_retention_split_is_deterministic_for_fixed_seed(self) -> None:
        # given
        source_dataset_path = _dataset_path()

        # when
        result_a = sample_retention_split(
            input_dataset_path=source_dataset_path,
            dataset_type=DatasetType.VALIDATION,
            num_rows=28,
            seed=101,
        )
        result_b = sample_retention_split(
            input_dataset_path=source_dataset_path,
            dataset_type=DatasetType.VALIDATION,
            num_rows=28,
            seed=101,
        )

        # then
        np.testing.assert_allclose(result_a.target_rta, result_b.target_rta)
        for metadata_key in result_a.metadata:
            np.testing.assert_array_equal(
                result_a.metadata[metadata_key], result_b.metadata[metadata_key]
            )

    def test_sample_retention_split_returns_empty_outputs_when_requested_rows_is_zero(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "fixture.hdf5")
            _create_fixture_dataset(
                dataset_path=dataset_path,
                train_rows_by_num_layers={2: 2, 3: 2},
                num_wavelengths=8,
            )

            # when
            result = sample_retention_split(
                input_dataset_path=dataset_path,
                dataset_type=DatasetType.TRAIN,
                num_rows=0,
                seed=3,
            )

            # then
            self.assertEqual(result.target_rta.shape, (0, 8, 3))
            self.assertEqual(result.metadata["origin"].shape[0], 0)
            self.assertEqual(result.metadata["retention_source_index"].shape[0], 0)

    def test_sample_retention_split_raises_when_num_rows_is_negative(self) -> None:
        # given
        source_dataset_path = _dataset_path()

        # when & then
        with self.assertRaises(ValueError):
            _ = sample_retention_split(
                input_dataset_path=source_dataset_path,
                dataset_type=DatasetType.TRAIN,
                num_rows=-1,
                seed=5,
            )

    def test_sample_retention_split_raises_when_numeric_num_layers_groups_are_missing(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "fixture.hdf5")
            with h5py.File(dataset_path, "w") as writer:
                writer.attrs["wavelengths_um"] = np.linspace(
                    3.0, 14.0, 5, dtype=np.float32
                )
                train_group = writer.create_group(DatasetType.TRAIN.name)
                train_group.attrs["num_rows"] = 3
                num_layers_group = train_group.create_group("num_layers=None")
                chunk_group = num_layers_group.create_group("chunk_idx=0")
                chunk_group.attrs["num_rows"] = 3
                chunk_group.create_dataset("RTA", data=_build_rta_block(3, 5))

            # when & then
            with self.assertRaises(ValueError):
                _ = sample_retention_split(
                    input_dataset_path=dataset_path,
                    dataset_type=DatasetType.TRAIN,
                    num_rows=1,
                    seed=8,
                )

    def test_sample_retention_split_raises_when_numeric_layer_key_is_not_group(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "fixture.hdf5")
            with h5py.File(dataset_path, "w") as writer:
                train_group = writer.create_group(DatasetType.TRAIN.name)
                train_group.attrs["num_rows"] = 1
                train_group.create_dataset(
                    "num_layers=2", data=np.array([1], dtype=np.int8)
                )

            # when & then
            with self.assertRaises(ValueError):
                _ = sample_retention_split(
                    input_dataset_path=dataset_path,
                    dataset_type=DatasetType.TRAIN,
                    num_rows=1,
                    seed=32,
                )

    def test_sample_retention_split_raises_when_chunk_key_is_not_group(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "fixture.hdf5")
            with h5py.File(dataset_path, "w") as writer:
                train_group = writer.create_group(DatasetType.TRAIN.name)
                train_group.attrs["num_rows"] = 1
                num_layers_group = train_group.create_group("num_layers=2")
                num_layers_group.create_dataset(
                    "chunk_idx=0", data=np.array([1], dtype=np.int8)
                )

            # when & then
            with self.assertRaises(ValueError):
                _ = sample_retention_split(
                    input_dataset_path=dataset_path,
                    dataset_type=DatasetType.TRAIN,
                    num_rows=1,
                    seed=33,
                )

    def test_sample_retention_split_raises_when_numeric_layer_has_no_chunk_groups(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "fixture.hdf5")
            with h5py.File(dataset_path, "w") as writer:
                train_group = writer.create_group(DatasetType.TRAIN.name)
                train_group.attrs["num_rows"] = 0
                num_layers_group = train_group.create_group("num_layers=2")
                num_layers_group.create_group("metadata").create_dataset(
                    "aux", data=np.array([1], dtype=np.int8)
                )

            # when & then
            with self.assertRaises(ValueError):
                _ = sample_retention_split(
                    input_dataset_path=dataset_path,
                    dataset_type=DatasetType.TRAIN,
                    num_rows=0,
                    seed=34,
                )

    def test_sample_retention_targets_samples_train_and_validation_with_split_metadata(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "fixture.hdf5")
            _create_fixture_dataset(
                dataset_path=dataset_path,
                train_rows_by_num_layers={2: 4, 3: 4},
                validation_rows_by_num_layers={2: 3, 4: 3},
                num_wavelengths=6,
            )

            # when
            sampled_results = sample_retention_targets(
                input_dataset_path=dataset_path,
                train_num_rows=4,
                validation_num_rows=3,
                seed=17,
            )
            train_result = sampled_results[DatasetType.TRAIN]
            validation_result = sampled_results[DatasetType.VALIDATION]

            # then
            self.assertEqual(train_result.target_rta.shape, (4, 6, 3))
            self.assertEqual(validation_result.target_rta.shape, (3, 6, 3))
            self.assertTrue(
                np.all(train_result.metadata["retention_source_dataset_type"] == 0)
            )
            self.assertTrue(
                np.all(validation_result.metadata["retention_source_dataset_type"] == 1)
            )
            self.assertEqual(
                int(
                    np.unique(train_result.metadata["retention_source_index"]).shape[0]
                ),
                4,
            )
            self.assertEqual(
                int(
                    np.unique(
                        validation_result.metadata["retention_source_index"]
                    ).shape[0]
                ),
                3,
            )

    def test_sample_retention_split_raises_when_requested_split_is_missing(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "fixture.hdf5")
            _create_fixture_dataset(
                dataset_path=dataset_path,
                train_rows_by_num_layers={2: 2, 3: 2},
                num_wavelengths=6,
            )

            # when & then
            with self.assertRaises(ValueError):
                _ = sample_retention_split(
                    input_dataset_path=dataset_path,
                    dataset_type=DatasetType.VALIDATION,
                    num_rows=1,
                    seed=18,
                )

    def test_sample_retention_split_raises_when_chunk_is_missing_rta(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "fixture.hdf5")
            with h5py.File(dataset_path, "w") as writer:
                train_group = writer.create_group(DatasetType.TRAIN.name)
                train_group.attrs["num_rows"] = 1
                num_layers_group = train_group.create_group("num_layers=2")
                chunk_group = num_layers_group.create_group("chunk_idx=0")
                chunk_group.attrs["num_rows"] = 1

            # when & then
            with self.assertRaises(ValueError):
                _ = sample_retention_split(
                    input_dataset_path=dataset_path,
                    dataset_type=DatasetType.TRAIN,
                    num_rows=1,
                    seed=19,
                )

    def test_sample_retention_split_raises_when_rta_shape_is_invalid(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "fixture.hdf5")
            with h5py.File(dataset_path, "w") as writer:
                train_group = writer.create_group(DatasetType.TRAIN.name)
                train_group.attrs["num_rows"] = 2
                num_layers_group = train_group.create_group("num_layers=2")
                chunk_group = num_layers_group.create_group("chunk_idx=0")
                chunk_group.attrs["num_rows"] = 2
                chunk_group.create_dataset("RTA", data=np.zeros((2, 5, 2), dtype=float))

            # when & then
            with self.assertRaises(ValueError):
                _ = sample_retention_split(
                    input_dataset_path=dataset_path,
                    dataset_type=DatasetType.TRAIN,
                    num_rows=1,
                    seed=20,
                )

    def test_sample_retention_split_raises_when_chunks_have_different_wavelength_lengths(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "fixture.hdf5")
            with h5py.File(dataset_path, "w") as writer:
                train_group = writer.create_group(DatasetType.TRAIN.name)
                train_group.attrs["num_rows"] = 2
                num_layers_two_group = train_group.create_group("num_layers=2")
                chunk_zero_group = num_layers_two_group.create_group("chunk_idx=0")
                chunk_zero_group.attrs["num_rows"] = 1
                chunk_zero_group.create_dataset("RTA", data=_build_rta_block(1, 5))

                num_layers_three_group = train_group.create_group("num_layers=3")
                chunk_one_group = num_layers_three_group.create_group("chunk_idx=0")
                chunk_one_group.attrs["num_rows"] = 1
                chunk_one_group.create_dataset("RTA", data=_build_rta_block(1, 6))

            # when & then
            with self.assertRaises(ValueError):
                _ = sample_retention_split(
                    input_dataset_path=dataset_path,
                    dataset_type=DatasetType.TRAIN,
                    num_rows=1,
                    seed=21,
                )

    def test_sample_retention_split_raises_when_split_has_no_chunks(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "fixture.hdf5")
            with h5py.File(dataset_path, "w") as writer:
                train_group = writer.create_group(DatasetType.TRAIN.name)
                train_group.attrs["num_rows"] = 0

            # when & then
            with self.assertRaises(ValueError):
                _ = sample_retention_split(
                    input_dataset_path=dataset_path,
                    dataset_type=DatasetType.TRAIN,
                    num_rows=0,
                    seed=22,
                )

    def test_sample_retention_split_uses_rta_shape_when_chunk_num_rows_attr_is_missing(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "fixture.hdf5")
            _create_fixture_dataset(
                dataset_path=dataset_path,
                train_rows_by_num_layers={2: 3},
                num_wavelengths=4,
            )
            with h5py.File(dataset_path, "r+") as writer:
                del writer[DatasetType.TRAIN.name]["num_layers=2"]["chunk_idx=0"].attrs[
                    "num_rows"
                ]

            # when
            result = sample_retention_split(
                input_dataset_path=dataset_path,
                dataset_type=DatasetType.TRAIN,
                num_rows=2,
                seed=23,
            )

            # then
            self.assertEqual(result.target_rta.shape, (2, 4, 3))

    def test_sample_retention_split_raises_when_chunk_num_rows_is_negative(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "fixture.hdf5")
            _create_fixture_dataset(
                dataset_path=dataset_path,
                train_rows_by_num_layers={2: 2},
                num_wavelengths=4,
            )
            with h5py.File(dataset_path, "r+") as writer:
                writer[DatasetType.TRAIN.name]["num_layers=2"]["chunk_idx=0"].attrs[
                    "num_rows"
                ] = -1

            # when & then
            with self.assertRaises(ValueError):
                _ = sample_retention_split(
                    input_dataset_path=dataset_path,
                    dataset_type=DatasetType.TRAIN,
                    num_rows=1,
                    seed=24,
                )

    def test_sample_retention_split_raises_when_chunk_num_rows_exceeds_rta_rows(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "fixture.hdf5")
            _create_fixture_dataset(
                dataset_path=dataset_path,
                train_rows_by_num_layers={2: 2},
                num_wavelengths=4,
            )
            with h5py.File(dataset_path, "r+") as writer:
                writer[DatasetType.TRAIN.name]["num_layers=2"]["chunk_idx=0"].attrs[
                    "num_rows"
                ] = 3

            # when & then
            with self.assertRaises(ValueError):
                _ = sample_retention_split(
                    input_dataset_path=dataset_path,
                    dataset_type=DatasetType.TRAIN,
                    num_rows=1,
                    seed=25,
                )

    def test_compute_layer_allocation_raises_when_layer_values_are_empty(self) -> None:
        # given
        layer_values = []
        available_counts_by_layer: Dict[int, int] = {}

        # when & then
        with self.assertRaises(ValueError) as context:
            _ = _compute_layer_allocation(
                layer_values=layer_values,
                available_counts_by_layer=available_counts_by_layer,
                requested_num_rows=1,
            )
        self.assertEqual(
            str(context.exception),
            "Cannot compute layer allocations without numeric layer bins.",
        )

    def test_compute_layer_allocation_raises_when_requested_num_rows_is_negative(
        self,
    ) -> None:
        # given
        layer_values = [2]
        available_counts_by_layer = {2: 1}

        # when / then
        with self.assertRaises(ValueError) as context:
            _ = _compute_layer_allocation(
                layer_values=layer_values,
                available_counts_by_layer=available_counts_by_layer,
                requested_num_rows=-1,
            )
        self.assertEqual(
            str(context.exception), "requested_num_rows must be >= 0. Got -1."
        )

    def test_compute_layer_allocation_accepts_zero_requested_rows(self) -> None:
        # given
        layer_values = [2, 4]
        available_counts_by_layer = {2: 3, 4: 5}

        # when
        allocation_by_layer = _compute_layer_allocation(
            layer_values=layer_values,
            available_counts_by_layer=available_counts_by_layer,
            requested_num_rows=0,
        )

        # then
        self.assertEqual(allocation_by_layer, {4: 0, 2: 0})

    def test_compute_layer_allocation_assigns_remainder_to_larger_layer_bins(
        self,
    ) -> None:
        # given
        layer_values = [3, 2, 4]
        available_counts_by_layer = {2: 10, 3: 10, 4: 10}

        # when
        allocation_by_layer = _compute_layer_allocation(
            layer_values=layer_values,
            available_counts_by_layer=available_counts_by_layer,
            requested_num_rows=5,
        )

        # then
        self.assertEqual(allocation_by_layer, {4: 2, 3: 2, 2: 1})

    def test_compute_layer_allocation_redistributes_shortfall_in_descending_order(
        self,
    ) -> None:
        # given
        layer_values = [2, 3, 4]
        available_counts_by_layer = {2: 10, 3: 3, 4: 1}

        # when
        allocation_by_layer = _compute_layer_allocation(
            layer_values=layer_values,
            available_counts_by_layer=available_counts_by_layer,
            requested_num_rows=7,
        )

        # then
        self.assertEqual(allocation_by_layer, {4: 1, 3: 3, 2: 3})

    def test_compute_layer_allocation_raises_when_shortfall_cannot_be_redistributed(
        self,
    ) -> None:
        # given
        layer_values = [2]
        available_counts_by_layer = {2: 0}

        # when & then
        with self.assertRaises(ValueError) as context:
            _ = _compute_layer_allocation(
                layer_values=layer_values,
                available_counts_by_layer=available_counts_by_layer,
                requested_num_rows=1,
            )
        self.assertEqual(
            str(context.exception),
            "requested_num_rows exceeds total availability for provided layers. "
            "requested_num_rows=1, total_available=0.",
        )

    def test_compute_layer_allocation_raises_runtime_error_on_inconsistent_availability(
        self,
    ) -> None:
        # given
        layer_values = [2, 3]

        class InconsistentAvailabilityByLayer(dict):
            def __init__(self):
                super().__init__({2: 1, 3: 1})
                self._lookup_count = 0

            def __getitem__(self, key: int) -> int:
                self._lookup_count += 1
                if self._lookup_count <= 2:
                    return super().__getitem__(key)
                return 0

        available_counts_by_layer = InconsistentAvailabilityByLayer()

        # when & then
        with self.assertRaises(RuntimeError) as context:
            _ = _compute_layer_allocation(
                layer_values=layer_values,
                available_counts_by_layer=available_counts_by_layer,  # type: ignore[arg-type]
                requested_num_rows=1,
            )
        self.assertEqual(
            str(context.exception),
            "Internal error: could not redistribute shortfall despite verified total "
            "availability. requested_num_rows=1, total_available=2.",
        )

    def test_compute_layer_allocation_redistributes_shortfall_with_bin_saturation(
        self,
    ) -> None:
        # given
        layer_values = [2, 3, 4]
        available_counts_by_layer = {2: 1, 3: 3, 4: 3}

        # when
        allocation_by_layer = _compute_layer_allocation(
            layer_values=layer_values,
            available_counts_by_layer=available_counts_by_layer,
            requested_num_rows=7,
        )

        # then
        self.assertEqual(sum(allocation_by_layer.values()), 7)
        self.assertEqual(allocation_by_layer[4], 3)
        self.assertEqual(allocation_by_layer[3], 3)
        self.assertEqual(allocation_by_layer[2], 1)
        self.assertTrue(
            all(
                allocation_by_layer[layer_value]
                <= available_counts_by_layer[layer_value]
                for layer_value in layer_values
            )
        )

    def test_validate_no_duplicate_source_indices_raises_when_duplicates_exist(
        self,
    ) -> None:
        # given
        selected_row_references = [
            _RetentionRowReference(
                num_layers=2,
                source_index=5,
                chunk_path="TRAIN/num_layers=2/chunk_idx=0",
                relative_index=0,
            ),
            _RetentionRowReference(
                num_layers=2,
                source_index=5,
                chunk_path="TRAIN/num_layers=2/chunk_idx=0",
                relative_index=1,
            ),
        ]

        # when & then
        with self.assertRaises(RuntimeError):
            _validate_no_duplicate_source_indices(
                selected_row_references=selected_row_references
            )

    def test_sample_retention_split_ignores_non_numeric_children_and_auxiliary_groups(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "fixture.hdf5")
            with h5py.File(dataset_path, "w") as writer:
                train_group = writer.create_group(DatasetType.TRAIN.name)
                train_group.attrs["num_rows"] = 4
                split_metadata_group = train_group.create_group("metadata")
                split_metadata_group.create_dataset(
                    "flags", data=np.array([1, 0], dtype=np.int8)
                )
                train_group.create_dataset(
                    "split_info",
                    data=np.array([0.1, 0.2], dtype=np.float32),
                )

                for num_layers in (2, 3):
                    num_layers_group = train_group.create_group(
                        f"num_layers={num_layers}"
                    )
                    num_layers_metadata_group = num_layers_group.create_group(
                        "metadata"
                    )
                    num_layers_metadata_group.create_dataset(
                        "flags", data=np.array([1], dtype=np.int8)
                    )
                    chunk_group = num_layers_group.create_group("chunk_idx=0")
                    chunk_group.attrs["num_rows"] = 2
                    chunk_group.create_dataset("RTA", data=_build_rta_block(2, 5))

            # when
            result = sample_retention_split(
                input_dataset_path=dataset_path,
                dataset_type=DatasetType.TRAIN,
                num_rows=3,
                seed=31,
            )

            # then
            self.assertEqual(result.target_rta.shape, (3, 5, 3))
            sampled_layer_values = np.unique(
                result.metadata["retention_source_num_layers"]
            )
            self.assertEqual(set(sampled_layer_values.tolist()), {2, 3})

    def test_sample_retention_split_has_stable_source_indices_across_hdf5_insertion_order(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            ordered_dataset_path = os.path.join(temp_dir, "ordered.hdf5")
            reversed_dataset_path = os.path.join(temp_dir, "reversed.hdf5")
            self._create_source_index_stability_fixture(
                dataset_path=ordered_dataset_path,
                layer_order=[2, 4],
                chunk_order_by_layer={2: [0, 1], 4: [0, 1]},
            )
            self._create_source_index_stability_fixture(
                dataset_path=reversed_dataset_path,
                layer_order=[4, 2],
                chunk_order_by_layer={2: [1, 0], 4: [1, 0]},
            )

            # when
            ordered_result = sample_retention_split(
                input_dataset_path=ordered_dataset_path,
                dataset_type=DatasetType.TRAIN,
                num_rows=5,
                seed=77,
            )
            reversed_result = sample_retention_split(
                input_dataset_path=reversed_dataset_path,
                dataset_type=DatasetType.TRAIN,
                num_rows=5,
                seed=77,
            )

            # then
            np.testing.assert_array_equal(
                ordered_result.metadata["retention_source_index"],
                reversed_result.metadata["retention_source_index"],
            )
            np.testing.assert_array_equal(
                ordered_result.metadata["retention_source_num_layers"],
                reversed_result.metadata["retention_source_num_layers"],
            )

    @staticmethod
    def _create_source_index_stability_fixture(
        dataset_path: str,
        layer_order: List[int],
        chunk_order_by_layer: Dict[int, List[int]],
    ) -> None:
        with h5py.File(dataset_path, "w") as writer:
            train_group = writer.create_group(DatasetType.TRAIN.name)
            train_group.attrs["num_rows"] = 8
            train_group.create_group("metadata").create_dataset(
                "aux", data=np.array([1], dtype=np.int8)
            )
            for num_layers in layer_order:
                num_layers_group = train_group.create_group(f"num_layers={num_layers}")
                num_layers_group.create_group("metadata").create_dataset(
                    "aux", data=np.array([1], dtype=np.int8)
                )
                for chunk_idx in chunk_order_by_layer[num_layers]:
                    chunk_group = num_layers_group.create_group(
                        f"chunk_idx={chunk_idx}"
                    )
                    chunk_group.attrs["num_rows"] = 2
                    chunk_group.create_dataset("RTA", data=_build_rta_block(2, 7))

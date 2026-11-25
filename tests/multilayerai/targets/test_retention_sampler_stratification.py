import os
import tempfile
import unittest
from typing import Dict

import h5py
import numpy as np

from multilayerai.dataset.dataset_type import DatasetType
from multilayerai.targets.retention_sampler import (
    sample_retention_split,
    sample_retention_targets,
)


def _build_rta_block(num_rows: int, num_wavelengths: int) -> np.ndarray:
    if num_rows == 0:
        return np.zeros((0, num_wavelengths, 3), dtype=np.float32)
    reflectivity = np.linspace(0.1, 0.8, num_rows, dtype=np.float32).reshape(-1, 1)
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

    for num_layers, num_rows in sorted(rows_by_num_layers.items()):
        num_layers_group = split_group.create_group(f"num_layers={num_layers}")
        chunk_group = num_layers_group.create_group("chunk_idx=0")
        chunk_group.attrs["num_rows"] = int(num_rows)
        chunk_group.create_dataset(
            "RTA",
            data=_build_rta_block(num_rows=num_rows, num_wavelengths=num_wavelengths),
            dtype=np.float32,
        )


def _create_fixture_dataset(dataset_path: str) -> None:
    with h5py.File(dataset_path, "w") as writer:
        writer.attrs["wavelengths_um"] = np.linspace(3.0, 14.0, 7, dtype=np.float32)
        _write_split(
            writer=writer,
            dataset_type=DatasetType.TRAIN,
            rows_by_num_layers={2: 8, 3: 8, 4: 8},
            num_wavelengths=7,
        )
        _write_split(
            writer=writer,
            dataset_type=DatasetType.VALIDATION,
            rows_by_num_layers={2: 6, 3: 6, 4: 6},
            num_wavelengths=7,
        )


class TestRetentionSamplerStratification(unittest.TestCase):
    def test_seeded_retention_keeps_numeric_chunk_order_and_exact_source_spectra(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            source_path = os.path.join(temp_dir, "retention.hdf5")
            source_spectra = {}
            with h5py.File(source_path, "w") as writer:
                for split, offset in (
                    (DatasetType.TRAIN, 0),
                    (DatasetType.VALIDATION, 16),
                ):
                    reflectance = (
                        offset
                        + np.arange(8, dtype=np.float32)[:, None]
                        + np.array([0.0, 0.5])
                    ) / 32
                    spectra = np.stack(
                        (reflectance, np.zeros_like(reflectance), 1 - reflectance),
                        axis=-1,
                    ).astype(np.float32)
                    source_spectra[split] = spectra
                    group = writer.create_group(split.name)
                    group.attrs["num_rows"] = len(spectra)
                    for depth, chunk, start, stop in (
                        (10, 10, 5, 8),
                        (10, 2, 3, 5),
                        (2, 10, 1, 3),
                        (2, 2, 0, 1),
                    ):
                        rows = group.create_group(
                            f"num_layers={depth}/chunk_idx={chunk}"
                        )
                        rows.attrs["num_rows"] = stop - start
                        # An allocated trailing row is not a logical source sample.
                        rows.create_dataset(
                            "RTA",
                            data=np.concatenate(
                                (spectra[start:stop], np.full_like(spectra[:1], -1))
                            ),
                        )

            # when
            results = sample_retention_targets(source_path, 5, 5, seed=99)

            # then
            for split, selected in (
                (DatasetType.TRAIN, [0, 2, 4, 5, 6]),
                (DatasetType.VALIDATION, [1, 2, 3, 5, 6]),
            ):
                with self.subTest(split=split):
                    result = results[split]
                    np.testing.assert_array_equal(
                        result.target_rta, source_spectra[split][selected]
                    )
                    expected_metadata = {
                        "origin": np.full(5, 1, dtype=np.int8),
                        "family_id": np.zeros(5, dtype=np.int16),
                        "variant": np.zeros(5, dtype=np.int8),
                        "pair_id": np.full(5, -1, dtype=np.int64),
                        "retention_source_dataset_type": np.full(
                            5, split.value, dtype=np.int8
                        ),
                        "retention_source_index": np.array(selected, dtype=np.int64),
                        "retention_source_num_layers": np.array(
                            [2, 2, 10, 10, 10], dtype=np.int16
                        ),
                    }
                    for name, column in expected_metadata.items():
                        np.testing.assert_array_equal(
                            result.metadata[name], column, strict=True
                        )

    def test_sample_retention_split_stratifies_evenly_over_numeric_num_layers_bins(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "fixture.hdf5")
            _create_fixture_dataset(dataset_path)

            # when
            result = sample_retention_split(
                input_dataset_path=dataset_path,
                dataset_type=DatasetType.TRAIN,
                num_rows=9,
                seed=13,
            )

            # then
            self.assertEqual(result.target_rta.shape, (9, 7, 3))
            sampled_layer_values, sampled_layer_counts = np.unique(
                result.metadata["retention_source_num_layers"], return_counts=True
            )
            observed_counts = {
                int(layer_value): int(layer_count)
                for layer_value, layer_count in zip(
                    sampled_layer_values, sampled_layer_counts
                )
            }
            self.assertEqual(observed_counts, {2: 3, 3: 3, 4: 3})
            self.assertTrue(np.all(result.metadata["origin"] == 1))
            self.assertTrue(np.all(result.metadata["family_id"] == 0))
            self.assertTrue(np.all(result.metadata["variant"] == 0))
            self.assertTrue(np.all(result.metadata["pair_id"] == -1))

    def test_sample_retention_split_allocates_remainder_to_largest_num_layers_bins(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "fixture.hdf5")
            _create_fixture_dataset(dataset_path)

            # when
            result = sample_retention_split(
                input_dataset_path=dataset_path,
                dataset_type=DatasetType.TRAIN,
                num_rows=10,
                seed=13,
            )

            # then
            self.assertEqual(result.target_rta.shape, (10, 7, 3))
            sampled_layer_values, sampled_layer_counts = np.unique(
                result.metadata["retention_source_num_layers"], return_counts=True
            )
            observed_counts = {
                int(layer_value): int(layer_count)
                for layer_value, layer_count in zip(
                    sampled_layer_values, sampled_layer_counts
                )
            }
            self.assertEqual(observed_counts, {2: 3, 3: 3, 4: 4})

    def test_sample_retention_targets_keeps_split_provenance_and_unique_indices(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "fixture.hdf5")
            _create_fixture_dataset(dataset_path)

            # when
            results = sample_retention_targets(
                input_dataset_path=dataset_path,
                train_num_rows=12,
                validation_num_rows=9,
                seed=99,
            )

            # then
            train_result = results[DatasetType.TRAIN]
            validation_result = results[DatasetType.VALIDATION]

            self.assertEqual(train_result.target_rta.shape, (12, 7, 3))
            self.assertEqual(validation_result.target_rta.shape, (9, 7, 3))
            self.assertTrue(
                np.all(
                    train_result.metadata["retention_source_dataset_type"]
                    == DatasetType.TRAIN.value
                )
            )
            self.assertTrue(
                np.all(
                    validation_result.metadata["retention_source_dataset_type"]
                    == DatasetType.VALIDATION.value
                )
            )
            self.assertEqual(
                len(np.unique(train_result.metadata["retention_source_index"])), 12
            )
            self.assertEqual(
                len(np.unique(validation_result.metadata["retention_source_index"])), 9
            )


if __name__ == "__main__":
    unittest.main()

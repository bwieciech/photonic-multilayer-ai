import os
import tempfile
import unittest
from itertools import product
from pathlib import Path

import h5py
import numpy as np

from multilayerai.dataset import DatasetType, RTADataset, RTADatasetMode
from multilayerai.scripts.subsample_target_dataset import subsample_target_dataset
from tests.multilayerai.testutils.target_dataset_fixtures import (
    write_minimal_target_dataset,
)


class TestSubsampleTargetDataset(unittest.TestCase):
    def setUp(self) -> None:
        self._temp_dir = tempfile.TemporaryDirectory()
        self._source_path = os.path.join(self._temp_dir.name, "source.hdf5")
        self._output_path = os.path.join(self._temp_dir.name, "subset.hdf5")
        # TRAIN is family-blocky: chunk 0 is family 0, chunk 1 is family 1.
        self._source_rta = write_minimal_target_dataset(
            self._source_path,
            train_chunk_rows=[8, 8],
            validation_chunk_rows=[8],
            train_family_ids=[0] * 8 + [1] * 8,
        )

    def tearDown(self) -> None:
        self._temp_dir.cleanup()

    def test_subsample_writes_requested_row_counts_and_attributes(self):
        # given / when
        subsample_target_dataset(self._source_path, self._output_path, 6, 4, seed=1)

        # then
        with h5py.File(self._output_path, "r") as file:
            self.assertEqual(int(file["TRAIN"].attrs["num_rows"]), 6)
            self.assertEqual(int(file["VALIDATION"].attrs["num_rows"]), 4)
            self.assertEqual(int(file.attrs["num_rows"]), 10)
            self.assertEqual(int(file.attrs["targets_schema_version"]), 1)
            self.assertEqual(int(file.attrs["max_layers"]), 4)

    def test_subsample_rows_come_from_source_rows(self):
        # given / when
        subsample_target_dataset(self._source_path, self._output_path, 6, 4, seed=2)

        # then: every subsampled RTA row exists among the source rows
        with h5py.File(self._output_path, "r") as file:
            written = file["TRAIN"]["num_layers=None"]["chunk_idx=0"]["RTA"][:]
        source_rows = self._source_rta["TRAIN"].reshape(16, -1)
        for row in written.reshape(written.shape[0], -1):
            distances = np.abs(source_rows - row).sum(axis=1)
            self.assertAlmostEqual(float(distances.min()), 0.0)

    def test_empty_splits_have_correct_counts_and_load_in_targets_mode(self):
        for (train, validation), shuffle in product(
            [(6, 0), (0, 4), (0, 0)], [False, True]
        ):
            with self.subTest(train=train, validation=validation, shuffle=shuffle):
                subsample_target_dataset(
                    self._source_path,
                    self._output_path,
                    train,
                    validation,
                    seed=7,
                    shuffle_rows=shuffle,
                )
                with h5py.File(self._output_path, "r") as file:
                    self.assertEqual(file.attrs["num_rows"], train + validation)
                    self.assertEqual(file["TRAIN"].attrs["num_rows"], train)
                    self.assertEqual(file["VALIDATION"].attrs["num_rows"], validation)
                for split, count in (
                    (DatasetType.TRAIN, train),
                    (DatasetType.VALIDATION, validation),
                ):
                    with RTADataset(
                        self._output_path, False, split, mode=RTADatasetMode.TARGETS
                    ) as dataset:
                        self.assertEqual(len(dataset), count)

    def test_can_subsample_a_dataset_with_an_existing_empty_split(self):
        subsample_target_dataset(self._source_path, self._output_path, 6, 0, seed=1)
        smaller_output = os.path.join(self._temp_dir.name, "smaller.hdf5")
        subsample_target_dataset(self._output_path, smaller_output, 2, 0, seed=2)
        with h5py.File(smaller_output, "r") as file:
            self.assertEqual(file.attrs["num_rows"], 2)
            self.assertEqual(file["VALIDATION"].attrs["num_rows"], 0)

    def test_failed_validation_split_preserves_destination(self):
        output = Path(self._output_path)
        with self.assertRaises(ValueError):
            subsample_target_dataset(self._source_path, self._output_path, 6, 9, seed=1)
        self.assertFalse(output.exists())

        subsample_target_dataset(self._source_path, self._output_path, 6, 4, seed=1)
        original = output.read_bytes()
        with self.assertRaises(ValueError):
            subsample_target_dataset(self._source_path, self._output_path, 6, 9, seed=1)
        self.assertEqual(output.read_bytes(), original)

    def test_subsample_mixes_families_across_blocky_chunks(self):
        # given / when
        subsample_target_dataset(self._source_path, self._output_path, 12, 4, seed=3)

        # then: with 12 of 16 rows drawn, both family blocks must be present
        with h5py.File(self._output_path, "r") as file:
            families = file["TRAIN"]["num_layers=None"]["chunk_idx=0"]["metadata"][
                "family_id"
            ][:]
        self.assertIn(0, families)
        self.assertIn(1, families)

    def test_subsample_is_deterministic_per_seed(self):
        # given
        other_output = os.path.join(self._temp_dir.name, "subset2.hdf5")

        # when
        subsample_target_dataset(self._source_path, self._output_path, 6, 4, seed=42)
        subsample_target_dataset(self._source_path, other_output, 6, 4, seed=42)

        # then
        with (
            h5py.File(self._output_path, "r") as first,
            h5py.File(other_output, "r") as second,
        ):
            np.testing.assert_array_equal(
                first["TRAIN"]["num_layers=None"]["chunk_idx=0"]["RTA"][:],
                second["TRAIN"]["num_layers=None"]["chunk_idx=0"]["RTA"][:],
            )

    def test_subsample_splits_output_into_requested_chunk_sizes(self):
        # given / when
        subsample_target_dataset(
            self._source_path, self._output_path, 6, 4, seed=1, output_chunk_rows=4
        )

        # then
        with h5py.File(self._output_path, "r") as file:
            train_group = file["TRAIN"]["num_layers=None"]
            self.assertEqual(sorted(train_group.keys()), ["chunk_idx=0", "chunk_idx=1"])
            self.assertEqual(int(train_group["chunk_idx=0"].attrs["num_rows"]), 4)
            self.assertEqual(int(train_group["chunk_idx=1"].attrs["num_rows"]), 2)

    def test_subsample_output_loads_in_targets_mode(self):
        # given / when
        subsample_target_dataset(self._source_path, self._output_path, 6, 4, seed=1)

        # then
        train = RTADataset(
            self._output_path, False, DatasetType.TRAIN, mode=RTADatasetMode.TARGETS
        )
        validation = RTADataset(
            self._output_path,
            False,
            DatasetType.VALIDATION,
            mode=RTADatasetMode.TARGETS,
        )
        self.assertEqual(len(train), 6)
        self.assertEqual(len(validation), 4)
        self.assertEqual(train[0].target_rta.shape, (6, 3))

    def test_subsample_with_shuffle_rows_interleaves_family_blocks(self):
        # given: TRAIN chunk 0 holds only family 0 and chunk 1 only family 1,
        # so an unshuffled full-split copy keeps family 0 in the first half.
        subsample_target_dataset(
            self._source_path, self._output_path, 16, 4, seed=3, shuffle_rows=True
        )

        # when
        with h5py.File(self._output_path, "r") as file:
            families = file["TRAIN"]["num_layers=None"]["chunk_idx=0"]["metadata"][
                "family_id"
            ][:]

        # then: the first half of the output must contain both families
        first_half = families[:8]
        self.assertIn(0, first_half)
        self.assertIn(1, first_half)

    def test_subsample_with_shuffle_rows_keeps_row_integrity(self):
        # given
        subsample_target_dataset(
            self._source_path, self._output_path, 12, 4, seed=5, shuffle_rows=True
        )

        # when
        with h5py.File(self._output_path, "r") as file:
            rta = file["TRAIN"]["num_layers=None"]["chunk_idx=0"]["RTA"][:]

        # then: every output row must be bit-identical to some source row
        source_rows = {
            row.tobytes() for row in self._source_rta["TRAIN"].reshape(16, -1)
        }
        for row in rta.reshape(rta.shape[0], -1):
            self.assertIn(row.tobytes(), source_rows)

    def test_subsample_rejects_oversized_requests(self):
        # given / when / then
        with self.assertRaises(ValueError):
            subsample_target_dataset(
                self._source_path, self._output_path, 17, 4, seed=1
            )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()

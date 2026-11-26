import hashlib
import json
import os
import pickle
import tempfile
import unittest
from pathlib import Path

import h5py

from multilayerai.dataset import DatasetType, RTADataset, RTADatasetMode
from multilayerai.dataset.split_metadata import dataset_identity
from tests.multilayerai.testutils.target_dataset_fixtures import (
    write_minimal_target_dataset,
)


class TestSplitMetadata(unittest.TestCase):
    def test_worker_refuses_to_reuse_cached_rows_when_its_dataset_was_replaced(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.hdf5"
            replacement = path.with_suffix(".replacement")
            for legacy in (True, False):
                with self.subTest(legacy=legacy):
                    write_minimal_target_dataset(str(path))
                    if not legacy:
                        with h5py.File(path, "r+") as file:
                            file.attrs["dataset_id"] = "original"
                    with RTADataset(
                        str(path),
                        cache_data=True,
                        dataset_type=DatasetType.TRAIN,
                        mode=RTADatasetMode.TARGETS,
                    ) as dataset:
                        expected = dataset.dataset_id
                        serialized = pickle.dumps(dataset)
                    with pickle.loads(serialized) as reopened:
                        self.assertEqual(reopened.dataset_id, expected)
                    # when
                    write_minimal_target_dataset(str(replacement))
                    if not legacy:
                        with h5py.File(replacement, "r+") as file:
                            file.attrs["dataset_id"] = "new"
                    replacement.replace(path)
                    # then
                    with self.assertRaisesRegex(
                        ValueError,
                        r"^The dataset changed before its reader could be reopened\.$",
                    ):
                        pickle.loads(serialized)

    def test_paths_and_open_readers_use_the_file_uuid_or_complete_legacy_sha256(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "spectra.hdf5"
            write_minimal_target_dataset(str(path))
            digest = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()

            # when / then
            for expected in (digest, "dataset-2"):
                with self.subTest(expected=expected):
                    if expected == "dataset-2":
                        with h5py.File(path, "r+") as writer:
                            writer.attrs["dataset_id"] = expected
                    self.assertEqual(dataset_identity(str(path)), expected)
                    with RTADataset(
                        str(path),
                        cache_data=False,
                        dataset_type=DatasetType.TRAIN,
                        mode=RTADatasetMode.TARGETS,
                    ) as dataset:
                        self.assertEqual(dataset.dataset_id, expected)

    def test_open_legacy_dataset_keeps_its_own_identity_when_the_path_is_replaced(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "spectra.hdf5"
            replacement = Path(directory) / "replacement.hdf5"
            write_minimal_target_dataset(str(path))
            expected = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
            write_minimal_target_dataset(str(replacement))
            with h5py.File(replacement, "r+") as writer:
                writer.attrs["dataset_id"] = "replacement"
            with RTADataset(
                str(path),
                cache_data=False,
                dataset_type=DatasetType.TRAIN,
                mode=RTADatasetMode.TARGETS,
            ) as dataset:
                # when
                os.replace(replacement, path)
                # then
                self.assertEqual(dataset.dataset_id, expected)
                self.assertEqual(dataset_identity(str(path)), "replacement")

    def test_missing_required_split_is_reported_in_legacy_and_declared_three_way_files(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "spectra.hdf5"
            for missing in DatasetType:
                with self.subTest(missing=missing):
                    with h5py.File(path, "w") as file:
                        for split in DatasetType:
                            if split != missing:
                                file.create_group(split.name)
                        if missing == DatasetType.TEST:
                            file.attrs["dataset_type_to_index"] = json.dumps(
                                {s.name: s.value for s in DatasetType}
                            )
                    # when / then
                    with self.assertRaisesRegex(
                        ValueError, f"^Missing split {missing.name} in dataset\\.$"
                    ):
                        RTADataset.available_splits(str(path))

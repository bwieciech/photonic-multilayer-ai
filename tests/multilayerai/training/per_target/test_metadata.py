import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from multilayerai.dataset import DatasetType, RTADataset, RTADatasetMode
from multilayerai.training.per_target.metadata import (
    DATASET_METADATA_KEYS,
    build_dataset_metadata,
    load_checkpoint_dataset_metadata,
    validate_dataset_metadata,
)
from tests.multilayerai.testutils.asset_paths import get_test_asset_paths


class TestPerTargetDatasetMetadata(unittest.TestCase):
    def setUp(self) -> None:
        dataset_path, _ = get_test_asset_paths()
        self.dataset_path = dataset_path
        with RTADataset(
            dataset_path,
            cache_data=False,
            dataset_type=DatasetType.TRAIN,
            mode=RTADatasetMode.TARGETS,
        ) as dataset:
            self.metadata = build_dataset_metadata(dataset)

    def test_builder_records_exact_vocabulary_tokens_and_wavelength_grid(self) -> None:
        # given / when / then
        self.assertEqual(tuple(self.metadata), DATASET_METADATA_KEYS)
        self.assertEqual(
            self.metadata["padding_idx"],
            len(self.metadata["materials_to_indices"]),
        )
        self.assertEqual(
            self.metadata["start_of_structure_idx"],
            self.metadata["padding_idx"] + 1,
        )
        self.assertEqual(
            self.metadata["end_of_structure_idx"],
            self.metadata["padding_idx"] + 2,
        )
        self.assertEqual(len(self.metadata["wavelengths_um"]), 111)
        self.assertEqual(self.metadata["wavelengths_dtype"], "float64")

    def test_loader_uses_persisted_metadata_or_legacy_source_dataset(self) -> None:
        # given / when
        persisted = load_checkpoint_dataset_metadata(
            {"dataset_metadata": self.metadata},
            source_dataset_path="unused",
        )
        legacy = load_checkpoint_dataset_metadata(
            {}, source_dataset_path=self.dataset_path
        )

        # then
        self.assertEqual(persisted, self.metadata)
        self.assertEqual(legacy, self.metadata)

    @patch("multilayerai.training.per_target.metadata.build_dataset_metadata")
    @patch("multilayerai.training.per_target.metadata.RTADataset")
    def test_loader_opens_legacy_source_in_lightweight_target_mode(
        self,
        dataset_class_mock: MagicMock,
        build_dataset_metadata_mock: MagicMock,
    ) -> None:
        # given
        source_dataset = object()
        dataset_class_mock.return_value.__enter__.return_value = source_dataset
        build_dataset_metadata_mock.return_value = self.metadata

        # when
        result = load_checkpoint_dataset_metadata(
            {}, source_dataset_path=self.dataset_path
        )

        # then
        dataset_class_mock.assert_called_once_with(
            self.dataset_path,
            cache_data=False,
            dataset_type=DatasetType.TRAIN,
            mode=RTADatasetMode.TARGETS,
        )
        build_dataset_metadata_mock.assert_called_once_with(source_dataset)
        self.assertEqual(result, self.metadata)

    def test_loader_rejects_malformed_or_unavailable_checkpoint_identity(self) -> None:
        # given / when / then
        with self.assertRaisesRegex(ValueError, "must be a mapping"):
            load_checkpoint_dataset_metadata(
                {"dataset_metadata": None}, source_dataset_path="unused"
            )
        with tempfile.TemporaryDirectory() as temp_dir:
            missing_path = os.path.join(temp_dir, "missing.hdf5")
            with self.assertRaisesRegex(ValueError, "identity is unavailable"):
                load_checkpoint_dataset_metadata({}, missing_path)

    def test_validator_accepts_equal_metadata_and_reports_missing_or_changed_keys(
        self,
    ) -> None:
        # given / when / then
        validate_dataset_metadata(self.metadata, self.metadata)
        missing = dict(self.metadata)
        missing.pop("wavelengths_dtype")
        with self.assertRaisesRegex(ValueError, "missing required keys"):
            validate_dataset_metadata(self.metadata, missing)
        changed = dict(self.metadata)
        changed["wavelengths_um"] = list(reversed(changed["wavelengths_um"]))
        with self.assertRaisesRegex(ValueError, "wavelengths_um"):
            validate_dataset_metadata(self.metadata, changed)

    def test_generated_target_metadata_accepts_source_grid_at_stored_precision(self):
        target_grid = np.asarray(self.metadata["wavelengths_um"], dtype=np.float32)
        standalone = {
            **self.metadata,
            "wavelengths_um": target_grid.tolist(),
            "wavelengths_dtype": "float32",
            "max_layers": 0,
        }
        validate_dataset_metadata(standalone, self.metadata)
        target_grid[1] = np.nextafter(target_grid[1], np.float32(np.inf))
        standalone["wavelengths_um"] = target_grid.tolist()
        with self.assertRaisesRegex(ValueError, "wavelengths_um"):
            validate_dataset_metadata(standalone, self.metadata)


if __name__ == "__main__":
    unittest.main()

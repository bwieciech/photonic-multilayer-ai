import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from multilayerai.dataset import DatasetType, RTADataset, RTADatasetMode
from multilayerai.dataset.split_metadata import dataset_identity
from multilayerai.evaluation.spectrum_overlap import (
    audit_upstream_overlap,
    inherited_datasets,
    spectrum_blocks,
)
from tests.multilayerai.testutils.target_dataset_fixtures import (
    float32_cutoff_pair,
    write_minimal_target_dataset,
)


class TestUpstreamOverlap(unittest.TestCase):
    def test_upstream_audit_detects_overlap_hidden_by_float32_normalization(
        self,
    ) -> None:
        # given
        pair = float32_cutoff_pair()
        for path in (self.source, self.target):
            write_minimal_target_dataset(
                path, num_wavelengths=2, train_chunk_rows=[1], validation_chunk_rows=[1]
            )
        with h5py.File(self.source, "r+") as source:
            source["TRAIN/num_layers=None/chunk_idx=0/RTA"][0] = pair[0]
            source["VALIDATION/num_layers=None/chunk_idx=0/RTA"][0] = [0, 1, 0]
            source.attrs["generator_config_json"] = json.dumps(
                {"closest_neighbor_threshold": 0.995}
            )
        with h5py.File(self.target, "r+") as target:
            target.copy("VALIDATION", "TEST")
            target["TEST/num_layers=None/chunk_idx=0/RTA"][0] = pair[1]
            target["TEST/num_layers=None/chunk_idx=0/dataset_type"][:] = 2
            target.attrs["num_rows"] += 1
        # when
        (report,) = audit_upstream_overlap(self.target, {self.source: None})
        # then
        self.assertEqual(
            (report["status"], report["matching_test_rows"]), ("overlap_found", 1)
        )

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.source = str(Path(directory.name) / "parent.hdf5")
        self.target = str(Path(directory.name) / "target.hdf5")
        for path in (self.source, self.target):
            write_minimal_target_dataset(
                path, train_chunk_rows=[2], validation_chunk_rows=[2]
            )
        with h5py.File(self.target, "r+") as f:
            f.copy("VALIDATION", "TEST")
            f.attrs["num_rows"] += 2
            f["TEST/num_layers=None/chunk_idx=0/dataset_type"][:] = 2

    def test_grid_comparison_preserves_precision_available_in_both_files(self) -> None:
        # given
        with (
            h5py.File(self.source, "r+") as source,
            h5py.File(self.target, "r+") as target,
        ):
            source_grid = np.asarray(source.attrs["wavelengths_um"], dtype=np.float64)
            target_grid = source_grid.copy()
            target_grid[1] = np.nextafter(source_grid[1], np.inf)
            source.attrs["wavelengths_um"] = source_grid
            target.attrs["wavelengths_um"] = target_grid

        # when / then
        with self.assertRaisesRegex(ValueError, "wavelength grid"):
            audit_upstream_overlap(self.target, {self.source: None})
        with h5py.File(self.target, "r+") as target:
            target.attrs["wavelengths_um"] = source_grid.astype(np.float32)
        self.assertEqual(
            audit_upstream_overlap(self.target, {self.source: None})[0]["status"],
            "threshold_unspecified",
        )
        with (
            h5py.File(self.source, "r+") as source,
            h5py.File(self.target, "r+") as target,
        ):
            source.attrs["wavelengths_um"] = source_grid.astype(np.float32)
            target.attrs["wavelengths_um"] = source_grid
        self.assertEqual(
            audit_upstream_overlap(self.target, {self.source: None})[0]["status"],
            "threshold_unspecified",
        )

    def test_audit_refuses_channel_major_spectra_even_when_the_flattened_width_matches(
        self,
    ) -> None:
        # given
        with h5py.File(self.source, "r+") as source:
            source.attrs["generator_config_json"] = json.dumps(
                {"closest_neighbor_threshold": 0.995}
            )
            chunk = source["VALIDATION/num_layers=None/chunk_idx=0"]
            transposed = chunk["RTA"][:].transpose(0, 2, 1)
            del chunk["RTA"]
            chunk.create_dataset("RTA", data=transposed)

        # when / then
        with self.assertRaisesRegex(ValueError, "RTA shape"):
            audit_upstream_overlap(self.target, {self.source: None})

    def test_spectrum_blocks_read_every_logical_row_across_block_and_chunk_boundaries(
        self,
    ) -> None:
        # given
        rows = np.arange(516, dtype=np.float32)
        values = np.zeros((516, 6, 3), dtype=np.float32)
        values[:, :, 0] = rows[:, None]
        values[:, :, 1] = 1.0
        with h5py.File(self.target, "r+") as target:
            del target["TEST/num_layers=None"]
            groups = target["TEST"].create_group("num_layers=None")
            first = groups.create_group("chunk_idx=0")
            first.create_dataset("RTA", data=values[:515])
            first.attrs["num_rows"] = 513
            last = groups.create_group("chunk_idx=1")
            last.create_dataset("RTA", data=values[515:])
            last.attrs["num_rows"] = 1
            empty = groups.create_group("chunk_idx=2")
            empty.create_dataset("RTA", data=values[:0])
            empty.attrs["num_rows"] = 0
            target["TEST"].attrs["num_rows"] = 514

            # when
            observed = np.concatenate(list(spectrum_blocks(target, DatasetType.TEST)))

        # then
        expected = (
            np.concatenate([values[:513], values[515:]])
            .reshape(514, -1)
            .astype(np.float64)
        )
        np.testing.assert_array_equal(observed, expected)

    def test_legacy_and_three_split_iteration_preserve_order_and_exact_counts(
        self,
    ) -> None:
        # given
        self.assertEqual(
            RTADataset.available_splits(self.source),
            (DatasetType.TRAIN, DatasetType.VALIDATION),
        )
        # when
        with (
            RTADataset(
                self.target, cache_data=False, mode=RTADatasetMode.TARGETS
            ) as all_data,
            RTADataset(
                self.target,
                cache_data=False,
                dataset_type=DatasetType.TEST,
                mode=RTADatasetMode.TARGETS,
            ) as test,
        ):
            # then
            self.assertEqual(len(all_data), 6)
            np.testing.assert_array_equal(all_data[-1].target_rta, test[-1].target_rta)
        with self.assertRaisesRegex(ValueError, "Missing split TEST"):
            RTADataset(self.source, cache_data=False, dataset_type=DatasetType.TEST)
        with h5py.File(self.target, "r+") as f:
            del f["TEST"]
            f.attrs["dataset_type_to_index"] = json.dumps(
                {s.name: s.value for s in DatasetType}
            )
        with self.assertRaisesRegex(ValueError, "Missing split TEST"):
            RTADataset.available_splits(self.target)

    def test_lineage_prefers_checkpoint_source_id_and_path_after_dataset_replacement(
        self,
    ) -> None:
        # given
        recorded_id = "original-parent"
        with h5py.File(self.source, "r+") as source:
            source.attrs["dataset_id"] = "new-parent"
        checkpoint = {
            "dataset_metadata": {
                "dataset_path": self.source,
                "dataset_id": recorded_id,
                "upstream_datasets": {self.source + ".ancestor": None},
            }
        }
        # when
        lineage = inherited_datasets(
            checkpoint, self.target, self.target, dataset_identity(self.target)
        )
        # then
        self.assertEqual(
            lineage, {self.source + ".ancestor": None, self.source: recorded_id}
        )

    def test_reference_records_identity_and_counts_only_held_out_rows_with_matches(
        self,
    ) -> None:
        # given
        with h5py.File(self.source, "r+") as f:
            f.attrs["dataset_id"] = "source"
            f.attrs["generator_config_json"] = json.dumps(
                {"closest_neighbor_threshold": 0.9999}
            )
        with h5py.File(self.target, "r+") as f:
            f["TEST/num_layers=None/chunk_idx=0/RTA"][1] = [1.0, 0.0, 0.0]
        # when
        refs = inherited_datasets(
            {}, self.source, self.target, dataset_identity(self.target)
        )
        (report,) = audit_upstream_overlap(self.target, refs)
        # then
        self.assertEqual(refs, {self.source: "source"})
        self.assertEqual(
            (
                report["status"],
                report["matching_test_rows"],
                report["audited_test_rows"],
                report["reference_rows"],
            ),
            ("overlap_found", 1, 2, 4),
        )
        with h5py.File(self.target, "r+") as f:
            f.attrs["generator_config_json"] = json.dumps(
                {"closest_neighbor_threshold": 1.0}
            )
        self.assertEqual(
            audit_upstream_overlap(self.target, refs)[0]["status"], "clear"
        )

    def test_parent_identity_and_missing_threshold_are_reported(self) -> None:
        # given
        missing = self.source + ".missing"
        upstream = {
            missing: None,
            self.target: "old",
            self.source: dataset_identity(self.source),
        }
        # when
        results = audit_upstream_overlap(self.target, upstream)
        # then
        self.assertEqual(
            [r["status"] for r in results],
            ["source_unavailable", "source_identity_changed", "threshold_unspecified"],
        )
        self.assertEqual(
            [(r["dataset_path"], r["dataset_id"]) for r in results],
            list(upstream.items()),
        )

        updated = inherited_datasets(
            {
                "dataset_metadata": {
                    "dataset_path": self.source,
                    "upstream_datasets": {missing: None},
                }
            },
            self.source,
            self.source,
            dataset_identity(self.source),
        )
        self.assertEqual(updated, {missing: None})

    def test_matching_rows_accumulate_across_test_chunks_and_both_reference_splits(
        self,
    ) -> None:
        # given
        with (
            h5py.File(self.target, "r+") as target,
            h5py.File(self.source, "r+") as source,
        ):
            source.attrs["generator_config_json"] = json.dumps(
                {"closest_neighbor_threshold": 0.9999}
            )
            test_layers = target["TEST/num_layers=None"]
            target.copy(test_layers["chunk_idx=0"], test_layers, "chunk_idx=1")
            test_layers["chunk_idx=1/RTA"][:] = source[
                "TRAIN/num_layers=None/chunk_idx=0/RTA"
            ][:]
            test_layers["chunk_idx=1/RTA"][1] = [1.0, 0.0, 0.0]
            target["TEST"].attrs["num_rows"] = 4
            source.copy("TRAIN", "TEST")
            source["TEST/num_layers=None/chunk_idx=0/RTA"][0] = [1.0, 0.0, 0.0]
        missing = self.source + ".missing"
        source_id = dataset_identity(self.source)

        # when
        missing_report, unspecified, actual = audit_upstream_overlap(
            self.target, {missing: None, self.target: None, self.source: source_id}
        )

        # then
        self.assertEqual(
            missing_report,
            {
                "dataset_path": missing,
                "dataset_id": None,
                "status": "source_unavailable",
            },
        )
        self.assertEqual(unspecified["status"], "threshold_unspecified")
        self.assertEqual(
            actual,
            {
                "dataset_path": self.source,
                "dataset_id": source_id,
                "status": "overlap_found",
                "closest_neighbor_threshold": 0.9999,
                "matching_test_rows": 3,
                "audited_test_rows": 4,
                "reference_rows": 4,
            },
        )

    def test_audit_rejects_incompatible_grids_and_invalid_chunk_and_split_counts(
        self,
    ) -> None:
        # given
        with h5py.File(self.source, "r+") as f:
            f.attrs["wavelengths_um"] = [1, 2]
        # when / then
        with self.assertRaisesRegex(ValueError, "wavelength grid"):
            audit_upstream_overlap(self.target, {self.source: None})
        with h5py.File(self.target, "r+") as f:
            chunk = f["TEST/num_layers=None/chunk_idx=0"]
            chunk.attrs["num_rows"] = 3
            with self.assertRaisesRegex(ValueError, "Invalid row count"):
                list(spectrum_blocks(f, DatasetType.TEST))
            chunk.attrs["num_rows"] = 1
            with self.assertRaisesRegex(ValueError, "Split row count mismatch"):
                list(spectrum_blocks(f, DatasetType.TEST))

    def test_expected_holdout_identity_rejects_replaced_test_before_auditing(
        self,
    ) -> None:
        # given
        original = dataset_identity(self.target)
        with h5py.File(self.target, "r+") as test:
            test.attrs["dataset_id"] = "replacement"

        # when / then
        with self.assertRaisesRegex(ValueError, "TEST dataset changed"):
            audit_upstream_overlap(
                self.target, {self.source: None}, expected_test_id=original
            )

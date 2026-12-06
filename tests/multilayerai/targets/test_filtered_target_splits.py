import json
import os
import shutil
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch

import h5py
import numpy as np

from multilayerai.dataset.dataset_type import DatasetType
from multilayerai.scripts import generate_target_dataset as target_generation
from multilayerai.scripts.generate_target_dataset import generate_target_dataset
from multilayerai.targets.generation_configuration import (
    SplitFamilyCounts,
    TargetDatasetGenerationConfig,
    TargetFamilyCounts,
)
from tests.multilayerai.testutils.spectrum_differences import (
    pairwise_mean_absolute_differences,
)


class TestFilteredTargetSplits(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        source = os.path.join(self.directory.name, "source.hdf5")
        self.output = os.path.join(self.directory.name, "targets.hdf5")
        with h5py.File(source, "w") as writer:
            writer.attrs["max_layers"] = 2
            writer.attrs["wavelengths_um"] = np.linspace(3, 14, 111)
            writer.attrs["materials_to_indices"] = json.dumps({"Air": 0})
            writer.attrs["dataset_id"] = "static-source"
            for split in DatasetType:
                group = writer.create_group(split.name)
                group.attrs["num_rows"] = 1
                chunk = group.create_group("num_layers=2/chunk_idx=0")
                chunk.attrs["num_rows"] = 1
                spectrum = np.zeros((1, 111, 3), dtype=np.float32)
                spectrum[:, :, split.value] = 1
                chunk.create_dataset("RTA", data=spectrum)
        counts = SplitFamilyCounts(0, 0, 0, 0, 3, 0, 1)
        self.config = TargetDatasetGenerationConfig(
            self.directory.name,
            self.output,
            TargetFamilyCounts(counts, counts, counts),
            input_dataset_path=source,
            min_mean_absolute_difference=0.01,
            max_chunk_size=1,
            hard_edge_fraction=0.5,
        )

    def test_global_filter_honors_all_family_quotas_and_preserves_each_retention_source(
        self,
    ) -> None:
        # given
        spectra = []

        # when
        generate_target_dataset(self.config)

        # then
        with h5py.File(self.output) as reader:
            self.assertEqual(reader.attrs["source_dataset_id"], "static-source")
            self.assertEqual(reader.attrs["num_rows"], 12)
            settings = json.loads(reader.attrs["generator_config_json"])
            self.assertEqual(settings["min_mean_absolute_difference"], 0.01)
            for split in DatasetType:
                self.assertEqual(reader[split.name].attrs["num_rows"], 4)
                chunks = list(reader[f"{split.name}/num_layers=None"].values())
                pairs = []
                for chunk in chunks:
                    row = chunk["RTA"][0]
                    spectra.append(row.reshape(-1).astype(np.float64))
                    self.assertEqual(chunk["dataset_type"][0], split.value)
                    metadata = chunk["metadata"]
                    if metadata["origin"][0] == 1:
                        self.assertEqual(metadata["retention_source_index"][0], 0)
                        self.assertEqual(
                            metadata["retention_source_dataset_type"][0], split.value
                        )
                        np.testing.assert_array_equal(
                            row, np.tile(np.eye(3)[split.value], (111, 1))
                        )
                    elif metadata["pair_id"][0] != -1:
                        pairs.append((metadata["pair_id"][0], metadata["variant"][0]))
                self.assertEqual(len(pairs), 2)
                self.assertEqual(pairs[0][0], pairs[1][0])
                self.assertNotEqual(pairs[0][1], pairs[1][1])
        vectors = np.stack(spectra)
        differences = pairwise_mean_absolute_differences(vectors, vectors)
        closest = differences[np.triu_indices(len(vectors), 1)].min()
        self.assertGreaterEqual(closest, 0.01)

    def test_impossible_retention_quota_keeps_previous_file_and_reports_split_and_layer(
        self,
    ) -> None:
        # given
        generate_target_dataset(self.config)
        with h5py.File(self.output) as reader:
            previous_id = reader.attrs["dataset_id"]
        with h5py.File(self.config.input_dataset_path, "r+") as source:
            source["TEST/num_layers=2/chunk_idx=0/RTA"][:] = source[
                "TRAIN/num_layers=2/chunk_idx=0/RTA"
            ][:]

        # when / then
        with self.assertRaisesRegex(
            ValueError, "TEST, 2 layers: requested 1, accepted 0, attempted 1"
        ):
            generate_target_dataset(self.config)
        with h5py.File(self.output) as reader:
            self.assertEqual(previous_id, reader.attrs["dataset_id"])

    def test_replacing_static_source_during_retention_cannot_publish_misattributed_spectra(
        self,
    ) -> None:
        # given
        generate_target_dataset(self.config)
        with h5py.File(self.output) as targets:
            prior_id = targets.attrs["dataset_id"]
        source = self.config.input_dataset_path
        replacement = os.path.join(self.directory.name, "replacement.hdf5")
        shutil.copyfile(source, replacement)
        with h5py.File(replacement, "r+") as writer:
            writer.attrs["dataset_id"] = "replacement"
        sample = target_generation.sample_configured_retention_targets

        def replace_after_sampling(*args, **kwargs):
            results = sample(*args, **kwargs)
            os.replace(replacement, source)
            return results

        # when / then
        with (
            patch.object(
                target_generation,
                "sample_configured_retention_targets",
                side_effect=replace_after_sampling,
            ),
            self.assertRaisesRegex(ValueError, "source dataset changed"),
        ):
            generate_target_dataset(self.config)
        with h5py.File(self.output) as targets:
            self.assertEqual(targets.attrs["dataset_id"], prior_id)

    def test_threshold_rejects_nonfinite_out_of_range_and_nonnumeric_values(
        self,
    ) -> None:
        # given / when / then
        for threshold in (True, "0.9", np.nan, np.inf, 1.01, -0.01):
            with (
                self.subTest(threshold=threshold),
                self.assertRaises(ValueError) as error,
            ):
                replace(self.config, min_mean_absolute_difference=threshold).validate()
            self.assertEqual(
                str(error.exception),
                "min_mean_absolute_difference must be a number in [0, 1].",
            )

    def test_json_preserves_inclusive_endpoints_and_disabled_threshold(
        self,
    ) -> None:
        # given
        settings = dict(
            input_dataset_path=self.config.input_dataset_path,
            refractive_indices_dir=self.directory.name,
            output_dataset_path=self.output,
            family_counts=self.config.family_counts.to_dict(),
        )
        # when / then
        self.assertIsNone(
            TargetDatasetGenerationConfig.from_dict(
                settings
            ).min_mean_absolute_difference
        )
        for threshold in (0, 0.05, 1, None):
            with self.subTest(threshold=threshold):
                config = TargetDatasetGenerationConfig.from_dict(
                    dict(settings, min_mean_absolute_difference=threshold)
                )
                self.assertEqual(config.min_mean_absolute_difference, threshold)

    def test_rejection_limit_defaults_to_disabled_and_json_can_set_or_disable_it(
        self,
    ) -> None:
        # given
        settings = dict(
            input_dataset_path=self.config.input_dataset_path,
            refractive_indices_dir=self.directory.name,
            output_dataset_path=self.output,
            family_counts=self.config.family_counts.to_dict(),
        )

        # when
        limits = [
            TargetDatasetGenerationConfig.from_dict(
                dict(settings, **overrides)
            ).max_consecutive_rejected_batches
            for overrides in (
                {},
                {"max_consecutive_rejected_batches": 250},
                {"max_consecutive_rejected_batches": None},
            )
        ]

        # then
        self.assertIsNone(self.config.max_consecutive_rejected_batches)
        self.assertEqual(limits, [None, 250, None])

    def test_rejection_limit_rejects_values_that_are_not_positive_integers(
        self,
    ) -> None:
        # given / when / then
        for limit in (0, -1, 2.5, True, "100"):
            with (
                self.subTest(limit=limit),
                self.assertRaises(ValueError) as error,
            ):
                replace(self.config, max_consecutive_rejected_batches=limit).validate()
            self.assertEqual(
                str(error.exception),
                "max_consecutive_rejected_batches must be a positive integer or null.",
            )

    def test_synthetic_training_row_conflicting_with_test_retention_exhausts_family_quota(
        self,
    ) -> None:
        # given
        counts = SplitFamilyCounts(0, 0, 0, 0, 0, 0, 0)
        config = replace(
            self.config,
            family_counts=TargetFamilyCounts(
                replace(counts, f6_rows=1), counts, replace(counts, retention_rows=1)
            ),
            max_consecutive_rejected_batches=7,
        )
        with h5py.File(config.input_dataset_path) as source:
            held_out = source["TEST/num_layers=2/chunk_idx=0/RTA"][0]

        # when / then
        with (
            patch.object(
                target_generation.F6NarrowPeakFamily, "render", return_value=held_out
            ),
            self.assertRaises(RuntimeError) as error,
        ):
            generate_target_dataset(config)
        self.assertEqual(
            str(error.exception),
            "No F6 proposals accepted in 7 consecutive batches for TRAIN: "
            "requested 1, accepted 0, attempted 7.",
        )
        self.assertFalse(os.path.exists(self.output))

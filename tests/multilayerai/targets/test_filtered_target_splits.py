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
            closest_neighbor_threshold=0.99999,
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
            self.assertEqual(settings["closest_neighbor_threshold"], 0.99999)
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
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        scores = vectors @ vectors.T
        self.assertLessEqual(scores[np.triu_indices(len(scores), 1)].max(), 0.99999)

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
        for threshold in (True, "0.9", np.nan, np.inf, 1.01, -1.01):
            with (
                self.subTest(threshold=threshold),
                self.assertRaisesRegex(ValueError, "closest_neighbor_threshold"),
            ):
                replace(self.config, closest_neighbor_threshold=threshold).validate()

    def test_json_preserves_inclusive_cosine_endpoints_and_disabled_threshold(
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
            TargetDatasetGenerationConfig.from_dict(settings).closest_neighbor_threshold
        )
        for threshold in (-1, -0.25, 0, 0.995, 1, None):
            with self.subTest(threshold=threshold):
                config = TargetDatasetGenerationConfig.from_dict(
                    dict(settings, closest_neighbor_threshold=threshold)
                )
                self.assertEqual(config.closest_neighbor_threshold, threshold)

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
        )
        with h5py.File(config.input_dataset_path) as source:
            held_out = source["TEST/num_layers=2/chunk_idx=0/RTA"][0]

        # when / then
        with (
            patch.object(
                target_generation.F6NarrowPeakFamily, "render", return_value=held_out
            ),
            self.assertRaisesRegex(
                RuntimeError, "F6.*TRAIN: requested 1, accepted 0, attempted 100"
            ),
        ):
            generate_target_dataset(config)
        self.assertFalse(os.path.exists(self.output))

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

from multilayerai.configuration.dataset_configuration import (
    DatasetConfiguration,
    MaterialConfiguration,
)
from multilayerai.dataset.dataset_type import DatasetType
from multilayerai.scripts import generate_static_dataset
from tests.multilayerai.testutils.spectrum_differences import (
    pairwise_mean_absolute_differences,
)


class TestGlobalStaticDataset(unittest.TestCase):
    def test_recorded_random_seed_replays_simulated_stacks_spectra_and_split_membership(
        self,
    ) -> None:
        # given
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        aliases = ["Air", "Glass", "Metal"]
        material_ids = dict(zip(aliases, [0, 2, 5]))
        optical_indices = {"Air": 1.0, "Glass": 1.5, "Metal": 2.5}
        materials = {
            alias: MaterialConfiguration(alias, lambda wl, n=n: n, False, 0.1, 0.3)
            for alias, n in optical_indices.items()
        }
        config = DatasetConfiguration(
            ".",
            str(root),
            num_training_structures=9,
            num_validation_structures=6,
            num_test_structures=7,
            num_materials_lo=1,
            num_materials_hi=2,
            num_layers_lo=1,
            num_layers_hi=3,
            max_chunk_size=3,
            random_seed=None,
            min_mean_absolute_difference=None,
        )
        wavelengths = [1.0, 1.5]

        def simulate(indices, thicknesses, angle, wavelengths, device):
            self.assertEqual(angle, 0)
            np.testing.assert_array_equal(thicknesses[:, [0, -1]], np.inf)
            for row in indices:
                self.assertEqual(row[0](1.0), 1.0)
            r = np.array(
                [[row[-1](wl) / (10 * wl) for wl in wavelengths] for row in indices]
            )
            t = (
                np.array([[row[1](wl) / 10 for wl in wavelengths] for row in indices])
                + thicknesses[:, 1:2] / 10
            )
            return {"R": r[..., None], "T": t[..., None]}

        def generate(settings, filename):
            generate_static_dataset.generate_dataset(
                settings,
                materials,
                material_ids,
                aliases,
                wavelengths,
                dataset_path=str(root / filename),
            )

        # when
        with patch.object(
            generate_static_dataset, "unpolarized_RT_vec", side_effect=simulate
        ):
            generate(config, "first.hdf5")
            with h5py.File(root / "first.hdf5") as first:
                saved = json.loads(first.attrs["generator_config_json"])
            self.assertIsInstance(saved["random_seed"], int)
            generate(replace(config, random_seed=saved["random_seed"]), "second.hdf5")

        # then
        self.assertEqual(saved["split_policy"], "global_stratified_v1")
        lookup = {material_ids[k]: v for k, v in optical_indices.items()}
        with (
            h5py.File(root / "first.hdf5") as first,
            h5py.File(root / "second.hdf5") as second,
        ):
            self.assertNotEqual(first.attrs["dataset_id"], second.attrs["dataset_id"])
            self.assertEqual(
                json.loads(first.attrs["materials_to_indices"]), material_ids
            )
            self.assertEqual(
                json.loads(first.attrs["indices_to_materials"]),
                {str(i): alias for alias, i in material_ids.items()},
            )
            self.assertEqual(
                json.loads(first.attrs["dataset_type_to_index"]),
                {"TRAIN": 0, "VALIDATION": 1, "TEST": 2},
            )
            self.assertEqual(int(first.attrs["max_layers"]), 3)
            np.testing.assert_array_equal(first.attrs["wavelengths_um"], wavelengths)
            for split in DatasetType:
                for layer, count in saved["layer_counts_by_split"][split.name].items():
                    chunks = first[f"{split.name}/num_layers={layer}"]
                    self.assertEqual(
                        sum(chunk.attrs["num_rows"] for chunk in chunks.values()), count
                    )
                    for chunk in chunks.values():
                        for column in chunk:
                            np.testing.assert_array_equal(
                                chunk[column][:], second[chunk.name][column][:]
                            )
                        indices = chunk["structures_materials"][:]
                        thickness = chunk["structures_thicknesses"][:, 1:2]
                        r = np.array(
                            [
                                [lookup[row[-1]] / (10 * wl) for wl in wavelengths]
                                for row in indices
                            ]
                        )
                        t = (
                            np.array([lookup[row[1]] / 10 for row in indices])[:, None]
                            + thickness / 10
                        )
                        expected = np.stack(
                            (r, np.broadcast_to(t, r.shape), 1 - r - t), axis=-1
                        )
                        np.testing.assert_allclose(chunk["RTA"][:], expected, atol=1e-7)

    def test_similar_stacks_across_layers_are_removed_before_all_three_split_quotas_are_filled(
        self,
    ) -> None:
        # given
        quotas = {
            "TRAIN": {"1": 3, "2": 2},
            "VALIDATION": {"1": 2, "2": 1},
            "TEST": {"1": 1, "2": 2},
        }
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        config = DatasetConfiguration(
            ".",
            directory.name,
            num_training_structures=5,
            num_validation_structures=3,
            num_test_structures=3,
            num_layers_lo=1,
            num_layers_hi=2,
            max_chunk_size=2,
            layer_counts_by_split=quotas,
        )
        simulated_layers = []
        proposed = 0

        def simulate(config, materials, ids, aliases, wavelengths, layer, size, rng):
            nonlocal proposed
            identifiers = np.arange(proposed + 1, proposed + 1 + size)
            proposed += size
            first_in_layer = layer not in simulated_layers
            simulated_layers.append(layer)
            if first_in_layer:
                identifiers[0] = 0
            digits = (identifiers[:, None] // np.array([1, 3, 9])) % 3
            spectra = np.eye(3)[digits]
            if first_in_layer and layer == 2:
                spectra[0] = [0.999, 0.001, 0]
            thicknesses = np.repeat(identifiers[:, None], layer + 2, axis=1)
            return np.zeros_like(thicknesses), thicknesses.astype(float), spectra

        # when
        with patch.object(
            generate_static_dataset, "simulate_structure_batch", side_effect=simulate
        ):
            generate_static_dataset.generate_dataset(
                config, {}, {}, [], [3.0, 5.0, 7.0]
            )

        # then
        self.assertEqual(simulated_layers, [1, 1, 1, 2, 2, 2])
        all_rows = []
        all_identifiers = []
        with h5py.File(Path(directory.name) / "dataset.hdf5") as file:
            self.assertEqual(file.attrs["num_rows"], 11)
            metadata = json.loads(file.attrs["generator_config_json"])
            self.assertEqual(metadata["layer_counts_by_split"], quotas)
            self.assertEqual(metadata["min_mean_absolute_difference"], 0.05)
            self.assertEqual(metadata["random_seed"], config.random_seed)
            self.assertTrue(file.attrs["dataset_id"])
            for split in DatasetType:
                for layer, expected in quotas[split.name].items():
                    chunks = file[f"{split.name}/num_layers={layer}"]
                    spectra = np.concatenate(
                        [chunk["RTA"][:] for chunk in chunks.values()]
                    )
                    identifiers = np.concatenate(
                        [
                            chunk["structures_thicknesses"][:, 1]
                            for chunk in chunks.values()
                        ]
                    )
                    self.assertEqual(len(spectra), expected)
                    digits = (
                        identifiers[:, None].astype(int) // np.array([1, 3, 9])
                    ) % 3
                    np.testing.assert_array_equal(spectra.argmax(axis=2), digits)
                    all_identifiers.extend(identifiers)
                    for chunk in chunks.values():
                        rows = int(chunk.attrs["num_rows"])
                        self.assertLessEqual(rows, config.max_chunk_size)
                        np.testing.assert_array_equal(
                            chunk["dataset_type"][:], np.full(rows, split.value)
                        )
                    all_rows.extend(spectra)
        self.assertEqual(all_identifiers.count(0), 1)
        self.assertEqual(proposed, 12)
        vectors = np.array(all_rows, dtype=np.float64).reshape(11, -1)
        differences = pairwise_mean_absolute_differences(vectors, vectors)
        closest = differences[np.triu_indices(11, k=1)].min()
        self.assertGreaterEqual(float(closest), config.min_mean_absolute_difference)

    def test_empty_splits_have_zero_rows_and_no_chunks(self) -> None:
        # given
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        config = DatasetConfiguration(
            ".", directory.name, num_training_structures=0, num_validation_structures=0
        )
        filename = Path(directory.name) / "dataset.hdf5"

        # when
        generate_static_dataset.generate_dataset(config, {}, {}, [], [3.0])

        # then
        with h5py.File(filename) as file:
            self.assertEqual(file.attrs["num_rows"], 0)
            for split in DatasetType:
                self.assertEqual(file[split.name].attrs["num_rows"], 0)
                self.assertEqual(len(file[split.name]), 0)

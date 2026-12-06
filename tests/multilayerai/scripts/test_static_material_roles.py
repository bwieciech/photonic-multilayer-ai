import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Tuple
from unittest.mock import patch

import h5py
import numpy as np
from numpy.typing import NDArray

from multilayerai.configuration.dataset_configuration import (
    DatasetConfiguration,
    MaterialConfiguration,
)
from multilayerai.dataset import DatasetType
from multilayerai.scripts import generate_static_dataset


class TestStaticMaterialRoles(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name)
        self.aliases = ["Ge", "Air", "Si", "LZOS%20K108"]
        self.indices = {alias: index for index, alias in enumerate(self.aliases)}
        self.materials = {
            alias: MaterialConfiguration(
                alias, lambda wl, n=index: 1.0 + n / 10.0, False, 0.1, 0.3
            )
            for alias, index in self.indices.items()
        }
        self.config = DatasetConfiguration(
            ".",
            str(self.output),
            num_layers_lo=2,
            num_layers_hi=2,
            num_materials_lo=1,
            num_materials_hi=3,
            num_training_structures=8,
            num_validation_structures=8,
            num_test_structures=8,
            max_chunk_size=4,
            min_mean_absolute_difference=None,
        )

    def test_both_roles_restrict_stacks_across_splits_and_preserve_vocabulary(
        self,
    ) -> None:
        # given
        config = replace(
            self.config,
            thin_film_materials=["Si", "Ge"],
            substrate_materials=["LZOS%20K108", "Ge", "Air"],
            num_materials_lo=2,
            num_materials_hi=2,
        )

        # when
        generate_static_dataset.generate_dataset(
            config, self.materials, self.indices, self.aliases, [3.0, 4.0]
        )

        # then
        observed_substrates = set()
        with h5py.File(self.output / "dataset.hdf5") as reader:
            saved_config = json.loads(reader.attrs["generator_config_json"])
            self.assertEqual(
                saved_config["thin_film_materials"], config.thin_film_materials
            )
            self.assertEqual(
                saved_config["substrate_materials"], config.substrate_materials
            )
            self.assertEqual(
                json.loads(reader.attrs["materials_to_indices"]), self.indices
            )
            for split in DatasetType:
                for chunk in reader[f"{split.name}/num_layers=2"].values():
                    materials = chunk["structures_materials"][:]
                    np.testing.assert_array_equal(materials[:, 0], self.indices["Air"])
                    np.testing.assert_array_equal(
                        np.sort(materials[:, 1:-1], axis=1),
                        np.tile(
                            [self.indices["Ge"], self.indices["Si"]],
                            (len(materials), 1),
                        ),
                    )
                    observed_substrates.update(materials[:, -1])
                    self.assertTrue(np.isfinite(chunk["RTA"][:]).all())
        self.assertEqual(
            observed_substrates,
            {self.indices[name] for name in config.substrate_materials},
        )

    def test_implicit_and_explicit_full_pools_generate_identical_stacks_and_spectra(
        self,
    ) -> None:
        # given
        all_materials = replace(
            self.config,
            thin_film_materials=["Si", "Ge", "LZOS%20K108"],
            substrate_materials=list(reversed(self.aliases)),
        )
        film_only = replace(
            self.config,
            thin_film_materials=["Si"],
            num_materials_hi=1,
        )
        substrate_only = replace(self.config, substrate_materials=["Si"])

        def simulate(
            config: DatasetConfiguration, count: int = 6
        ) -> Tuple[NDArray[int], NDArray[float], NDArray[float]]:
            return generate_static_dataset.simulate_structure_batch(
                config,
                self.materials,
                self.indices,
                self.aliases,
                [3.0, 4.0],
                2,
                count,
                np.random.default_rng(41),
            )

        # when
        materials, thicknesses, spectra = simulate(self.config)
        explicit_materials, explicit_thicknesses, explicit_spectra = simulate(
            all_materials
        )
        films_restricted, _, _ = simulate(film_only, count=24)
        substrates_restricted, substrate_thicknesses, _ = simulate(substrate_only)

        # then
        np.testing.assert_array_equal(materials, explicit_materials)
        np.testing.assert_array_equal(thicknesses, explicit_thicknesses)
        np.testing.assert_array_equal(spectra, explicit_spectra)
        np.testing.assert_array_equal(substrates_restricted[:, :-1], materials[:, :-1])
        np.testing.assert_array_equal(substrates_restricted[:, -1], self.indices["Si"])
        np.testing.assert_array_equal(substrate_thicknesses, thicknesses)
        np.testing.assert_array_equal(films_restricted[:, 1:-1], self.indices["Si"])
        self.assertEqual(set(films_restricted[:, -1]), set(self.indices.values()))

    def test_material_count_bounds_apply_to_implicit_and_explicit_film_pools(
        self,
    ) -> None:
        # given
        for films in (None, ["Ge", "Si"]):
            size = len(self.aliases) - 1 if films is None else len(films)
            for low, high in ((0, 1), (2, 1), (1, size + 1), (True, 1), (1, 1.5)):
                config = replace(
                    self.config,
                    thin_film_materials=films,
                    num_materials_lo=low,
                    num_materials_hi=high,
                )

                # when / then
                with (
                    self.subTest(films=films, bounds=(low, high)),
                    self.assertRaisesRegex(ValueError, "num_materials_lo"),
                ):
                    generate_static_dataset.generate_dataset(
                        config, self.materials, self.indices, self.aliases, [3.0, 4.0]
                    )
                self.assertFalse((self.output / "dataset.hdf5").exists())

    def test_invalid_aliases_fail_before_simulation_even_for_empty_splits(self) -> None:
        # given
        empty = replace(
            self.config,
            num_training_structures=0,
            num_validation_structures=0,
            num_test_structures=0,
        )
        invalid = (
            (
                replace(empty, substrate_materials=["Unknown"]),
                r"^substrate_materials\b.*Unknown",
            ),
            (
                replace(empty, thin_film_materials=["Ge", "Air"]),
                "thin_film_materials.*Air",
            ),
        )

        # when / then
        with patch.object(
            generate_static_dataset, "simulate_structure_batch"
        ) as simulation:
            for config, message in invalid:
                with (
                    self.subTest(config=config),
                    self.assertRaisesRegex(ValueError, message),
                ):
                    generate_static_dataset.generate_dataset(
                        config, self.materials, self.indices, self.aliases, [3.0, 4.0]
                    )
            simulation.assert_not_called()
        self.assertFalse((self.output / "dataset.hdf5").exists())

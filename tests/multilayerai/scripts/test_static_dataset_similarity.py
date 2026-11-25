import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

from multilayerai.configuration.dataset_configuration import (
    DatasetConfiguration,
    MaterialConfiguration,
)
from multilayerai.dataset import DatasetType
from multilayerai.scripts import generate_static_dataset


class TestStaticDatasetSimilarity(unittest.TestCase):
    def test_multichunk_generation_uses_requested_material_pools_and_reports_progress(
        self,
    ) -> None:
        # given
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        config = DatasetConfiguration(
            "",
            directory.name,
            max_chunk_size=2,
            num_materials_lo=2,
            num_materials_hi=2,
            num_layers_lo=1,
            num_layers_hi=1,
            num_training_structures=5,
            num_validation_structures=0,
            closest_neighbor_threshold=None,
        )
        names = ["Air", "X", "Y"]
        materials = {
            name: MaterialConfiguration(name, lambda _: 1.0, False, 0.1, 0.2)
            for name in names
        }
        sizes = iter((2, 2, 1))

        def simulate(indices, thicknesses, angle, wavelengths, device):
            size = next(sizes)
            self.assertEqual(len(thicknesses), size)
            self.assertEqual(angle, 0)
            self.assertEqual(device, "cuda")
            self.assertEqual(wavelengths, [4.0, 6.0])
            return {"R": np.full((size, 2, 1), 0.25), "T": np.full((size, 2, 1), 0.5)}

        progress = StringIO()

        # when
        with (
            patch.object(
                generate_static_dataset.torch.cuda, "is_available", return_value=True
            ),
            patch.object(
                generate_static_dataset, "unpolarized_RT_vec", side_effect=simulate
            ),
            patch.object(
                generate_static_dataset,
                "sample_structure",
                return_value=([1], [lambda _: 1.0], [0.15]),
            ) as sample,
            patch.object(np.random, "randint", wraps=np.random.randint) as randint,
            patch.object(np.random, "choice", wraps=np.random.choice) as choice,
            patch.object(generate_static_dataset, "time") as clock,
            redirect_stdout(progress),
        ):
            clock.perf_counter.side_effect = [10.0, 12.9]
            generate_static_dataset.generate_dataset(
                DatasetType.TRAIN,
                config,
                materials,
                dict(zip(names, range(3))),
                names,
                [4.0, 6.0],
            )

        # then
        self.assertEqual(
            [call.args for call in randint.call_args_list],
            [(1, 2, 5), (2, 3, 2), (2, 3, 2), (2, 3, 1)],
        )
        self.assertEqual(
            [len(set(call.args[2])) for call in sample.call_args_list], [2] * 5
        )
        pool_draws = [call for call in choice.call_args_list if len(call.args) == 2]
        self.assertEqual(len(pool_draws), 5)
        for draw in pool_draws:
            self.assertEqual(draw.args[1], 2)
            self.assertIs(draw.kwargs["replace"], False)
        self.assertEqual(
            progress.getvalue().splitlines(),
            [
                "Rows to generate: 5",
                "Generating 5 rows for the TRAIN dataset",
                "---> Generating 5 structures with 1 layers",
                "-> Chunk 1/3. Remaining structures: 2",
                "-> Chunk 2/3. Remaining structures: 2",
                "-> Chunk 3/3. Remaining structures: 1",
                "=== Generated 5 structures with 1 layers in 2s ===",
            ],
        )
        with h5py.File(Path(directory.name) / "dataset.hdf5") as file:
            groups = file["TRAIN/num_layers=1"]
            self.assertEqual(
                [groups[k]["RTA"].shape[0] for k in sorted(groups)], [2, 2, 1]
            )

    def test_partial_acceptance_resets_the_consecutive_rejection_limit(self) -> None:
        # given
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        config = DatasetConfiguration(
            "",
            directory.name,
            num_layers_lo=1,
            num_layers_hi=1,
            num_materials_lo=1,
            num_materials_hi=1,
            num_training_structures=3,
            closest_neighbor_threshold=0.99,
            max_num_neighbors_above_threshold=0,
        )
        materials = {
            name: MaterialConfiguration(name, lambda _: 1.0, False, 0.1, 0.2)
            for name in ("Air", "X")
        }
        responses = []
        for channels in ([0, 0, 0], [0, 0], [0, 1], [1], [1], [2]):
            rows = np.eye(3)[channels, None, :]
            responses.append({"R": rows[:, :, :1], "T": rows[:, :, 1:2]})

        # when
        with (
            patch.object(
                generate_static_dataset, "MAX_CONSECUTIVE_REJECTED_BATCHES", 3
            ),
            patch.object(
                generate_static_dataset, "unpolarized_RT_vec", side_effect=responses
            ),
        ):
            generate_static_dataset.generate_dataset(
                DatasetType.TRAIN,
                config,
                materials,
                {"Air": 0, "X": 1},
                list(materials),
                [4.0],
            )

        # then
        with h5py.File(Path(directory.name) / "dataset.hdf5") as file:
            np.testing.assert_array_equal(
                file["TRAIN/num_layers=1/chunk_idx=0/RTA"][:, 0], np.eye(3)
            )

    def test_resampling_replaces_only_rejected_spectra_and_their_labels(self) -> None:
        # given
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        config = DatasetConfiguration(
            "",
            temporary.name,
            num_layers_lo=1,
            num_layers_hi=1,
            num_materials_lo=1,
            num_materials_hi=1,
            num_training_structures=3,
            closest_neighbor_threshold=0.99,
            max_num_neighbors_above_threshold=0,
        )
        indices = {"Air": 0, "X": 1, "Y": 2}
        materials = {
            name: MaterialConfiguration(name, lambda _: 1.0, False, 0.01, 0.5)
            for name in indices
        }
        structures = [
            ([indices[name]], [materials[name].refractive_index_function], [thickness])
            for name, thickness in (("X", 0.125), ("Y", 0.25), ("Y", 0.375), ("X", 0.5))
        ]
        first = {
            "R": np.array([1, 0.99, 0])[:, None, None],
            "T": np.array([0, 0.01, 1])[:, None, None],
        }
        refill = {"R": np.zeros((1, 1, 1)), "T": np.zeros((1, 1, 1))}

        # when
        with (
            patch.object(
                generate_static_dataset, "sample_structure", side_effect=structures
            ),
            patch.object(
                generate_static_dataset,
                "unpolarized_RT_vec",
                side_effect=[first, refill],
            ),
        ):
            generate_static_dataset.generate_dataset(
                DatasetType.TRAIN, config, materials, indices, list(indices), [4.0]
            )

        # then
        with h5py.File(Path(temporary.name) / "dataset.hdf5") as file:
            chunk = file["TRAIN/num_layers=1/chunk_idx=0"]
            self.assertEqual(file["TRAIN"].attrs["num_rows"], 3)
            np.testing.assert_array_equal(chunk["RTA"][:, 0, :], np.eye(3))
            np.testing.assert_array_equal(
                chunk["structures_materials"][:, 1], [1, 2, 1]
            )
            np.testing.assert_array_equal(
                chunk["structures_thicknesses"][:, 1], [0.125, 0.375, 0.5]
            )

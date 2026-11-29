import io
import json
import os
import runpy
import tempfile
import unittest
from contextlib import chdir
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable, Dict, List
from unittest import mock

import h5py
import numpy as np
from numpy.typing import NDArray

from multilayerai.configuration.dataset_configuration import (
    DatasetConfiguration,
    MaterialConfiguration,
)
from multilayerai.dataset.dataset_type import DatasetType
from multilayerai.scripts import generate_static_dataset


def _constant_n(value: complex) -> Callable[[float], complex]:
    return lambda _: value


def _fake_unpolarized_rt_vec(
    _n_funcs: NDArray[object],
    thicknesses: NDArray[float],
    _th_0: float,
    wavelengths: List[float],
    device: str,
) -> Dict[str, NDArray[float]]:
    batch_size = int(thicknesses.shape[0])
    num_wavelengths = len(wavelengths)
    r = np.full((batch_size, num_wavelengths, 1), 0.2, dtype=np.float32)
    t = np.full((batch_size, num_wavelengths, 1), 0.3, dtype=np.float32)
    _ = device
    return {"R": r, "T": t}


class TestGenerateStaticDataset(unittest.TestCase):
    def test_direct_generation_at_an_explicit_path_preserves_existing_data(
        self,
    ) -> None:
        # given
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "held-out.hdf5"
        path.write_bytes(b"previous generation")
        config = DatasetConfiguration(
            ".", ".", num_training_structures=0, num_validation_structures=0
        )
        # when / then
        with self.assertRaises(FileExistsError):
            generate_static_dataset.generate_dataset(
                config, {}, {}, [], [3.0], dataset_path=str(path)
            )
        self.assertEqual(path.read_bytes(), b"previous generation")

    def test_disabled_filter_fills_unsorted_layer_quotas_in_ascending_batches(
        self,
    ) -> None:
        # given
        quotas = {DatasetType.TRAIN: {2: 1, 1: 3}}
        expected_batches = [(1, 2), (1, 1), (2, 1)]

        def simulate(layer, size):
            self.assertEqual((layer, size), expected_batches.pop(0))
            return (
                np.full((size, layer + 2), 1),
                np.full((size, layer + 2), 0.2),
                np.full((size, 2, 3), 1 / 3),
            )

        with h5py.File("quota.hdf5", "w", driver="core", backing_store=False) as file:
            file.attrs["num_rows"] = 0
            file.create_group("TRAIN").attrs["num_rows"] = 0
            writer = generate_static_dataset.StaticSplitWriter(file, quotas, 2)
            # when
            generate_static_dataset.fill_split_quotas(
                writer,
                {2: np.zeros(1, dtype=np.int8), 1: np.zeros(3, dtype=np.int8)},
                None,
                np.random.default_rng(1),
                simulate,
            )
            # then
            self.assertEqual(file.attrs["num_rows"], 4)
            self.assertEqual(expected_batches, [])

    def test_stalled_similarity_filter_fails_without_publishing_a_partial_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "X_mock.csv").write_text("wl,n\n1,1.00027\n20,1.00027\n")
            config = DatasetConfiguration(
                refractive_indices_dir=directory,
                output_dir=str(root / "out"),
                max_chunk_size=1,
                num_training_structures=2,
                num_validation_structures=0,
                num_layers_lo=1,
                num_layers_hi=1,
                num_materials_lo=1,
                num_materials_hi=1,
                wavelength_points=3,
                closest_neighbor_threshold=0.99,
            )
            path = root / "config.json"
            path.write_text(json.dumps(asdict(config)))
            spectrum = {"R": np.zeros((1, 3, 1)), "T": np.ones((1, 3, 1))}
            with (
                mock.patch(
                    "sys.argv", ["generate_static_dataset", "--config-path", str(path)]
                ),
                mock.patch.object(
                    generate_static_dataset, "MAX_CONSECUTIVE_REJECTED_BATCHES", 3
                ),
                mock.patch.object(
                    generate_static_dataset,
                    "unpolarized_RT_vec",
                    side_effect=[spectrum] * 4,
                ) as simulate,
                self.assertRaises(RuntimeError) as error,
            ):
                generate_static_dataset.main()
            self.assertEqual(
                str(error.exception),
                "No spectra accepted in 3 consecutive batches for 1 layers. "
                "Requested 2, accepted 1, attempted 4. closest_neighbor_threshold=0.99.",
            )
            self.assertEqual(simulate.call_count, 4)
            self.assertFalse((root / "out" / "dataset.hdf5").exists())

    def test_single_material_generation_can_retry_after_later_batch_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "X_mock.csv").write_text("wl,n\n1,1.5\n20,1.5\n")
            config = DatasetConfiguration(
                refractive_indices_dir=directory,
                output_dir=str(root / "out"),
                num_materials_lo=1,
                num_materials_hi=1,
                num_layers_lo=1,
                num_layers_hi=1,
                wavelength_points=3,
                max_chunk_size=16,
                num_training_structures=16,
                num_validation_structures=1,
                closest_neighbor_threshold=None,
                random_seed=0,
            )
            path = root / "config.json"
            path.write_text(json.dumps(asdict(config)))
            output = root / "out" / "dataset.hdf5"

            def simulate(n, d, angle, wavelengths, device):
                if len(n) == 1:
                    raise ValueError("second batch simulation failed")
                return _fake_unpolarized_rt_vec(n, d, angle, wavelengths, device)

            with mock.patch(
                "sys.argv", ["generate_static_dataset", "--config-path", str(path)]
            ):
                with (
                    mock.patch.object(
                        generate_static_dataset, "unpolarized_RT_vec", simulate
                    ),
                    self.assertRaisesRegex(
                        ValueError, "second batch simulation failed"
                    ),
                ):
                    generate_static_dataset.main()
                self.assertFalse(output.exists())
                generate_static_dataset.main()
            with h5py.File(output) as file:
                self.assertEqual(file.attrs["num_rows"], 17)
                materials = file["TRAIN/num_layers=1/chunk_idx=0/structures_materials"][
                    :
                ]
                self.assertTrue(
                    np.all(
                        materials[:, 1]
                        == json.loads(file.attrs["materials_to_indices"])["X"]
                    )
                )

    def test_write_data_preserves_large_material_ids_and_layer_counts(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            h5py.File(os.path.join(directory, "dataset.hdf5"), "w") as file,
        ):
            file.attrs["num_rows"] = 0
            file.create_group("TRAIN").attrs["num_rows"] = 0
            materials = np.arange(132).reshape(1, -1)
            generate_static_dataset.write_data(
                file,
                130,
                0,
                2,
                DatasetType.TRAIN,
                materials,
                np.ones_like(materials, dtype=float),
                np.zeros((1, 2, 3)),
            )
            chunk = file["TRAIN/num_layers=130/chunk_idx=0"]
            np.testing.assert_array_equal(chunk["structures_materials"][:], materials)
            self.assertEqual(chunk["num_layers"][0], 130)

    def _material_configs(self) -> Dict[str, MaterialConfiguration]:
        return {
            "Air": MaterialConfiguration(
                alias="Air",
                refractive_index_function=_constant_n(1.0 + 0.0j),
                has_absorbing_properties=False,
                thickness_um_lo=0.01,
                thickness_um_hi=0.5,
            ),
            "A": MaterialConfiguration(
                alias="A",
                refractive_index_function=_constant_n(1.5 + 0.0j),
                has_absorbing_properties=False,
                thickness_um_lo=0.05,
                thickness_um_hi=0.1,
            ),
            "B": MaterialConfiguration(
                alias="B",
                refractive_index_function=_constant_n(2.0 + 0.0j),
                has_absorbing_properties=False,
                thickness_um_lo=0.2,
                thickness_um_hi=0.3,
            ),
        }

    @staticmethod
    def _materials_to_indices(materials: List[str]) -> Dict[str, int]:
        return {material: idx for idx, material in enumerate(materials)}

    def test_sample_structure_avoids_consecutive_duplicates(self) -> None:
        # given
        configs = self._material_configs()
        materials_to_indices = self._materials_to_indices(["Air", "A", "B"])

        with mock.patch.object(
            generate_static_dataset.np.random, "choice", side_effect=["A", "A", "B"]
        ):
            with mock.patch.object(
                generate_static_dataset.np.random, "uniform", side_effect=[0.06, 0.25]
            ) as draw:
                # when
                materials, n_funcs, thicknesses = (
                    generate_static_dataset.sample_structure(
                        configs,
                        materials_to_indices,
                        chosen_materials=["A", "B"],
                        num_layers=2,
                    )
                )

        # then
        self.assertEqual(
            materials, [materials_to_indices["A"], materials_to_indices["B"]]
        )
        self.assertEqual(thicknesses, [0.06, 0.25])
        self.assertEqual(
            draw.call_args_list, [mock.call(0.05, 0.1), mock.call(0.2, 0.3)]
        )
        self.assertEqual(n_funcs[0], configs["A"].refractive_index_function)
        self.assertEqual(n_funcs[1], configs["B"].refractive_index_function)

    def test_sample_structure_excludes_air_from_finite_layers(self) -> None:
        # given
        configs = self._material_configs()
        materials_to_indices = self._materials_to_indices(["Air", "A"])

        with mock.patch.object(
            generate_static_dataset.np.random, "uniform", side_effect=[0.06, 0.07, 0.08]
        ):
            # when
            materials, n_funcs, thicknesses = generate_static_dataset.sample_structure(
                configs,
                materials_to_indices,
                chosen_materials=["Air", "A"],
                num_layers=3,
            )

        # then
        self.assertEqual(materials, [materials_to_indices["A"]] * 3)
        self.assertEqual(thicknesses, [0.06, 0.07, 0.08])
        self.assertEqual(n_funcs, [configs["A"].refractive_index_function] * 3)

    def test_sample_structure_raises_when_only_air_is_available(self) -> None:
        # given
        configs = self._material_configs()
        materials_to_indices = self._materials_to_indices(["Air"])

        # when & then
        with self.assertRaises(ValueError):
            _ = generate_static_dataset.sample_structure(
                configs,
                materials_to_indices,
                chosen_materials=["Air"],
                num_layers=1,
            )

    def test_create_dataset_file_if_missing_initializes_once(self) -> None:
        # given
        wavelengths_um = [1.0, 2.0]
        materials_to_indices = self._materials_to_indices(["Air", "A", "B"])
        config = DatasetConfiguration(refractive_indices_dir=".", output_dir=".")

        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "dataset.hdf5")
            with h5py.File(dataset_path, "a") as file:
                # when
                generate_static_dataset.create_dataset_file_if_missing(
                    file,
                    wavelengths_um=wavelengths_um,
                    config=config,
                    materials_to_indices=materials_to_indices,
                )
                generate_static_dataset.create_dataset_file_if_missing(
                    file,
                    wavelengths_um=wavelengths_um,
                    config=config,
                    materials_to_indices=materials_to_indices,
                )

                # then
                self.assertTrue(bool(file.attrs["initialized"]))
                self.assertIn(DatasetType.TRAIN.name, file)
                self.assertIn(DatasetType.VALIDATION.name, file)
                self.assertEqual(int(file[DatasetType.TRAIN.name].attrs["num_rows"]), 0)

    def test_write_data_creates_groups_and_increments_counts(self) -> None:
        # given
        wavelengths_um = [1.0, 2.0]
        materials_to_indices = self._materials_to_indices(["Air", "A", "B"])
        config = DatasetConfiguration(refractive_indices_dir=".", output_dir=".")
        structures_materials = np.array([[0, 1, 2, 1], [0, 2, 1, 2]], dtype=np.int8)
        structures_thicknesses = np.array(
            [[np.inf, 0.1, 0.2, np.inf], [np.inf, 0.2, 0.3, np.inf]], dtype=np.float32
        )
        rta = np.zeros((2, len(wavelengths_um), 3), dtype=np.float32)

        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "dataset.hdf5")
            with h5py.File(dataset_path, "a") as file:
                generate_static_dataset.create_dataset_file_if_missing(
                    file,
                    wavelengths_um=wavelengths_um,
                    config=config,
                    materials_to_indices=materials_to_indices,
                )

                # when
                generate_static_dataset.write_data(
                    file=file,
                    num_layers=2,
                    chunk_idx=0,
                    num_wavelengths=len(wavelengths_um),
                    dataset_type=DatasetType.TRAIN,
                    structures_materials=structures_materials,
                    structures_thicknesses=structures_thicknesses,
                    RTA=rta,
                )
                generate_static_dataset.write_data(
                    file=file,
                    num_layers=2,
                    chunk_idx=1,
                    num_wavelengths=len(wavelengths_um),
                    dataset_type=DatasetType.TRAIN,
                    structures_materials=structures_materials,
                    structures_thicknesses=structures_thicknesses,
                    RTA=rta,
                )

                # then
                self.assertEqual(int(file.attrs["num_rows"]), 4)
                self.assertEqual(int(file[DatasetType.TRAIN.name].attrs["num_rows"]), 4)
                self.assertIn("num_layers=2", file[DatasetType.TRAIN.name])
                self.assertIn(
                    "chunk_idx=1", file[DatasetType.TRAIN.name]["num_layers=2"]
                )

    def test_retired_neighbor_setting_reports_threshold_only_migration(self) -> None:
        # given
        settings = {
            "refractive_indices_dir": ".",
            "output_dir": ".",
            "max_num_neighbors_above_threshold": 0,
        }

        # when / then
        with self.assertRaisesRegex(
            ValueError, "Remove max_num_neighbors_above_threshold"
        ):
            DatasetConfiguration.from_dict(settings)

    def test_generate_dataset_without_neighbor_filter_writes_data(self) -> None:
        # given
        configs = self._material_configs()
        materials_to_indices = self._materials_to_indices(["Air", "A", "B"])
        wavelengths_um = [1.0, 2.0]
        spectrum = {"R": np.zeros((1, 2, 1)), "T": np.ones((1, 2, 1))}

        with tempfile.TemporaryDirectory() as temp_dir:
            config = replace(
                DatasetConfiguration(refractive_indices_dir=".", output_dir=temp_dir),
                closest_neighbor_threshold=None,
                num_validation_structures=0,
                num_training_structures=1,
                num_layers_lo=2,
                num_layers_hi=2,
                num_materials_lo=2,
                num_materials_hi=2,
                max_chunk_size=10,
            )

            with mock.patch.object(
                generate_static_dataset,
                "unpolarized_RT_vec",
                side_effect=[spectrum],
            ):
                with mock.patch.object(
                    generate_static_dataset,
                    "sample_structure",
                    return_value=(
                        [materials_to_indices["A"], materials_to_indices["B"]],
                        [
                            configs["A"].refractive_index_function,
                            configs["B"].refractive_index_function,
                        ],
                        [0.06, 0.25],
                    ),
                ):
                    # when
                    generate_static_dataset.generate_dataset(
                        dataset_config=config,
                        available_materials_configurations_by_alias=configs,
                        materials_to_indices=materials_to_indices,
                        available_materials_aliases=list(configs.keys()),
                        wavelengths_um=wavelengths_um,
                    )

            # then
            with h5py.File(os.path.join(temp_dir, "dataset.hdf5"), "r") as reader:
                self.assertTrue(bool(reader.attrs["initialized"]))
                self.assertEqual(int(reader.attrs["num_rows"]), 1)
                self.assertEqual(
                    int(reader[DatasetType.TRAIN.name].attrs["num_rows"]), 1
                )

    def test_generate_dataset_does_not_sample_air_in_finite_layers(self) -> None:
        # given
        configs = {
            "Air": self._material_configs()["Air"],
            "A": self._material_configs()["A"],
        }
        materials_to_indices = self._materials_to_indices(["Air", "A"])
        wavelengths_um = [1.0, 2.0]
        spectrum = {"R": np.zeros((1, 2, 1)), "T": np.ones((1, 2, 1))}

        with tempfile.TemporaryDirectory() as temp_dir:
            config = replace(
                DatasetConfiguration(refractive_indices_dir=".", output_dir=temp_dir),
                closest_neighbor_threshold=None,
                num_validation_structures=0,
                num_training_structures=1,
                num_layers_lo=3,
                num_layers_hi=3,
                num_materials_lo=1,
                num_materials_hi=1,
                max_chunk_size=10,
            )

            with mock.patch.object(
                generate_static_dataset,
                "unpolarized_RT_vec",
                side_effect=[spectrum],
            ):
                # when
                generate_static_dataset.generate_dataset(
                    dataset_config=config,
                    available_materials_configurations_by_alias=configs,
                    materials_to_indices=materials_to_indices,
                    available_materials_aliases=list(configs.keys()),
                    wavelengths_um=wavelengths_um,
                )

            # then
            with h5py.File(os.path.join(temp_dir, "dataset.hdf5"), "r") as reader:
                chunk = reader[DatasetType.TRAIN.name]["num_layers=3"]["chunk_idx=0"]
                written_materials = chunk["structures_materials"][0]
                finite_layers = written_materials[1:-1]
                self.assertTrue((finite_layers != materials_to_indices["Air"]).all())

    def test_generator_reports_missing_and_ambiguous_material_inputs(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = DatasetConfiguration(directory, str(root / "out"))
            path = root / "config.json"
            path.write_text(json.dumps(asdict(config)))

            # when / then
            with mock.patch("sys.argv", ["generate", "--config-path", str(path)]):
                with self.assertRaisesRegex(
                    ValueError, "No refractive-index CSV files"
                ):
                    generate_static_dataset.main()
                for source in ("X_one.csv", "X_two.csv"):
                    (root / source).write_text("wl,n\n1,1.5\n20,1.5\n")
                with self.assertRaisesRegex(
                    ValueError, "Multiple refractive-index tables"
                ):
                    generate_static_dataset.main()
                self.assertFalse((root / "out" / "dataset.hdf5").exists())

    def test_main_module_executes_with_patched_configuration(self) -> None:
        # given
        config_payload = {
            "refractive_indices_dir": "/does/not/matter",
            "output_dir": "/tmp/does/not/matter",
            "max_chunk_size": 10,
            "num_materials_lo": 1,
            "num_materials_hi": 1,
            "num_layers_lo": 2,
            "num_layers_hi": 2,
            "wavelength_um_lo": 1.0,
            "wavelength_um_hi": 2.0,
            "wavelength_points": 2,
            "num_training_structures": 1,
            "num_validation_structures": 1,
            "closest_neighbor_threshold": None,
            "random_seed": 0,
        }

        class FakeParser:
            def __init__(self, file_path: str) -> None:
                self.file_path = file_path

            def function(self, wavelengths: NDArray[float]) -> NDArray[np.complex128]:
                return np.ones_like(wavelengths, dtype=np.complex128)

        with tempfile.TemporaryDirectory() as temp_dir:
            config_payload["output_dir"] = temp_dir
            config_payload["refractive_indices_dir"] = os.path.join(temp_dir, "ri")

            script_path = os.path.abspath(generate_static_dataset.__file__)
            config_contents = json.dumps(config_payload)
            real_open = open

            def open_side_effect(file: Any, mode: str = "r", *args: Any, **kwargs: Any):
                if os.path.basename(str(file)) == "dataset_configuration.json":
                    return io.StringIO(config_contents)
                return real_open(file, mode, *args, **kwargs)

            with (
                mock.patch("builtins.open", side_effect=open_side_effect),
                mock.patch(
                    "sys.argv",
                    [
                        "generate_static_dataset",
                        "--config-path",
                        "dataset_configuration.json",
                    ],
                ),
            ):
                with mock.patch(
                    "glob.glob",
                    return_value=[os.path.join(temp_dir, "A_info.csv")],
                ):
                    with mock.patch(
                        "multilayerai.utils.refractiveindex_info.RefractiveIndexInfoCsvParser",
                        FakeParser,
                    ):
                        with mock.patch(
                            "multilayerai.tmm_vectorized.tmm_vectorized.unpolarized_RT_vec",
                            side_effect=_fake_unpolarized_rt_vec,
                        ):
                            with mock.patch(
                                "torch.cuda.is_available", return_value=False
                            ):
                                # when
                                runpy.run_path(script_path, run_name="__main__")

            # then
            self.assertTrue(os.path.isfile(os.path.join(temp_dir, "dataset.hdf5")))

    def test_prepare_output_dataset_path_creates_missing_output_directory(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = os.path.join(temp_dir, "datasets", "static_default")

            # when
            dataset_path = generate_static_dataset.prepare_output_dataset_path(
                output_dir
            )

            # then
            self.assertEqual(dataset_path, os.path.join(output_dir, "dataset.hdf5"))
            self.assertTrue(os.path.isdir(output_dir))
            self.assertFalse(os.path.exists(dataset_path))

    def test_prepare_output_dataset_path_accepts_existing_empty_output_directory(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            # when
            dataset_path = generate_static_dataset.prepare_output_dataset_path(temp_dir)

            # then
            self.assertEqual(dataset_path, os.path.join(temp_dir, "dataset.hdf5"))
            self.assertEqual(os.listdir(temp_dir), [])

    def test_prepare_output_dataset_path_accepts_empty_and_one_character_dirs(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir, chdir(temp_dir):
            # when
            working_directory_path = (
                generate_static_dataset.prepare_output_dataset_path("")
            )
            nested_path = generate_static_dataset.prepare_output_dataset_path("a")

            # then
            self.assertEqual(working_directory_path, "dataset.hdf5")
            self.assertEqual(nested_path, os.path.join("a", "dataset.hdf5"))
            self.assertEqual(os.listdir(temp_dir), ["a"])
            self.assertTrue(os.path.isdir(os.path.join(temp_dir, "a")))

    def test_prepare_output_dataset_path_refuses_existing_dataset_file(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "dataset.hdf5")
            with open(dataset_path, "wb") as file:
                file.write(b"existing dataset")

            # when & then
            with self.assertRaisesRegex(FileExistsError, "already exists"):
                generate_static_dataset.prepare_output_dataset_path(temp_dir)
            with open(dataset_path, "rb") as file:
                self.assertEqual(file.read(), b"existing dataset")

    def test_main_module_refuses_to_append_to_existing_dataset(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "dataset.hdf5")
            with open(dataset_path, "wb") as file:
                file.write(b"existing dataset")
            config_contents = json.dumps(
                {
                    "refractive_indices_dir": os.path.join(temp_dir, "ri"),
                    "output_dir": temp_dir,
                    "max_chunk_size": 10,
                    "num_materials_lo": 2,
                    "num_materials_hi": 2,
                    "num_layers_lo": 2,
                    "num_layers_hi": 2,
                    "wavelength_um_lo": 1.0,
                    "wavelength_um_hi": 2.0,
                    "wavelength_points": 2,
                    "num_training_structures": 1,
                    "num_validation_structures": 1,
                    "closest_neighbor_threshold": None,
                    "random_seed": 0,
                }
            )
            real_open = open

            def open_side_effect(file: Any, mode: str = "r", *args: Any, **kwargs: Any):
                if os.path.basename(str(file)) == "dataset_configuration.json":
                    return io.StringIO(config_contents)
                return real_open(file, mode, *args, **kwargs)

            # when & then
            with (
                mock.patch("builtins.open", side_effect=open_side_effect),
                mock.patch(
                    "sys.argv",
                    [
                        "generate_static_dataset",
                        "--config-path",
                        "dataset_configuration.json",
                    ],
                ),
            ):
                with self.assertRaisesRegex(FileExistsError, "already exists"):
                    runpy.run_path(
                        os.path.abspath(generate_static_dataset.__file__),
                        run_name="__main__",
                    )
            with open(dataset_path, "rb") as file:
                self.assertEqual(file.read(), b"existing dataset")


if __name__ == "__main__":
    unittest.main()

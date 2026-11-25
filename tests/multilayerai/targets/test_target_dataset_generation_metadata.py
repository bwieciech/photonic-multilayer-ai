import json
import os
import tempfile
import unittest
from typing import Optional
from unittest.mock import patch

import h5py
import numpy as np

from multilayerai.targets.generation_configuration import (
    SplitFamilyCounts,
    StandaloneDatasetMetadata,
    TargetDatasetGenerationConfig,
    TargetFamilyCounts,
)
from multilayerai.targets.generation_metadata import (
    SourceDatasetMetadata,
    build_standalone_dataset_metadata,
    read_source_dataset_metadata,
    resolve_dataset_metadata,
    resolve_materials_to_indices,
)
from tests.multilayerai.testutils.refractive_index_fixtures import (
    make_minimal_refractive_index_dir,
)


def make_zero_family_counts() -> TargetFamilyCounts:
    zero_split = SplitFamilyCounts(0, 0, 0, 0, 0, 0, 0)
    return TargetFamilyCounts(train=zero_split, validation=zero_split)


def write_source_metadata(
    dataset_path: str,
    include_wavelengths: bool = True,
    include_materials: bool = True,
    include_max_layers: bool = True,
) -> None:
    with h5py.File(dataset_path, "w") as writer:
        if include_wavelengths:
            writer.attrs["wavelengths_um"] = np.array(
                [3.0, 8.0, 14.0], dtype=np.float64
            )
        if include_materials:
            writer.attrs["materials_to_indices"] = json.dumps({"Air": "0", "Ge": 1})
        if include_max_layers:
            writer.attrs["max_layers"] = np.int64(20)


class TestReadSourceDatasetMetadata(unittest.TestCase):
    def test_reads_and_normalizes_source_attributes(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_path = os.path.join(temporary_directory, "source.hdf5")
            write_source_metadata(dataset_path)

            # when
            metadata = read_source_dataset_metadata(dataset_path)

            # then
            np.testing.assert_array_equal(
                metadata.wavelengths_um,
                np.array([3.0, 8.0, 14.0], dtype=np.float32),
            )
            self.assertEqual(metadata.wavelengths_um.dtype, np.float32)
            self.assertEqual(metadata.materials_to_indices, {"Air": 0, "Ge": 1})
            self.assertEqual(metadata.max_layers, 20)

    def test_rejects_missing_required_source_attributes(self) -> None:
        # given
        cases = [
            ({"include_wavelengths": False}, "wavelengths_um"),
            ({"include_materials": False}, "materials_to_indices"),
            ({"include_max_layers": False}, "max_layers"),
        ]

        # when & then
        for omitted_attribute, expected_message in cases:
            with self.subTest(omitted_attribute=omitted_attribute):
                with tempfile.TemporaryDirectory() as temporary_directory:
                    dataset_path = os.path.join(temporary_directory, "source.hdf5")
                    write_source_metadata(dataset_path, **omitted_attribute)
                    with self.assertRaisesRegex(ValueError, expected_message):
                        read_source_dataset_metadata(dataset_path)

    def test_rejects_non_vector_and_empty_wavelength_attributes(self) -> None:
        # given
        invalid_wavelengths = [
            np.array(3.0, dtype=np.float32),
            np.array([], dtype=np.float32),
        ]

        # when & then
        for wavelengths_um in invalid_wavelengths:
            with self.subTest(shape=wavelengths_um.shape):
                with tempfile.TemporaryDirectory() as temporary_directory:
                    dataset_path = os.path.join(temporary_directory, "source.hdf5")
                    write_source_metadata(dataset_path)
                    with h5py.File(dataset_path, "a") as writer:
                        del writer.attrs["wavelengths_um"]
                        writer.attrs["wavelengths_um"] = wavelengths_um
                    with self.assertRaisesRegex(ValueError, "non-empty 1D array"):
                        read_source_dataset_metadata(dataset_path)


class TestResolveDatasetMetadata(unittest.TestCase):
    def setUp(self) -> None:
        self.refractive_indices = make_minimal_refractive_index_dir(
            aliases_to_nk={
                "Ge": (4.0, 0.0),
                "Ag": (0.15, 4.5),
                "Si": (3.4, 0.0),
            }
        )

    def tearDown(self) -> None:
        self.refractive_indices.cleanup()

    def make_config(
        self,
        input_dataset_path: Optional[str] = None,
        standalone_metadata: Optional[StandaloneDatasetMetadata] = None,
    ) -> TargetDatasetGenerationConfig:
        return TargetDatasetGenerationConfig(
            input_dataset_path=input_dataset_path,
            standalone_dataset_metadata=standalone_metadata,
            refractive_indices_dir=self.refractive_indices.name,
            output_dataset_path="/tmp/targets.hdf5",
            family_counts=make_zero_family_counts(),
        )

    def test_source_mode_reads_metadata_from_source_dataset(self) -> None:
        # given
        expected = SourceDatasetMetadata(
            wavelengths_um=np.array([3.0], dtype=np.float32),
            materials_to_indices={"Air": 0},
            max_layers=20,
        )
        config = self.make_config(input_dataset_path="/tmp/source.hdf5")

        # when
        with patch(
            "multilayerai.targets.generation_metadata.read_source_dataset_metadata",
            return_value=expected,
        ) as reader:
            observed = resolve_dataset_metadata(config)

        # then
        self.assertIs(observed, expected)
        reader.assert_called_once_with("/tmp/source.hdf5")

    def test_standalone_mode_builds_grid_material_mapping_and_neutral_layer_count(
        self,
    ) -> None:
        # given
        standalone_metadata = StandaloneDatasetMetadata(3.0, 14.0, 3)
        config = self.make_config(standalone_metadata=standalone_metadata)

        # when
        observed = resolve_dataset_metadata(config)

        # then
        np.testing.assert_array_equal(
            observed.wavelengths_um,
            np.array([3.0, 8.5, 14.0], dtype=np.float32),
        )
        self.assertEqual(set(observed.materials_to_indices), {"Ge", "Ag", "Si", "Air"})
        self.assertEqual(sorted(observed.materials_to_indices.values()), [0, 1, 2, 3])
        self.assertEqual(observed.max_layers, 0)

    def test_resolve_rejects_unvalidated_config_without_metadata_source(self) -> None:
        # given
        config = self.make_config()

        # when & then
        with self.assertRaisesRegex(RuntimeError, "was not validated"):
            resolve_dataset_metadata(config)

    def test_build_standalone_metadata_returns_float32_grid(self) -> None:
        # given
        metadata = StandaloneDatasetMetadata(4, 6, 5)

        # when
        observed = build_standalone_dataset_metadata(
            standalone_metadata=metadata,
            refractive_indices_dir=self.refractive_indices.name,
        )

        # then
        np.testing.assert_array_equal(
            observed.wavelengths_um,
            np.array([4.0, 4.5, 5.0, 5.5, 6.0], dtype=np.float32),
        )
        self.assertEqual(observed.wavelengths_um.dtype, np.float32)


class TestResolveMaterialsToIndices(unittest.TestCase):
    def test_sorts_filenames_ignores_duplicate_aliases_and_adds_air(self) -> None:
        # given
        csv_paths = [
            "/indices/Ge_source_first.csv",
            "/indices/Ag_first.csv",
            "/indices/Ge_source_second.csv",
        ]

        # when
        with patch(
            "multilayerai.targets.generation_metadata.glob.glob",
            return_value=csv_paths,
        ):
            observed = resolve_materials_to_indices("/indices")

        # then
        self.assertEqual(observed, {"Ag": 0, "Ge": 1, "Air": 2})

    def test_does_not_duplicate_air_discovered_from_csv_filename(self) -> None:
        # given
        csv_paths = ["/indices/Air_fixture.csv", "/indices/Si_fixture.csv"]

        # when
        with patch(
            "multilayerai.targets.generation_metadata.glob.glob",
            return_value=csv_paths,
        ):
            observed = resolve_materials_to_indices("/indices")

        # then
        self.assertEqual(observed, {"Air": 0, "Si": 1})

    def test_empty_directory_still_resolves_air(self) -> None:
        # given
        csv_paths = []

        # when
        with patch(
            "multilayerai.targets.generation_metadata.glob.glob",
            return_value=csv_paths,
        ):
            observed = resolve_materials_to_indices("/indices")

        # then
        self.assertEqual(observed, {"Air": 0})


if __name__ == "__main__":
    unittest.main()

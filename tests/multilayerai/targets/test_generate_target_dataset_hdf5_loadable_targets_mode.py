import json
import os
import tempfile
import unittest
from collections import Counter
from typing import List

import h5py
import numpy as np

from multilayerai.dataset import RTADataset, RTADatasetMode, RTATargetSample
from multilayerai.dataset.dataset_type import DatasetType
from multilayerai.scripts.generate_target_dataset import (
    TargetDatasetGenerationConfig,
    generate_target_dataset,
)
from multilayerai.targets.generation_configuration import (
    StandaloneDatasetMetadata,
    TargetFamilyCounts,
)
from multilayerai.targets.parameter_bounds import TargetParameterBounds
from multilayerai.targets.metadata_schema import FamilyId, Origin
from tests.multilayerai.testutils.refractive_index_fixtures import (
    make_minimal_refractive_index_dir,
)


class TestGenerateTargetDatasetHdf5LoadableTargetsMode(unittest.TestCase):
    def setUp(self) -> None:
        self._refractive_indices_tmp = make_minimal_refractive_index_dir(
            aliases_to_nk={
                "Ge": (4.0, 0.0),
                "Si": (3.4, 0.0),
                "Ag": (0.15, 4.5),
                "Al": (0.3, 5.0),
                "TiN": (2.0, 3.0),
                "ZnSe": (2.4, 0.0),
            }
        )

    def tearDown(self) -> None:
        self._refractive_indices_tmp.cleanup()

    def _project_root(self) -> str:
        return os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "..")
        )

    def _read_split_column(
        self,
        reader: h5py.File,
        dataset_type: DatasetType,
        column_name: str,
    ) -> np.ndarray:
        chunks = reader[f"{dataset_type.name}/num_layers=None"]
        chunk_names: List[str] = sorted(
            chunks,
            key=lambda chunk_name: int(chunk_name.split("=")[1]),
        )
        return np.concatenate(
            [
                chunks[chunk_name]["metadata"][column_name][:]
                for chunk_name in chunk_names
            ]
        )

    def _read_split_rta(
        self,
        reader: h5py.File,
        dataset_type: DatasetType,
    ) -> np.ndarray:
        chunks = reader[f"{dataset_type.name}/num_layers=None"]
        chunk_names: List[str] = sorted(
            chunks,
            key=lambda chunk_name: int(chunk_name.split("=")[1]),
        )
        return np.concatenate(
            [chunks[chunk_name]["RTA"][:] for chunk_name in chunk_names]
        )

    def test_generates_every_family_and_retention_with_complete_metadata(self) -> None:
        # given
        project_root = self._project_root()
        input_dataset_path = os.path.join(
            project_root, "tests", "assets", "dataset.hdf5"
        )
        raw_split_counts = {
            "F0": 1,
            "F1": 1,
            "F2": 1,
            "F3": 1,
            "F4a": 1,
            "F4b": 1,
            "F5": 1,
            "F6": 1,
            "F7": 1,
            "retention": 1,
        }
        family_counts = TargetFamilyCounts.from_dict(
            {
                "TRAIN": dict(raw_split_counts),
                "VALIDATION": dict(raw_split_counts),
            }
        )
        parameter_bounds = TargetParameterBounds.from_dict(
            {
                "F5": {
                    "lambda1": {"min": 5.0, "max": 5.0},
                    "band_width": {"min": 2.0, "max": 2.0},
                },
                "F6": {
                    "center": {"min": 8.0, "max": 8.0},
                    "sigma": {"min": 0.3, "max": 0.3},
                },
                "F7": {
                    "template_id": {"choices": [0]},
                    "salisbury": {
                        "center": {"min": 4.0, "max": 4.0},
                        "top_materials": {"choices": ["Ag"]},
                        "spacer_materials": {"choices": ["Ge"]},
                        "back_materials": {"choices": ["Ag"]},
                        "ag_top_thickness_um": {"min": 0.01, "max": 0.01},
                        "back_thickness_um": {"min": 0.2, "max": 0.2},
                        "spacer_jitter": {"min": 1.0, "max": 1.0},
                    },
                },
            }
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dataset_path = os.path.join(
                temporary_directory, "all_family_targets.hdf5"
            )
            config = TargetDatasetGenerationConfig(
                input_dataset_path=input_dataset_path,
                refractive_indices_dir=self._refractive_indices_tmp.name,
                output_dataset_path=output_dataset_path,
                family_counts=family_counts,
                family_parameter_bounds=parameter_bounds,
                max_chunk_size=4,
                seed=91,
                hard_edge_fraction=0.0,
                tmm_device="cpu",
            )

            # when
            written_output_path = generate_target_dataset(config)

            # then
            self.assertEqual(written_output_path, output_dataset_path)
            with h5py.File(output_dataset_path, "r") as reader:
                self.assertEqual(int(reader.attrs["num_rows"]), 20)
                expected_family_counts = Counter(
                    {
                        FamilyId.F0.value: 1,
                        FamilyId.F1.value: 1,
                        FamilyId.F2.value: 1,
                        FamilyId.F3.value: 1,
                        FamilyId.F4A.value: 1,
                        FamilyId.F4B.value: 1,
                        FamilyId.F5.value: 1,
                        FamilyId.F6.value: 1,
                        FamilyId.F7.value: 1,
                        FamilyId.NONE.value: 1,
                    }
                )
                for dataset_type in (DatasetType.TRAIN, DatasetType.VALIDATION):
                    family_ids = self._read_split_column(
                        reader, dataset_type, "family_id"
                    )
                    origins = self._read_split_column(reader, dataset_type, "origin")
                    edge_widths = self._read_split_column(reader, dataset_type, "w")
                    target_rta = self._read_split_rta(reader, dataset_type)
                    self.assertEqual(
                        Counter(int(value) for value in family_ids),
                        expected_family_counts,
                    )
                    self.assertEqual(
                        int(np.count_nonzero(origins == Origin.RETENTION.value)), 1
                    )
                    boxy_mask = np.isin(
                        family_ids,
                        np.array(
                            [
                                FamilyId.F1.value,
                                FamilyId.F2.value,
                                FamilyId.F3.value,
                                FamilyId.F4A.value,
                                FamilyId.F4B.value,
                                FamilyId.F5.value,
                            ],
                            dtype=np.int16,
                        ),
                    )
                    self.assertTrue(np.all(np.isfinite(edge_widths[boxy_mask])))
                    self.assertTrue(np.all(np.isnan(edge_widths[~boxy_mask])))
                    f5_row = target_rta[family_ids == FamilyId.F5.value][0]
                    self.assertGreater(float(np.max(f5_row[:, 1])), 0.0)
                    f5_mask = family_ids == FamilyId.F5.value
                    f6_mask = family_ids == FamilyId.F6.value
                    f7_mask = family_ids == FamilyId.F7.value
                    np.testing.assert_array_equal(
                        self._read_split_column(reader, dataset_type, "lambda1")[
                            f5_mask
                        ],
                        np.array([5.0], dtype=np.float32),
                    )
                    np.testing.assert_array_equal(
                        self._read_split_column(reader, dataset_type, "band_width")[
                            f5_mask
                        ],
                        np.array([2.0], dtype=np.float32),
                    )
                    np.testing.assert_array_equal(
                        self._read_split_column(reader, dataset_type, "center")[
                            f6_mask
                        ],
                        np.array([8.0], dtype=np.float32),
                    )
                    np.testing.assert_array_equal(
                        self._read_split_column(reader, dataset_type, "sigma")[f6_mask],
                        np.array([0.3], dtype=np.float32),
                    )
                    for column_name, expected_value in (
                        ("template_id", 0.0),
                        ("center", 4.0),
                        ("top_material_index", 0.0),
                        ("spacer_material_index", 0.0),
                        ("back_material_index", 0.0),
                        ("layer_0_um", 0.01),
                        ("layer_1_um", 0.25),
                        ("layer_2_um", 0.2),
                    ):
                        np.testing.assert_array_equal(
                            self._read_split_column(reader, dataset_type, column_name)[
                                f7_mask
                            ],
                            np.array([expected_value], dtype=np.float32),
                        )
                    np.testing.assert_allclose(
                        target_rta.sum(axis=2),
                        np.ones((10, 111), dtype=np.float32),
                        atol=1e-6,
                        rtol=0.0,
                    )

                generator_config = json.loads(reader.attrs["generator_config_json"])
                self.assertEqual(
                    generator_config["per_family_allocations"],
                    family_counts.to_dict(),
                )
                self.assertEqual(
                    generator_config["parameter_bounds"]["F5"]["band_width"],
                    {"min": 2.0, "max": 2.0},
                )
                self.assertEqual(
                    generator_config["parameter_bounds"]["F5"]["submode_probability"],
                    0.25,
                )
                self.assertEqual(
                    generator_config["parameter_bounds"]["F5"][
                        "corner_snap_probability"
                    ],
                    0.25,
                )
                self.assertEqual(
                    generator_config["parameter_bounds"]["F6"]["center"],
                    {"min": 8.0, "max": 8.0},
                )
                self.assertEqual(
                    generator_config["parameter_bounds"]["F6"][
                        "corner_snap_probability"
                    ],
                    0.25,
                )
                self.assertEqual(
                    generator_config["parameter_bounds"]["F7"]["template_id"],
                    {"choices": [0]},
                )

            for dataset_type in (DatasetType.TRAIN, DatasetType.VALIDATION):
                dataset = RTADataset(
                    dataset_path=output_dataset_path,
                    cache_data=False,
                    dataset_type=dataset_type,
                    mode=RTADatasetMode.TARGETS,
                )
                try:
                    self.assertEqual(len(dataset), 10)
                finally:
                    dataset._reader.close()

    def test_generated_dataset_loads_in_targets_mode(self) -> None:
        # given
        project_root = self._project_root()
        input_dataset_path = os.path.join(
            project_root, "tests", "assets", "dataset.hdf5"
        )
        refractive_indices_dir = self._refractive_indices_tmp.name

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            config = TargetDatasetGenerationConfig(
                input_dataset_path=input_dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_dataset_path=output_dataset_path,
                max_chunk_size=8,
                seed=77,
                hard_edge_fraction=0.25,
                strict_thickness_max_um=0.5,
                tmm_device="cpu",
                family_counts=TargetFamilyCounts.from_dict(
                    {
                        "TRAIN": {
                            "F0": 2,
                            "F1": 4,
                            "F2": 4,
                            "F3": 2,
                            "F4a": 2,
                            "F4b": 2,
                            "F5": 0,
                            "F6": 0,
                            "F7": 0,
                            "retention": 8,
                        },
                        "VALIDATION": {
                            "F0": 1,
                            "F1": 2,
                            "F2": 2,
                            "F3": 1,
                            "F4a": 2,
                            "F4b": 2,
                            "F5": 0,
                            "F6": 0,
                            "F7": 0,
                            "retention": 4,
                        },
                    }
                ),
            )

            # when
            written_output_path = generate_target_dataset(config)

            # then
            self.assertEqual(written_output_path, output_dataset_path)
            with h5py.File(output_dataset_path, "r") as reader:
                self.assertEqual(int(reader.attrs["num_rows"]), 38)
                self.assertEqual(
                    int(reader[DatasetType.TRAIN.name].attrs["num_rows"]), 24
                )
                self.assertEqual(
                    int(reader[DatasetType.VALIDATION.name].attrs["num_rows"]), 14
                )
                self.assertEqual(
                    sorted(reader[DatasetType.TRAIN.name].keys()), ["num_layers=None"]
                )
                self.assertEqual(
                    sorted(reader[DatasetType.VALIDATION.name].keys()),
                    ["num_layers=None"],
                )
                generator_config = json.loads(reader.attrs["generator_config_json"])
                self.assertTrue("seed" in generator_config)
                self.assertTrue("split_sizes" in generator_config)
                self.assertTrue("per_family_allocations" in generator_config)
                self.assertTrue("parameter_bounds" in generator_config)
                self.assertTrue("hard_edge_fraction" in generator_config)
                self.assertTrue("tmm_device" in generator_config)
                self.assertEqual(generator_config["metadata_mode"], "source_dataset")
                self.assertEqual(
                    generator_config["per_family_allocations"]["VALIDATION"],
                    {
                        "F0": 1,
                        "F1": 2,
                        "F2": 2,
                        "F3": 1,
                        "F4a": 2,
                        "F4b": 2,
                        "F5": 0,
                        "F6": 0,
                        "F7": 0,
                        "retention": 4,
                    },
                )

            train_dataset = RTADataset(
                dataset_path=output_dataset_path,
                cache_data=False,
                dataset_type=DatasetType.TRAIN,
                mode=RTADatasetMode.TARGETS,
            )
            validation_dataset = RTADataset(
                dataset_path=output_dataset_path,
                cache_data=False,
                dataset_type=DatasetType.VALIDATION,
                mode=RTADatasetMode.TARGETS,
            )
            self.assertEqual(len(train_dataset), 24)
            self.assertEqual(len(validation_dataset), 14)

            for dataset in (train_dataset, validation_dataset):
                for index in range(len(dataset)):
                    sample = dataset[index]
                    self.assertIsInstance(sample, RTATargetSample)
                    self.assertEqual(sample.target_rta.shape, (111, 3))
                    self.assertTrue(np.all(np.isfinite(sample.target_rta)))
                    np.testing.assert_allclose(
                        sample.target_rta.sum(axis=1),
                        np.ones((111,), dtype=np.float32),
                        atol=1e-6,
                        rtol=0.0,
                    )

    def test_standalone_f4a_override_preserves_widths_and_generator_provenance(
        self,
    ) -> None:
        # given
        family_counts = TargetFamilyCounts.from_dict(
            {
                "TRAIN": {
                    "F0": 0,
                    "F1": 0,
                    "F2": 0,
                    "F3": 0,
                    "F4a": 256,
                    "F4b": 0,
                    "F5": 0,
                    "F6": 0,
                    "F7": 0,
                    "retention": 0,
                },
                "VALIDATION": {
                    "F0": 0,
                    "F1": 0,
                    "F2": 0,
                    "F3": 0,
                    "F4a": 0,
                    "F4b": 0,
                    "F5": 0,
                    "F6": 0,
                    "F7": 0,
                    "retention": 0,
                },
            }
        )
        parameter_bounds = TargetParameterBounds.from_dict(
            {"F4a": {"band_width": {"min": 3.0, "max": 6.0}}}
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dataset_path = os.path.join(
                temporary_directory, "f4a_override_targets.hdf5"
            )
            config = TargetDatasetGenerationConfig(
                input_dataset_path=None,
                standalone_dataset_metadata=StandaloneDatasetMetadata(3.0, 14.0, 111),
                refractive_indices_dir=self._refractive_indices_tmp.name,
                output_dataset_path=output_dataset_path,
                family_counts=family_counts,
                family_parameter_bounds=parameter_bounds,
                max_chunk_size=64,
                seed=78,
                hard_edge_fraction=0.0,
                tmm_device="cpu",
            )

            # when
            generate_target_dataset(config)

            # then
            with h5py.File(output_dataset_path, "r") as reader:
                chunk_groups = reader[f"{DatasetType.TRAIN.name}/num_layers=None"]
                lambda1_um = np.concatenate(
                    [
                        chunk_groups[chunk_name]["metadata/lambda1"][:]
                        for chunk_name in sorted(chunk_groups)
                    ]
                )
                lambda2_um = np.concatenate(
                    [
                        chunk_groups[chunk_name]["metadata/lambda2"][:]
                        for chunk_name in sorted(chunk_groups)
                    ]
                )
                widths_um = lambda2_um.astype(np.float64) - lambda1_um.astype(
                    np.float64
                )
                generator_config = json.loads(reader.attrs["generator_config_json"])

            self.assertEqual(widths_um.shape, (256,))
            self.assertTrue(np.all(widths_um >= 3.0))
            self.assertTrue(np.all(widths_um <= 6.0))
            self.assertTrue(np.all(lambda2_um <= np.float32(13.8)))
            self.assertEqual(
                generator_config["parameter_bounds"]["F4a"]["band_width"],
                {"min": 3.0, "max": 6.0},
            )


if __name__ == "__main__":
    unittest.main()

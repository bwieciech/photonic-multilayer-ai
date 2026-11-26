import json
import os
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import h5py
import numpy as np

from multilayerai.dataset import RTADataset, RTADatasetMode
from multilayerai.dataset.dataset_type import DatasetType
from multilayerai.scripts import generate_target_dataset as module
from multilayerai.targets.generation_configuration import (
    SplitFamilyCounts,
    StandaloneDatasetMetadata,
    TargetDatasetGenerationConfig,
    TargetFamilyCounts,
)
from multilayerai.targets.generation_metadata import SourceDatasetMetadata
from multilayerai.targets.metadata_schema import FamilyId, Origin
from multilayerai.targets.retention_sampler import RetentionSamplingResult
from tests.multilayerai.testutils.refractive_index_fixtures import (
    make_minimal_refractive_index_dir,
)


def make_split_counts(
    f0_rows: int = 0,
    f1_rows: int = 0,
    f2_rows: int = 0,
    f3_rows: int = 0,
    f4a_rows: int = 0,
    f4b_rows: int = 0,
    retention_rows: int = 0,
    f5_rows: int = 0,
    f6_rows: int = 0,
    f7_rows: int = 0,
) -> SplitFamilyCounts:
    return SplitFamilyCounts(
        f0_rows=f0_rows,
        f1_rows=f1_rows,
        f2_rows=f2_rows,
        f3_rows=f3_rows,
        f4a_rows=f4a_rows,
        f4b_rows=f4b_rows,
        retention_rows=retention_rows,
        f5_rows=f5_rows,
        f6_rows=f6_rows,
        f7_rows=f7_rows,
    )


def read_split_metadata_values(
    reader: h5py.File,
    dataset_type: DatasetType,
    column_name: str,
) -> List[int]:
    values: List[int] = []
    chunks_group = reader[f"{dataset_type.name}/num_layers=None"]
    chunk_names = sorted(
        chunks_group.keys(),
        key=lambda name: int(name.split("=")[1]),
    )
    for chunk_name in chunk_names:
        values.extend(
            int(value) for value in chunks_group[chunk_name]["metadata"][column_name][:]
        )
    return values


class TestStandaloneTargetDatasetGeneration(unittest.TestCase):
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

    def test_generates_exact_source_free_family_counts_without_retention_calls(
        self,
    ) -> None:
        # given
        train_counts = make_split_counts(1, 2, 1, 1, 1, 1, 0)
        validation_counts = make_split_counts(1, 1, 2, 1, 1, 1, 0)
        family_counts = TargetFamilyCounts(
            train=train_counts,
            validation=validation_counts,
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dataset_path = os.path.join(
                temporary_directory, "standalone_targets.hdf5"
            )
            config = TargetDatasetGenerationConfig(
                input_dataset_path=None,
                standalone_dataset_metadata=StandaloneDatasetMetadata(3.0, 14.0, 11),
                refractive_indices_dir=self.refractive_indices.name,
                output_dataset_path=output_dataset_path,
                family_counts=family_counts,
                max_chunk_size=4,
                seed=19,
                hard_edge_fraction=0.5,
                strict_thickness_max_um=0.5,
                tmm_device="cpu",
            )

            # when
            with patch(
                "multilayerai.targets.generation_metadata.read_source_dataset_metadata"
            ) as source_reader:
                with patch.object(module, "sample_retention_targets") as sampler:
                    written_path = module.generate_target_dataset(config)

            # then
            self.assertEqual(written_path, output_dataset_path)
            source_reader.assert_not_called()
            sampler.assert_not_called()
            with h5py.File(output_dataset_path, "r") as reader:
                np.testing.assert_array_equal(
                    reader.attrs["wavelengths_um"],
                    np.linspace(3.0, 14.0, 11, dtype=np.float32),
                )
                materials_to_indices = json.loads(reader.attrs["materials_to_indices"])
                self.assertEqual(set(materials_to_indices), {"Ge", "Ag", "Si", "Air"})
                self.assertEqual(sorted(materials_to_indices.values()), [0, 1, 2, 3])
                self.assertEqual(int(reader.attrs["max_layers"]), 0)
                self.assertEqual(int(reader.attrs["num_rows"]), 14)
                generator_config = json.loads(reader.attrs["generator_config_json"])
                self.assertEqual(generator_config["metadata_mode"], "standalone")
                self.assertEqual(
                    generator_config["per_family_allocations"],
                    family_counts.to_dict(),
                )

                expected_train_families = Counter(
                    {
                        int(FamilyId.F0): 1,
                        int(FamilyId.F1): 2,
                        int(FamilyId.F2): 1,
                        int(FamilyId.F3): 1,
                        int(FamilyId.F4A): 1,
                        int(FamilyId.F4B): 1,
                    }
                )
                expected_validation_families = Counter(
                    {
                        int(FamilyId.F0): 1,
                        int(FamilyId.F1): 1,
                        int(FamilyId.F2): 2,
                        int(FamilyId.F3): 1,
                        int(FamilyId.F4A): 1,
                        int(FamilyId.F4B): 1,
                    }
                )
                self.assertEqual(
                    Counter(
                        read_split_metadata_values(
                            reader, DatasetType.TRAIN, "family_id"
                        )
                    ),
                    expected_train_families,
                )
                self.assertEqual(
                    Counter(
                        read_split_metadata_values(
                            reader, DatasetType.VALIDATION, "family_id"
                        )
                    ),
                    expected_validation_families,
                )
                self.assertEqual(
                    set(
                        read_split_metadata_values(reader, DatasetType.TRAIN, "origin")
                    ),
                    {int(Origin.SYNTHETIC)},
                )

            dataset = RTADataset(
                dataset_path=output_dataset_path,
                cache_data=False,
                dataset_type=DatasetType.TRAIN,
                mode=RTADatasetMode.TARGETS,
            )
            self.assertEqual(len(dataset), 7)
            self.assertEqual(dataset.max_layers, 0)
            self.assertEqual(dataset[0].target_rta.shape, (11, 3))


class TestGenerationOrchestrationHelpers(unittest.TestCase):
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
        family_counts: TargetFamilyCounts,
        input_dataset_path: Optional[str] = None,
    ) -> TargetDatasetGenerationConfig:
        standalone_metadata = (
            StandaloneDatasetMetadata(3.0, 14.0, 11)
            if input_dataset_path is None
            else None
        )
        return TargetDatasetGenerationConfig(
            input_dataset_path=input_dataset_path,
            standalone_dataset_metadata=standalone_metadata,
            refractive_indices_dir=self.refractive_indices.name,
            output_dataset_path="/tmp/targets.hdf5",
            family_counts=family_counts,
            max_chunk_size=8,
            seed=13,
            hard_edge_fraction=0.2,
            tmm_device="cpu",
        )

    def test_build_f0_family_skips_initialization_when_both_counts_are_zero(
        self,
    ) -> None:
        # given
        zero_counts = make_split_counts()
        config = self.make_config(TargetFamilyCounts(zero_counts, zero_counts))

        # when
        with patch.object(module, "F0MotifSimulatedFamily") as family_class:
            family = module.build_f0_family(config)

        # then
        self.assertIsNone(family)
        family_class.assert_not_called()

    def test_build_f0_family_passes_refractive_directory_and_device(self) -> None:
        # given
        config = replace(
            self.make_config(
                TargetFamilyCounts(make_split_counts(f0_rows=1), make_split_counts())
            ),
            tmm_device="auto",
        )

        # when
        with patch(
            "multilayerai.targets.generation_configuration.torch.cuda.is_available",
            return_value=True,
        ) as is_available:
            with patch.object(module, "F0MotifSimulatedFamily") as family_class:
                family = module.build_f0_family(config)

        # then
        self.assertIs(family, family_class.return_value)
        family_class.assert_called_once_with(
            refractive_indices_dir=self.refractive_indices.name,
            device="cuda",
            parameter_bounds=config.family_parameter_bounds.f0,
        )
        is_available.assert_called_once_with()

    def test_build_f7_family_skips_initialization_when_both_counts_are_zero(
        self,
    ) -> None:
        # given
        zero_counts = make_split_counts()
        config = self.make_config(TargetFamilyCounts(zero_counts, zero_counts))

        # when
        with patch.object(module, "F7RenderedMotifFamily") as family_class:
            family = module.build_f7_family(config)

        # then
        self.assertIsNone(family)
        family_class.assert_not_called()

    def test_build_f7_family_passes_refractive_directory_device_and_bounds(
        self,
    ) -> None:
        # given
        config = self.make_config(
            TargetFamilyCounts(
                make_split_counts(f7_rows=1),
                make_split_counts(),
            )
        )

        # when
        with patch.object(module, "F7RenderedMotifFamily") as family_class:
            family = module.build_f7_family(config)

        # then
        self.assertIs(family, family_class.return_value)
        family_class.assert_called_once_with(
            refractive_indices_dir=self.refractive_indices.name,
            device="cpu",
            parameter_bounds=config.family_parameter_bounds.f7,
        )

    def test_retention_sampling_is_skipped_when_both_counts_are_zero(self) -> None:
        # given
        zero_counts = make_split_counts()
        config = self.make_config(TargetFamilyCounts(zero_counts, zero_counts))

        # when
        with patch.object(module, "sample_retention_targets") as sampler:
            observed = module.sample_configured_retention_targets(config)

        # then
        self.assertEqual(observed, {})
        sampler.assert_not_called()

    def test_retention_sampling_uses_exact_split_counts_and_derived_seed(self) -> None:
        # given
        family_counts = TargetFamilyCounts(
            make_split_counts(retention_rows=2),
            make_split_counts(retention_rows=3),
        )
        config = self.make_config(
            family_counts,
            input_dataset_path="/tmp/source.hdf5",
        )
        expected: Dict[DatasetType, RetentionSamplingResult] = {}

        # when
        with patch.object(
            module,
            "sample_retention_targets",
            return_value=expected,
        ) as sampler:
            observed = module.sample_configured_retention_targets(config)

        # then
        self.assertIs(observed, expected)
        sampler.assert_called_once_with(
            input_dataset_path="/tmp/source.hdf5",
            train_num_rows=2,
            validation_num_rows=3,
            test_num_rows=0,
            similarity_filter=None,
            seed=module.derive_split_seed(13, DatasetType.TRAIN, 97),
        )

    def test_retention_sampling_rejects_unvalidated_missing_source_path(self) -> None:
        # given
        family_counts = TargetFamilyCounts(
            make_split_counts(retention_rows=1),
            make_split_counts(),
        )
        config = self.make_config(family_counts)

        # when & then
        with self.assertRaisesRegex(RuntimeError, "was not validated"):
            module.sample_configured_retention_targets(config)

    def test_add_f0_rows_rejects_missing_initialized_family(self) -> None:
        # given
        family_counts = make_split_counts(f0_rows=1)
        config = self.make_config(TargetFamilyCounts(family_counts, family_counts))
        metadata = SourceDatasetMetadata(
            wavelengths_um=np.array([3.0], dtype=np.float32),
            materials_to_indices={"Air": 0},
            max_layers=0,
        )

        # when & then
        with self.assertRaisesRegex(RuntimeError, "was not initialized"):
            module.add_f0_rows_for_split(
                config=config,
                dataset_metadata=metadata,
                family_counts=family_counts,
                dataset_type=DatasetType.TRAIN,
                f0_family=None,
                chunk_writer=object(),
            )

    def test_add_f0_rows_returns_without_initialized_family_for_zero_count(
        self,
    ) -> None:
        # given
        family_counts = make_split_counts()
        config = self.make_config(TargetFamilyCounts(family_counts, family_counts))
        metadata = SourceDatasetMetadata(
            wavelengths_um=np.array([3.0], dtype=np.float32),
            materials_to_indices={"Air": 0},
            max_layers=0,
        )

        # when
        module.add_f0_rows_for_split(
            config=config,
            dataset_metadata=metadata,
            family_counts=family_counts,
            dataset_type=DatasetType.TRAIN,
            f0_family=None,
            chunk_writer=object(),
        )

        # then
        self.assertEqual(family_counts.f0_rows, 0)

    def test_add_f0_rows_passes_strict_thickness_limit_to_generator(self) -> None:
        # given
        family_counts = make_split_counts(f0_rows=2)
        config = self.make_config(TargetFamilyCounts(family_counts, family_counts))
        config = replace(config, strict_thickness_max_um=0.4)
        metadata = SourceDatasetMetadata(
            wavelengths_um=np.array([3.0], dtype=np.float32),
            materials_to_indices={"Air": 0},
            max_layers=0,
        )
        f0_family = object()
        chunk_writer = object()

        # when
        with patch.object(module, "generate_f0_rows") as generator:
            module.add_f0_rows_for_split(
                config=config,
                dataset_metadata=metadata,
                family_counts=family_counts,
                dataset_type=DatasetType.TRAIN,
                f0_family=f0_family,
                chunk_writer=chunk_writer,
            )

        # then
        generator.assert_called_once_with(
            f0_family=f0_family,
            num_rows=2,
            dataset_type=DatasetType.TRAIN,
            seed=13,
            wavelengths_um=metadata.wavelengths_um,
            strict_thickness_max_um=0.4,
            chunk_writer=chunk_writer,
        )

    def test_add_f6_rows_passes_exact_count_to_smooth_generator(self) -> None:
        # given
        family_counts = make_split_counts(f6_rows=3)
        config = self.make_config(TargetFamilyCounts(family_counts, family_counts))
        metadata = SourceDatasetMetadata(
            wavelengths_um=np.array([3.0, 14.0], dtype=np.float32),
            materials_to_indices={"Air": 0},
            max_layers=0,
        )
        family = object()
        chunk_writer = object()

        # when
        with patch.object(module, "generate_smooth_family_rows") as generator:
            module.add_f6_rows_for_split(
                config=config,
                dataset_metadata=metadata,
                family_counts=family_counts,
                dataset_type=DatasetType.TRAIN,
                f6_family=family,
                chunk_writer=chunk_writer,
            )

        # then
        generator.assert_called_once_with(
            family=family,
            family_id=FamilyId.F6,
            num_rows=3,
            dataset_type=DatasetType.TRAIN,
            seed=13,
            wavelengths_um=metadata.wavelengths_um,
            chunk_writer=chunk_writer,
        )

    def test_add_f7_rows_handles_zero_missing_and_initialized_family(self) -> None:
        # given
        zero_counts = make_split_counts()
        positive_counts = make_split_counts(f7_rows=2)
        config = self.make_config(TargetFamilyCounts(positive_counts, zero_counts))
        metadata = SourceDatasetMetadata(
            wavelengths_um=np.array([3.0, 14.0], dtype=np.float32),
            materials_to_indices={"Air": 0},
            max_layers=0,
        )
        family = object()
        chunk_writer = object()

        # when
        module.add_f7_rows_for_split(
            config=config,
            dataset_metadata=metadata,
            family_counts=zero_counts,
            dataset_type=DatasetType.TRAIN,
            f7_family=None,
            chunk_writer=chunk_writer,
        )

        # then
        with self.assertRaisesRegex(RuntimeError, "F7 family was not initialized"):
            module.add_f7_rows_for_split(
                config=config,
                dataset_metadata=metadata,
                family_counts=positive_counts,
                dataset_type=DatasetType.TRAIN,
                f7_family=None,
                chunk_writer=chunk_writer,
            )
        with patch.object(module, "generate_f7_rows") as generator:
            module.add_f7_rows_for_split(
                config=config,
                dataset_metadata=metadata,
                family_counts=positive_counts,
                dataset_type=DatasetType.TRAIN,
                f7_family=family,
                chunk_writer=chunk_writer,
            )
        generator.assert_called_once_with(
            f7_family=family,
            num_rows=2,
            dataset_type=DatasetType.TRAIN,
            seed=13,
            wavelengths_um=metadata.wavelengths_um,
            chunk_writer=chunk_writer,
        )

    def test_add_retention_rows_rejects_missing_sampling_result(self) -> None:
        # given
        family_counts = make_split_counts(retention_rows=1)
        metadata = SourceDatasetMetadata(
            wavelengths_um=np.array([3.0], dtype=np.float32),
            materials_to_indices={"Air": 0},
            max_layers=0,
        )

        # when & then
        with self.assertRaisesRegex(RuntimeError, "were not sampled"):
            module.add_retention_rows_for_split(
                dataset_metadata=metadata,
                family_counts=family_counts,
                dataset_type=DatasetType.TRAIN,
                retention_result=None,
                chunk_writer=object(),
            )

    def test_add_retention_rows_returns_for_zero_count(self) -> None:
        # given
        family_counts = make_split_counts()
        metadata = SourceDatasetMetadata(
            wavelengths_um=np.array([3.0], dtype=np.float32),
            materials_to_indices={"Air": 0},
            max_layers=0,
        )

        # when
        module.add_retention_rows_for_split(
            dataset_metadata=metadata,
            family_counts=family_counts,
            dataset_type=DatasetType.TRAIN,
            retention_result=None,
            chunk_writer=object(),
        )

        # then
        self.assertEqual(family_counts.retention_rows, 0)

    def test_add_boxy_rows_for_split_passes_all_exact_counts(self) -> None:
        # given
        family_counts = make_split_counts(
            f1_rows=1,
            f2_rows=2,
            f3_rows=3,
            f4a_rows=4,
            f4b_rows=5,
            f5_rows=6,
        )
        config = self.make_config(TargetFamilyCounts(family_counts, family_counts))
        metadata = SourceDatasetMetadata(
            wavelengths_um=np.array([3.0, 14.0], dtype=np.float32),
            materials_to_indices={"Air": 0},
            max_layers=0,
        )
        families: Dict[str, Any] = {
            "F1": object(),
            "F2": object(),
            "F3": object(),
            "F4a": object(),
            "F4b": object(),
            "F5": object(),
        }

        # when
        with patch.object(module, "generate_boxy_family_rows") as generator:
            module.add_boxy_rows_for_split(
                config=config,
                dataset_metadata=metadata,
                family_counts=family_counts,
                dataset_type=DatasetType.TRAIN,
                boxy_families=families,
                pair_id_generator=module.PairIdGenerator(),
                chunk_writer=object(),
            )

        # then
        self.assertEqual(generator.call_count, 6)
        self.assertEqual(
            [call.kwargs["num_rows"] for call in generator.call_args_list],
            [1, 2, 3, 4, 5, 6],
        )
        self.assertEqual(
            [call.kwargs["family_id"] for call in generator.call_args_list],
            [
                FamilyId.F1,
                FamilyId.F2,
                FamilyId.F3,
                FamilyId.F4A,
                FamilyId.F4B,
                FamilyId.F5,
            ],
        )


if __name__ == "__main__":
    unittest.main()

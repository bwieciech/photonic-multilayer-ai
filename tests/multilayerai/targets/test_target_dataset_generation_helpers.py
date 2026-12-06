import argparse
import io
import json
import os
import runpy
import sys
import tempfile
import unittest
import warnings
from contextlib import chdir, redirect_stderr
from dataclasses import replace
from typing import Any, Dict, List, Mapping, Optional, Tuple
from unittest.mock import Mock, patch

import h5py
import numpy as np
from numpy.typing import NDArray

from multilayerai.dataset.dataset_type import DatasetType
from multilayerai.scripts import generate_target_dataset as module
from multilayerai.targets.generation_configuration import (
    SplitFamilyCounts,
    StandaloneDatasetMetadata,
    TargetDatasetGenerationConfig,
    TargetFamilyCounts,
)
from multilayerai.targets.hdf5_writer import create_targets_dataset_file
from multilayerai.targets.parameter_bounds import TargetParameterBounds
from multilayerai.targets.retention_sampler import RetentionSamplingResult
from multilayerai.targets.target_families import build_boxy_target_family_library
from tests.multilayerai.testutils.refractive_index_fixtures import (
    make_minimal_refractive_index_dir,
)


class RecordingChunkWriter:
    def __init__(self, max_chunk_size: int = 8):
        self.similarity_filter = None
        self.max_consecutive_rejected_batches = 100
        self.center_wavelength_holdout = None
        self.max_chunk_size = max_chunk_size
        self.rows: List[Tuple[NDArray[np.float32], Mapping[str, Any]]] = []

    def add_row(
        self,
        target_rta: NDArray[np.float32],
        metadata_row: Mapping[str, Any],
    ) -> None:
        self.rows.append((np.asarray(target_rta), metadata_row))


class ValidF0BatchFamily:
    def sample_params(self, rng: np.random.Generator) -> Dict[str, float]:
        return {
            "ge_top_um": float(rng.uniform(0.2, 0.4)),
            "ag_ultrathin_um": 0.01,
            "ge_mid_um": 0.6,
            "ag_back_um": 0.04,
        }

    def render_batch(
        self,
        wavelengths_um: NDArray[np.float32],
        params_batch: List[Dict[str, float]],
        variant: str,
        w: Optional[float],
    ) -> NDArray[np.float32]:
        self.last_variant = variant
        self.last_width = w
        row = np.zeros((len(wavelengths_um), 3), dtype=np.float32)
        row[:, 0] = 1.0
        return np.repeat(row[np.newaxis, :, :], len(params_batch), axis=0)


class MismatchedF0BatchFamily(ValidF0BatchFamily):
    def render_batch(
        self,
        wavelengths_um: NDArray[np.float32],
        params_batch: List[Dict[str, float]],
        variant: str,
        w: Optional[float],
    ) -> NDArray[np.float32]:
        return np.zeros((0, len(wavelengths_um), 3), dtype=np.float32)


class ValidF7BatchFamily:
    def __init__(self) -> None:
        self.batch_sizes: List[int] = []

    def sample_params(self, rng: np.random.Generator) -> Dict[str, float]:
        return {
            "template_id": 0.0,
            "center": float(rng.uniform(7.0, 9.0)),
            "top_material_index": 0.0,
            "spacer_material_index": 0.0,
            "back_material_index": 0.0,
            "layer_0_um": 0.01,
            "layer_1_um": 0.5,
            "layer_2_um": 0.2,
        }

    def render_batch(
        self,
        wavelengths_um: NDArray[np.float32],
        params_batch: List[Dict[str, float]],
        variant: str,
        w: Optional[float],
    ) -> NDArray[np.float32]:
        self.last_variant = variant
        self.last_width = w
        self.batch_sizes.append(len(params_batch))
        rows = []
        for params in params_batch:
            reflectance = np.float32((float(params["center"]) - 7.0) / 2.0)
            row = np.empty((len(wavelengths_um), 3), dtype=np.float32)
            row[:, 0] = reflectance
            row[:, 1] = np.float32(0.0)
            row[:, 2] = np.float32(1.0) - reflectance
            rows.append(row)
        return np.stack(rows, axis=0)


class MismatchedF7BatchFamily(ValidF7BatchFamily):
    def render_batch(
        self,
        wavelengths_um: NDArray[np.float32],
        params_batch: List[Dict[str, float]],
        variant: str,
        w: Optional[float],
    ) -> NDArray[np.float32]:
        return np.zeros((0, len(wavelengths_um), 3), dtype=np.float32)


def make_zero_split_counts() -> SplitFamilyCounts:
    return SplitFamilyCounts(0, 0, 0, 0, 0, 0, 0)


def make_zero_raw_counts() -> Dict[str, Any]:
    return {
        "F0": 0,
        "F1": 0,
        "F2": 0,
        "F3": 0,
        "F4a": 0,
        "F4b": 0,
        "F5": 0,
        "F6": 0,
        "F7": 0,
        "retention": None,
    }


def make_raw_config(
    refractive_indices_dir: str,
    output_dataset_path: str,
) -> Dict[str, Any]:
    return {
        "input_dataset_path": None,
        "standalone_dataset_metadata": {
            "wavelength_um_lo": 3.0,
            "wavelength_um_hi": 14.0,
            "wavelength_points": 11,
        },
        "refractive_indices_dir": refractive_indices_dir,
        "output_dataset_path": output_dataset_path,
        "max_chunk_size": 8,
        "seed": 5,
        "hard_edge_fraction": 0.2,
        "strict_thickness_max_um": None,
        "tmm_device": "cpu",
        "family_counts": {
            "TRAIN": make_zero_raw_counts(),
            "VALIDATION": make_zero_raw_counts(),
        },
    }


class TestPairAndChunkWriters(unittest.TestCase):
    def test_pair_ids_increment_per_split_and_family(self) -> None:
        # given
        generator = module.PairIdGenerator()

        # when
        observed = [
            generator.next(DatasetType.TRAIN, module.FamilyId.F1),
            generator.next(DatasetType.TRAIN, module.FamilyId.F1),
            generator.next(DatasetType.TRAIN, module.FamilyId.F2),
            generator.next(DatasetType.VALIDATION, module.FamilyId.F1),
        ]

        # then
        self.assertEqual(observed, [0, 1, 0, 0])

    def test_chunk_writer_flushes_at_limit_and_ignores_empty_flush(self) -> None:
        # given
        target_rta = np.array([[0.7, 0.0, 0.3]], dtype=np.float64)
        metadata_row = module.build_retention_metadata_row(
            retention_source_dataset_type=DatasetType.TRAIN.value,
            retention_source_index=2,
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_path = os.path.join(temporary_directory, "writer.hdf5")
            with h5py.File(dataset_path, "w") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.array([3.0], dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=0,
                    generator_config={},
                )
                chunk_writer = module.TargetsChunkWriter(
                    file=writer,
                    dataset_type=DatasetType.TRAIN,
                    max_chunk_size=2,
                )

                # when
                chunk_writer.add_row(target_rta, metadata_row)
                chunk_index_after_first_row = chunk_writer.chunk_idx
                chunk_writer.add_row(target_rta, metadata_row)
                chunk_index_after_second_row = chunk_writer.chunk_idx
                chunk_writer.flush()

                # then
                self.assertEqual(chunk_index_after_first_row, 0)
                self.assertEqual(chunk_index_after_second_row, 1)
                self.assertEqual(chunk_writer.chunk_idx, 1)
                self.assertEqual(chunk_writer.target_rows, [])
                self.assertEqual(
                    int(writer[DatasetType.TRAIN.name].attrs["num_rows"]), 2
                )
                written_rta = writer["TRAIN/num_layers=None/chunk_idx=0/RTA"][:]
                self.assertEqual(written_rta.dtype, np.float32)
                np.testing.assert_array_equal(
                    written_rta,
                    np.repeat(
                        target_rta.astype(np.float32)[np.newaxis, :, :],
                        2,
                        axis=0,
                    ),
                )


class TestConfigEntrypoints(unittest.TestCase):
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

    def test_parse_args_reads_required_config_path(self) -> None:
        # given
        arguments = ["--config-path", "/tmp/config.json"]

        # when
        parsed = module.parse_args(arguments)

        # then
        self.assertEqual(parsed.config_path, "/tmp/config.json")

    def test_parse_args_rejects_missing_required_config_path(self) -> None:
        # given
        arguments: List[str] = []

        # when & then
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                module.parse_args(arguments)

    def test_load_generation_config_parses_and_validates_json(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = os.path.join(temporary_directory, "config.json")
            output_path = os.path.join(temporary_directory, "targets.hdf5")
            with open(config_path, "w") as writer:
                json.dump(
                    make_raw_config(self.refractive_indices.name, output_path),
                    writer,
                )

            # when
            config = module.load_generation_config(config_path)

            # then
            self.assertEqual(config.output_dataset_path, output_path)
            self.assertEqual(config.family_counts.train.total_rows, 0)
            self.assertEqual(config.family_counts.validation.total_rows, 0)

    def test_main_uses_parsed_config_and_returns_generated_path(self) -> None:
        # given
        namespace = argparse.Namespace(config_path="/tmp/config.json")
        zero_split = make_zero_split_counts()
        config = TargetDatasetGenerationConfig(
            refractive_indices_dir=self.refractive_indices.name,
            output_dataset_path="/tmp/targets.hdf5",
            family_counts=TargetFamilyCounts(zero_split, zero_split),
            standalone_dataset_metadata=StandaloneDatasetMetadata(3.0, 14.0, 11),
        )

        # when
        with patch.object(module, "parse_args", return_value=namespace) as parser:
            with patch.object(
                module, "load_generation_config", return_value=config
            ) as loader:
                with patch.object(
                    module,
                    "generate_target_dataset",
                    return_value="/tmp/targets.hdf5",
                ) as generator:
                    observed = module.main([])

        # then
        self.assertEqual(observed, "/tmp/targets.hdf5")
        parser.assert_called_once_with([])
        loader.assert_called_once_with(config_path="/tmp/config.json")
        generator.assert_called_once_with(config=config)

    def test_module_entrypoint_generates_dataset_from_json_config(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = os.path.join(temporary_directory, "config.json")
            output_path = os.path.join(temporary_directory, "targets.hdf5")
            with open(config_path, "w") as writer:
                json.dump(
                    make_raw_config(self.refractive_indices.name, output_path),
                    writer,
                )
            arguments = [
                "generate_target_dataset.py",
                "--config-path",
                config_path,
            ]

            # when
            with patch.object(sys, "argv", arguments):
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message=".*generate_target_dataset.*found in sys.modules.*",
                        category=RuntimeWarning,
                    )
                    runpy.run_module(
                        "multilayerai.scripts.generate_target_dataset",
                        run_name="__main__",
                    )

            # then
            self.assertTrue(os.path.exists(output_path))

    def test_generation_accepts_output_path_when_parent_creation_is_unneeded(
        self,
    ) -> None:
        # given
        zero_split = make_zero_split_counts()
        with (
            tempfile.TemporaryDirectory() as temporary_directory,
            chdir(temporary_directory),
        ):
            output_path = "targets.hdf5"
            config = TargetDatasetGenerationConfig(
                refractive_indices_dir=self.refractive_indices.name,
                output_dataset_path=output_path,
                family_counts=TargetFamilyCounts(zero_split, zero_split),
                standalone_dataset_metadata=StandaloneDatasetMetadata(3.0, 14.0, 11),
            )

            # when
            observed = module.generate_target_dataset(config)

            # then
            self.assertEqual(observed, output_path)
            self.assertTrue(os.path.exists(output_path))

    def test_failed_generation_preserves_previous_dataset(self) -> None:
        zero_split = make_zero_split_counts()
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "targets.hdf5")
            config = TargetDatasetGenerationConfig(
                refractive_indices_dir=self.refractive_indices.name,
                output_dataset_path=path,
                family_counts=TargetFamilyCounts(zero_split, zero_split),
                standalone_dataset_metadata=StandaloneDatasetMetadata(3.0, 14.0, 11),
            )
            module.generate_target_dataset(config)
            with h5py.File(path, "r+") as file:
                file.attrs["previous"] = True
            with (
                patch.object(
                    module,
                    "validate_output_counts",
                    side_effect=ValueError("late failure"),
                ),
                self.assertRaisesRegex(ValueError, "late failure"),
            ):
                module.generate_target_dataset(config)
            with h5py.File(path) as file:
                self.assertTrue(file.attrs["previous"])

    def test_generation_creates_one_character_output_directory(self) -> None:
        # given
        zero_split = make_zero_split_counts()
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = os.path.join("x", "targets.hdf5")
            config = TargetDatasetGenerationConfig(
                refractive_indices_dir=self.refractive_indices.name,
                output_dataset_path=output_path,
                family_counts=TargetFamilyCounts(zero_split, zero_split),
                standalone_dataset_metadata=StandaloneDatasetMetadata(3.0, 14.0, 11),
            )

            # when
            with chdir(temporary_directory):
                observed = module.generate_target_dataset(config)

                # then
                self.assertEqual(observed, output_path)
                self.assertTrue(os.path.exists(output_path))


class TestSyntheticRowGenerationHelpers(unittest.TestCase):
    def test_batched_generators_reject_misaligned_filter_masks(self) -> None:
        # given
        writer = RecordingChunkWriter(max_chunk_size=2)
        writer.similarity_filter = Mock(spec=module.SpectrumSimilarityFilter)
        writer.similarity_filter.accept.return_value = np.array([True, False])
        wavelengths = np.array([3.0, 4.0], dtype=np.float32)
        # when / then
        for generate in (
            lambda: module.generate_f0_rows(
                ValidF0BatchFamily(), 1, DatasetType.TEST, 2, wavelengths, None, writer
            ),
            lambda: module.generate_f7_rows(
                ValidF7BatchFamily(), 1, DatasetType.TEST, 2, wavelengths, writer
            ),
        ):
            with (
                self.subTest(generate=generate),
                self.assertRaisesRegex(ValueError, "zip"),
            ):
                generate()

    def test_partial_batch_keeps_later_accepted_rows_and_their_parameters(self) -> None:
        # given
        wavelengths = np.array([3.0, 4.0], dtype=np.float32)
        split = DatasetType.TEST
        for family_id in (module.FamilyId.F0, module.FamilyId.F7):
            with self.subTest(family=family_id):
                writer = RecordingChunkWriter(max_chunk_size=2)
                writer.similarity_filter = Mock(spec=module.SpectrumSimilarityFilter)
                writer.similarity_filter.accept.side_effect = [
                    np.array([False, True]),
                    np.array([True]),
                ]
                if family_id == module.FamilyId.F0:
                    family = ValidF0BatchFamily()
                    module.generate_f0_rows(
                        family, 2, split, 12, wavelengths, None, writer
                    )
                    key = "ge_top_um"
                else:
                    family = ValidF7BatchFamily()
                    module.generate_f7_rows(family, 2, split, 12, wavelengths, writer)
                    key = "center"
                # then
                expected = [
                    family.sample_params(
                        module.build_unpaired_rng(12, split, family_id, index)
                    )[key]
                    for index in (1, 2)
                ]
                self.assertEqual(
                    [metadata[key] for _, metadata in writer.rows], expected
                )

    def test_conflict_with_either_pair_member_refills_both_variants(self) -> None:
        # given
        wavelengths = np.array([3.0, 4.0], dtype=np.float32)
        blocked, first, second = [
            np.tile(basis, (2, 1)) for basis in np.eye(3, dtype=np.float32)
        ]
        writer = RecordingChunkWriter()
        writer.similarity_filter = module.SpectrumSimilarityFilter(6, 0.05)
        writer.similarity_filter.accept(blocked[None, :, :])
        family = build_boxy_target_family_library()["F1"]

        # when
        with patch.object(
            family,
            "render",
            side_effect=[blocked, second, first, blocked, first, second],
        ):
            module.generate_boxy_family_rows(
                family,
                module.FamilyId.F1,
                2,
                0.5,
                DatasetType.TEST,
                9,
                wavelengths,
                module.PairIdGenerator(),
                writer,
            )

        # then
        np.testing.assert_array_equal([row for row, _ in writer.rows], [first, second])
        self.assertEqual([metadata["pair_id"] for _, metadata in writer.rows], [2, 2])

    def test_saturated_generators_name_the_family_split_and_exact_attempt_budget(
        self,
    ) -> None:
        # given
        wavelengths = np.linspace(3, 14, 111, dtype=np.float32)
        split = DatasetType.TEST
        writer = RecordingChunkWriter(max_chunk_size=2)
        writer.similarity_filter = module.SpectrumSimilarityFilter(333, 1)
        writer.similarity_filter.accept(np.full((1, 111, 3), 1 / 3, dtype=np.float32))
        family = build_boxy_target_family_library()["F1"]
        generators = [
            (
                "F0",
                lambda: module.generate_f0_rows(
                    ValidF0BatchFamily(), 2, split, 11, wavelengths, None, writer
                ),
                2,
                200,
            ),
            (
                "F7",
                lambda: module.generate_f7_rows(
                    ValidF7BatchFamily(), 2, split, 11, wavelengths, writer
                ),
                2,
                200,
            ),
            (
                "F6",
                lambda: module.generate_smooth_family_rows(
                    module.F6NarrowPeakFamily(),
                    module.FamilyId.F6,
                    2,
                    split,
                    11,
                    wavelengths,
                    writer,
                ),
                2,
                100,
            ),
            (
                "F1",
                lambda: module.generate_boxy_family_rows(
                    family,
                    module.FamilyId.F1,
                    2,
                    0.0,
                    split,
                    11,
                    wavelengths,
                    module.PairIdGenerator(),
                    writer,
                ),
                2,
                100,
            ),
            (
                "F1",
                lambda: module.generate_boxy_family_rows(
                    family,
                    module.FamilyId.F1,
                    4,
                    0.5,
                    split,
                    11,
                    wavelengths,
                    module.PairIdGenerator(),
                    writer,
                ),
                2,
                100,
            ),
        ]

        # when / then
        for name, generate, requested, attempted in generators:
            with (
                self.subTest(name=name, generate=generate),
                self.assertRaises(RuntimeError) as error,
            ):
                generate()
            self.assertEqual(
                str(error.exception),
                f"No {name} proposals accepted in 100 consecutive batches for TEST: requested {requested}, accepted 0, attempted {attempted}.",
            )
            self.assertEqual(writer.rows, [])

    def test_each_synthetic_family_replaces_rejected_proposals_and_preserves_pairs(
        self,
    ) -> None:
        # given
        writer = RecordingChunkWriter(max_chunk_size=1)
        similarity_filter = Mock(spec=module.SpectrumSimilarityFilter)
        writer.similarity_filter = similarity_filter
        similarity_filter.accept.side_effect = [np.array([False]), np.array([True])] * 2
        similarity_filter.accept_group.side_effect = [False, True] * 3
        wavelengths = np.linspace(3, 14, 111, dtype=np.float32)
        split = DatasetType.TEST

        # when
        module.generate_f0_rows(
            ValidF0BatchFamily(), 1, split, 11, wavelengths, None, writer
        )
        module.generate_f7_rows(ValidF7BatchFamily(), 1, split, 11, wavelengths, writer)
        module.generate_smooth_family_rows(
            module.F6NarrowPeakFamily(),
            module.FamilyId.F6,
            1,
            split,
            11,
            wavelengths,
            writer,
        )
        module.generate_boxy_family_rows(
            build_boxy_target_family_library()["F1"],
            module.FamilyId.F1,
            3,
            0.5,
            split,
            11,
            wavelengths,
            module.PairIdGenerator(),
            writer,
        )

        # then
        self.assertEqual(len(writer.rows), 6)
        self.assertEqual(similarity_filter.accept.call_count, 4)
        self.assertEqual(similarity_filter.accept_group.call_count, 6)
        self.assertEqual(
            [metadata["pair_id"] for _, metadata in writer.rows], [-1, -1, -1, -1, 1, 1]
        )

    def test_generate_f0_rows_batches_and_preserves_unclipped_parameters(self) -> None:
        # given
        family = ValidF0BatchFamily()
        writer = RecordingChunkWriter(max_chunk_size=2)
        wavelengths_um = np.array([3.0, 4.0, 5.0], dtype=np.float32)

        # when
        module.generate_f0_rows(
            f0_family=family,
            num_rows=3,
            dataset_type=DatasetType.TRAIN,
            seed=17,
            wavelengths_um=wavelengths_um,
            strict_thickness_max_um=None,
            chunk_writer=writer,
        )

        # then
        self.assertEqual(len(writer.rows), 3)
        self.assertEqual(family.last_variant, module.SMOOTH_VARIANT)
        self.assertIsNone(family.last_width)
        for target_rta, metadata in writer.rows:
            np.testing.assert_array_equal(
                target_rta,
                np.array(
                    [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                    dtype=np.float32,
                ),
            )
            self.assertGreater(float(metadata["ge_top_um"]), 0.2)
            self.assertLess(float(metadata["ge_top_um"]), 0.4)

    def test_generate_f0_rows_draw_parameters_from_the_unspawned_unpaired_stream(
        self,
    ) -> None:
        # given
        writer = RecordingChunkWriter()

        # when
        module.generate_f0_rows(
            f0_family=ValidF0BatchFamily(),
            num_rows=3,
            dataset_type=DatasetType.TRAIN,
            seed=17,
            wavelengths_um=np.array([3.0], dtype=np.float32),
            strict_thickness_max_um=None,
            chunk_writer=writer,
        )

        # then
        expected_values = [
            module.build_unpaired_rng(
                17, DatasetType.TRAIN, module.FamilyId.F0, index
            ).uniform(0.2, 0.4)
            for index in range(3)
        ]
        self.assertEqual(
            [metadata["ge_top_um"] for _, metadata in writer.rows], expected_values
        )

    def test_generate_f0_rows_rejects_mismatched_render_batch_size(self) -> None:
        # given
        writer = RecordingChunkWriter()

        # when & then
        with self.assertRaisesRegex(RuntimeError, "batch size mismatch"):
            module.generate_f0_rows(
                f0_family=MismatchedF0BatchFamily(),
                num_rows=1,
                dataset_type=DatasetType.TRAIN,
                seed=17,
                wavelengths_um=np.array([3.0], dtype=np.float32),
                strict_thickness_max_um=None,
                chunk_writer=writer,
            )

    def test_generate_smooth_family_rows_writes_unpaired_f6_metadata(self) -> None:
        # given
        family = module.F6NarrowPeakFamily()
        writer = RecordingChunkWriter(max_chunk_size=2)
        wavelengths_um = np.array([3.0, 8.0, 14.0], dtype=np.float32)

        # when
        module.generate_smooth_family_rows(
            family=family,
            family_id=module.FamilyId.F6,
            num_rows=2,
            dataset_type=DatasetType.TRAIN,
            seed=18,
            wavelengths_um=wavelengths_um,
            chunk_writer=writer,
        )

        # then
        self.assertEqual(len(writer.rows), 2)
        for target_rta, metadata in writer.rows:
            self.assertEqual(metadata["family_id"], module.FamilyId.F6.value)
            self.assertEqual(metadata["variant"], module.Variant.SMOOTH.value)
            self.assertEqual(metadata["pair_id"], -1)
            self.assertTrue(np.isnan(metadata["w"]))
            self.assertTrue(np.isfinite(metadata["center"]))
            np.testing.assert_array_equal(target_rta.sum(axis=1), np.ones(3))

    def test_generate_smooth_family_rows_draw_from_the_unspawned_unpaired_stream(
        self,
    ) -> None:
        # given
        family = module.F6NarrowPeakFamily()
        writer = RecordingChunkWriter()

        # when
        module.generate_smooth_family_rows(
            family=family,
            family_id=module.FamilyId.F6,
            num_rows=2,
            dataset_type=DatasetType.TRAIN,
            seed=18,
            wavelengths_um=np.array([3.0, 8.0, 14.0], dtype=np.float32),
            chunk_writer=writer,
        )

        # then
        expected_centers = [
            family.sample_params(
                module.build_unpaired_rng(
                    18, DatasetType.TRAIN, module.FamilyId.F6, index
                )
            )["center"]
            for index in range(2)
        ]
        self.assertEqual(
            [metadata["center"] for _, metadata in writer.rows], expected_centers
        )

    def test_generate_f7_rows_draw_parameters_from_the_unspawned_unpaired_stream(
        self,
    ) -> None:
        # given
        writer = RecordingChunkWriter()

        # when
        module.generate_f7_rows(
            f7_family=ValidF7BatchFamily(),
            num_rows=3,
            dataset_type=DatasetType.TRAIN,
            seed=19,
            wavelengths_um=np.array([3.0, 8.0, 14.0], dtype=np.float32),
            chunk_writer=writer,
        )

        # then
        expected_centers = [
            module.build_unpaired_rng(
                19, DatasetType.TRAIN, module.FamilyId.F7, index
            ).uniform(7.0, 9.0)
            for index in range(3)
        ]
        self.assertEqual(
            [metadata["center"] for _, metadata in writer.rows], expected_centers
        )

    def test_generate_f7_rows_batches_and_writes_reconstructive_metadata(self) -> None:
        # given
        family = ValidF7BatchFamily()
        writer = RecordingChunkWriter(max_chunk_size=2)
        wavelengths_um = np.array([3.0, 8.0, 14.0], dtype=np.float32)

        # when
        module.generate_f7_rows(
            f7_family=family,
            num_rows=3,
            dataset_type=DatasetType.TRAIN,
            seed=19,
            wavelengths_um=wavelengths_um,
            chunk_writer=writer,
        )

        # then
        self.assertEqual(family.batch_sizes, [2, 1])
        self.assertEqual(family.last_variant, module.SMOOTH_VARIANT)
        self.assertIsNone(family.last_width)
        self.assertEqual(len(writer.rows), 3)
        for target_rta, metadata in writer.rows:
            self.assertEqual(metadata["family_id"], module.FamilyId.F7.value)
            self.assertEqual(metadata["template_id"], 0.0)
            self.assertTrue(np.isfinite(metadata["center"]))
            self.assertEqual(metadata["layer_2_um"], 0.2)
            expected_reflectance = np.float32((metadata["center"] - 7.0) / 2.0)
            expected_target_rta = np.empty((3, 3), dtype=np.float32)
            expected_target_rta[:, 0] = expected_reflectance
            expected_target_rta[:, 1] = np.float32(0.0)
            expected_target_rta[:, 2] = np.float32(1.0) - expected_reflectance
            np.testing.assert_array_equal(target_rta, expected_target_rta)

    def test_generate_f7_rows_rejects_mismatched_render_batch_size(self) -> None:
        # given
        writer = RecordingChunkWriter()

        # when & then
        with self.assertRaisesRegex(RuntimeError, "batch size mismatch"):
            module.generate_f7_rows(
                f7_family=MismatchedF7BatchFamily(),
                num_rows=1,
                dataset_type=DatasetType.TRAIN,
                seed=19,
                wavelengths_um=np.array([3.0], dtype=np.float32),
                chunk_writer=writer,
            )

    def test_generate_boxy_rows_pairs_hard_and_smooth_rows_for_odd_count(self) -> None:
        # given
        family = build_boxy_target_family_library()["F1"]
        writer = RecordingChunkWriter()

        # when
        module.generate_boxy_family_rows(
            family=family,
            family_id=module.FamilyId.F1,
            num_rows=3,
            hard_edge_fraction=0.5,
            dataset_type=DatasetType.TRAIN,
            seed=1,
            wavelengths_um=np.array([3.0, 4.0, 5.0], dtype=np.float32),
            pair_id_generator=module.PairIdGenerator(),
            chunk_writer=writer,
        )

        # then
        self.assertEqual(len(writer.rows), 3)
        variants = [int(metadata["variant"]) for _, metadata in writer.rows]
        pair_ids = [int(metadata["pair_id"]) for _, metadata in writer.rows]
        self.assertEqual(
            variants,
            [
                int(module.Variant.SMOOTH),
                int(module.Variant.HARD),
                int(module.Variant.SMOOTH),
            ],
        )
        self.assertEqual(pair_ids, [-1, 0, 0])
        np.testing.assert_array_equal(writer.rows[1][0].sum(axis=1), np.ones(3))
        np.testing.assert_array_equal(writer.rows[2][0].sum(axis=1), np.ones(3))

    def test_generate_boxy_rows_below_half_hard_fraction_writes_unique_targets(
        self,
    ) -> None:
        # given
        family = build_boxy_target_family_library()["F1"]
        writer = RecordingChunkWriter()
        wavelengths_um = np.linspace(3.0, 14.0, 111, dtype=np.float32)

        # when
        module.generate_boxy_family_rows(
            family=family,
            family_id=module.FamilyId.F1,
            num_rows=8,
            hard_edge_fraction=0.25,
            dataset_type=DatasetType.TRAIN,
            seed=123,
            wavelengths_um=wavelengths_um,
            pair_id_generator=module.PairIdGenerator(),
            chunk_writer=writer,
        )

        # then
        pair_ids = [int(metadata["pair_id"]) for _, metadata in writer.rows]
        self.assertEqual(pair_ids, [-1, -1, -1, -1, 0, 0, 1, 1])
        unique_targets = {target_rta.tobytes() for target_rta, _ in writer.rows}
        self.assertEqual(len(unique_targets), 8)
        unpaired_absorptances = [
            float(metadata["A_35"]) for _, metadata in writer.rows[:2]
        ]
        paired_smooth_absorptances = [
            float(writer.rows[5][1]["A_35"]),
            float(writer.rows[7][1]["A_35"]),
        ]
        self.assertTrue(np.all(np.isfinite(unpaired_absorptances)))
        self.assertTrue(np.all(np.isfinite(paired_smooth_absorptances)))
        self.assertNotEqual(unpaired_absorptances[0], paired_smooth_absorptances[0])
        self.assertNotEqual(unpaired_absorptances[1], paired_smooth_absorptances[1])

    def test_generate_boxy_rows_at_half_hard_fraction_with_even_count_only_pairs_rows(
        self,
    ) -> None:
        # given
        family = build_boxy_target_family_library()["F1"]
        writer = RecordingChunkWriter()

        # when
        with patch.object(
            module, "build_boxy_unpaired_rng", wraps=module.build_boxy_unpaired_rng
        ) as boxy_unpaired_rng_mock:
            module.generate_boxy_family_rows(
                family=family,
                family_id=module.FamilyId.F1,
                num_rows=4,
                hard_edge_fraction=0.5,
                dataset_type=DatasetType.TRAIN,
                seed=123,
                wavelengths_um=np.array([3.0, 4.0, 5.0], dtype=np.float32),
                pair_id_generator=module.PairIdGenerator(),
                chunk_writer=writer,
            )

        # then
        pair_ids = [int(metadata["pair_id"]) for _, metadata in writer.rows]
        self.assertEqual(pair_ids, [0, 0, 1, 1])
        boxy_unpaired_rng_mock.assert_not_called()

    def test_add_paired_rows_scopes_pair_identifier_to_split_and_family(self) -> None:
        # given
        family = build_boxy_target_family_library()["F1"]
        pair_id_generator = Mock()
        pair_id_generator.next.return_value = 4
        writer = RecordingChunkWriter()

        # when
        module.add_paired_rows(
            family=family,
            family_id=module.FamilyId.F1,
            num_pairs=1,
            dataset_type=DatasetType.VALIDATION,
            seed=1,
            wavelengths_um=np.array([3.0, 4.0, 5.0], dtype=np.float32),
            pair_id_generator=pair_id_generator,
            params_sampler=family.sample_params,
            edge_width_sampler=family.sample_edge_width_um,
            chunk_writer=writer,
        )

        # then
        pair_id_generator.next.assert_called_once_with(
            dataset_type=DatasetType.VALIDATION,
            family_id=module.FamilyId.F1,
        )
        self.assertEqual([row[1]["pair_id"] for row in writer.rows], [4, 4])

    def test_add_retention_rows_rejects_split_mismatch(self) -> None:
        # given
        retention_result = RetentionSamplingResult(
            target_rta=np.array([[[0.7, 0.0, 0.3]]], dtype=np.float32),
            metadata={
                "retention_source_dataset_type": np.array(
                    [DatasetType.VALIDATION.value], dtype=np.int8
                ),
                "retention_source_index": np.array([1], dtype=np.int64),
            },
        )

        # when & then
        with self.assertRaisesRegex(ValueError, "split mismatch"):
            module.add_retention_rows(
                retention_result=retention_result,
                dataset_type=DatasetType.TRAIN,
                wavelengths_um=np.array([3.0], dtype=np.float32),
                chunk_writer=RecordingChunkWriter(),
            )

    def test_clip_f0_params_clips_known_present_values_only(self) -> None:
        # given
        params: Dict[str, Any] = {
            "ge_top_um": 0.8,
            "ag_ultrathin_um": 0.7,
            "ge_mid_um": 0.9,
            "ag_back_um": 0.6,
            "unrelated": "unchanged",
        }

        # when
        clipped = module.clip_f0_params(params, strict_thickness_max_um=0.5)

        # then
        self.assertEqual(
            clipped,
            {
                "ge_top_um": 0.5,
                "ag_ultrathin_um": 0.5,
                "ge_mid_um": 0.5,
                "ag_back_um": 0.5,
                "unrelated": "unchanged",
            },
        )
        self.assertEqual(params["ge_top_um"], 0.8)

    def test_clip_f0_params_ignores_known_values_that_are_absent(self) -> None:
        # given
        params: Dict[str, Any] = {"ge_top_um": 0.8}

        # when
        clipped = module.clip_f0_params(params, strict_thickness_max_um=0.5)

        # then
        self.assertEqual(clipped, {"ge_top_um": 0.5})

    def test_hard_row_count_is_rounded_and_bounded_by_pair_capacity(self) -> None:
        # given
        cases = [
            ((5, 0.2), 1),
            ((3, 0.5), 1),
            ((2, 1.0), 1),
            ((4, -0.5), 0),
        ]

        # when & then
        for arguments, expected in cases:
            with self.subTest(arguments=arguments):
                self.assertEqual(module.compute_num_hard_rows(*arguments), expected)

    def test_f0_batch_size_validates_and_clamps_chunk_size(self) -> None:
        # given
        invalid_size = 0

        # when & then
        with self.assertRaisesRegex(ValueError, "must be >= 1"):
            module.resolve_f0_batch_size(invalid_size)
        self.assertEqual(module.resolve_f0_batch_size(1), 1)
        self.assertEqual(module.resolve_f0_batch_size(7), 7)
        self.assertEqual(
            module.resolve_f0_batch_size(module.MAX_F0_BATCH_SIZE + 1),
            module.MAX_F0_BATCH_SIZE,
        )

    def test_f7_batch_size_validates_and_clamps_chunk_size(self) -> None:
        # given
        invalid_size = 0

        # when & then
        with self.assertRaisesRegex(ValueError, "must be >= 1"):
            module.resolve_f7_batch_size(invalid_size)
        self.assertEqual(module.resolve_f7_batch_size(1), 1)
        self.assertEqual(module.resolve_f7_batch_size(7), 7)
        self.assertEqual(
            module.resolve_f7_batch_size(module.MAX_F7_BATCH_SIZE + 1),
            module.MAX_F7_BATCH_SIZE,
        )


class TestRandomAndMetadataHelpers(unittest.TestCase):
    def test_random_generators_are_deterministic_for_their_seed_coordinates(
        self,
    ) -> None:
        # given
        unpaired_arguments = (7, DatasetType.TRAIN, module.FamilyId.F3, 2)
        pair_arguments = (7, DatasetType.TRAIN, module.FamilyId.F3, 2)

        # when
        unpaired_a = module.build_unpaired_rng(*unpaired_arguments).random(3)
        unpaired_b = module.build_unpaired_rng(*unpaired_arguments).random(3)
        paired = module.build_pair_rng(*pair_arguments).random(3)
        train_seed = module.derive_split_seed(7, DatasetType.TRAIN, 97)
        validation_seed = module.derive_split_seed(7, DatasetType.VALIDATION, 97)

        # then
        expected_random_values = np.array(
            [0.74625284, 0.79260446, 0.65696159], dtype=np.float64
        )
        np.testing.assert_allclose(unpaired_a, expected_random_values, atol=1e-8)
        np.testing.assert_array_equal(unpaired_a, unpaired_b)
        np.testing.assert_allclose(paired, expected_random_values, atol=1e-8)
        self.assertEqual(train_seed, 4024786686)
        self.assertEqual(validation_seed, 646826181)
        self.assertNotEqual(train_seed, validation_seed)

    def test_boxy_unpaired_generator_is_deterministic_and_differs_from_pair_generator(
        self,
    ) -> None:
        # given
        coordinates = (7, DatasetType.TRAIN, module.FamilyId.F3, 2)

        # when
        boxy_unpaired_a = module.build_boxy_unpaired_rng(*coordinates).random(3)
        boxy_unpaired_b = module.build_boxy_unpaired_rng(*coordinates).random(3)
        paired = module.build_pair_rng(*coordinates).random(3)

        # then
        expected_boxy_unpaired_values = np.array(
            [0.74594568, 0.88491672, 0.8919655], dtype=np.float64
        )
        np.testing.assert_allclose(
            boxy_unpaired_a, expected_boxy_unpaired_values, atol=1e-8
        )
        np.testing.assert_array_equal(boxy_unpaired_a, boxy_unpaired_b)
        self.assertFalse(np.any(boxy_unpaired_a == paired))

    def test_synthetic_metadata_populates_params_width_and_nan_defaults(self) -> None:
        # given
        params = {"A_hi": 0.9, "lambda1": 8.0, "ignored": 3.0}

        # when
        metadata = module.build_synthetic_metadata_row(
            family_id=module.FamilyId.F2,
            variant=module.Variant.SMOOTH,
            pair_id=4,
            params=params,
            edge_width_um=0.1,
        )

        # then
        self.assertEqual(metadata["origin"], int(module.Origin.SYNTHETIC))
        self.assertEqual(metadata["family_id"], int(module.FamilyId.F2))
        self.assertEqual(metadata["variant"], int(module.Variant.SMOOTH))
        self.assertEqual(metadata["pair_id"], 4)
        self.assertEqual(metadata["A_hi"], 0.9)
        self.assertEqual(metadata["lambda1"], 8.0)
        self.assertEqual(metadata["w"], 0.1)
        self.assertTrue(np.isnan(metadata["A_lo"]))
        self.assertNotIn("ignored", metadata)

    def test_retention_metadata_uses_none_family_and_source_identity(self) -> None:
        # given
        source_split = DatasetType.VALIDATION.value
        source_index = 12

        # when
        metadata = module.build_retention_metadata_row(source_split, source_index)

        # then
        self.assertEqual(metadata["origin"], int(module.Origin.RETENTION))
        self.assertEqual(metadata["family_id"], int(module.FamilyId.NONE))
        self.assertEqual(metadata["variant"], int(module.Variant.SMOOTH))
        self.assertEqual(metadata["pair_id"], module.PAIR_ID_NONE)
        self.assertEqual(metadata["retention_source_dataset_type"], source_split)
        self.assertEqual(metadata["retention_source_index"], source_index)

    def test_base_metadata_rejects_missing_required_column(self) -> None:
        # given
        required_columns = module.REQUIRED_METADATA_COLUMNS + ("missing",)

        # when & then
        with patch.object(module, "REQUIRED_METADATA_COLUMNS", required_columns):
            with self.assertRaisesRegex(RuntimeError, "Missing required metadata"):
                module.build_base_metadata_row(
                    origin=module.Origin.SYNTHETIC,
                    family_id=module.FamilyId.F1,
                    variant=module.Variant.SMOOTH,
                    pair_id=-1,
                    retention_source_dataset_type=-1,
                    retention_source_index=-1,
                )

    def test_generated_target_validation_rejects_wrong_shape(self) -> None:
        # given
        target_rta = np.zeros((3, 2), dtype=np.float32)

        # when & then
        with self.assertRaisesRegex(ValueError, "invalid shape"):
            module.validate_generated_target(target_rta, expected_wavelength_points=3)


class TestProvenanceAndOutputValidation(unittest.TestCase):
    def make_config(self) -> TargetDatasetGenerationConfig:
        zero_split = make_zero_split_counts()
        return TargetDatasetGenerationConfig(
            refractive_indices_dir="/tmp/indices",
            output_dataset_path="/tmp/targets.hdf5",
            family_counts=TargetFamilyCounts(zero_split, zero_split),
            standalone_dataset_metadata=StandaloneDatasetMetadata(3.0, 14.0, 11),
            max_chunk_size=9,
            seed=23,
            hard_edge_fraction=0.25,
            strict_thickness_max_um=None,
            tmm_device="cpu",
        )

    def test_generator_payload_records_exact_counts_and_has_no_canary_section(
        self,
    ) -> None:
        # given
        config = self.make_config()

        # when
        payload = module.build_generator_config_payload(
            config=config,
            family_counts=config.family_counts,
        )

        # then
        self.assertEqual(payload["seed"], 23)
        self.assertEqual(
            payload["split_sizes"], {"TRAIN": 0, "VALIDATION": 0, "TEST": 0}
        )
        self.assertEqual(
            payload["per_family_allocations"], config.family_counts.to_dict()
        )
        self.assertEqual(payload["metadata_mode"], "standalone")
        self.assertEqual(payload["hard_edge_fraction"], 0.25)
        self.assertIsNone(payload["strict_thickness_max_um"])
        self.assertEqual(payload["tmm_device"], "cpu")
        self.assertEqual(payload["max_chunk_size"], 9)
        self.assertNotIn("validation_canaries", payload["parameter_bounds"])
        self.assertEqual(
            set(payload["parameter_bounds"]),
            {
                "edge_width_um",
                "F0",
                "F1",
                "F2",
                "F3",
                "F4a",
                "F4b",
                "F5",
                "F6",
                "F7",
            },
        )

    def test_generator_payload_records_cpu_when_auto_has_no_cuda(self) -> None:
        # given
        config = replace(self.make_config(), tmm_device="auto")

        # when
        with patch(
            "multilayerai.targets.generation_configuration.torch.cuda.is_available",
            return_value=False,
        ) as is_available:
            payload = module.build_generator_config_payload(
                config=config,
                family_counts=config.family_counts,
            )

        # then
        self.assertEqual(payload["tmm_device"], "cpu")
        is_available.assert_called_once_with()

    def test_generator_payload_records_a_configured_thickness_cap(self) -> None:
        # given
        config = replace(self.make_config(), strict_thickness_max_um=0.6)

        # when
        payload = module.build_generator_config_payload(
            config=config,
            family_counts=config.family_counts,
        )

        # then
        self.assertEqual(payload["strict_thickness_max_um"], 0.6)

    def test_generator_payload_records_resolved_parameter_bound_overrides(
        self,
    ) -> None:
        # given
        parameter_bounds = TargetParameterBounds.from_dict(
            {
                "F0": {"ge_top_um": {"min": 0.2}},
                "F2": {
                    "lambda1": {"value": 7.5},
                    "lambda2": {"choices": [9.0, 11.0, 13.0]},
                },
                "F4a": {"band_width": {"min": 3.0, "max": 6.0}},
            }
        )
        config = replace(self.make_config(), family_parameter_bounds=parameter_bounds)

        # when
        payload = module.build_generator_config_payload(
            config=config,
            family_counts=config.family_counts,
        )
        direct_parameter_payload = module.build_parameter_bounds_payload(
            parameter_bounds=parameter_bounds
        )

        # then
        self.assertEqual(
            payload["parameter_bounds"]["F4a"]["band_width"],
            {"min": 3.0, "max": 6.0},
        )
        self.assertEqual(
            payload["parameter_bounds"]["F4a"]["A_base"],
            {"min": 0.6, "max": 0.95},
        )
        self.assertEqual(
            payload["parameter_bounds"]["F0"]["ge_top_um"],
            {
                "distribution": "normal_clipped",
                "mean": 0.343,
                "std": 0.05,
                "min": 0.2,
                "max": 0.8,
            },
        )
        self.assertEqual(
            payload["parameter_bounds"]["F2"]["lambda1"],
            {"value": 7.5},
        )
        self.assertEqual(
            payload["parameter_bounds"]["F2"]["lambda2"],
            {"choices": [9.0, 11.0, 13.0]},
        )
        self.assertEqual(
            direct_parameter_payload["F2"],
            payload["parameter_bounds"]["F2"],
        )
        self.assertEqual(payload["parameter_bounds"]["F3"]["lambda2"], {"max": 13.8})

    def test_parameter_bounds_payload_preserves_complete_default_metadata(self) -> None:
        # given
        expected_payload = TargetParameterBounds().to_dict()
        expected_payload["F0"] = {
            "ge_top_um": {
                "distribution": "normal_clipped",
                "mean": 0.343,
                "std": 0.05,
                "min": 0.15,
                "max": 0.80,
            },
            "ag_ultrathin_um": {
                "distribution": "normal_clipped",
                "mean": 0.010,
                "std": 0.003,
                "min": 0.003,
                "max": 0.030,
            },
            "ge_mid_um": {
                "distribution": "normal_clipped",
                "mean": 0.610,
                "std": 0.08,
                "min": 0.20,
                "max": 1.00,
            },
            "ag_back_um": {
                "distribution": "normal_clipped",
                "mean": 0.040,
                "std": 0.010,
                "min": 0.015,
                "max": 0.150,
            },
        }
        expected_payload["F3"]["lambda2"] = {"max": 13.8}
        expected_payload["F4a"]["lambda2"] = {"max": 13.8}
        expected_payload["F4b"]["lambda2_a"] = {"max": 13.8}
        expected_payload["F4b"]["lambda2_b"] = {"max": 13.8}
        expected_payload["F5"]["lambda2"] = {"max": 13.8}
        expected_payload["F5"]["submode_probability"] = 0.25
        expected_payload["F5"]["corner_snap_probability"] = 0.25
        expected_payload["F6"]["corner_snap_probability"] = 0.25

        # when
        payload = module.build_parameter_bounds_payload()

        # then
        self.assertEqual(payload, expected_payload)

    def test_validate_output_counts_reports_each_possible_mismatch(self) -> None:
        # given
        cases = [
            ((1, 1, 2), (2, 1), "TRAIN"),
            ((1, 1, 2), (1, 2), "VALIDATION"),
            ((1, 1, 3), (1, 1), "total"),
        ]

        # when & then
        for observed, expected, expected_message in cases:
            with self.subTest(observed=observed, expected=expected):
                with tempfile.TemporaryDirectory() as temporary_directory:
                    dataset_path = os.path.join(temporary_directory, "counts.hdf5")
                    with h5py.File(dataset_path, "w") as writer:
                        train_rows, validation_rows, total_rows = observed
                        writer.attrs["num_rows"] = total_rows
                        writer.create_group(DatasetType.TRAIN.name).attrs[
                            "num_rows"
                        ] = train_rows
                        writer.create_group(DatasetType.VALIDATION.name).attrs[
                            "num_rows"
                        ] = validation_rows
                        with self.assertRaisesRegex(ValueError, expected_message):
                            module.validate_output_counts(
                                writer,
                                {
                                    DatasetType.TRAIN: expected[0],
                                    DatasetType.VALIDATION: expected[1],
                                },
                            )


if __name__ == "__main__":
    unittest.main()

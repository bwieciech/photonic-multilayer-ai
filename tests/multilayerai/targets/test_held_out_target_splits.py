import json
import os
import tempfile
import unittest
from dataclasses import replace
from typing import Any, Dict, List
from unittest.mock import patch

import h5py
import numpy as np

from multilayerai.dataset.dataset_type import DatasetType
from multilayerai.scripts import generate_target_dataset as module
from multilayerai.targets.center_wavelength_holdout import (
    CENTER_WAVELENGTH_UM_BY_FAMILY,
    CenterWavelengthHoldout,
)
from multilayerai.targets.generation_configuration import (
    SplitFamilyCounts,
    StandaloneDatasetMetadata,
    TargetDatasetGenerationConfig,
    TargetFamilyCounts,
)
from multilayerai.targets.metadata_schema import FamilyId, Variant
from multilayerai.targets.target_families import F6NarrowPeakFamily
from tests.multilayerai.targets.test_target_dataset_generation_helpers import (
    RecordingChunkWriter,
    ValidF7BatchFamily,
)

SEED = 29


def build_counts(**rows_by_family: int) -> SplitFamilyCounts:
    return replace(SplitFamilyCounts(0, 0, 0, 0, 0, 0, 0), **rows_by_family)


def read_metadata(reader: h5py.File, split: DatasetType) -> List[Dict[str, Any]]:
    chunks = reader[f"{split.name}/num_layers=None"]
    rows = []
    for chunk_index in range(len(chunks)):
        metadata = chunks[f"chunk_idx={chunk_index}/metadata"]
        columns = {name: metadata[name][:] for name in metadata}
        rows.extend(
            {name: values[row].item() for name, values in columns.items()}
            for row in range(len(columns["family_id"]))
        )
    return rows


def center_wavelength_um(row: Dict[str, Any]) -> float:
    return CENTER_WAVELENGTH_UM_BY_FAMILY[FamilyId(row["family_id"])](row)


class TestHeldOutTargetSplits(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.output = os.path.join(self.directory.name, "targets.hdf5")
        self.holdout = CenterWavelengthHoldout(
            0.25, ((8.0, 8.5),), ((5.5, 6.0), (10.0, 10.5))
        )

    def build_config(
        self, family_counts: TargetFamilyCounts, holdout: CenterWavelengthHoldout
    ) -> TargetDatasetGenerationConfig:
        return TargetDatasetGenerationConfig(
            self.directory.name,
            self.output,
            family_counts,
            standalone_dataset_metadata=StandaloneDatasetMetadata(3, 14, 111),
            seed=SEED,
            hard_edge_fraction=0.25,
            max_chunk_size=16,
            center_wavelength_holdout=holdout,
        )

    def test_every_synthetic_row_is_centered_in_the_region_of_its_own_split(
        self,
    ) -> None:
        # given
        counts = {
            DatasetType.TRAIN: build_counts(
                f3_rows=8, f4a_rows=8, f4b_rows=8, f5_rows=8, f6_rows=5
            ),
            DatasetType.VALIDATION: build_counts(
                f3_rows=4, f4a_rows=4, f4b_rows=4, f5_rows=4, f6_rows=3
            ),
            DatasetType.TEST: build_counts(
                f3_rows=8, f4a_rows=4, f4b_rows=8, f5_rows=4, f6_rows=6
            ),
        }
        config = self.build_config(TargetFamilyCounts(*counts.values()), self.holdout)

        # when
        module.generate_target_dataset(config)

        # then
        with h5py.File(self.output) as reader:
            settings = json.loads(reader.attrs["generator_config_json"])
            rows_by_split = {split: read_metadata(reader, split) for split in counts}
        self.assertEqual(
            settings["center_wavelength_holdout"],
            {
                "guard_um": 0.25,
                "windows_um": {
                    "VALIDATION": [[8.0, 8.5]],
                    "TEST": [[5.5, 6.0], [10.0, 10.5]],
                },
            },
        )
        for split, rows in rows_by_split.items():
            rows_by_family = {
                family.name: sum(row["family_id"] == family.value for row in rows)
                for family in CENTER_WAVELENGTH_UM_BY_FAMILY
            }
            expected = counts[split]
            self.assertEqual(
                rows_by_family,
                {
                    "F3": expected.f3_rows,
                    "F4A": expected.f4a_rows,
                    "F4B": expected.f4b_rows,
                    "F5": expected.f5_rows,
                    "F6": expected.f6_rows,
                    "F7": 0,
                },
            )
            for row in rows:
                admitting_splits = [
                    candidate
                    for candidate in DatasetType
                    if self.holdout.admits(candidate, center_wavelength_um(row))
                ]
                self.assertEqual(admitting_splits, [split], row)

    def test_hard_and_smooth_members_of_a_pair_stay_together_in_one_split(self) -> None:
        # given
        counts = build_counts(f3_rows=8, f4b_rows=8)
        config = self.build_config(
            TargetFamilyCounts(counts, counts, counts), self.holdout
        )

        # when
        module.generate_target_dataset(config)

        # then
        with h5py.File(self.output) as reader:
            rows_by_split = {
                split: read_metadata(reader, split) for split in DatasetType
            }
        for split, rows in rows_by_split.items():
            for family in (FamilyId.F3, FamilyId.F4B):
                paired = [
                    row
                    for row in rows
                    if row["family_id"] == family.value and row["pair_id"] != -1
                ]
                unpaired = [
                    row
                    for row in rows
                    if row["family_id"] == family.value and row["pair_id"] == -1
                ]
                members = {}
                for row in paired:
                    members.setdefault(row["pair_id"], []).append(row)
                with self.subTest(split=split, family=family):
                    self.assertEqual(len(unpaired), 4)
                    self.assertEqual(len(members), 2)
                    for hard, smooth in members.values():
                        self.assertEqual(hard["variant"], Variant.HARD.value)
                        self.assertEqual(smooth["variant"], Variant.SMOOTH.value)
                        self.assertEqual(
                            center_wavelength_um(hard), center_wavelength_um(smooth)
                        )

    def test_holdout_keeps_the_rows_of_centerless_families_in_their_only_split(
        self,
    ) -> None:
        # given
        config = self.build_config(
            TargetFamilyCounts(
                build_counts(f1_rows=4, f6_rows=2),
                build_counts(f6_rows=2),
                build_counts(f2_rows=4, f6_rows=2),
            ),
            self.holdout,
        )

        # when
        module.generate_target_dataset(config)

        # then
        with h5py.File(self.output) as reader:
            families_by_split = {
                split.name: sorted(
                    row["family_id"] for row in read_metadata(reader, split)
                )
                for split in DatasetType
            }
        self.assertEqual(
            families_by_split,
            {
                "TRAIN": [FamilyId.F1.value] * 4 + [FamilyId.F6.value] * 2,
                "VALIDATION": [FamilyId.F6.value] * 2,
                "TEST": [FamilyId.F2.value] * 4 + [FamilyId.F6.value] * 2,
            },
        )

    def test_unreachable_region_fails_before_anything_is_written(self) -> None:
        # given
        peaks = build_counts(f6_rows=2)
        below_every_peak = CenterWavelengthHoldout(0.25, ((1.0, 1.5),), ((2.0, 2.5),))
        covering_every_peak = CenterWavelengthHoldout(0.25, (), ((0.0, 20.0),))
        cases = (
            (
                below_every_peak,
                TargetFamilyCounts(peaks, peaks, peaks),
                "TEST', 'VALIDATION",
            ),
            (
                below_every_peak,
                TargetFamilyCounts(peaks, build_counts(), peaks),
                "TEST",
            ),
            (
                covering_every_peak,
                TargetFamilyCounts(peaks, build_counts(), peaks),
                "TRAIN",
            ),
        )

        # when / then
        for holdout, family_counts, unreachable in cases:
            with (
                self.subTest(unreachable=unreachable),
                self.assertRaises(ValueError) as error,
            ):
                module.generate_target_dataset(
                    replace(
                        self.build_config(family_counts, holdout),
                        max_consecutive_rejected_batches=5,
                    )
                )
            self.assertEqual(
                str(error.exception),
                f"center_wavelength_holdout leaves no F6 targets for ['{unreachable}']: "
                "none of 10000 sampled center wavelengths fell in the region of those "
                "splits.",
            )
            self.assertFalse(os.path.exists(self.output))

    def test_unreachable_region_is_accepted_when_no_rows_are_requested_from_it(
        self,
    ) -> None:
        # given
        below_every_peak = CenterWavelengthHoldout(0.25, ((1.0, 1.5),), ((2.0, 2.5),))
        config = self.build_config(
            TargetFamilyCounts(build_counts(f6_rows=3), build_counts(), build_counts()),
            below_every_peak,
        )

        # when
        module.generate_target_dataset(config)

        # then
        with h5py.File(self.output) as reader:
            self.assertEqual(len(read_metadata(reader, DatasetType.TRAIN)), 3)

    def test_reachability_probes_only_requested_families_that_have_a_center(
        self,
    ) -> None:
        # given
        config = self.build_config(
            TargetFamilyCounts(
                build_counts(f1_rows=2, f3_rows=1, f6_rows=2),
                build_counts(f6_rows=1),
                build_counts(),
            ),
            self.holdout,
        )
        families = [
            ("F1", FamilyId.F1, object()),
            ("F3", FamilyId.F3, F6NarrowPeakFamily()),
            ("F5", FamilyId.F5, None),
            ("F6", FamilyId.F6, F6NarrowPeakFamily()),
            ("F7", FamilyId.F7, None),
        ]
        probes = []

        def record_probe(family_id, sample_params, rng):
            probes.append((family_id, sample_params, rng.bit_generator.state))
            return {DatasetType.TRAIN, DatasetType.VALIDATION}

        # when
        with patch.object(
            CenterWavelengthHoldout, "reachable_splits", side_effect=record_probe
        ):
            module.require_reachable_holdout_regions(config, families)

        # then
        self.assertEqual([probe[0] for probe in probes], [FamilyId.F3, FamilyId.F6])
        self.assertEqual(
            [probe[1] for probe in probes],
            [families[1][2].sample_params, families[3][2].sample_params],
        )
        self.assertEqual(
            [probe[2] for probe in probes],
            [
                np.random.default_rng([SEED, family.value]).bit_generator.state
                for family in (FamilyId.F3, FamilyId.F6)
            ],
        )

    def test_reachability_is_not_probed_without_a_holdout(self) -> None:
        # given
        counts = build_counts(f6_rows=2)
        config = self.build_config(TargetFamilyCounts(counts, counts, counts), None)

        # when / then
        module.require_reachable_holdout_regions(
            config, [("F6", FamilyId.F6, object())]
        )

    def test_rendered_motif_batches_render_only_admitted_parameters(self) -> None:
        # given
        family = ValidF7BatchFamily()
        writer = RecordingChunkWriter(max_chunk_size=2)
        writer.center_wavelength_holdout = CenterWavelengthHoldout(
            0.25, (), ((8.0, 8.5),)
        )
        wavelengths_um = np.array([3.0, 8.0, 14.0], dtype=np.float32)
        proposed_centers = [
            ValidF7BatchFamily().sample_params(
                module.build_unpaired_rng(SEED, DatasetType.TEST, FamilyId.F7, index)
            )["center"]
            for index in range(64)
        ]
        expected_centers = [
            center for center in proposed_centers if 8.0 <= center < 8.5
        ][:5]

        # when
        module.generate_f7_rows(
            family, 5, DatasetType.TEST, SEED, wavelengths_um, writer
        )

        # then
        self.assertEqual(
            [metadata["center"] for _, metadata in writer.rows], expected_centers
        )
        self.assertEqual(sum(family.batch_sizes), 5)
        self.assertNotIn(0, family.batch_sizes)
        self.assertFalse(
            8.0 <= proposed_centers[0] < 8.5 or 8.0 <= proposed_centers[1] < 8.5
        )

    def test_holdout_rejections_count_toward_the_consecutive_rejection_limit(
        self,
    ) -> None:
        # given
        writer = RecordingChunkWriter()
        writer.center_wavelength_holdout = CenterWavelengthHoldout(
            0.25, (), ((2.0, 2.5),)
        )
        wavelengths_um = np.linspace(3, 14, 111, dtype=np.float32)

        # when / then
        with self.assertRaises(RuntimeError) as error:
            module.generate_smooth_family_rows(
                F6NarrowPeakFamily(),
                FamilyId.F6,
                2,
                DatasetType.TEST,
                SEED,
                wavelengths_um,
                writer,
            )
        self.assertEqual(
            str(error.exception),
            "No F6 proposals accepted in 100 consecutive batches for TEST: "
            "requested 2, accepted 0, attempted 100.",
        )
        self.assertEqual(writer.rows, [])

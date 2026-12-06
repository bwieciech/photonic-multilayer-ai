import json
import os
import tempfile
import unittest
from dataclasses import replace

from multilayerai.targets.center_wavelength_holdout import CenterWavelengthHoldout
from multilayerai.targets.generation_configuration import (
    SplitFamilyCounts,
    StandaloneDatasetMetadata,
    TargetDatasetGenerationConfig,
    TargetFamilyCounts,
)

REPOSITORY_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)


def build_counts(**rows_by_family: int) -> SplitFamilyCounts:
    return replace(SplitFamilyCounts(0, 0, 0, 0, 0, 0, 0), **rows_by_family)


class TestCenterWavelengthHoldoutConfiguration(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        for alias in ("Ge", "Ag", "Si"):
            with open(os.path.join(self.directory.name, f"{alias}_fixture.csv"), "w"):
                pass
        self.holdout = CenterWavelengthHoldout(
            0.25, ((8.0, 8.5),), ((5.5, 6.0), (10.0, 10.5))
        )
        self.settings = {
            "refractive_indices_dir": self.directory.name,
            "output_dataset_path": os.path.join(self.directory.name, "targets.hdf5"),
            "standalone_dataset_metadata": {
                "wavelength_um_lo": 3,
                "wavelength_um_hi": 14,
                "wavelength_points": 111,
            },
            "family_counts": TargetFamilyCounts(
                build_counts(f3_rows=2),
                build_counts(f3_rows=2),
                build_counts(f3_rows=2),
            ).to_dict(),
        }

    def build_config(self, family_counts: TargetFamilyCounts, holdout):
        return TargetDatasetGenerationConfig(
            self.directory.name,
            self.settings["output_dataset_path"],
            family_counts,
            standalone_dataset_metadata=StandaloneDatasetMetadata(3, 14, 111),
            center_wavelength_holdout=holdout,
        )

    def test_holdout_defaults_to_disabled_and_json_can_set_or_disable_it(self) -> None:
        # given
        raw_holdout = self.holdout.to_dict()

        # when
        holdouts = [
            TargetDatasetGenerationConfig.from_dict(
                dict(self.settings, **overrides)
            ).center_wavelength_holdout
            for overrides in (
                {},
                {"center_wavelength_holdout": raw_holdout},
                {"center_wavelength_holdout": None},
            )
        ]

        # then
        self.assertEqual(holdouts, [None, self.holdout, None])

    def test_from_dict_rejects_an_invalid_holdout(self) -> None:
        # given
        negative_guard = dict(self.holdout.to_dict(), guard_um=-0.25)
        missing_windows = {"guard_um": 0.25}

        # when / then
        with self.assertRaisesRegex(ValueError, "guard_um must be a non-negative"):
            TargetDatasetGenerationConfig.from_dict(
                dict(self.settings, center_wavelength_holdout=negative_guard)
            )
        with self.assertRaisesRegex(ValueError, "keys guard_um and windows_um"):
            TargetDatasetGenerationConfig.from_dict(
                dict(self.settings, center_wavelength_holdout=missing_windows)
            )

    def test_validate_checks_a_directly_constructed_holdout(self) -> None:
        # given
        counts = build_counts(f3_rows=2)
        overlapping = CenterWavelengthHoldout(0.25, ((5.0, 9.0),), ((5.5, 6.0),))
        config = self.build_config(
            TargetFamilyCounts(counts, counts, counts), overlapping
        )

        # when / then
        with self.assertRaisesRegex(ValueError, "windows must not overlap"):
            config.validate()

    def test_holdout_rejects_centerless_families_with_rows_in_several_splits(
        self,
    ) -> None:
        # given
        empty = build_counts()
        fields_by_family = {"F0": "f0_rows", "F1": "f1_rows", "F2": "f2_rows"}

        # when / then
        for family_name, field_name in fields_by_family.items():
            populated = build_counts(**{field_name: 1})
            config = self.build_config(
                TargetFamilyCounts(populated, empty, populated), self.holdout
            )
            with (
                self.subTest(family_name=family_name),
                self.assertRaises(ValueError) as error,
            ):
                config.validate()
            self.assertEqual(
                str(error.exception),
                f"center_wavelength_holdout cannot separate {family_name} across "
                f"splits, because {family_name} has no center wavelength. Give it "
                "rows in one split only. Received rows in ['TRAIN', 'TEST'].",
            )

    def test_holdout_accepts_centerless_families_with_rows_in_one_split(self) -> None:
        # given
        empty = build_counts()
        populated = build_counts(f0_rows=2, f1_rows=2, f2_rows=2)
        split_orders = (
            (populated, empty, empty),
            (empty, populated, empty),
            (empty, empty, populated),
        )

        # when / then
        for train, validation, test in split_orders:
            with self.subTest(train=train, validation=validation, test=test):
                self.build_config(
                    TargetFamilyCounts(train, validation, test), self.holdout
                ).validate()

    def test_centerless_families_may_span_splits_without_a_holdout(self) -> None:
        # given
        populated = build_counts(f0_rows=2, f1_rows=2, f2_rows=2)
        config = self.build_config(
            TargetFamilyCounts(populated, populated, populated), None
        )

        # when / then
        config.validate()

    def test_default_target_configuration_holds_out_the_documented_windows(
        self,
    ) -> None:
        # given
        with open(
            os.path.join(REPOSITORY_ROOT, "configs/datasets/targets.json")
        ) as file:
            raw_config = json.load(file)

        # when
        holdout = CenterWavelengthHoldout.from_dict(
            raw_config["center_wavelength_holdout"]
        )

        # then
        holdout.validate()
        self.assertEqual(holdout, self.holdout)

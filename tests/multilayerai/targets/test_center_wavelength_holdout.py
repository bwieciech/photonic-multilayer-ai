import unittest

import numpy as np

from multilayerai.dataset.dataset_type import DatasetType
from multilayerai.targets.center_wavelength_holdout import (
    CENTER_WAVELENGTH_UM_BY_FAMILY,
    FAMILIES_WITHOUT_CENTER_WAVELENGTH,
    REACHABILITY_PROBE_DRAWS,
    CenterWavelengthHoldout,
)
from multilayerai.targets.metadata_schema import FamilyId


def build_holdout(guard_um: float = 0.25) -> CenterWavelengthHoldout:
    return CenterWavelengthHoldout(
        guard_um=guard_um,
        validation_windows_um=((8.0, 8.5),),
        test_windows_um=((5.5, 6.0), (10.0, 10.5)),
    )


def build_raw_holdout() -> dict:
    return {
        "guard_um": 0.25,
        "windows_um": {
            "VALIDATION": [[8.0, 8.5]],
            "TEST": [[5.5, 6.0], [10.0, 10.5]],
        },
    }


class TestCenterWavelengthHoldout(unittest.TestCase):
    def test_center_wavelength_follows_the_definition_of_each_family(self) -> None:
        # given
        params_and_centers = {
            FamilyId.F3: ({"lambda1": 4.0, "lambda2": 7.0}, 5.5),
            FamilyId.F4A: ({"lambda1": 9.0, "lambda2": 10.0}, 9.5),
            FamilyId.F4B: (
                {
                    "lambda1_a": 4.0,
                    "lambda2_a": 5.0,
                    "lambda1_b": 8.0,
                    "lambda2_b": 11.0,
                },
                7.5,
            ),
            FamilyId.F5: ({"lambda1": 4.0, "band_width": 3.0}, 5.5),
            FamilyId.F6: ({"center": 6.25}, 6.25),
            FamilyId.F7: ({"center": 9.5}, 9.5),
        }

        # when
        centers = {
            family: CENTER_WAVELENGTH_UM_BY_FAMILY[family](params)
            for family, (params, _) in params_and_centers.items()
        }

        # then
        self.assertEqual(set(CENTER_WAVELENGTH_UM_BY_FAMILY), set(params_and_centers))
        self.assertEqual(
            centers,
            {family: center for family, (_, center) in params_and_centers.items()},
        )

    def test_families_without_center_wavelength_are_the_fixed_position_families(
        self,
    ) -> None:
        # given / when / then
        self.assertEqual(
            FAMILIES_WITHOUT_CENTER_WAVELENGTH,
            (FamilyId.F0, FamilyId.F1, FamilyId.F2),
        )

    def test_held_out_split_admits_only_centers_inside_its_own_windows(self) -> None:
        # given
        holdout = build_holdout()
        admitted_by_split = {
            DatasetType.TEST: (5.5, 5.75, 5.999, 10.0, 10.499),
            DatasetType.VALIDATION: (8.0, 8.25, 8.499),
        }
        rejected_by_split = {
            DatasetType.TEST: (5.499, 6.0, 8.25, 9.999, 10.5, 3.0),
            DatasetType.VALIDATION: (7.999, 8.5, 5.75, 10.25),
        }

        # when / then
        for split, centers in admitted_by_split.items():
            for center in centers:
                with self.subTest(split=split, admitted=center):
                    self.assertTrue(holdout.admits(split, center))
        for split, centers in rejected_by_split.items():
            for center in centers:
                with self.subTest(split=split, rejected=center):
                    self.assertFalse(holdout.admits(split, center))

    def test_train_admits_only_centers_outside_the_guard_zone_of_every_window(
        self,
    ) -> None:
        # given
        holdout = build_holdout()
        admitted = (3.0, 5.249, 6.25, 7.749, 8.75, 9.749, 10.75, 14.0)
        rejected = (5.25, 5.4, 5.75, 6.0, 6.249, 7.75, 8.25, 8.749, 9.75, 10.749)

        # when / then
        for center in admitted:
            with self.subTest(admitted=center):
                self.assertTrue(holdout.admits(DatasetType.TRAIN, center))
        for center in rejected:
            with self.subTest(rejected=center):
                self.assertFalse(holdout.admits(DatasetType.TRAIN, center))

    def test_zero_guard_assigns_every_center_to_exactly_one_split(self) -> None:
        # given
        holdout = build_holdout(guard_um=0.0)
        centers_and_splits = {
            5.499: DatasetType.TRAIN,
            5.5: DatasetType.TEST,
            6.0: DatasetType.TRAIN,
            8.0: DatasetType.VALIDATION,
            8.5: DatasetType.TRAIN,
            10.0: DatasetType.TEST,
        }

        # when
        admitting_splits = {
            center: [split for split in DatasetType if holdout.admits(split, center)]
            for center in centers_and_splits
        }

        # then
        self.assertEqual(
            admitting_splits,
            {center: [split] for center, split in centers_and_splits.items()},
        )

    def test_admits_target_uses_the_family_center_and_ignores_centerless_families(
        self,
    ) -> None:
        # given
        holdout = build_holdout()
        test_band = {"lambda1": 4.5, "lambda2": 7.0}
        two_bands_centered_in_validation = {
            "lambda1_a": 6.0,
            "lambda2_a": 7.0,
            "lambda1_b": 9.0,
            "lambda2_b": 10.5,
        }
        three_band_levels = {"A_35": 0.1, "A_58": 0.5, "A_814": 0.9}

        # when
        splits_by_target = {
            name: [
                split
                for split in DatasetType
                if holdout.admits_target(split, family, params)
            ]
            for name, family, params in (
                ("band", FamilyId.F3, test_band),
                ("two bands", FamilyId.F4B, two_bands_centered_in_validation),
                ("levels", FamilyId.F1, three_band_levels),
            )
        }

        # then
        self.assertEqual(
            splits_by_target,
            {
                "band": [DatasetType.TEST],
                "two bands": [DatasetType.VALIDATION],
                "levels": list(DatasetType),
            },
        )

    def test_from_dict_reads_the_guard_and_windows_and_to_dict_restores_them(
        self,
    ) -> None:
        # given
        raw_holdout = build_raw_holdout()

        # when
        holdout = CenterWavelengthHoldout.from_dict(raw_holdout)

        # then
        self.assertEqual(holdout, build_holdout())
        self.assertEqual(holdout.to_dict(), raw_holdout)
        holdout.validate()

    def test_to_dict_serializes_integer_values_as_floats_for_json(self) -> None:
        # given
        holdout = CenterWavelengthHoldout(1, ((8, 9),), ())

        # when
        serialized = holdout.to_dict()

        # then
        self.assertEqual(
            serialized,
            {"guard_um": 1.0, "windows_um": {"VALIDATION": [[8.0, 9.0]], "TEST": []}},
        )
        self.assertIsInstance(serialized["guard_um"], float)
        self.assertIsInstance(serialized["windows_um"]["VALIDATION"][0][0], float)
        self.assertIsInstance(serialized["windows_um"]["VALIDATION"][0][1], float)

    def test_from_dict_rejects_containers_with_wrong_types_or_keys(self) -> None:
        # given
        invalid_holdouts = (
            [0.25, {}],
            {"guard_um": 0.25},
            {"windows_um": build_raw_holdout()["windows_um"]},
            dict(build_raw_holdout(), extra=1),
        )
        invalid_windows = (
            [[8.0, 8.5]],
            {"VALIDATION": []},
            {"TEST": []},
            {"VALIDATION": [], "TEST": [], "TRAIN": []},
        )

        # when / then
        for raw_holdout in invalid_holdouts:
            with (
                self.subTest(raw_holdout=raw_holdout),
                self.assertRaisesRegex(
                    ValueError,
                    "center_wavelength_holdout must be a dictionary with the keys "
                    "guard_um and windows_um",
                ),
            ):
                CenterWavelengthHoldout.from_dict(raw_holdout)
        for raw_windows in invalid_windows:
            with (
                self.subTest(raw_windows=raw_windows),
                self.assertRaisesRegex(
                    ValueError,
                    "windows_um must be a dictionary with the keys VALIDATION and TEST",
                ),
            ):
                CenterWavelengthHoldout.from_dict(
                    {"guard_um": 0.25, "windows_um": raw_windows}
                )

    def test_from_dict_rejects_window_lists_that_are_not_start_end_pairs(self) -> None:
        # given
        invalid_window_lists = (
            (8.0, 8.5),
            [8.0, 8.5],
            [[8.0, 8.5, 9.0]],
            [[8.0]],
            [(8.0, 8.5)],
            [[8.0, 8.5], "9-10"],
        )

        # when / then
        for split_name in ("VALIDATION", "TEST"):
            for windows in invalid_window_lists:
                raw_holdout = build_raw_holdout()
                raw_holdout["windows_um"][split_name] = windows
                with (
                    self.subTest(split_name=split_name, windows=windows),
                    self.assertRaisesRegex(
                        ValueError,
                        f"windows_um.{split_name} must be a list of "
                        r"\[start, end\] pairs",
                    ),
                ):
                    CenterWavelengthHoldout.from_dict(raw_holdout)

    def test_validate_rejects_guards_that_are_not_non_negative_finite_numbers(
        self,
    ) -> None:
        # given
        invalid_guards = (-0.01, float("nan"), float("inf"), True, "0.25", None)

        # when / then
        for guard_um in invalid_guards:
            with (
                self.subTest(guard_um=guard_um),
                self.assertRaisesRegex(
                    ValueError, "guard_um must be a non-negative finite number"
                ),
            ):
                CenterWavelengthHoldout(guard_um, (), ()).validate()

    def test_validate_accepts_zero_and_numpy_guards(self) -> None:
        # given
        valid_guards = (0, 0.0, np.float32(0.5), np.int64(1))

        # when / then
        for guard_um in valid_guards:
            with self.subTest(guard_um=guard_um):
                CenterWavelengthHoldout(guard_um, (), ()).validate()

    def test_validate_rejects_windows_without_finite_increasing_edges(self) -> None:
        # given
        invalid_windows = (
            (8.5, 8.0),
            (8.0, 8.0),
            (float("nan"), 8.5),
            (8.0, float("inf")),
            ("8.0", 8.5),
            (8.0, None),
            (False, 8.5),
        )

        # when / then
        for window in invalid_windows:
            with (
                self.subTest(split="VALIDATION", window=window),
                self.assertRaisesRegex(
                    ValueError,
                    "windows_um.VALIDATION needs finite windows with start < end",
                ),
            ):
                CenterWavelengthHoldout(0.25, (window,), ()).validate()
            with (
                self.subTest(split="TEST", window=window),
                self.assertRaisesRegex(
                    ValueError,
                    "windows_um.TEST needs finite windows with start < end",
                ),
            ):
                CenterWavelengthHoldout(0.25, (), (window,)).validate()

    def test_validate_rejects_overlapping_windows_in_any_listing_order(self) -> None:
        # given
        overlapping_holdouts = (
            CenterWavelengthHoldout(0.0, (), ((5.5, 6.0), (5.9, 6.5))),
            CenterWavelengthHoldout(0.0, ((5.9, 6.5),), ((10.0, 10.5), (5.5, 6.0))),
            CenterWavelengthHoldout(0.0, ((5.0, 9.0),), ((5.5, 6.0),)),
        )

        # when / then
        for holdout in overlapping_holdouts:
            with (
                self.subTest(holdout=holdout),
                self.assertRaisesRegex(ValueError, "windows must not overlap"),
            ):
                holdout.validate()

    def test_validate_requires_the_guard_between_windows_of_different_splits(
        self,
    ) -> None:
        # given
        too_close = CenterWavelengthHoldout(0.25, ((8.0, 8.5),), ((8.74, 9.0),))
        too_close_before = CenterWavelengthHoldout(0.25, ((8.0, 8.5),), ((7.0, 7.76),))

        # when / then
        with self.assertRaises(ValueError) as error:
            too_close.validate()
        self.assertEqual(
            str(error.exception),
            "center_wavelength_holdout windows must not overlap, and windows of "
            "different splits must be at least guard_um apart. Received "
            "VALIDATION [8.0, 8.5] and TEST [8.74, 9.0].",
        )
        with self.assertRaisesRegex(
            ValueError, r"Received TEST \[7.0, 7.76\] and VALIDATION \[8.0, 8.5\]"
        ):
            too_close_before.validate()

    def test_validate_accepts_windows_exactly_one_guard_apart(self) -> None:
        # given
        binary_exact = CenterWavelengthHoldout(0.25, ((8.0, 8.5),), ((8.75, 9.0),))
        decimal_rounded_below = CenterWavelengthHoldout(
            0.3, ((5.5, 6.0),), ((6.3, 6.8),)
        )

        # when / then
        self.assertLess(6.3 - 6.0, 0.3)
        binary_exact.validate()
        decimal_rounded_below.validate()

    def test_validate_lets_windows_of_one_split_touch_but_not_overlap(self) -> None:
        # given
        touching = CenterWavelengthHoldout(0.25, (), ((5.5, 6.0), (6.0, 6.5)))
        closer_than_guard = CenterWavelengthHoldout(0.25, (), ((5.5, 6.0), (6.1, 6.5)))
        overlapping = CenterWavelengthHoldout(0.25, (), ((5.5, 6.0), (5.99, 6.5)))

        # when / then
        touching.validate()
        closer_than_guard.validate()
        with self.assertRaisesRegex(ValueError, "windows must not overlap"):
            overlapping.validate()

    def test_reachable_splits_reports_every_split_a_sampled_center_falls_in(
        self,
    ) -> None:
        # given
        holdout = build_holdout()
        centers = iter([4.0, 5.75] * (REACHABILITY_PROBE_DRAWS // 2))

        # when
        reachable = holdout.reachable_splits(
            FamilyId.F6, lambda rng: {"center": next(centers)}, np.random.default_rng(0)
        )

        # then
        self.assertEqual(reachable, {DatasetType.TRAIN, DatasetType.TEST})

    def test_reachable_splits_counts_a_hit_on_the_last_probe_draw_and_stops_there(
        self,
    ) -> None:
        # given
        holdout = build_holdout()
        centers = [4.0] * (REACHABILITY_PROBE_DRAWS - 1) + [8.25, 5.75]
        generator = np.random.default_rng(0)
        received_generators = []

        def sample_params(rng: np.random.Generator) -> dict:
            received_generators.append(rng)
            return {"center": centers[len(received_generators) - 1]}

        # when
        reachable = holdout.reachable_splits(FamilyId.F6, sample_params, generator)

        # then
        self.assertEqual(REACHABILITY_PROBE_DRAWS, 10_000)
        self.assertEqual(reachable, {DatasetType.TRAIN, DatasetType.VALIDATION})
        self.assertEqual(len(received_generators), REACHABILITY_PROBE_DRAWS)
        self.assertTrue(all(rng is generator for rng in received_generators))

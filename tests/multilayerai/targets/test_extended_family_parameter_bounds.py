import unittest
from dataclasses import replace

import numpy as np

from multilayerai.targets.parameter_bounds import (
    F1ParameterBounds,
    F2ParameterBounds,
    F3ParameterBounds,
    F4aParameterBounds,
    F4bParameterBounds,
    ParameterRange,
    TargetParameterBounds,
)
from multilayerai.targets.target_families import build_boxy_target_family_library


class TestExtendedFamilyParameterBounds(unittest.TestCase):
    def test_boxy_family_library_threads_shared_edge_width_into_f5(self) -> None:
        # given
        bounds = TargetParameterBounds.from_dict(
            {"edge_width_um": {"min": 0.12, "max": 0.34}}
        )

        # when
        family = build_boxy_target_family_library(bounds)["F5"]

        # then
        self.assertEqual(family.edge_width_bounds_um, (0.12, 0.34))

    def test_resolves_and_serializes_f5_and_f6_partial_bounds(self) -> None:
        # given
        raw_bounds = {
            "F5": {
                "lambda1": {"min": 4.0, "max": 7.0},
                "band_width": {"min": 2.0, "max": 4.0},
                "A_blk": {"min": 0.8, "max": 0.9},
                "T_hi": {"min": 0.7, "max": 0.8},
                "rho": {"min": 0.1, "max": 0.2},
                "symmetric_split": {"min": 0.3, "max": 0.4},
            },
            "F6": {
                "center": {"min": 5.0, "max": 12.0},
                "sigma": {"min": 0.2, "max": 0.5},
                "amplitude": {"min": 0.8, "max": 0.9},
                "baseline": {"min": 0.02, "max": 0.08},
            },
        }

        # when
        bounds = TargetParameterBounds.from_dict(raw_bounds)
        payload = bounds.to_dict()

        # then
        self.assertEqual(bounds.f5.band_wavelength_um, ParameterRange(4.0, 7.0))
        self.assertEqual(bounds.f5.band_width_um, ParameterRange(2.0, 4.0))
        self.assertEqual(bounds.f6.center_wavelength_um, ParameterRange(5.0, 12.0))
        self.assertEqual(bounds.f6.sigma_um, ParameterRange(0.2, 0.5))
        self.assertEqual(payload["F5"], raw_bounds["F5"])
        self.assertEqual(payload["F6"], raw_bounds["F6"])

    def test_resolves_corner_snap_probability_for_every_existing_boxy_family(
        self,
    ) -> None:
        # given
        raw_bounds = {
            family_name: {"corner_snap_probability": probability}
            for family_name, probability in zip(
                ("F1", "F2", "F3", "F4a", "F4b"),
                (0.1, 0.2, 0.3, 0.4, 0.5),
                strict=True,
            )
        }

        # when
        bounds = TargetParameterBounds.from_dict(raw_bounds)
        payload = bounds.to_dict()

        # then
        self.assertEqual(bounds.f1.corner_snap_probability, 0.1)
        self.assertEqual(bounds.f2.corner_snap_probability, 0.2)
        self.assertEqual(bounds.f3.corner_snap_probability, 0.3)
        self.assertEqual(bounds.f4a.corner_snap_probability, 0.4)
        self.assertEqual(bounds.f4b.corner_snap_probability, 0.5)
        for family_name, family_bounds in raw_bounds.items():
            self.assertEqual(
                payload[family_name]["corner_snap_probability"],
                family_bounds["corner_snap_probability"],
            )

    def test_corner_snap_probability_accepts_exact_endpoints(self) -> None:
        # given
        raw_bounds = {
            "F1": {"corner_snap_probability": 0.0},
            "F2": {"corner_snap_probability": 1.0},
        }

        # when
        bounds = TargetParameterBounds.from_dict(raw_bounds)

        # then
        self.assertEqual(bounds.f1.corner_snap_probability, 0.0)
        self.assertEqual(bounds.f2.corner_snap_probability, 1.0)

    def test_rejects_invalid_corner_snap_probability_for_every_family(self) -> None:
        # given
        invalid_values = (True, "0.5", np.nan, np.inf, -0.1, 1.1)

        # when & then
        for family_name in ("F1", "F2", "F3", "F4a", "F4b"):
            for invalid_value in invalid_values:
                with self.subTest(
                    family_name=family_name,
                    invalid_value=invalid_value,
                ):
                    with self.assertRaisesRegex(
                        ValueError,
                        rf"family_parameter_bounds\.{family_name}\.corner_snap_probability",
                    ):
                        TargetParameterBounds.from_dict(
                            {family_name: {"corner_snap_probability": invalid_value}}
                        )

    def test_direct_family_bounds_validate_corner_snap_probability(self) -> None:
        # given
        defaults = TargetParameterBounds()
        cases = [
            replace(
                defaults, f1=replace(F1ParameterBounds(), corner_snap_probability=2)
            ),
            replace(
                defaults, f2=replace(F2ParameterBounds(), corner_snap_probability=2)
            ),
            replace(
                defaults, f3=replace(F3ParameterBounds(), corner_snap_probability=2)
            ),
            replace(
                defaults,
                f4a=replace(F4aParameterBounds(), corner_snap_probability=2),
            ),
            replace(
                defaults,
                f4b=replace(F4bParameterBounds(), corner_snap_probability=2),
            ),
        ]

        # when & then
        for bounds in cases:
            with self.subTest(bounds=bounds):
                with self.assertRaisesRegex(ValueError, r"must stay within \[0, 1\]"):
                    bounds.validate()

    def test_rejects_infeasible_f5_width_and_symmetric_split(self) -> None:
        # given
        invalid_cases = [
            (
                {
                    "F5": {
                        "lambda1": {"min": 10.0, "max": 11.0},
                        "band_width": {"min": 4.0, "max": 4.0},
                    }
                },
                "maximum band width",
            ),
            (
                {"F5": {"symmetric_split": {"min": 0.4, "max": 0.6}}},
                r"within \[0, 0.5\]",
            ),
        ]

        # when & then
        for raw_bounds, expected_message in invalid_cases:
            with self.subTest(raw_bounds=raw_bounds):
                with self.assertRaisesRegex(ValueError, expected_message):
                    TargetParameterBounds.from_dict(raw_bounds)


if __name__ == "__main__":
    unittest.main()

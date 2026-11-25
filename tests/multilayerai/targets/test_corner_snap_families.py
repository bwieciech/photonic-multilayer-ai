import unittest
from typing import Dict, List, Tuple

import numpy as np

from multilayerai.targets.parameter_bounds import TargetParameterBounds
from multilayerai.targets.target_families import (
    HARD_VARIANT,
    TargetFamily,
    TargetParams,
    build_boxy_target_family_library,
)


class ThresholdRng:
    def __init__(self, random_value: float) -> None:
        self.random_value = random_value
        self.random_calls = 0

    def uniform(self, minimum: float, maximum: float) -> float:
        return minimum

    def random(self) -> float:
        self.random_calls += 1
        return self.random_value


class TestCornerSnapFamilies(unittest.TestCase):
    def _build_families(self, probability: float) -> Dict[str, TargetFamily]:
        bounds = TargetParameterBounds.from_dict(
            {
                family_name: {"corner_snap_probability": probability}
                for family_name in ("F1", "F2", "F3", "F4a", "F4b")
            }
        )
        return build_boxy_target_family_library(bounds)

    def test_probability_one_samples_exact_corner_parameters(self) -> None:
        # given
        families = self._build_families(probability=1.0)
        expected_values = {
            "F1": {"A_35": 1.0, "A_58": 1.0, "A_814": 0.0},
            "F2": {"A_hi": 1.0, "A_lo": 0.0},
            "F3": {"A_hi": 1.0, "A_lo": 0.0},
            "F4a": {"A_base": 1.0, "A_notch": 0.0},
            "F4b": {"A_hi": 1.0, "A_lo": 0.0},
        }

        # when
        params_by_family = {
            family_name: families[family_name].sample_params(
                np.random.default_rng(100 + family_index)
            )
            for family_index, family_name in enumerate(expected_values)
        }

        # then
        for family_name, expected_params in expected_values.items():
            with self.subTest(family_name=family_name):
                for parameter_name, expected_value in expected_params.items():
                    self.assertEqual(
                        params_by_family[family_name][parameter_name], expected_value
                    )

    def test_probability_one_rounds_each_three_band_midpoint_to_unit_absorptance(
        self,
    ) -> None:
        # given
        fixed_levels = {
            band: {"min": 0.5, "max": 0.5} for band in ("A_35", "A_58", "A_814")
        }
        bounds = TargetParameterBounds.from_dict(
            {"F1": {**fixed_levels, "corner_snap_probability": 1.0}}
        )
        family = build_boxy_target_family_library(bounds)["F1"]

        # when
        params = family.sample_params(np.random.default_rng(75))

        # then
        self.assertEqual(params, {"A_35": 1.0, "A_58": 1.0, "A_814": 1.0})

    def test_probability_one_snaps_ordered_f4b_bands(self) -> None:
        # given
        bounds = TargetParameterBounds.from_dict(
            {
                "F4b": {
                    "lambda1_a": {"min": 3.2, "max": 3.2},
                    "lambda1_b": {"min": 10.0, "max": 10.0},
                    "band_width_a": {"min": 0.5, "max": 0.5},
                    "band_width_b": {"min": 0.5, "max": 0.5},
                    "corner_snap_probability": 1.0,
                }
            }
        )
        family = build_boxy_target_family_library(bounds)["F4b"]

        # when
        params = family.sample_params(np.random.default_rng(104))

        # then
        self.assertEqual(params["lambda1_a"], 3.2)
        self.assertEqual(params["lambda1_b"], 10.0)
        self.assertEqual(params["A_hi"], 1.0)
        self.assertEqual(params["A_lo"], 0.0)

    def test_probability_one_renders_exact_zero_and_one_plateaus(self) -> None:
        # given
        families = self._build_families(probability=1.0)
        sampled = {
            family_name: families[family_name].sample_params(
                np.random.default_rng(200 + family_index)
            )
            for family_index, family_name in enumerate(("F1", "F2", "F3", "F4a", "F4b"))
        }
        cases = self._build_render_cases(sampled)

        # when
        absorptance_by_family = {
            family_name: families[family_name].render(
                wavelengths_um=wavelengths_um,
                params=sampled[family_name],
                variant=HARD_VARIANT,
                w=None,
            )[:, 2]
            for family_name, wavelengths_um, _ in cases
        }

        # then
        for family_name, _, expected_absorptance in cases:
            with self.subTest(family_name=family_name):
                np.testing.assert_array_equal(
                    absorptance_by_family[family_name],
                    expected_absorptance,
                )

    def test_interior_probability_uses_strict_threshold_and_one_random_draw(
        self,
    ) -> None:
        # given
        family = self._build_families(probability=0.25)["F1"]
        cases = (
            (
                float(np.nextafter(0.25, 0.0)),
                {"A_35": 0.0, "A_58": 0.0, "A_814": 0.0},
            ),
            (0.25, {"A_35": 0.05, "A_58": 0.05, "A_814": 0.05}),
        )

        # when & then
        for random_value, expected_params in cases:
            with self.subTest(random_value=random_value):
                rng = ThresholdRng(random_value)
                params = family.sample_params(rng)
                self.assertEqual(params, expected_params)
                self.assertEqual(rng.random_calls, 1)

    def test_probability_zero_preserves_seeded_params_and_rng_position(self) -> None:
        # given
        default_families = build_boxy_target_family_library()
        zero_probability_families = self._build_families(probability=0.0)
        expected_observations = {
            "F1": (
                {
                    "A_35": 0.6533330798018782,
                    "A_58": 0.5539343814313047,
                    "A_814": 0.3918084974563611,
                },
                0.2517851088005173,
            ),
            "F2": (
                {
                    "lambda1": 8.0,
                    "lambda2": 13.0,
                    "A_hi": 0.7560800488577292,
                    "A_lo": 0.09343056779924937,
                },
                0.9268731720184784,
            ),
            "F3": (
                {
                    "lambda1": 9.505894235975106,
                    "lambda2": 13.32971245381248,
                    "A_hi": 0.9795155435189913,
                    "A_lo": 0.14353735441077325,
                },
                0.19137031905955626,
            ),
            "F4a": (
                {
                    "lambda1": 7.275830223635027,
                    "lambda2": 8.097478852346006,
                    "A_base": 0.8826933339626692,
                    "A_notch": 0.07574158619756194,
                },
                0.8157795313236993,
            ),
            "F4b": (
                {
                    "lambda1_a": 6.747088370115912,
                    "lambda2_a": 8.090072737661968,
                    "lambda1_b": 8.68281418328652,
                    "lambda2_b": 10.53110101149182,
                    "A_hi": 0.7593107922711656,
                    "A_lo": 0.19981530744027573,
                },
                0.156398738579541,
            ),
        }

        # when
        observations: Dict[str, Tuple[TargetParams, TargetParams, float, float]] = {}
        for family_index, family_name in enumerate(("F1", "F2", "F3", "F4a", "F4b")):
            default_rng = np.random.default_rng(300 + family_index)
            zero_probability_rng = np.random.default_rng(300 + family_index)
            default_params = default_families[family_name].sample_params(default_rng)
            zero_probability_params = zero_probability_families[
                family_name
            ].sample_params(zero_probability_rng)
            observations[family_name] = (
                default_params,
                zero_probability_params,
                float(default_rng.random()),
                float(zero_probability_rng.random()),
            )

        # then
        for family_name, (
            default_params,
            zero_params,
            default_next,
            zero_next,
        ) in observations.items():
            expected_params, expected_next = expected_observations[family_name]
            self.assertEqual(default_params, expected_params)
            self.assertEqual(zero_params, expected_params)
            self.assertEqual(default_next, expected_next)
            self.assertEqual(zero_next, expected_next)
            self.assertEqual(zero_params, default_params)
            self.assertEqual(zero_next, default_next)

    def _build_render_cases(
        self,
        sampled: Dict[str, TargetParams],
    ) -> List[Tuple[str, np.ndarray, np.ndarray]]:
        f2_midpoint = (
            float(sampled["F2"]["lambda1"]) + float(sampled["F2"]["lambda2"])
        ) / 2.0
        f3_midpoint = (
            float(sampled["F3"]["lambda1"]) + float(sampled["F3"]["lambda2"])
        ) / 2.0
        f4a_midpoint = (
            float(sampled["F4a"]["lambda1"]) + float(sampled["F4a"]["lambda2"])
        ) / 2.0
        f4b_a_midpoint = (
            float(sampled["F4b"]["lambda1_a"]) + float(sampled["F4b"]["lambda2_a"])
        ) / 2.0
        f4b_b_midpoint = (
            float(sampled["F4b"]["lambda1_b"]) + float(sampled["F4b"]["lambda2_b"])
        ) / 2.0
        return [
            ("F1", np.array([4.0, 6.0, 9.0]), np.array([1.0, 1.0, 0.0])),
            (
                "F2",
                np.array([3.0, f2_midpoint, 14.1]),
                np.array([0.0, 1.0, 0.0]),
            ),
            (
                "F3",
                np.array([3.0, f3_midpoint, 14.0]),
                np.array([0.0, 1.0, 0.0]),
            ),
            (
                "F4a",
                np.array([3.0, f4a_midpoint, 14.0]),
                np.array([1.0, 0.0, 1.0]),
            ),
            (
                "F4b",
                np.array([3.0, f4b_a_midpoint, f4b_b_midpoint]),
                np.array([0.0, 1.0, 1.0]),
            ),
        ]


if __name__ == "__main__":
    unittest.main()

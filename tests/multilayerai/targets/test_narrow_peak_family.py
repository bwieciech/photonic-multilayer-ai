import unittest
from typing import List

import numpy as np

from multilayerai.targets import (
    F0MotifSimulatedFamily,
    F1ThreeBandAbsorptanceFamily,
    F2RadiativeCoolingWindowFamily,
    F3RandomBandPassFamily,
    F4aNotchFamily,
    F4bTwoBandFamily,
    F5TransmitBandBlockFamily,
    F6NarrowPeakFamily,
)
from multilayerai.targets.parameter_bounds import F6ParameterBounds, ParameterRange
from multilayerai.targets.target_families import HARD_VARIANT, SMOOTH_VARIANT


class ScriptedProbabilityRng:
    def __init__(self, probability_values: List[float]) -> None:
        self.probability_values = iter(probability_values)

    @staticmethod
    def uniform(low: float, high: float) -> float:
        return (low + high) / 2.0

    def random(self) -> float:
        return float(next(self.probability_values))


class TestNarrowPeakFamily(unittest.TestCase):
    def setUp(self) -> None:
        self.family = F6NarrowPeakFamily()
        self.wavelengths_um = np.linspace(3.0, 14.0, 111)

    def test_public_family_uses_required_name_and_exact_default_bounds(self) -> None:
        # given
        expected_bounds = F6ParameterBounds(
            center_wavelength_um=ParameterRange(3.5, 13.5),
            sigma_um=ParameterRange(0.10, 0.60),
            amplitude=ParameterRange(0.70, 1.0),
            baseline=ParameterRange(0.0, 0.10),
        )

        # when
        family = F6NarrowPeakFamily()

        # then
        self.assertEqual(family.name, "F6")
        self.assertEqual(family.parameter_bounds, expected_bounds)
        self.assertFalse(family.supports_hard_edge_pairing)

    def test_family_pairing_contract_marks_only_smooth_only_families_disabled(
        self,
    ) -> None:
        # given
        boxy_family_types = (
            F1ThreeBandAbsorptanceFamily,
            F2RadiativeCoolingWindowFamily,
            F3RandomBandPassFamily,
            F4aNotchFamily,
            F4bTwoBandFamily,
            F5TransmitBandBlockFamily,
        )

        # when
        boxy_pairing_support = [
            family_type.supports_hard_edge_pairing for family_type in boxy_family_types
        ]
        smooth_only_pairing_support = [
            F0MotifSimulatedFamily.supports_hard_edge_pairing,
            F6NarrowPeakFamily.supports_hard_edge_pairing,
        ]

        # then
        self.assertEqual(boxy_pairing_support, [True] * len(boxy_family_types))
        self.assertEqual(smooth_only_pairing_support, [False, False])

    def test_sample_params_stay_in_default_bounds_and_cover_snap_states(self) -> None:
        # given
        rng = np.random.default_rng(20260823)

        # when
        params_batch = [self.family.sample_params(rng) for _ in range(512)]

        # then
        self.assertEqual(
            set(params_batch[0]),
            {"center", "sigma", "amplitude", "baseline", "snap"},
        )
        for params in params_batch:
            self.assertTrue(3.5 <= float(params["center"]) <= 13.5)
            self.assertTrue(0.10 <= float(params["sigma"]) <= 0.60)
            self.assertTrue(0.70 <= float(params["amplitude"]) <= 1.0)
            self.assertTrue(0.0 <= float(params["baseline"]) <= 0.10)
            self.assertIn(int(params["snap"]), (0, 1))
            if int(params["snap"]) == 1:
                self.assertEqual(params["amplitude"], 1.0)
                self.assertEqual(params["baseline"], 0.0)
        self.assertEqual({int(params["snap"]) for params in params_batch}, {0, 1})

    def test_sample_params_respect_injected_fixed_bounds_without_snap(self) -> None:
        # given
        bounds = F6ParameterBounds(
            center_wavelength_um=ParameterRange(8.5, 8.5),
            sigma_um=ParameterRange(0.4, 0.4),
            amplitude=ParameterRange(0.8, 0.8),
            baseline=ParameterRange(0.05, 0.05),
        )
        family = F6NarrowPeakFamily(parameter_bounds=bounds)
        rng = ScriptedProbabilityRng([0.25])

        # when
        params = family.sample_params(rng)  # type: ignore[arg-type]

        # then
        self.assertEqual(
            params,
            {
                "center": 8.5,
                "sigma": 0.4,
                "amplitude": 0.8,
                "baseline": 0.05,
                "snap": 0,
            },
        )

    def test_sample_params_snap_threshold_is_strict(self) -> None:
        # given
        below_threshold = np.nextafter(0.25, 0.0)
        rng = ScriptedProbabilityRng([below_threshold])

        # when
        params = self.family.sample_params(rng)  # type: ignore[arg-type]

        # then
        self.assertEqual(params["snap"], 1)
        self.assertEqual(params["amplitude"], 1.0)
        self.assertEqual(params["baseline"], 0.0)

    def test_sample_params_are_deterministic_for_seed(self) -> None:
        # given
        first_rng = np.random.default_rng(731)
        second_rng = np.random.default_rng(731)

        # when
        first_params = [self.family.sample_params(first_rng) for _ in range(32)]
        second_params = [self.family.sample_params(second_rng) for _ in range(32)]

        # then
        self.assertEqual(first_params, second_params)

    def test_render_has_expected_peak_location_value_and_sigma_width(self) -> None:
        # given
        params = {
            "center": 8.5,
            "sigma": 0.5,
            "amplitude": 0.8,
            "baseline": 0.1,
            "snap": 0,
        }
        expected_sigma_value = 0.1 + 0.8 * np.exp(-0.5)

        # when
        target_rta = self.family.render(
            wavelengths_um=self.wavelengths_um,
            params=params,
            variant=SMOOTH_VARIANT,
            w=None,
        )

        # then
        peak_index = int(np.argmax(target_rta[:, 2]))
        self.assertEqual(self.wavelengths_um[peak_index], 8.5)
        self.assertAlmostEqual(float(target_rta[peak_index, 2]), 0.9, places=7)
        self.assertAlmostEqual(float(target_rta[50, 2]), expected_sigma_value, places=7)
        self.assertAlmostEqual(float(target_rta[60, 2]), expected_sigma_value, places=7)
        np.testing.assert_array_equal(
            target_rta[:, 1], np.zeros(self.wavelengths_um.shape[0], dtype=np.float32)
        )

    def test_render_has_expected_full_width_at_half_maximum_on_grid(self) -> None:
        # given
        sigma_um = 0.5 / np.sqrt(2.0 * np.log(2.0))
        params = {
            "center": 8.5,
            "sigma": sigma_um,
            "amplitude": 0.8,
            "baseline": 0.0,
            "snap": 0,
        }

        # when
        target_rta = self.family.render(
            wavelengths_um=self.wavelengths_um,
            params=params,
            variant=SMOOTH_VARIANT,
            w=None,
        )

        # then
        self.assertAlmostEqual(float(target_rta[50, 2]), 0.4, places=7)
        self.assertAlmostEqual(float(target_rta[60, 2]), 0.4, places=7)
        above_half_maximum_indices = np.flatnonzero(target_rta[:, 2] >= 0.4 - 1e-7)
        self.assertEqual(self.wavelengths_um[above_half_maximum_indices[0]], 8.0)
        self.assertEqual(self.wavelengths_um[above_half_maximum_indices[-1]], 9.0)

    def test_render_snap_overrides_values_and_reaches_exact_unit_peak(self) -> None:
        # given
        params = {
            "center": 8.5,
            "sigma": 0.2,
            "amplitude": 0.7,
            "baseline": 0.1,
            "snap": 1,
        }

        # when
        target_rta = self.family.render(
            wavelengths_um=self.wavelengths_um,
            params=params,
            variant=SMOOTH_VARIANT,
            w=None,
        )

        # then
        np.testing.assert_array_equal(
            target_rta[55], np.array([0.0, 0.0, 1.0], dtype=np.float32)
        )
        self.assertAlmostEqual(float(target_rta[57, 2]), np.exp(-0.5), places=7)
        np.testing.assert_array_equal(
            target_rta[0], np.array([1.0, 0.0, 0.0], dtype=np.float32)
        )

    def test_render_clips_unsnapped_peak_and_conserves_energy_exactly(self) -> None:
        # given
        params = {
            "center": 8.5,
            "sigma": 0.6,
            "amplitude": 1.0,
            "baseline": 0.1,
            "snap": 0,
        }

        # when
        target_rta = self.family.render(
            wavelengths_um=self.wavelengths_um,
            params=params,
            variant=SMOOTH_VARIANT,
            w=None,
        )

        # then
        self.assertEqual(float(target_rta[55, 2]), 1.0)
        self.assertTrue(np.all(target_rta >= 0.0))
        self.assertTrue(np.all(target_rta <= 1.0))
        np.testing.assert_array_equal(
            target_rta.sum(axis=1, dtype=np.float32),
            np.ones(self.wavelengths_um.shape[0], dtype=np.float32),
        )

    def test_render_rejects_hard_variant_and_edge_width(self) -> None:
        # given
        params = {
            "center": 8.5,
            "sigma": 0.2,
            "amplitude": 0.8,
            "baseline": 0.0,
            "snap": 0,
        }

        # when / then
        with self.assertRaisesRegex(
            ValueError,
            "F6 supports only variant=SMOOTH. Received variant=HARD.",
        ):
            self.family.render(
                wavelengths_um=self.wavelengths_um,
                params=params,
                variant=HARD_VARIANT,
                w=None,
            )
        with self.assertRaisesRegex(
            ValueError,
            "F6 does not accept w. Received w=0.2.",
        ):
            self.family.render(
                wavelengths_um=self.wavelengths_um,
                params=params,
                variant=SMOOTH_VARIANT,
                w=0.2,
            )

    def test_render_rejects_nonpositive_sigma_and_nonbinary_snap(self) -> None:
        # given
        params = {
            "center": 8.5,
            "sigma": 0.0,
            "amplitude": 0.8,
            "baseline": 0.0,
            "snap": 0,
        }

        # when / then
        for invalid_sigma in (0.0, -0.2):
            with self.subTest(invalid_sigma=invalid_sigma):
                params["sigma"] = invalid_sigma
                with self.assertRaisesRegex(
                    ValueError,
                    f"sigma must be positive. Received sigma={invalid_sigma}.",
                ):
                    self.family.render(
                        wavelengths_um=self.wavelengths_um,
                        params=params,
                        variant=SMOOTH_VARIANT,
                        w=None,
                    )
        params["sigma"] = 0.2
        params["snap"] = 0.5
        with self.assertRaisesRegex(
            ValueError,
            "Target family flag snap must be 0 or 1. Received 0.5.",
        ):
            self.family.render(
                wavelengths_um=self.wavelengths_um,
                params=params,
                variant=SMOOTH_VARIANT,
                w=None,
            )


if __name__ == "__main__":
    unittest.main()

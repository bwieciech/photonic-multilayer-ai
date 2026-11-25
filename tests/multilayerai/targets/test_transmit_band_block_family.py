import unittest
from typing import List

import numpy as np

from multilayerai.targets import F5TransmitBandBlockFamily
from multilayerai.targets.parameter_bounds import F5ParameterBounds, ParameterRange
from multilayerai.targets.target_families import HARD_VARIANT, SMOOTH_VARIANT, box


class ScriptedProbabilityRng:
    def __init__(self, probability_values: List[float]) -> None:
        self.probability_values = iter(probability_values)

    @staticmethod
    def uniform(low: float, high: float) -> float:
        return (low + high) / 2.0

    def random(self) -> float:
        return float(next(self.probability_values))


class TestTransmitBandBlockFamily(unittest.TestCase):
    def setUp(self) -> None:
        self.family = F5TransmitBandBlockFamily()
        self.wavelengths_um = np.array([4.0, 5.0, 6.0, 7.0, 8.0])

    def test_public_family_uses_required_name_and_exact_default_bounds(self) -> None:
        # given
        expected_bounds = F5ParameterBounds(
            band_wavelength_um=ParameterRange(3.2, 13.8),
            band_width_um=ParameterRange(1.0, 6.0),
            absorptivity_blocked=ParameterRange(0.70, 1.0),
            transmittance_high=ParameterRange(0.60, 1.0),
            reflectance_share=ParameterRange(0.0, 0.5),
            symmetric_split=ParameterRange(0.25, 0.5),
        )

        # when
        family = F5TransmitBandBlockFamily()

        # then
        self.assertEqual(family.name, "F5")
        self.assertEqual(family.parameter_bounds, expected_bounds)

    def test_constructor_preserves_injected_edge_width_bounds(self) -> None:
        # given
        edge_width_bounds_um = (0.11, 0.13)

        # when
        family = F5TransmitBandBlockFamily(edge_width_bounds_um=edge_width_bounds_um)

        # then
        self.assertEqual(family.edge_width_bounds_um, edge_width_bounds_um)

    def test_sample_params_stay_in_default_bounds_and_cover_both_flags(self) -> None:
        # given
        rng = np.random.default_rng(20260823)

        # when
        params_batch = [self.family.sample_params(rng) for _ in range(512)]

        # then
        self.assertEqual(
            set(params_batch[0]),
            {
                "lambda1",
                "band_width",
                "A_blk",
                "T_hi",
                "rho",
                "symmetric_split",
                "submode",
                "snap",
            },
        )
        for params in params_batch:
            lambda1_um = float(params["lambda1"])
            band_width_um = float(params["band_width"])
            self.assertTrue(3.2 <= lambda1_um <= 13.8)
            self.assertTrue(1.0 <= band_width_um <= 6.0)
            self.assertLessEqual(lambda1_um + band_width_um, 13.8)
            self.assertTrue(0.70 <= float(params["A_blk"]) <= 1.0)
            self.assertTrue(0.60 <= float(params["T_hi"]) <= 1.0)
            self.assertTrue(0.0 <= float(params["rho"]) <= 0.5)
            self.assertTrue(0.25 <= float(params["symmetric_split"]) <= 0.5)
            self.assertIn(int(params["submode"]), (0, 1))
            self.assertIn(int(params["snap"]), (0, 1))
        self.assertEqual({int(params["submode"]) for params in params_batch}, {0, 1})
        self.assertEqual({int(params["snap"]) for params in params_batch}, {0, 1})
        self.assertEqual(
            {(int(params["submode"]), int(params["snap"])) for params in params_batch},
            {(0, 0), (0, 1), (1, 0), (1, 1)},
        )

    def test_sample_params_respect_injected_fixed_bounds(self) -> None:
        # given
        bounds = F5ParameterBounds(
            band_wavelength_um=ParameterRange(4.0, 4.0),
            band_width_um=ParameterRange(2.0, 2.0),
            absorptivity_blocked=ParameterRange(0.8, 0.8),
            transmittance_high=ParameterRange(0.7, 0.7),
            reflectance_share=ParameterRange(0.4, 0.4),
            symmetric_split=ParameterRange(0.3, 0.3),
        )
        family = F5TransmitBandBlockFamily(parameter_bounds=bounds)
        rng = ScriptedProbabilityRng([0.25, 0.25])

        # when
        params = family.sample_params(rng)  # type: ignore[arg-type]

        # then
        self.assertEqual(
            params,
            {
                "lambda1": 4.0,
                "band_width": 2.0,
                "A_blk": 0.8,
                "T_hi": 0.7,
                "rho": 0.4,
                "symmetric_split": 0.3,
                "submode": 0,
                "snap": 0,
            },
        )

    def test_sample_params_snap_normal_mode_to_ideal_transmit_block(self) -> None:
        # given
        rng = ScriptedProbabilityRng([0.25, np.nextafter(0.25, 0.0)])

        # when
        params = self.family.sample_params(rng)  # type: ignore[arg-type]

        # then
        self.assertEqual(params["submode"], 0)
        self.assertEqual(params["snap"], 1)
        self.assertEqual(params["A_blk"], 1.0)
        self.assertEqual(params["T_hi"], 1.0)
        self.assertEqual(params["rho"], 0.0)

    def test_sample_params_snap_submode_to_ideal_beamsplitter(self) -> None:
        # given
        below_threshold = np.nextafter(0.25, 0.0)
        rng = ScriptedProbabilityRng([below_threshold, below_threshold])

        # when
        params = self.family.sample_params(rng)  # type: ignore[arg-type]

        # then
        self.assertEqual(params["submode"], 1)
        self.assertEqual(params["snap"], 1)
        self.assertEqual(params["A_blk"], 1.0)
        self.assertEqual(params["T_hi"], 1.0)
        self.assertEqual(params["rho"], 0.0)
        self.assertEqual(params["symmetric_split"], 0.5)

    def test_sample_params_keeps_unsnapped_symmetric_submode_independent(self) -> None:
        # given
        rng = ScriptedProbabilityRng([np.nextafter(0.25, 0.0), 0.25])

        # when
        params = self.family.sample_params(rng)  # type: ignore[arg-type]

        # then
        self.assertEqual(params["submode"], 1)
        self.assertEqual(params["snap"], 0)
        self.assertEqual(params["A_blk"], 0.85)
        self.assertEqual(params["T_hi"], 0.8)
        self.assertEqual(params["rho"], 0.25)
        self.assertEqual(params["symmetric_split"], 0.375)

    def test_sample_params_are_deterministic_for_seed(self) -> None:
        # given
        first_rng = np.random.default_rng(731)
        second_rng = np.random.default_rng(731)

        # when
        first_params = [self.family.sample_params(first_rng) for _ in range(32)]
        second_params = [self.family.sample_params(second_rng) for _ in range(32)]

        # then
        self.assertEqual(first_params, second_params)

    def test_render_routes_normal_mode_envelope_into_transmittance(self) -> None:
        # given
        params = {
            "lambda1": 5.0,
            "band_width": 2.0,
            "A_blk": 0.75,
            "T_hi": 0.75,
            "rho": 0.5,
            "symmetric_split": 0.3,
            "submode": 0,
            "snap": 0,
        }
        expected = np.array(
            [
                [0.125, 0.75, 0.125],
                [0.25, 0.0, 0.75],
                [0.25, 0.0, 0.75],
                [0.25, 0.0, 0.75],
                [0.125, 0.75, 0.125],
            ],
            dtype=np.float32,
        )

        # when
        target_rta = self.family.render(
            wavelengths_um=self.wavelengths_um,
            params=params,
            variant=HARD_VARIANT,
            w=None,
        )

        # then
        np.testing.assert_array_equal(target_rta, expected)

    def test_render_routes_submode_to_symmetric_reflectance_and_transmittance(
        self,
    ) -> None:
        # given
        params = {
            "lambda1": 5.0,
            "band_width": 2.0,
            "A_blk": 0.9,
            "T_hi": 0.8,
            "rho": 0.1,
            "symmetric_split": 0.375,
            "submode": 1,
            "snap": 0,
        }

        # when
        target_rta = self.family.render(
            wavelengths_um=self.wavelengths_um,
            params=params,
            variant=HARD_VARIANT,
            w=None,
        )

        # then
        np.testing.assert_array_equal(
            target_rta[[0, 4]],
            np.tile(np.array([[0.375, 0.375, 0.25]], dtype=np.float32), (2, 1)),
        )
        np.testing.assert_array_equal(
            target_rta[1:4],
            np.tile(np.array([[0.1, 0.0, 0.9]], dtype=np.float32), (3, 1)),
        )

    def test_render_snap_overrides_supplied_values_for_both_submodes(self) -> None:
        # given
        shared_params = {
            "lambda1": 5.0,
            "band_width": 2.0,
            "A_blk": 0.7,
            "T_hi": 0.6,
            "rho": 0.5,
            "symmetric_split": 0.25,
            "snap": 1,
        }

        # when
        transmit_target = self.family.render(
            wavelengths_um=self.wavelengths_um,
            params={**shared_params, "submode": 0},
            variant=HARD_VARIANT,
            w=None,
        )
        beamsplitter_target = self.family.render(
            wavelengths_um=self.wavelengths_um,
            params={**shared_params, "submode": 1},
            variant=HARD_VARIANT,
            w=None,
        )

        # then
        np.testing.assert_array_equal(
            transmit_target[[0, 4]],
            np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (2, 1)),
        )
        np.testing.assert_array_equal(
            beamsplitter_target[[0, 4]],
            np.tile(np.array([[0.5, 0.5, 0.0]], dtype=np.float32), (2, 1)),
        )
        expected_block = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (3, 1))
        np.testing.assert_array_equal(transmit_target[1:4], expected_block)
        np.testing.assert_array_equal(beamsplitter_target[1:4], expected_block)

    def test_render_smooth_and_hard_variants_share_sampled_parameters(self) -> None:
        # given
        params = {
            "lambda1": 5.0,
            "band_width": 2.0,
            "A_blk": 0.8,
            "T_hi": 0.75,
            "rho": 0.4,
            "symmetric_split": 0.3,
            "submode": 0,
            "snap": 0,
        }
        original_params = dict(params)
        edge_width_um = 0.2
        mask = box(self.wavelengths_um, 5.0, 7.0, edge_width_um)
        expected_reflectance = 0.1 + 0.1 * mask
        expected_transmittance = 0.75 * (1.0 - mask)

        # when
        smooth_target = self.family.render(
            wavelengths_um=self.wavelengths_um,
            params=params,
            variant=SMOOTH_VARIANT,
            w=edge_width_um,
        )
        hard_target = self.family.render(
            wavelengths_um=self.wavelengths_um,
            params=params,
            variant=HARD_VARIANT,
            w=None,
        )

        # then
        self.assertEqual(params, original_params)
        np.testing.assert_allclose(
            smooth_target[:, 0], expected_reflectance, atol=1e-7, rtol=0.0
        )
        np.testing.assert_allclose(
            smooth_target[:, 1], expected_transmittance, atol=1e-7, rtol=0.0
        )
        self.assertFalse(np.array_equal(smooth_target, hard_target))
        np.testing.assert_array_equal(
            smooth_target.sum(axis=1, dtype=np.float32),
            np.ones(self.wavelengths_um.shape[0], dtype=np.float32),
        )

    def test_render_rejects_non_binary_flags(self) -> None:
        # given
        params = {
            "lambda1": 5.0,
            "band_width": 2.0,
            "A_blk": 0.8,
            "T_hi": 0.75,
            "rho": 0.4,
            "symmetric_split": 0.3,
            "submode": 0.5,
            "snap": 0,
        }

        # when
        with self.assertRaises(ValueError) as context:
            self.family.render(
                wavelengths_um=self.wavelengths_um,
                params=params,
                variant=HARD_VARIANT,
                w=None,
            )

        # then
        self.assertEqual(
            str(context.exception),
            "Target family flag submode must be 0 or 1. Received 0.5.",
        )

    def test_render_requires_all_routing_parameters(self) -> None:
        # given
        params = {
            "lambda1": 5.0,
            "band_width": 2.0,
            "A_blk": 0.8,
            "T_hi": 0.75,
            "rho": 0.4,
            "submode": 0,
            "snap": 0,
        }

        # when
        with self.assertRaises(ValueError) as context:
            self.family.render(
                wavelengths_um=self.wavelengths_um,
                params=params,
                variant=HARD_VARIANT,
                w=None,
            )

        # then
        self.assertEqual(
            str(context.exception),
            "Missing target family parameter: symmetric_split.",
        )


if __name__ == "__main__":
    unittest.main()

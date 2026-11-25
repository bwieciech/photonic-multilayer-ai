import unittest

import numpy as np
from scipy.special import expit

from multilayerai.targets.target_families import (
    HARD_VARIANT,
    SMOOTH_VARIANT,
    build_boxy_target_family_library,
)


class TestBoxyTargetSpectra(unittest.TestCase):
    def test_three_band_plateaus_assign_shared_edges_to_the_following_band(
        self,
    ) -> None:
        # given
        wavelengths_um = np.array([2.8, 3.0, 4.8, 5.0, 5.2, 7.8, 8.0, 8.2, 14.0, 14.2])
        family = build_boxy_target_family_library()["F1"]
        levels = {"A_35": 0.17, "A_58": 0.43, "A_814": 0.81}
        edge_width_um = 0.2
        hard = np.array([0.0, 0.17, 0.17, 0.43, 0.43, 0.43, 0.81, 0.81, 0.81, 0.0])
        smooth = sum(
            level
            * expit((wavelengths_um - left) / edge_width_um)
            * expit((right - wavelengths_um) / edge_width_um)
            for left, right, level in (
                (3.0, 5.0, 0.17),
                (5.0, 8.0, 0.43),
                (8.0, 14.0, 0.81),
            )
        )

        # when
        hard_rta = family.render(wavelengths_um, levels, HARD_VARIANT, None)
        smooth_rta = family.render(
            wavelengths_um, levels, SMOOTH_VARIANT, edge_width_um
        )

        # then
        for result, absorptance in ((hard_rta, hard), (smooth_rta, smooth)):
            expected = np.column_stack(
                (1 - absorptance, np.zeros_like(wavelengths_um), absorptance)
            )
            np.testing.assert_allclose(result, expected, atol=1e-7, rtol=0)
            self.assertEqual(result.dtype, np.float32)

    def test_single_band_notch_and_two_band_rta_match_their_requested_levels(
        self,
    ) -> None:
        # given
        wavelengths_um = np.array([4.8, 5.0, 5.2, 6.8, 7.0, 7.2, 8.0, 8.2, 9.0, 9.2])
        edge_width_um = 0.2
        first_hard_mask = np.array([0.0, 1, 1, 1, 1, 0, 0, 0, 0, 0])
        pair_hard_mask = np.array([0.0, 1, 1, 1, 0, 0, 1, 1, 1, 0])
        first_smooth_mask = expit((wavelengths_um - 5) / edge_width_um) * expit(
            (7 - wavelengths_um) / edge_width_um
        )
        second_smooth_mask = expit((wavelengths_um - 8) / edge_width_um) * expit(
            (9 - wavelengths_um) / edge_width_um
        )
        single_band_params = {
            "lambda1": 5.0,
            "lambda2": 7.0,
            "A_hi": 0.73,
            "A_lo": 0.18,
        }
        notch_params = {"lambda1": 5.0, "lambda2": 7.0, "A_notch": 0.18, "A_base": 0.73}
        two_band_params = {
            "lambda1_a": 5.0,
            "lambda2_a": 7.0,
            "lambda1_b": 8.0,
            "lambda2_b": 9.0,
            "A_hi": 0.73,
            "A_lo": 0.18,
        }
        families = build_boxy_target_family_library()
        for family_name, params, hard, smooth in (
            (
                "F2",
                single_band_params,
                0.18 + 0.55 * first_hard_mask,
                0.18 + 0.55 * first_smooth_mask,
            ),
            (
                "F3",
                single_band_params,
                0.18 + 0.55 * first_hard_mask,
                0.18 + 0.55 * first_smooth_mask,
            ),
            (
                "F4a",
                notch_params,
                0.73 - 0.55 * first_hard_mask,
                0.73 - 0.55 * first_smooth_mask,
            ),
            (
                "F4b",
                two_band_params,
                0.18 + 0.55 * pair_hard_mask,
                0.18 + 0.55 * np.maximum(first_smooth_mask, second_smooth_mask),
            ),
        ):
            for variant, edge_width, expected_absorptance in (
                (HARD_VARIANT, None, hard),
                (SMOOTH_VARIANT, edge_width_um, smooth),
            ):
                with self.subTest(family=family_name, variant=variant):
                    # when
                    rta = families[family_name].render(
                        wavelengths_um, params, variant, edge_width
                    )

                    # then
                    expected = np.column_stack(
                        (
                            1 - expected_absorptance,
                            np.zeros_like(wavelengths_um),
                            expected_absorptance,
                        )
                    )
                    np.testing.assert_allclose(rta, expected, rtol=0, atol=1e-7)
                    self.assertEqual(rta.dtype, np.float32)

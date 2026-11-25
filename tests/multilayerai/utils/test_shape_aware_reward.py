import unittest

import numpy as np

from multilayerai.utils.tmm import (
    compute_band_contrast_reward,
    compute_l1_reward,
    compute_reward,
    compute_shape_aware_reward,
)


def build_two_level_target(num_wavelengths: int = 111) -> np.ndarray:
    wavelengths = np.linspace(3.0, 14.0, num_wavelengths)
    absorptivity = np.where((wavelengths > 5.0) & (wavelengths < 8.0), 1.0, 0.0)
    transmittance = np.zeros_like(wavelengths)
    reflectance = 1.0 - absorptivity - transmittance
    return np.stack((reflectance, transmittance, absorptivity), axis=-1)


class TestShapeAwareReward(unittest.TestCase):
    def test_default_rewards_preserve_each_spectrum_when_scoring_a_mixed_float32_batch(
        self,
    ) -> None:
        # given
        target = np.array(
            [
                [
                    [0.18, 0.58, 0.24],
                    [0.23, 0.32, 0.45],
                    [0.57, 0.39, 0.04],
                    [0.31, 0.21, 0.48],
                ],
                [
                    [0.90, 0.07, 0.03],
                    [0.82, 0.12, 0.06],
                    [0.63, 0.11, 0.26],
                    [0.77, 0.02, 0.21],
                ],
            ],
            dtype=np.float32,
        )
        simulated = np.array(
            [
                [
                    [0.25, 0.60, 0.15],
                    [0.38, 0.39, 0.23],
                    [0.31, 0.16, 0.53],
                    [0.56, 0.30, 0.14],
                ],
                [
                    [0.51, 0.30, 0.19],
                    [0.76, 0.15, 0.09],
                    [0.45, 0.25, 0.30],
                    [0.40, 0.29, 0.31],
                ],
            ],
            dtype=np.float32,
        )
        for mode, scorer, weights in (
            (
                "shape_aware",
                compute_shape_aware_reward,
                {"l1_weight": 1.0, "shape_weight": 0.5},
            ),
            (
                "band_contrast",
                compute_band_contrast_reward,
                {"l1_weight": 1.0, "shape_weight": 0.5, "band_weight": 0.5},
            ),
        ):
            expected = [
                scorer(t[None].astype(float), s[None].astype(float), **weights)[0]
                for t, s in zip(target, simulated)
            ]

            # when
            direct = scorer(target, simulated)
            dispatched = compute_reward(target, simulated, reward_mode=mode)

            # then
            for reward in (direct, dispatched):
                self.assertEqual(reward.shape, (2,))
                np.testing.assert_allclose(reward, expected, atol=1e-14, rtol=0)

    def test_channel_weighted_shape_and_median_band_rewards_match_three_channel_example(
        self,
    ) -> None:
        # given
        target = (
            np.array([[10, 70, 20], [30, 40, 30], [30, 20, 50], [80, 10, 10]]) / 100
        )
        simulated = (
            np.array([[25, 60, 15], [38, 39, 23], [31, 16, 53], [56, 30, 14]]) / 100
        )
        epsilon = 0.03
        absolute_error = 102 / (100 * 12)
        # Centered sums of squares and products, in original percentage units.
        target_squares = np.array([2675, 2100, 875])
        predicted_squares = np.array([541, 1020.75, 1002.75])
        cross_products = np.array([1175, 1305, 892.5])
        cosine = cross_products / (
            np.sqrt(target_squares * predicted_squares) + epsilon * 100**2
        )
        variances = target_squares / (4 * 100**2)
        channel_weights = variances / (sum(variances) + epsilon)
        shape_score = np.dot(channel_weights, cosine)
        # Reflectance has a tie at the median. Its high band includes three bins.
        high_errors = (
            np.array([15 / (3 + epsilon), 11 / (2 + epsilon), 4 / (2 + epsilon)]) / 100
        )
        low_errors = (
            np.array([15 / (1 + epsilon), 16 / (2 + epsilon), 1 / (2 + epsilon)]) / 100
        )
        band_error = np.dot(channel_weights, high_errors + low_errors)
        expected_shape = -1.3 * absolute_error + 0.6 * shape_score
        expected_band = expected_shape - 1.7 * band_error
        inputs = dict(
            target_rta=target[None],
            sim_rta=simulated[None],
            l1_weight=1.3,
            shape_weight=0.6,
            epsilon=epsilon,
        )

        # when
        shape = compute_shape_aware_reward(**inputs)
        band = compute_band_contrast_reward(**inputs, band_weight=1.7)
        penalized = compute_band_contrast_reward(
            **inputs,
            band_weight=1.7,
            is_valid=np.array([False]),
            is_finished=np.array([False]),
            invalid_penalty=-0.4,
            unfinished_penalty=-0.8,
        )

        # then
        for actual, expected in (
            (shape, expected_shape),
            (band, expected_band),
            (penalized, expected_band - 1.2),
        ):
            self.assertEqual(actual.shape, (1,))
            np.testing.assert_allclose(actual, [expected], atol=1e-14, rtol=0)

    def test_shape_rewards_reject_different_batch_sizes_even_if_broadcastable(
        self,
    ) -> None:
        # given
        target = np.full((2, 4, 3), 1 / 3)
        simulated = target[:1]

        # when & then
        for reward in (compute_shape_aware_reward, compute_band_contrast_reward):
            with (
                self.subTest(reward=reward.__name__),
                self.assertRaisesRegex(ValueError, "shapes must match"),
            ):
                reward(target, simulated)

    def test_perfect_prediction_scores_full_shape_bonus(self):
        # given
        target = build_two_level_target()[np.newaxis]

        # when
        reward = compute_shape_aware_reward(
            target, target.copy(), l1_weight=1.0, shape_weight=0.5
        )

        # then
        self.assertAlmostEqual(float(reward[0]), 0.5, places=4)

    def test_flat_mean_prediction_scores_zero_shape_bonus(self):
        # given
        target = build_two_level_target()[np.newaxis]
        flat = np.tile(target.mean(axis=1, keepdims=True), (1, target.shape[1], 1))

        # when
        reward = compute_shape_aware_reward(
            target, flat, l1_weight=1.0, shape_weight=0.5
        )

        # then
        expected_l1 = float(np.abs(target - flat).mean())
        self.assertAlmostEqual(float(reward[0]), -expected_l1, places=4)

    def test_correct_shape_low_amplitude_beats_flat_under_shape_reward(self):
        # given
        target = build_two_level_target()[np.newaxis]
        low_amplitude = target * 0.5
        flat = np.tile(target.mean(axis=1, keepdims=True), (1, target.shape[1], 1))

        # when
        reward_low = compute_shape_aware_reward(target, low_amplitude)
        reward_flat = compute_shape_aware_reward(target, flat)

        # then
        self.assertGreater(float(reward_low[0]), float(reward_flat[0]))
        self.assertGreater(float(reward_low[0]), 0.0)

    def test_metal_mirror_gets_no_shape_bonus(self):
        # given
        target = build_two_level_target()[np.newaxis]
        mirror = np.zeros_like(target)
        mirror[..., 0] = 1.0

        # when
        reward = compute_shape_aware_reward(target, mirror)

        # then
        expected_l1 = float(np.abs(target - mirror).mean())
        self.assertAlmostEqual(float(reward[0]), -expected_l1, places=4)

    def test_shape_bonus_widens_gap_between_good_and_degenerate(self):
        # given
        target = build_two_level_target()[np.newaxis]
        good = target * 0.5
        mirror = np.zeros_like(target)
        mirror[..., 0] = 1.0

        # when
        l1_gap = float(
            compute_l1_reward(target, good)[0] - compute_l1_reward(target, mirror)[0]
        )
        shape_gap = float(
            compute_shape_aware_reward(target, good)[0]
            - compute_shape_aware_reward(target, mirror)[0]
        )

        # then
        self.assertGreater(shape_gap, l1_gap)

    def test_shape_aware_reward_applies_validity_penalties_per_sample(self):
        # given
        target = np.repeat(build_two_level_target()[np.newaxis], 2, axis=0)
        expected = np.array([-1.5, -1.0], dtype=float)

        # when
        reward = compute_shape_aware_reward(
            target,
            target.copy(),
            is_valid=np.array([[1], [0]], dtype=np.int8),
            is_finished=np.array([[0], [1]], dtype=np.int8),
            invalid_penalty=-1.5,
            unfinished_penalty=-2.0,
            shape_weight=0.5,
        )

        # then
        np.testing.assert_allclose(reward, expected, rtol=0.0, atol=1e-4)

    def test_shape_aware_reward_rejects_missing_or_mismatched_penalty_masks(self):
        # given
        target = np.repeat(build_two_level_target()[np.newaxis], 2, axis=0)

        # when / then
        with self.assertRaises(ValueError) as context:
            _ = compute_shape_aware_reward(target, target.copy(), invalid_penalty=-1.0)
        self.assertEqual(
            str(context.exception),
            "is_valid must be provided when invalid_penalty is non-zero.",
        )

        with self.assertRaises(ValueError) as context:
            _ = compute_shape_aware_reward(
                target,
                target.copy(),
                is_valid=np.array([True]),
                invalid_penalty=-1.0,
            )
        self.assertEqual(
            str(context.exception),
            "is_valid must match the batch dimension of the reward.",
        )

        with self.assertRaises(ValueError) as context:
            _ = compute_shape_aware_reward(
                target, target.copy(), unfinished_penalty=-1.0
            )
        self.assertEqual(
            str(context.exception),
            "is_finished must be provided when unfinished_penalty is non-zero.",
        )

        with self.assertRaises(ValueError) as context:
            _ = compute_shape_aware_reward(
                target,
                target.copy(),
                is_finished=np.array([True]),
                unfinished_penalty=-1.0,
            )
        self.assertEqual(
            str(context.exception),
            "is_finished must match the batch dimension of the reward.",
        )

    def test_compute_reward_dispatches_to_l1_mode(self):
        # given
        target = build_two_level_target()[np.newaxis]
        prediction = target * 0.7

        # when
        dispatched = compute_reward(target, prediction)
        direct = compute_l1_reward(target, prediction)

        # then
        np.testing.assert_allclose(dispatched, direct)

    def test_compute_reward_dispatches_to_shape_aware_mode(self):
        # given
        target = build_two_level_target()[np.newaxis]
        prediction = target * 0.7

        # when
        dispatched = compute_reward(
            target, prediction, reward_mode="shape_aware", shape_weight=0.5
        )
        direct = compute_shape_aware_reward(target, prediction, shape_weight=0.5)

        # then
        np.testing.assert_allclose(dispatched, direct)

    def test_compute_reward_raises_on_unknown_mode(self):
        # given
        target = build_two_level_target()[np.newaxis]

        # when & then
        with self.assertRaisesRegex(ValueError, "unknown"):
            compute_reward(target, target.copy(), reward_mode="unknown")

    def test_band_contrast_penalizes_out_of_band_leak_more_than_shape(self):
        # given
        target = build_two_level_target()[np.newaxis]
        wavelengths = np.linspace(3.0, 14.0, target.shape[1])
        long_window = (wavelengths >= 8.0) & (wavelengths <= 14.0)
        clean = target.copy()
        leak = target.copy()
        leak[0, long_window, 2] = 0.3
        leak[0, long_window, 0] = 1.0 - 0.3

        # when
        shape_gap = float(
            compute_shape_aware_reward(target, clean)[0]
            - compute_shape_aware_reward(target, leak)[0]
        )
        band_gap = float(
            compute_band_contrast_reward(target, clean)[0]
            - compute_band_contrast_reward(target, leak)[0]
        )

        # then
        self.assertGreater(band_gap, shape_gap)

    def test_band_contrast_perfect_prediction_matches_shape_perfect(self):
        # given
        target = build_two_level_target()[np.newaxis]

        # when
        reward = compute_band_contrast_reward(
            target, target.copy(), shape_weight=0.5, band_weight=0.5
        )

        # then
        self.assertAlmostEqual(float(reward[0]), 0.5, places=4)

    def test_compute_reward_dispatches_to_band_contrast_mode(self):
        # given
        target = build_two_level_target()[np.newaxis]
        prediction = target * 0.7

        # when
        dispatched = compute_reward(
            target, prediction, reward_mode="band_contrast", band_weight=0.5
        )
        direct = compute_band_contrast_reward(target, prediction, band_weight=0.5)

        # then
        np.testing.assert_allclose(dispatched, direct)


if __name__ == "__main__":
    unittest.main()

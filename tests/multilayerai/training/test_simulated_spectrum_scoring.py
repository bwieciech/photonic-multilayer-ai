import unittest

import numpy as np
import torch

from multilayerai.training.simulated_spectrum_scoring import score_simulated_spectra
from multilayerai.utils.tmm import compute_l1_reward, compute_shape_aware_reward
from tests.multilayerai.training.rl_reward_test_support import (
    build_rta_from_absorptivity,
)


class TestScoreSimulatedSpectra(unittest.TestCase):
    def setUp(self) -> None:
        target = build_rta_from_absorptivity(
            np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
        )
        self.finite_simulation = build_rta_from_absorptivity(
            np.array([0.25, 0.25, 0.25, 0.5, 0.5, 0.5], dtype=np.float64)
        )
        self.non_finite_simulation = self.finite_simulation.copy()
        self.non_finite_simulation[2, 0] = np.nan
        self.targets = np.repeat(target[None, :, :], repeats=3, axis=0)
        self.simulations = np.stack(
            [
                self.finite_simulation,
                self.non_finite_simulation,
                np.full_like(self.finite_simulation, 1.0 / 3.0),
            ],
            axis=0,
        )

    def test_finite_rows_receive_configured_and_l1_rewards(self) -> None:
        # given
        finite_rows = np.array([0, 2])
        expected_configured = compute_shape_aware_reward(
            self.targets[finite_rows],
            self.simulations[finite_rows],
            l1_weight=0.4,
            shape_weight=1.3,
        )
        expected_l1 = compute_l1_reward(
            self.targets[finite_rows], self.simulations[finite_rows]
        )

        # when
        reward_scores = score_simulated_spectra(
            target_rta=self.targets,
            simulated_rta=self.simulations,
            non_finite_reward=-1.0,
            reward_mode="shape_aware",
            l1_weight=0.4,
            shape_weight=1.3,
            band_weight=0.2,
        )

        # then
        self.assertEqual(reward_scores.batch_size, torch.Size([3]))
        self.assertEqual(reward_scores.configured_rewards.dtype, torch.float32)
        self.assertEqual(reward_scores.l1_rewards.dtype, torch.float32)
        torch.testing.assert_close(
            reward_scores.is_finite, torch.tensor([True, False, True])
        )
        torch.testing.assert_close(
            reward_scores.configured_rewards[finite_rows],
            torch.as_tensor(expected_configured, dtype=torch.float32),
        )
        torch.testing.assert_close(
            reward_scores.l1_rewards[finite_rows],
            torch.as_tensor(expected_l1, dtype=torch.float32),
        )

    def test_non_finite_row_receives_fallback_reward_and_no_l1_score(self) -> None:
        # given
        non_finite_reward = -1.0

        # when
        reward_scores = score_simulated_spectra(
            target_rta=self.targets,
            simulated_rta=self.simulations,
            non_finite_reward=non_finite_reward,
            reward_mode="l1",
            l1_weight=1.0,
            shape_weight=0.5,
            band_weight=0.5,
        )

        # then
        self.assertEqual(float(reward_scores.configured_rewards[1]), -1.0)
        self.assertTrue(bool(torch.isnan(reward_scores.l1_rewards[1])))
        self.assertTrue(
            bool(torch.isfinite(reward_scores.finite_configured_rewards()).all())
        )

    def test_all_non_finite_rows_only_receive_fallback_reward(self) -> None:
        # given
        simulations = np.stack(
            [self.non_finite_simulation, np.full_like(self.finite_simulation, np.inf)],
            axis=0,
        )

        # when
        reward_scores = score_simulated_spectra(
            target_rta=self.targets[:2],
            simulated_rta=simulations,
            non_finite_reward=0.0,
            reward_mode="band_contrast",
            l1_weight=1.0,
            shape_weight=0.5,
            band_weight=0.5,
        )

        # then
        torch.testing.assert_close(
            reward_scores.configured_rewards, torch.zeros(2, dtype=torch.float32)
        )
        self.assertTrue(bool(torch.isnan(reward_scores.l1_rewards).all()))
        self.assertEqual(reward_scores.count_non_finite(), 2)


if __name__ == "__main__":
    unittest.main()

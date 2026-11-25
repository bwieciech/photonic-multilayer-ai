import unittest

import torch

from multilayerai.training.reward_scores import RewardScores


class TestRewardScores(unittest.TestCase):
    def setUp(self) -> None:
        self.reward_scores = RewardScores(
            configured_rewards=torch.tensor([-0.2, -1.0, -0.4], dtype=torch.float32),
            l1_rewards=torch.tensor([-0.1, float("nan"), -0.3], dtype=torch.float32),
            is_finite=torch.tensor([True, False, True]),
            batch_size=[3],
        )

    def test_finite_configured_rewards_keep_only_finite_spectrum_rows(self) -> None:
        # given
        reward_scores = self.reward_scores

        # when
        finite_rewards = reward_scores.finite_configured_rewards()

        # then
        torch.testing.assert_close(
            finite_rewards, torch.tensor([-0.2, -0.4], dtype=torch.float32)
        )

    def test_finite_l1_rewards_drop_the_unscored_row(self) -> None:
        # given
        reward_scores = self.reward_scores

        # when
        finite_l1_rewards = reward_scores.finite_l1_rewards()

        # then
        torch.testing.assert_close(
            finite_l1_rewards, torch.tensor([-0.1, -0.3], dtype=torch.float32)
        )

    def test_count_non_finite_returns_number_of_unscored_rows(self) -> None:
        # given
        reward_scores = self.reward_scores

        # when
        non_finite_count = reward_scores.count_non_finite()

        # then
        self.assertEqual(non_finite_count, 1)
        self.assertIsInstance(non_finite_count, int)


if __name__ == "__main__":
    unittest.main()

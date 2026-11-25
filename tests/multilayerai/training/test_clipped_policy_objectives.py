import copy
import math
import unittest

import torch

from multilayerai.training.wrappers.grpo_inverse_designer_training_wrapper import (
    GRPOInverseDesignerTrainingWrapper,
)
from multilayerai.training.wrappers.ppo_inverse_designer_training_wrapper import (
    PPOInverseDesignerTrainingWrapper,
)
from tests.multilayerai.training.rl_reward_test_support import build_validation_model


class TestClippedPolicyObjectives(unittest.TestCase):
    def setUp(self) -> None:
        self.model = build_validation_model()
        self.settings = {
            "optimizer": torch.optim.Adam(self.model.parameters()),
            "indices_to_alias": {0: "Air", 1: "Glass", 2: "Film"},
            "refractive_indices_by_alias": {},
            "wavelengths_um": [3.0],
            "t_min_um": 0.1,
            "t_max_um": 0.5,
            "padding_idx": 3,
            "start_of_structure_idx": 4,
            "end_of_structure_idx": 5,
            "air_material_idx": 0,
            "max_steps": 2,
            "clip_eps": 0.2,
            "entropy_coef": 0.125,
        }
        ratios = torch.tensor([[1.5, 0.5], [1.1, 0.2]])
        self.old_log_probability = torch.full_like(ratios, -2.0)
        self.new_log_probability = (
            self.old_log_probability + ratios.log()
        ).requires_grad_()
        self.advantages = torch.tensor([[2.0, -3.0], [4.0, 99.0]])
        self.entropy = torch.tensor([[1.0, 0.5], [0.25, 80.0]])
        self.active_tokens = torch.tensor([[True, True], [True, False]])
        self.expected_entropy = 1.75 / 3
        self.expected_approximate_kl = -math.log(1.5 * 0.5 * 1.1) / 3

    def test_extreme_half_precision_likelihood_ratios_remain_bounded_in_both_objectives(
        self,
    ) -> None:
        # given
        settings = self.settings | {"entropy_coef": 0.0}
        ppo = PPOInverseDesignerTrainingWrapper(**settings, value_coef=0.0)
        grpo = GRPOInverseDesignerTrainingWrapper(
            **settings,
            reference_model=copy.deepcopy(self.model),
            group_size=2,
            beta=0.0,
        )
        old = torch.zeros((1, 1), dtype=torch.float16)
        zero = torch.zeros((1, 1))
        active = torch.ones((1, 1), dtype=torch.bool)
        for new_log_probability, advantage, expected in (
            (100.0, -1.0, math.exp(20.0)),
            (-100.0, 1.0, -math.exp(-20.0)),
        ):
            with self.subTest(new_log_probability=new_log_probability):
                new = torch.full_like(old, new_log_probability)
                advantages = torch.full_like(zero, advantage)

                # when
                ppo_losses = ppo._compute_ppo_losses(
                    new, old, zero, zero, advantages, zero, active
                )
                grpo_losses = grpo._compute_grpo_losses(
                    new, old, advantages, zero, zero, active
                )

                # then
                for losses in (ppo_losses, grpo_losses):
                    torch.testing.assert_close(
                        losses["policy_loss"],
                        torch.tensor(expected),
                        rtol=1e-6,
                        atol=0.0,
                    )

    def test_clip_fraction_counts_only_ratios_strictly_outside_clip_interval(
        self,
    ) -> None:
        # given
        settings = self.settings | {"clip_eps": 0.5}
        ppo = PPOInverseDesignerTrainingWrapper(**settings)
        grpo = GRPOInverseDesignerTrainingWrapper(
            **settings, reference_model=copy.deepcopy(self.model), group_size=2
        )
        new = torch.tensor([[0.5, 1.5, 2.0]]).log()
        zero = torch.zeros_like(new)
        active = torch.ones_like(new, dtype=torch.bool)

        # when
        ppo_losses = ppo._compute_ppo_losses(new, zero, zero, zero, zero, zero, active)
        grpo_losses = grpo._compute_grpo_losses(new, zero, zero, zero, zero, active)

        # then
        self.assertAlmostEqual(ppo_losses["clip_fraction"].item(), 1 / 3)
        self.assertAlmostEqual(grpo_losses["clip_fraction"].item(), 1 / 3)

    def test_thickness_log_likelihood_is_a_normalized_density_in_physical_units(
        self,
    ) -> None:
        # given
        wrappers = (
            PPOInverseDesignerTrainingWrapper(**self.settings),
            GRPOInverseDesignerTrainingWrapper(
                **self.settings, reference_model=copy.deepcopy(self.model), group_size=2
            ),
        )
        thickness = torch.tensor([0.16, 0.4], dtype=torch.float64, requires_grad=True)
        alpha = torch.tensor([2.5, 4.0], dtype=thickness.dtype)
        beta = torch.tensor([3.0, 1.5], dtype=thickness.dtype)
        interval = 0.4
        unit = (thickness - 0.1) / interval
        expected = torch.distributions.Beta(alpha, beta).log_prob(unit) - math.log(
            interval
        )
        expected_slope = ((alpha - 1) / unit - (beta - 1) / (1 - unit)) / interval

        for wrapper in wrappers:
            with self.subTest(wrapper=type(wrapper).__name__):
                # when
                score = wrapper._beta_log_prob_physical(
                    thickness, alpha, beta, thickness.device, thickness.dtype
                )
                (slope,) = torch.autograd.grad(score.sum(), thickness)

                # then
                self.assertEqual(score.shape, thickness.shape)
                torch.testing.assert_close(score, expected)
                torch.testing.assert_close(slope, expected_slope)

    def test_ppo_clips_both_signs_and_averages_only_active_tokens(self) -> None:
        # given
        wrapper = PPOInverseDesignerTrainingWrapper(**self.settings, value_coef=0.75)
        values = torch.tensor([[2.0, -1.0], [3.0, 10.0]], requires_grad=True)
        returns = torch.tensor([[0.0, 2.0], [1.0, 60.0]])
        # The three active surrogates are 1.2*2, 0.8*(-3), and 1.1*4.
        expected_policy = -4.4 / 3
        expected_value = (2**2 + (-3) ** 2 + 2**2) / 6

        # when
        losses = wrapper._compute_ppo_losses(
            self.new_log_probability,
            self.old_log_probability,
            values,
            returns,
            self.advantages,
            self.entropy,
            self.active_tokens,
        )
        losses["loss"].backward()

        # then
        expected = {
            "policy_loss": expected_policy,
            "value_loss": expected_value,
            "entropy": self.expected_entropy,
            "approx_kl": self.expected_approximate_kl,
            "clip_fraction": 2 / 3,
            "loss": expected_policy
            + 0.75 * expected_value
            - 0.125 * self.expected_entropy,
        }
        for key, value in expected.items():
            with self.subTest(metric=key):
                torch.testing.assert_close(losses[key], torch.tensor(value))
        torch.testing.assert_close(
            self.new_log_probability.grad, torch.tensor([[0.0, 0.0], [-4.4 / 3, 0.0]])
        )
        torch.testing.assert_close(
            values.grad, torch.tensor([[0.5, -0.75], [0.5, 0.0]])
        )

    def test_grpo_averages_trajectories_and_applies_reference_kl_and_entropy(
        self,
    ) -> None:
        # given
        wrapper = GRPOInverseDesignerTrainingWrapper(
            **self.settings,
            reference_model=copy.deepcopy(self.model),
            group_size=2,
            beta=0.4,
        )
        reference_kl = torch.tensor([[0.9, 0.3], [0.6, 90.0]], requires_grad=True)
        expected_policy = -((2.4 - 2.4) / 2 + 4.4) / 2

        # when
        losses = wrapper._compute_grpo_losses(
            self.new_log_probability,
            self.old_log_probability,
            self.advantages,
            self.entropy,
            reference_kl,
            self.active_tokens,
        )
        losses["loss"].backward()

        # then
        expected = {
            "policy_loss": expected_policy,
            "kl_ref": 0.6,
            "entropy": self.expected_entropy,
            "approx_kl": self.expected_approximate_kl,
            "clip_fraction": 2 / 3,
            "loss": expected_policy + 0.4 * 0.6 - 0.125 * self.expected_entropy,
        }
        for key, value in expected.items():
            with self.subTest(metric=key):
                torch.testing.assert_close(losses[key], torch.tensor(value))
        torch.testing.assert_close(
            self.new_log_probability.grad, torch.tensor([[0.0, 0.0], [-2.2, 0.0]])
        )
        torch.testing.assert_close(
            reference_kl.grad, torch.tensor([[0.4 / 3, 0.4 / 3], [0.4 / 3, 0.0]])
        )

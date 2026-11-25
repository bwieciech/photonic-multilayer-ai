import copy
import unittest
from unittest.mock import patch

import numpy as np
import torch
from numpy.typing import NDArray

from multilayerai.training.wrappers.dpo_inverse_designer_training_wrapper import (
    DPOInverseDesignerTrainingWrapper,
)
from multilayerai.utils.tmm import (
    compute_band_contrast_reward,
    compute_l1_reward,
    compute_shape_aware_reward,
)
from tests.multilayerai.training.test_dpo_inverse_designer_training_wrapper import (
    DummyTwoCandidateInverseDesigner,
    build_configured_synthetic_ranking_wrapper,
)


def build_rta_from_absorptivity(
    absorptivity: NDArray[np.float64],
) -> NDArray[np.float64]:
    return np.stack(
        [1.0 - absorptivity, np.zeros_like(absorptivity), absorptivity], axis=-1
    )


class TestDPORewardRanking(unittest.TestCase):
    def test_default_reward_mode_ranks_candidates_with_previous_l1_behavior(
        self,
    ) -> None:
        # given
        candidate_materials = torch.tensor(
            [[0, 1, 2, 5], [0, 2, 1, 5]], dtype=torch.long
        )
        candidate_thicknesses = torch.tensor(
            [[0.0, 0.4, 0.6, 0.0], [0.0, 0.6, 0.4, 0.0]],
            dtype=torch.float32,
        )
        model = DummyTwoCandidateInverseDesigner(
            num_tokens=6,
            padding_idx=3,
            end_of_structure_idx=5,
            candidates_materials=candidate_materials,
            candidates_thicknesses=candidate_thicknesses,
        )

        # when
        wrapper = DPOInverseDesignerTrainingWrapper(
            optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
            reference_model=copy.deepcopy(model).eval(),
            indices_to_alias={0: "Air", 1: "Mat1", 2: "Mat2"},
            refractive_indices_by_alias={
                "Air": lambda wavelength_um: 1.0,
                "Mat1": lambda wavelength_um: 1.5,
                "Mat2": lambda wavelength_um: 2.0,
            },
            wavelengths_um=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            t_min_um=0.1,
            t_max_um=1.1,
            padding_idx=3,
            start_of_structure_idx=4,
            end_of_structure_idx=5,
            air_material_idx=0,
            max_steps=4,
            num_candidates=2,
        )

        # then
        self.assertEqual(wrapper._reward_mode, "l1")
        self.assertEqual(wrapper._reward_l1_weight, 1.0)
        self.assertEqual(wrapper._reward_shape_weight, 0.5)
        self.assertEqual(wrapper._reward_band_weight, 0.5)

        # given
        target = build_rta_from_absorptivity(
            np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
        )
        simulations = np.stack(
            [
                target,
                build_rta_from_absorptivity(np.full((6,), 0.5, dtype=np.float64)),
            ],
            axis=0,
        )
        repeated_target = np.repeat(target[np.newaxis, :, :], repeats=2, axis=0)
        expected_rewards = compute_l1_reward(repeated_target, simulations).astype(
            np.float32
        )

        with patch(
            "multilayerai.training.wrappers."
            "dpo_inverse_designer_training_wrapper.compute_rta_norm",
            return_value=simulations,
        ):
            # when
            pairs = wrapper._construct_preference_pairs(
                model=model,
                rta_targets=torch.as_tensor(target, dtype=torch.float32).unsqueeze(0),
            )

        # then
        self.assertEqual(int(pairs.rta_targets.shape[0]), 1)
        self.assertTrue(torch.equal(pairs.winner_materials[0], candidate_materials[0]))
        self.assertTrue(torch.equal(pairs.loser_materials[0], candidate_materials[1]))
        self.assertTrue(
            torch.equal(
                pairs.winner_rewards,
                torch.as_tensor(expected_rewards[[0]], dtype=torch.float32),
            )
        )
        self.assertTrue(
            torch.equal(
                pairs.loser_rewards,
                torch.as_tensor(expected_rewards[[1]], dtype=torch.float32),
            )
        )

    def test_band_contrast_reward_ranks_equal_l1_candidate_by_band_structure(
        self,
    ) -> None:
        # given
        candidate_materials = torch.tensor(
            [[0, 1, 2, 5], [0, 2, 1, 5]], dtype=torch.long
        )
        candidate_thicknesses = torch.tensor(
            [[0.0, 0.4, 0.6, 0.0], [0.0, 0.6, 0.4, 0.0]],
            dtype=torch.float32,
        )
        model = DummyTwoCandidateInverseDesigner(
            num_tokens=6,
            padding_idx=3,
            end_of_structure_idx=5,
            candidates_materials=candidate_materials,
            candidates_thicknesses=candidate_thicknesses,
        )
        reward_l1_weight = 0.25
        reward_shape_weight = 0.75
        reward_band_weight = 1.25
        wrapper = build_configured_synthetic_ranking_wrapper(
            model=model,
            reward_mode="band_contrast",
            reward_l1_weight=reward_l1_weight,
            reward_shape_weight=reward_shape_weight,
            reward_band_weight=reward_band_weight,
        )
        target = build_rta_from_absorptivity(
            np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
        )
        smooth_filled_band = build_rta_from_absorptivity(
            np.array([0.25, 0.25, 0.25, 0.5, 0.5, 0.5], dtype=np.float64)
        )
        comb_like_band = build_rta_from_absorptivity(
            np.array([0.0, 0.25, 1.0, 1.0, 1.0, 0.0], dtype=np.float64)
        )
        simulations = np.stack([smooth_filled_band, comb_like_band], axis=0)
        repeated_target = np.repeat(target[np.newaxis, :, :], repeats=2, axis=0)
        l1_rewards = compute_l1_reward(repeated_target, simulations)
        shaped_rewards = compute_band_contrast_reward(
            repeated_target,
            simulations,
            l1_weight=reward_l1_weight,
            shape_weight=reward_shape_weight,
            band_weight=reward_band_weight,
        )

        with patch(
            "multilayerai.training.wrappers."
            "dpo_inverse_designer_training_wrapper.compute_rta_norm",
            return_value=simulations,
        ):
            # when
            pairs = wrapper._construct_preference_pairs(
                model=model,
                rta_targets=torch.as_tensor(target, dtype=torch.float32).unsqueeze(0),
            )

        # then
        self.assertEqual(float(l1_rewards[0]), float(l1_rewards[1]))
        self.assertGreater(float(shaped_rewards[0]), float(shaped_rewards[1]))
        self.assertTrue(torch.equal(pairs.winner_materials[0], candidate_materials[0]))
        self.assertTrue(torch.equal(pairs.loser_materials[0], candidate_materials[1]))
        self.assertTrue(
            torch.equal(
                pairs.winner_rewards,
                torch.as_tensor(shaped_rewards[[0]], dtype=torch.float32),
            )
        )
        self.assertTrue(
            torch.equal(
                pairs.loser_rewards,
                torch.as_tensor(shaped_rewards[[1]], dtype=torch.float32),
            )
        )

    def test_shape_aware_reward_uses_configured_weights_for_candidate_scoring(
        self,
    ) -> None:
        # given
        candidate_materials = torch.tensor(
            [[0, 1, 2, 5], [0, 2, 1, 5]], dtype=torch.long
        )
        candidate_thicknesses = torch.tensor(
            [[0.0, 0.4, 0.6, 0.0], [0.0, 0.6, 0.4, 0.0]],
            dtype=torch.float32,
        )
        model = DummyTwoCandidateInverseDesigner(
            num_tokens=6,
            padding_idx=3,
            end_of_structure_idx=5,
            candidates_materials=candidate_materials,
            candidates_thicknesses=candidate_thicknesses,
        )
        reward_l1_weight = 0.4
        reward_shape_weight = 1.3
        wrapper = build_configured_synthetic_ranking_wrapper(
            model=model,
            reward_mode="shape_aware",
            reward_l1_weight=reward_l1_weight,
            reward_shape_weight=reward_shape_weight,
            reward_band_weight=0.2,
        )
        target = build_rta_from_absorptivity(
            np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
        )
        simulations = np.stack(
            [
                build_rta_from_absorptivity(
                    np.array([0.25, 0.25, 0.25, 0.5, 0.5, 0.5], dtype=np.float64)
                ),
                build_rta_from_absorptivity(
                    np.array([0.0, 0.25, 1.0, 1.0, 1.0, 0.0], dtype=np.float64)
                ),
            ],
            axis=0,
        )
        repeated_target = np.repeat(target[np.newaxis, :, :], repeats=2, axis=0)
        expected_rewards = compute_shape_aware_reward(
            repeated_target,
            simulations,
            l1_weight=reward_l1_weight,
            shape_weight=reward_shape_weight,
        ).astype(np.float32)

        with patch(
            "multilayerai.training.wrappers."
            "dpo_inverse_designer_training_wrapper.compute_rta_norm",
            return_value=simulations,
        ):
            # when
            rewards = wrapper._simulate_and_score_both(
                materials=candidate_materials,
                thicknesses=candidate_thicknesses,
                rta_targets=torch.as_tensor(repeated_target, dtype=torch.float32),
                device=torch.device("cpu"),
            ).configured_rewards

        # then
        self.assertTrue(
            torch.equal(rewards, torch.as_tensor(expected_rewards, dtype=torch.float32))
        )

    def test_default_scoring_path_preserves_unshaped_l1_reward(self) -> None:
        # given
        candidate_materials = torch.tensor(
            [[0, 1, 2, 5], [0, 2, 1, 5]], dtype=torch.long
        )
        candidate_thicknesses = torch.tensor(
            [[0.0, 0.4, 0.6, 0.0], [0.0, 0.6, 0.4, 0.0]],
            dtype=torch.float32,
        )
        model = DummyTwoCandidateInverseDesigner(
            num_tokens=6,
            padding_idx=3,
            end_of_structure_idx=5,
            candidates_materials=candidate_materials,
            candidates_thicknesses=candidate_thicknesses,
        )
        wrapper = build_configured_synthetic_ranking_wrapper(
            model=model,
            reward_mode="shape_aware",
            reward_l1_weight=0.4,
            reward_shape_weight=1.3,
            reward_band_weight=0.2,
        )
        target = build_rta_from_absorptivity(
            np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
        )
        simulations = np.stack(
            [
                build_rta_from_absorptivity(
                    np.array([0.25, 0.25, 0.25, 0.5, 0.5, 0.5], dtype=np.float64)
                ),
                build_rta_from_absorptivity(
                    np.array([0.0, 0.25, 1.0, 1.0, 1.0, 0.0], dtype=np.float64)
                ),
            ],
            axis=0,
        )
        repeated_target = np.repeat(target[np.newaxis, :, :], repeats=2, axis=0)
        expected_l1_rewards = compute_l1_reward(repeated_target, simulations).astype(
            np.float32
        )
        configured_rewards = compute_shape_aware_reward(
            repeated_target,
            simulations,
            l1_weight=0.4,
            shape_weight=1.3,
        ).astype(np.float32)

        with patch(
            "multilayerai.training.wrappers."
            "dpo_inverse_designer_training_wrapper.compute_rta_norm",
            return_value=simulations,
        ):
            # when
            rewards = wrapper._simulate_and_score_both(
                materials=candidate_materials,
                thicknesses=candidate_thicknesses,
                rta_targets=torch.as_tensor(repeated_target, dtype=torch.float32),
                device=torch.device("cpu"),
            ).l1_rewards

        # then
        self.assertFalse(np.array_equal(expected_l1_rewards, configured_rewards))
        torch.testing.assert_close(
            rewards, torch.as_tensor(expected_l1_rewards, dtype=torch.float32)
        )

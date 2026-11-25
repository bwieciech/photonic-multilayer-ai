import math
import unittest
from typing import Any, Dict, Optional, Tuple
from unittest.mock import patch

import numpy as np
import torch
from numpy.typing import NDArray

from multilayerai.training.wrappers.ppo_inverse_designer_training_wrapper import (
    RolloutStats,
)
from multilayerai.utils.tmm import (
    compute_band_contrast_reward,
    compute_l1_reward,
    compute_shape_aware_reward,
)
from tests.multilayerai.training.rl_reward_test_support import (
    FixedValidationInverseDesigner,
    build_dpo_wrapper,
    build_grpo_wrapper,
    build_ppo_wrapper,
    build_rta_from_absorptivity,
    build_validation_model,
)


PPO_SIMULATOR_PATH = (
    "multilayerai.training.wrappers."
    "ppo_inverse_designer_training_wrapper.compute_rta_norm"
)
GRPO_SIMULATOR_PATH = (
    "multilayerai.training.wrappers."
    "grpo_inverse_designer_training_wrapper.compute_rta_norm"
)


class TestRLRolloutRewards(unittest.TestCase):
    def setUp(self) -> None:
        self.target = build_rta_from_absorptivity(
            np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
        )
        self.simulation = build_rta_from_absorptivity(
            np.array([0.25, 0.25, 0.25, 0.5, 0.5, 0.5], dtype=np.float64)
        )

    def test_dual_score_api_returns_float32_scores_with_batch_metadata(self) -> None:
        # given
        model = build_validation_model()
        wrappers = [
            (
                "ppo",
                build_ppo_wrapper(model=model, reward_mode="band_contrast"),
                "multilayerai.training.wrappers."
                "ppo_inverse_designer_training_wrapper.compute_rta_norm",
            ),
            (
                "grpo",
                build_grpo_wrapper(model=model, reward_mode="band_contrast"),
                "multilayerai.training.wrappers."
                "grpo_inverse_designer_training_wrapper.compute_rta_norm",
            ),
            (
                "dpo",
                build_dpo_wrapper(model=model, reward_mode="band_contrast"),
                "multilayerai.training.wrappers."
                "dpo_inverse_designer_training_wrapper.compute_rta_norm",
            ),
        ]
        materials = torch.tensor([[0, 1, 2, 5], [0, 2, 1, 5]], dtype=torch.long)
        thicknesses = torch.tensor(
            [[0.0, 0.4, 0.6, 0.0], [0.0, 0.6, 0.4, 0.0]],
            dtype=torch.float32,
        )
        second_simulation = build_rta_from_absorptivity(
            np.full((6,), 0.5, dtype=np.float64)
        )
        simulations = np.stack([self.simulation, second_simulation], axis=0)
        target_batch = np.repeat(self.target[None, :, :], repeats=2, axis=0)
        targets = torch.as_tensor(target_batch, dtype=torch.float32)
        expected_configured_rewards = torch.as_tensor(
            compute_band_contrast_reward(
                target_batch,
                simulations,
                l1_weight=0.4,
                shape_weight=1.3,
                band_weight=0.2,
            ),
            dtype=torch.float32,
        )
        expected_l1_rewards = torch.as_tensor(
            compute_l1_reward(target_batch, simulations), dtype=torch.float32
        )

        for method, wrapper, simulator_path in wrappers:
            with (
                self.subTest(method=method),
                patch(simulator_path, return_value=simulations) as simulator_mock,
            ):
                # when
                scores = wrapper._simulate_and_score_both(
                    materials=materials,
                    thicknesses=thicknesses,
                    rta_targets=targets,
                    device=torch.device("cpu"),
                )

                # then
                self.assertEqual(scores.batch_size, torch.Size([2]))
                self.assertEqual(scores.configured_rewards.dtype, torch.float32)
                self.assertEqual(scores.l1_rewards.dtype, torch.float32)
                torch.testing.assert_close(
                    scores.configured_rewards, expected_configured_rewards
                )
                torch.testing.assert_close(scores.l1_rewards, expected_l1_rewards)
                simulator_mock.assert_called_once()

    def test_ppo_and_grpo_single_score_api_returns_configured_reward(self) -> None:
        # given
        model = build_validation_model()
        wrappers = [
            (
                "ppo",
                build_ppo_wrapper(model=model, reward_mode="shape_aware"),
                "multilayerai.training.wrappers."
                "ppo_inverse_designer_training_wrapper.compute_rta_norm",
            ),
            (
                "grpo",
                build_grpo_wrapper(model=model, reward_mode="shape_aware"),
                "multilayerai.training.wrappers."
                "grpo_inverse_designer_training_wrapper.compute_rta_norm",
            ),
        ]
        targets = torch.as_tensor(self.target, dtype=torch.float32)[None]
        materials = torch.tensor([[0, 1, 2, 5]], dtype=torch.long)
        thicknesses = torch.tensor([[0.0, 0.4, 0.6, 0.0]], dtype=torch.float32)
        expected_reward = float(
            compute_shape_aware_reward(
                self.target[None, :, :],
                self.simulation[None, :, :],
                l1_weight=0.4,
                shape_weight=1.3,
            )[0]
        )

        for method, wrapper, simulator_path in wrappers:
            with (
                self.subTest(method=method),
                patch(
                    simulator_path, return_value=self.simulation[None, :, :]
                ) as simulator_mock,
            ):
                # when
                rewards = wrapper._simulate_and_score(
                    materials=materials,
                    thicknesses=thicknesses,
                    rta_targets=targets,
                    device=torch.device("cpu"),
                )

                # then
                self.assertAlmostEqual(float(rewards[0]), expected_reward, places=6)
                simulator_mock.assert_called_once()

    def test_ppo_and_grpo_band_contrast_scoring_uses_band_weight(self) -> None:
        # given
        model = build_validation_model()
        wrappers = [
            (
                "ppo",
                build_ppo_wrapper(model=model, reward_mode="band_contrast"),
                "multilayerai.training.wrappers."
                "ppo_inverse_designer_training_wrapper.compute_rta_norm",
            ),
            (
                "grpo",
                build_grpo_wrapper(model=model, reward_mode="band_contrast"),
                "multilayerai.training.wrappers."
                "grpo_inverse_designer_training_wrapper.compute_rta_norm",
            ),
        ]
        targets = torch.as_tensor(self.target, dtype=torch.float32)[None]
        materials = torch.tensor([[0, 1, 2, 5]], dtype=torch.long)
        thicknesses = torch.tensor([[0.0, 0.4, 0.6, 0.0]], dtype=torch.float32)
        expected_reward = float(
            compute_band_contrast_reward(
                self.target[None, :, :],
                self.simulation[None, :, :],
                l1_weight=0.4,
                shape_weight=1.3,
                band_weight=0.2,
            )[0]
        )

        for method, wrapper, simulator_path in wrappers:
            with (
                self.subTest(method=method),
                patch(
                    simulator_path, return_value=self.simulation[None, :, :]
                ) as simulator_mock,
            ):
                # when
                rewards = wrapper._simulate_and_score(
                    materials=materials,
                    thicknesses=thicknesses,
                    rta_targets=targets,
                    device=torch.device("cpu"),
                )

                # then
                self.assertAlmostEqual(float(rewards[0]), expected_reward, places=6)
                simulator_mock.assert_called_once()

    def test_ppo_and_grpo_rollout_l1_metrics_are_unshaped(self) -> None:
        # given
        materials = torch.tensor([[0, 1, 2, 5], [0, 2, 1, 5]], dtype=torch.long)
        thicknesses = torch.tensor(
            [[0.0, 0.4, 0.6, 0.0], [0.0, 0.6, 0.4, 0.0]],
            dtype=torch.float32,
        )
        model = FixedValidationInverseDesigner(
            materials_by_example=materials,
            thicknesses_by_example=thicknesses,
            valid_by_example=torch.tensor([True, True]),
        )
        ppo_wrapper = build_ppo_wrapper(model=model, reward_mode="shape_aware")
        grpo_wrapper = build_grpo_wrapper(model=model, reward_mode="shape_aware")
        target_batch = np.repeat(self.target[None, :, :], repeats=2, axis=0)
        targets = torch.as_tensor(target_batch, dtype=torch.float32)
        finished_mask = torch.tensor([True, True], dtype=torch.bool)
        valid_mask = torch.tensor([True, True], dtype=torch.bool)
        second_simulation = build_rta_from_absorptivity(
            np.full((6,), 0.5, dtype=np.float64)
        )
        simulations = np.stack([self.simulation, second_simulation], axis=0)
        expected_configured_rewards = compute_shape_aware_reward(
            target_batch,
            simulations,
            l1_weight=0.4,
            shape_weight=1.3,
        )
        expected_l1_mean = float(-compute_l1_reward(target_batch, simulations).mean())

        with (
            patch(
                "multilayerai.training.wrappers."
                "ppo_inverse_designer_training_wrapper.compute_rta_norm",
                return_value=simulations,
            ) as ppo_simulator_mock,
            patch(
                "multilayerai.training.wrappers."
                "grpo_inverse_designer_training_wrapper.compute_rta_norm",
                return_value=simulations,
            ) as grpo_simulator_mock,
        ):
            # when
            ppo_rewards, ppo_stats = ppo_wrapper._compute_terminal_rewards(
                rta_targets=targets,
                action_materials=materials,
                thicknesses_physical=thicknesses,
                finished_mask=finished_mask,
                valid_mask=valid_mask,
                device=torch.device("cpu"),
            )
            grpo_rewards, grpo_l1_mean, grpo_validity_rate = (
                grpo_wrapper._compute_terminal_rewards(
                    rta_targets=targets,
                    action_materials=materials,
                    thicknesses_physical=thicknesses,
                    finished_mask=finished_mask,
                    valid_mask=valid_mask,
                    device=torch.device("cpu"),
                )
            )

        # then
        torch.testing.assert_close(
            ppo_rewards,
            torch.as_tensor(expected_configured_rewards, dtype=torch.float32),
        )
        torch.testing.assert_close(
            grpo_rewards,
            torch.as_tensor(expected_configured_rewards, dtype=torch.float32),
        )
        self.assertAlmostEqual(float(ppo_stats.spectrum_l1_mean), expected_l1_mean)
        self.assertAlmostEqual(float(grpo_l1_mean), expected_l1_mean)
        self.assertEqual(ppo_stats.validity_rate, 1.0)
        self.assertEqual(grpo_validity_rate, 1.0)
        ppo_simulator_mock.assert_called_once()
        grpo_simulator_mock.assert_called_once()

    def test_rollout_requires_finished_and_valid_candidates(self) -> None:
        # given
        materials = torch.tensor(
            [
                [0, 1, 2, 5],
                [0, 2, 1, 5],
                [0, 1, 2, 3],
                [0, 2, 1, 3],
            ],
            dtype=torch.long,
        )
        model = FixedValidationInverseDesigner(
            materials_by_example=materials,
            thicknesses_by_example=torch.zeros((4, 4), dtype=torch.float32),
            valid_by_example=torch.tensor([True, False, True, False]),
        )
        ppo_wrapper = build_ppo_wrapper(model=model, reward_mode="shape_aware")
        grpo_wrapper = build_grpo_wrapper(model=model, reward_mode="shape_aware")
        target_batch = np.repeat(self.target[None, :, :], repeats=4, axis=0)
        targets = torch.as_tensor(target_batch, dtype=torch.float32)
        finished_mask = torch.tensor([True, True, False, False], dtype=torch.bool)
        valid_mask = torch.tensor([True, False, True, False], dtype=torch.bool)
        expected_reward = float(
            compute_shape_aware_reward(
                self.target[None, :, :],
                self.simulation[None, :, :],
                l1_weight=0.4,
                shape_weight=1.3,
            )[0]
        )
        expected_l1_mean = float(
            -compute_l1_reward(self.target[None, :, :], self.simulation[None, :, :])[0]
        )

        with (
            patch(
                "multilayerai.training.wrappers."
                "ppo_inverse_designer_training_wrapper.compute_rta_norm",
                return_value=self.simulation[None, :, :],
            ) as ppo_simulator_mock,
            patch(
                "multilayerai.training.wrappers."
                "grpo_inverse_designer_training_wrapper.compute_rta_norm",
                return_value=self.simulation[None, :, :],
            ) as grpo_simulator_mock,
        ):
            # when
            ppo_rewards, ppo_stats = ppo_wrapper._compute_terminal_rewards(
                rta_targets=targets,
                action_materials=materials,
                thicknesses_physical=torch.zeros((4, 4), dtype=torch.float32),
                finished_mask=finished_mask,
                valid_mask=valid_mask,
                device=torch.device("cpu"),
            )
            grpo_rewards, grpo_l1_mean, grpo_validity_rate = (
                grpo_wrapper._compute_terminal_rewards(
                    rta_targets=targets,
                    action_materials=materials,
                    thicknesses_physical=torch.zeros((4, 4), dtype=torch.float32),
                    finished_mask=finished_mask,
                    valid_mask=valid_mask,
                    device=torch.device("cpu"),
                )
            )

        # then
        expected_rewards = torch.tensor(
            [expected_reward, 0.0, 0.0, 0.0], dtype=torch.float32
        )
        torch.testing.assert_close(ppo_rewards, expected_rewards)
        torch.testing.assert_close(grpo_rewards, expected_rewards)
        self.assertAlmostEqual(float(ppo_stats.spectrum_l1_mean), expected_l1_mean)
        self.assertAlmostEqual(float(grpo_l1_mean), expected_l1_mean)
        self.assertEqual(ppo_stats.validity_rate, 0.5)
        self.assertEqual(grpo_validity_rate, 0.5)
        self.assertEqual(len(ppo_simulator_mock.call_args.kwargs["n_funcs"]), 1)
        self.assertEqual(len(grpo_simulator_mock.call_args.kwargs["n_funcs"]), 1)

    def build_two_structure_model(self) -> FixedValidationInverseDesigner:
        return FixedValidationInverseDesigner(
            materials_by_example=torch.tensor(
                [[0, 1, 2, 5], [0, 2, 1, 5]], dtype=torch.long
            ),
            thicknesses_by_example=torch.tensor(
                [[0.0, 0.4, 0.6, 0.0], [0.0, 0.6, 0.4, 0.0]], dtype=torch.float32
            ),
            valid_by_example=torch.tensor([True, True]),
        )

    def build_two_target_batch(self) -> torch.Tensor:
        return torch.as_tensor(
            np.repeat(self.target[None, :, :], repeats=2, axis=0),
            dtype=torch.float32,
        )

    def build_finite_and_non_finite_simulations(self) -> NDArray[np.float64]:
        non_finite_simulation = self.simulation.copy()
        non_finite_simulation[2, 0] = np.nan
        return np.stack([self.simulation, non_finite_simulation], axis=0)

    def build_terminal_reward_arguments(
        self, valid_mask: torch.Tensor
    ) -> Dict[str, Any]:
        return {
            "rta_targets": self.build_two_target_batch(),
            "action_materials": torch.tensor(
                [[0, 1, 2, 5], [0, 2, 1, 5]], dtype=torch.long
            ),
            "thicknesses_physical": torch.zeros((2, 4), dtype=torch.float32),
            "finished_mask": torch.tensor([True, True], dtype=torch.bool),
            "valid_mask": valid_mask,
            "device": torch.device("cpu"),
        }

    def compute_ppo_terminal_rewards(
        self,
        invalid_penalty: float,
        simulations: NDArray[np.float64],
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, RolloutStats]:
        wrapper = build_ppo_wrapper(
            model=self.build_two_structure_model(),
            reward_mode="shape_aware",
            invalid_penalty=invalid_penalty,
        )
        with patch(PPO_SIMULATOR_PATH, return_value=simulations):
            return wrapper._compute_terminal_rewards(
                **self.build_terminal_reward_arguments(valid_mask)
            )

    def compute_grpo_terminal_rewards(
        self,
        invalid_penalty: float,
        simulations: NDArray[np.float64],
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[float], float]:
        wrapper = build_grpo_wrapper(
            model=self.build_two_structure_model(),
            reward_mode="shape_aware",
            invalid_penalty=invalid_penalty,
        )
        with patch(GRPO_SIMULATOR_PATH, return_value=simulations):
            return wrapper._compute_terminal_rewards(
                **self.build_terminal_reward_arguments(valid_mask)
            )

    def test_terminal_rewards_score_non_finite_spectrum_as_invalid_structure(
        self,
    ) -> None:
        # given
        simulations = self.build_finite_and_non_finite_simulations()
        valid_mask = torch.tensor([True, True], dtype=torch.bool)
        expected_reward = float(
            compute_shape_aware_reward(
                self.target[None, :, :],
                self.simulation[None, :, :],
                l1_weight=0.4,
                shape_weight=1.3,
            )[0]
        )
        expected_l1_mean = float(
            -compute_l1_reward(self.target[None, :, :], self.simulation[None, :, :])[0]
        )

        # when
        ppo_rewards, ppo_stats = self.compute_ppo_terminal_rewards(
            invalid_penalty=-1.0, simulations=simulations, valid_mask=valid_mask
        )
        grpo_rewards, grpo_l1_mean, grpo_validity_rate = (
            self.compute_grpo_terminal_rewards(
                invalid_penalty=-1.0, simulations=simulations, valid_mask=valid_mask
            )
        )

        # then
        expected_rewards = torch.tensor([expected_reward, -1.0], dtype=torch.float32)
        torch.testing.assert_close(ppo_rewards, expected_rewards)
        torch.testing.assert_close(grpo_rewards, expected_rewards)
        self.assertAlmostEqual(float(ppo_stats.spectrum_l1_mean), expected_l1_mean)
        self.assertAlmostEqual(float(grpo_l1_mean), expected_l1_mean)
        self.assertEqual(ppo_stats.validity_rate, 0.5)
        self.assertEqual(grpo_validity_rate, 0.5)
        torch.testing.assert_close(valid_mask, torch.tensor([True, True]))

    def test_terminal_rewards_without_penalties_give_non_finite_spectrum_zero(
        self,
    ) -> None:
        # given
        simulations = self.build_finite_and_non_finite_simulations()
        valid_mask = torch.tensor([True, True], dtype=torch.bool)
        expected_reward = float(
            compute_shape_aware_reward(
                self.target[None, :, :],
                self.simulation[None, :, :],
                l1_weight=0.4,
                shape_weight=1.3,
            )[0]
        )

        # when
        ppo_rewards, ppo_stats = self.compute_ppo_terminal_rewards(
            invalid_penalty=0.0, simulations=simulations, valid_mask=valid_mask
        )
        grpo_rewards, _, grpo_validity_rate = self.compute_grpo_terminal_rewards(
            invalid_penalty=0.0, simulations=simulations, valid_mask=valid_mask
        )

        # then
        expected_rewards = torch.tensor([expected_reward, 0.0], dtype=torch.float32)
        torch.testing.assert_close(ppo_rewards, expected_rewards)
        torch.testing.assert_close(grpo_rewards, expected_rewards)
        self.assertEqual(ppo_stats.validity_rate, 0.5)
        self.assertEqual(grpo_validity_rate, 0.5)

    def test_terminal_rewards_report_no_l1_mean_when_every_spectrum_is_non_finite(
        self,
    ) -> None:
        # given
        all_non_finite = np.full_like(
            self.build_finite_and_non_finite_simulations(), np.nan
        )
        valid_mask = torch.tensor([True, True], dtype=torch.bool)

        # when
        ppo_rewards, ppo_stats = self.compute_ppo_terminal_rewards(
            invalid_penalty=-1.0, simulations=all_non_finite, valid_mask=valid_mask
        )
        grpo_rewards, grpo_l1_mean, grpo_validity_rate = (
            self.compute_grpo_terminal_rewards(
                invalid_penalty=-1.0, simulations=all_non_finite, valid_mask=valid_mask
            )
        )

        # then
        torch.testing.assert_close(ppo_rewards, torch.full((2,), -1.0))
        torch.testing.assert_close(grpo_rewards, torch.full((2,), -1.0))
        self.assertIsNone(ppo_stats.spectrum_l1_mean)
        self.assertIsNone(grpo_l1_mean)
        self.assertEqual(ppo_stats.validity_rate, 0.0)
        self.assertEqual(grpo_validity_rate, 0.0)

    def test_terminal_rewards_map_non_finite_scores_back_to_their_batch_rows(
        self,
    ) -> None:
        # given
        materials = torch.tensor([[0, 1, 2, 5]] * 3, dtype=torch.long)
        valid_mask = torch.tensor([False, True, True], dtype=torch.bool)
        simulations = np.stack(
            [np.full_like(self.simulation, np.nan), self.simulation], axis=0
        )
        arguments = {
            "rta_targets": torch.as_tensor(
                np.repeat(self.target[None, :, :], repeats=3, axis=0),
                dtype=torch.float32,
            ),
            "action_materials": materials,
            "thicknesses_physical": torch.zeros((3, 4), dtype=torch.float32),
            "finished_mask": torch.tensor([True, True, True], dtype=torch.bool),
            "valid_mask": valid_mask,
            "device": torch.device("cpu"),
        }
        model = build_validation_model()
        ppo_wrapper = build_ppo_wrapper(
            model=model, reward_mode="l1", invalid_penalty=-1.0, unfinished_penalty=-2.0
        )
        grpo_wrapper = build_grpo_wrapper(
            model=model, reward_mode="l1", invalid_penalty=-1.0, unfinished_penalty=-2.0
        )

        # when
        with patch(PPO_SIMULATOR_PATH, return_value=simulations):
            ppo_rewards, ppo_stats = ppo_wrapper._compute_terminal_rewards(**arguments)
        with patch(GRPO_SIMULATOR_PATH, return_value=simulations):
            grpo_rewards, grpo_l1_mean, grpo_validity_rate = (
                grpo_wrapper._compute_terminal_rewards(**arguments)
            )

        # then
        expected_rewards = torch.tensor([-1.0, -1.0, -0.25], dtype=torch.float32)
        torch.testing.assert_close(ppo_rewards, expected_rewards)
        torch.testing.assert_close(grpo_rewards, expected_rewards)
        self.assertAlmostEqual(ppo_stats.validity_rate, 1.0 / 3.0)
        self.assertAlmostEqual(grpo_validity_rate, 1.0 / 3.0)
        self.assertAlmostEqual(float(ppo_stats.spectrum_l1_mean), 0.25)
        self.assertAlmostEqual(float(grpo_l1_mean), 0.25)

    def test_train_step_with_non_finite_spectrum_keeps_parameters_finite(
        self,
    ) -> None:
        # given
        simulations = self.build_finite_and_non_finite_simulations()
        targets = self.build_two_target_batch()
        ppo_model = self.build_two_structure_model()
        grpo_model = build_validation_model()
        ppo_wrapper = build_ppo_wrapper(
            model=ppo_model, reward_mode="shape_aware", invalid_penalty=-1.0
        )
        grpo_wrapper = build_grpo_wrapper(
            model=grpo_model, reward_mode="shape_aware", invalid_penalty=-1.0
        )

        with (
            patch(PPO_SIMULATOR_PATH, return_value=simulations),
            patch(GRPO_SIMULATOR_PATH, return_value=simulations),
        ):
            # when
            ppo_output = ppo_wrapper.train_step(
                model=ppo_model,
                batch={"target_rta": targets},
                global_step=0,
                epoch_index=0,
            )
            grpo_output = grpo_wrapper.train_step(
                model=grpo_model,
                batch={"target_rta": targets[:1]},
                global_step=0,
                epoch_index=0,
            )

        # then
        for method, model, output in [
            ("ppo", ppo_model, ppo_output),
            ("grpo", grpo_model, grpo_output),
        ]:
            with self.subTest(method=method):
                self.assertTrue(math.isfinite(float(output.loss)))
                self.assertTrue(math.isfinite(output.metrics["training_reward"]))
                self.assertEqual(output.metrics["rollout_validity_rate"], 0.5)
                for parameter in model.parameters():
                    self.assertTrue(bool(torch.isfinite(parameter).all()))

    def test_public_training_metrics_keep_reward_and_l1_distinct(self) -> None:
        # given
        ppo_model = build_validation_model()
        grpo_model = build_validation_model()
        ppo_wrapper = build_ppo_wrapper(model=ppo_model, reward_mode="shape_aware")
        grpo_wrapper = build_grpo_wrapper(model=grpo_model, reward_mode="shape_aware")
        batch = {"target_rta": torch.as_tensor(self.target, dtype=torch.float32)[None]}
        expected_reward = float(
            compute_shape_aware_reward(
                self.target[None, :, :],
                self.simulation[None, :, :],
                l1_weight=0.4,
                shape_weight=1.3,
            )[0]
        )
        expected_l1_mean = float(
            -compute_l1_reward(self.target[None, :, :], self.simulation[None, :, :])[0]
        )

        with (
            patch(
                "multilayerai.training.wrappers."
                "ppo_inverse_designer_training_wrapper.compute_rta_norm",
                return_value=self.simulation[None, :, :],
            ) as ppo_simulator_mock,
            patch(
                "multilayerai.training.wrappers."
                "grpo_inverse_designer_training_wrapper.compute_rta_norm",
                return_value=np.repeat(self.simulation[None, :, :], repeats=2, axis=0),
            ) as grpo_simulator_mock,
        ):
            # when
            ppo_output = ppo_wrapper.train_step(
                model=ppo_model, batch=batch, global_step=3, epoch_index=0
            )
            grpo_output = grpo_wrapper.train_step(
                model=grpo_model, batch=batch, global_step=3, epoch_index=0
            )

        # then
        for method, output in [("ppo", ppo_output), ("grpo", grpo_output)]:
            with self.subTest(method=method):
                self.assertAlmostEqual(
                    output.metrics["training_reward"], expected_reward
                )
                self.assertAlmostEqual(
                    output.metrics["rollout_spectrum_l1_mean"], expected_l1_mean
                )
                self.assertNotAlmostEqual(
                    output.metrics["rollout_spectrum_l1_mean"],
                    -output.metrics["training_reward"],
                )
        ppo_simulator_mock.assert_called_once()
        grpo_simulator_mock.assert_called_once()


if __name__ == "__main__":
    unittest.main()

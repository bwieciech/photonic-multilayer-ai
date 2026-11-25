import unittest
from typing import Dict, List, Tuple
from unittest.mock import patch

import numpy as np
import torch
from numpy.typing import NDArray

from multilayerai.utils.tmm import compute_l1_reward, compute_shape_aware_reward
from tests.multilayerai.training.rl_reward_test_support import (
    FixedValidationInverseDesigner,
    build_rta_from_absorptivity,
    build_validation_cases,
    build_validation_model,
)


class TestRLValidationRewards(unittest.TestCase):
    def setUp(self) -> None:
        self.target = build_rta_from_absorptivity(
            np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
        )
        self.simulation = build_rta_from_absorptivity(
            np.array([0.25, 0.25, 0.25, 0.5, 0.5, 0.5], dtype=np.float64)
        )

    def test_shape_aware_validation_separates_configured_reward_from_l1(
        self,
    ) -> None:
        # given
        model = build_validation_model()
        expected_validation_reward = float(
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
        dataloader = [
            {"target_rta": torch.as_tensor(self.target, dtype=torch.float32)[None]}
        ]

        for method, wrapper, simulator_path in build_validation_cases(
            model=model, reward_mode="shape_aware"
        ):
            with (
                self.subTest(method=method),
                patch(
                    simulator_path, return_value=self.simulation[None, :, :]
                ) as simulator_mock,
            ):
                # when
                output = wrapper.evaluate(
                    model=model, dataloader=dataloader, split="validation"
                )

                # then
                self.assertIsNotNone(output.validation_reward)
                self.assertAlmostEqual(
                    float(output.validation_reward), expected_validation_reward
                )
                self.assertAlmostEqual(
                    output.metrics["spectrum_l1_mean"], expected_l1_mean
                )
                self.assertNotAlmostEqual(
                    output.metrics["spectrum_l1_mean"],
                    -float(output.validation_reward),
                )
                simulator_mock.assert_called_once()

    def test_l1_validation_preserves_previous_reward_and_metric_values(self) -> None:
        # given
        model = build_validation_model()
        expected_validation_reward = float(
            compute_l1_reward(self.target[None, :, :], self.simulation[None, :, :])[0]
        )
        dataloader = [
            {"target_rta": torch.as_tensor(self.target, dtype=torch.float32)[None]}
        ]

        for method, wrapper, simulator_path in build_validation_cases(
            model=model, reward_mode="l1"
        ):
            with (
                self.subTest(method=method),
                patch(
                    simulator_path, return_value=self.simulation[None, :, :]
                ) as simulator_mock,
            ):
                # when
                output = wrapper.evaluate(
                    model=model, dataloader=dataloader, split="validation"
                )

                # then
                self.assertAlmostEqual(
                    float(output.validation_reward), expected_validation_reward
                )
                self.assertAlmostEqual(
                    output.metrics["spectrum_l1_mean"], -expected_validation_reward
                )
                simulator_mock.assert_called_once()

    def test_validation_averages_distinct_l1_values_from_one_simulation(self) -> None:
        # given
        materials = torch.tensor([[0, 1, 2, 5], [0, 2, 1, 5]], dtype=torch.long)
        thicknesses = torch.tensor(
            [[0.0, 0.4, 0.6, 0.0], [0.0, 0.6, 0.4, 0.0]],
            dtype=torch.float32,
        )
        model = FixedValidationInverseDesigner(
            materials_by_example=materials,
            thicknesses_by_example=thicknesses,
            valid_by_example=torch.tensor([True, True], dtype=torch.bool),
        )
        second_simulation = build_rta_from_absorptivity(
            np.full((6,), 0.5, dtype=np.float64)
        )
        simulations = np.stack([self.simulation, second_simulation], axis=0)
        targets = np.repeat(self.target[None, :, :], repeats=2, axis=0)
        expected_rewards = compute_l1_reward(targets, simulations)
        expected_reward_mean = float(expected_rewards.mean())
        dataloader = [{"target_rta": torch.as_tensor(targets, dtype=torch.float32)}]

        for method, wrapper, simulator_path in build_validation_cases(
            model=model, reward_mode="l1"
        ):
            with (
                self.subTest(method=method),
                patch(simulator_path, return_value=simulations) as simulator_mock,
            ):
                # when
                output = wrapper.evaluate(
                    model=model, dataloader=dataloader, split="validation"
                )

                # then
                self.assertAlmostEqual(
                    float(output.validation_reward), expected_reward_mean
                )
                self.assertAlmostEqual(
                    output.metrics["spectrum_l1_mean"], -expected_reward_mean
                )
                simulator_mock.assert_called_once()
                self.assertEqual(len(simulator_mock.call_args.kwargs["n_funcs"]), 2)

    def test_validation_accumulates_scores_across_multiple_batches(self) -> None:
        # given
        model = build_validation_model()
        second_simulation = build_rta_from_absorptivity(
            np.full((6,), 0.5, dtype=np.float64)
        )
        simulations = np.stack([self.simulation, second_simulation], axis=0)
        targets = np.repeat(self.target[None, :, :], repeats=2, axis=0)
        expected_validation_reward = float(
            compute_shape_aware_reward(
                targets,
                simulations,
                l1_weight=0.4,
                shape_weight=1.3,
            ).mean()
        )
        expected_l1_mean = float(-compute_l1_reward(targets, simulations).mean())
        dataloader = [
            {"target_rta": torch.as_tensor(self.target, dtype=torch.float32)[None]},
            {"target_rta": torch.as_tensor(self.target, dtype=torch.float32)[None]},
        ]

        for invalid_penalty in [0.0, -1.0]:
            for method, wrapper, simulator_path in build_validation_cases(
                model=model,
                reward_mode="shape_aware",
                invalid_penalty=invalid_penalty,
            ):
                with (
                    self.subTest(method=method, invalid_penalty=invalid_penalty),
                    patch(
                        simulator_path,
                        side_effect=[
                            self.simulation[None, :, :],
                            second_simulation[None, :, :],
                        ],
                    ) as simulator_mock,
                ):
                    # when
                    output = wrapper.evaluate(
                        model=model, dataloader=dataloader, split="validation"
                    )

                    # then
                    self.assertAlmostEqual(
                        float(output.validation_reward), expected_validation_reward
                    )
                    self.assertAlmostEqual(
                        output.metrics["spectrum_l1_mean"], expected_l1_mean
                    )
                    self.assertEqual(simulator_mock.call_count, 2)

    def test_only_finished_and_valid_candidates_contribute_to_validation(
        self,
    ) -> None:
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
        targets = np.repeat(self.target[None, :, :], repeats=4, axis=0)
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
        dataloader = [{"target_rta": torch.as_tensor(targets, dtype=torch.float32)}]

        for method, wrapper, simulator_path in build_validation_cases(
            model=model, reward_mode="shape_aware"
        ):
            with (
                self.subTest(method=method),
                patch(
                    simulator_path, return_value=self.simulation[None, :, :]
                ) as simulator_mock,
            ):
                # when
                output = wrapper.evaluate(
                    model=model, dataloader=dataloader, split="validation"
                )

                # then
                self.assertAlmostEqual(float(output.validation_reward), expected_reward)
                self.assertAlmostEqual(
                    output.metrics["spectrum_l1_mean"], expected_l1_mean
                )
                self.assertEqual(output.metrics["finished_rate"], 0.5)
                self.assertEqual(output.metrics["validity_rate"], 0.5)
                simulator_mock.assert_called_once()
                self.assertEqual(len(simulator_mock.call_args.kwargs["n_funcs"]), 1)

    def test_penalties_do_not_contribute_to_spectrum_l1_mean(self) -> None:
        # given
        model = build_validation_model(include_invalid_example=True)
        configured_reward = float(
            compute_shape_aware_reward(
                self.target[None, :, :],
                self.simulation[None, :, :],
                l1_weight=0.4,
                shape_weight=1.3,
            )[0]
        )
        expected_validation_reward = (configured_reward - 2.0) / 2.0
        expected_l1_mean = float(
            -compute_l1_reward(self.target[None, :, :], self.simulation[None, :, :])[0]
        )
        targets = np.repeat(self.target[None, :, :], repeats=2, axis=0)
        dataloader = [{"target_rta": torch.as_tensor(targets, dtype=torch.float32)}]

        for method, wrapper, simulator_path in build_validation_cases(
            model=model,
            reward_mode="shape_aware",
            invalid_penalty=-1.0,
            unfinished_penalty=-2.0,
        ):
            with (
                self.subTest(method=method),
                patch(
                    simulator_path, return_value=self.simulation[None, :, :]
                ) as simulator_mock,
            ):
                # when
                output = wrapper.evaluate(
                    model=model, dataloader=dataloader, split="validation"
                )

                # then
                self.assertAlmostEqual(
                    float(output.validation_reward), expected_validation_reward
                )
                self.assertAlmostEqual(
                    output.metrics["spectrum_l1_mean"], expected_l1_mean
                )
                simulator_mock.assert_called_once()

    def test_no_simulated_candidate_does_not_fabricate_l1_from_penalties(
        self,
    ) -> None:
        # given
        model = FixedValidationInverseDesigner(
            materials_by_example=torch.tensor([[0, 1, 2, 3]], dtype=torch.long),
            thicknesses_by_example=torch.zeros((1, 4), dtype=torch.float32),
            valid_by_example=torch.tensor([False], dtype=torch.bool),
        )
        dataloader = [
            {"target_rta": torch.as_tensor(self.target, dtype=torch.float32)[None]}
        ]

        for method, wrapper, simulator_path in build_validation_cases(
            model=model,
            reward_mode="shape_aware",
            invalid_penalty=-1.0,
            unfinished_penalty=-2.0,
        ):
            with self.subTest(method=method), patch(simulator_path) as simulator_mock:
                # when
                output = wrapper.evaluate(
                    model=model, dataloader=dataloader, split="validation"
                )

                # then
                self.assertEqual(output.validation_reward, -2.0)
                self.assertNotIn("spectrum_l1_mean", output.metrics)
                simulator_mock.assert_not_called()

    def test_individual_penalties_do_not_create_spectrum_l1(self) -> None:
        # given
        model = FixedValidationInverseDesigner(
            materials_by_example=torch.tensor([[0, 1, 2, 3]], dtype=torch.long),
            thicknesses_by_example=torch.zeros((1, 4), dtype=torch.float32),
            valid_by_example=torch.tensor([False], dtype=torch.bool),
        )
        dataloader = [
            {"target_rta": torch.as_tensor(self.target, dtype=torch.float32)[None]}
        ]
        penalty_cases = [(0.0, -2.0, -2.0), (-1.0, 0.0, -1.0)]

        for invalid_penalty, unfinished_penalty, expected_reward in penalty_cases:
            for method, wrapper, simulator_path in build_validation_cases(
                model=model,
                reward_mode="shape_aware",
                invalid_penalty=invalid_penalty,
                unfinished_penalty=unfinished_penalty,
            ):
                with (
                    self.subTest(
                        method=method,
                        invalid_penalty=invalid_penalty,
                        unfinished_penalty=unfinished_penalty,
                    ),
                    patch(simulator_path) as simulator_mock,
                ):
                    # when
                    output = wrapper.evaluate(
                        model=model, dataloader=dataloader, split="validation"
                    )

                    # then
                    self.assertEqual(output.validation_reward, expected_reward)
                    self.assertNotIn("spectrum_l1_mean", output.metrics)
                    simulator_mock.assert_not_called()

    def build_non_finite_validation_case(
        self,
    ) -> Tuple[FixedValidationInverseDesigner, List[Dict[str, torch.Tensor]]]:
        model = FixedValidationInverseDesigner(
            materials_by_example=torch.tensor(
                [[0, 1, 2, 5], [0, 2, 1, 5], [0, 1, 2, 5]], dtype=torch.long
            ),
            thicknesses_by_example=torch.tensor(
                [[0.0, 0.4, 0.6, 0.0], [0.0, 0.6, 0.4, 0.0], [0.0, 0.3, 0.7, 0.0]],
                dtype=torch.float32,
            ),
            valid_by_example=torch.tensor([True, True, True], dtype=torch.bool),
        )
        targets = np.repeat(self.target[None, :, :], repeats=3, axis=0)
        dataloader = [{"target_rta": torch.as_tensor(targets, dtype=torch.float32)}]
        return model, dataloader

    def build_finite_and_non_finite_simulations(self) -> NDArray[np.float64]:
        simulations = np.repeat(self.simulation[None, :, :], repeats=3, axis=0)
        simulations[1, 4, 2] = np.inf
        return simulations

    def test_validation_with_penalties_scores_non_finite_spectrum_as_invalid(
        self,
    ) -> None:
        # given
        model, dataloader = self.build_non_finite_validation_case()
        simulations = self.build_finite_and_non_finite_simulations()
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

        for method, wrapper, simulator_path in build_validation_cases(
            model=model,
            reward_mode="shape_aware",
            invalid_penalty=-1.0,
            unfinished_penalty=-1.0,
        ):
            with (
                self.subTest(method=method),
                patch(simulator_path, return_value=simulations),
            ):
                # when
                output = wrapper.evaluate(
                    model=model, dataloader=dataloader, split="validation"
                )

                # then
                self.assertAlmostEqual(
                    float(output.validation_reward),
                    (2.0 * expected_reward - 1.0) / 3.0,
                )
                self.assertAlmostEqual(
                    output.metrics["spectrum_l1_mean"], expected_l1_mean
                )
                self.assertAlmostEqual(output.metrics["validity_rate"], 2.0 / 3.0)

    def test_validation_without_penalties_excludes_non_finite_spectrum(self) -> None:
        # given
        model, dataloader = self.build_non_finite_validation_case()
        simulations = self.build_finite_and_non_finite_simulations()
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

        for method, wrapper, simulator_path in build_validation_cases(
            model=model, reward_mode="shape_aware"
        ):
            with (
                self.subTest(method=method),
                patch(simulator_path, return_value=simulations),
            ):
                # when
                output = wrapper.evaluate(
                    model=model, dataloader=dataloader, split="validation"
                )

                # then
                self.assertAlmostEqual(float(output.validation_reward), expected_reward)
                self.assertAlmostEqual(
                    output.metrics["spectrum_l1_mean"], expected_l1_mean
                )
                self.assertAlmostEqual(output.metrics["validity_rate"], 2.0 / 3.0)

    def test_validation_without_penalties_has_no_reward_when_all_spectra_non_finite(
        self,
    ) -> None:
        # given
        model, dataloader = self.build_non_finite_validation_case()
        simulations = np.full_like(
            self.build_finite_and_non_finite_simulations(), np.nan
        )

        for method, wrapper, simulator_path in build_validation_cases(
            model=model, reward_mode="shape_aware"
        ):
            with (
                self.subTest(method=method),
                patch(simulator_path, return_value=simulations),
            ):
                # when
                output = wrapper.evaluate(
                    model=model, dataloader=dataloader, split="validation"
                )

                # then
                self.assertIsNone(output.validation_reward)
                self.assertNotIn("spectrum_l1_mean", output.metrics)
                self.assertEqual(output.metrics["validity_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()

import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from numpy.typing import NDArray

from multilayerai.configuration.transformer_inverse_designer_training_configuration import (
    TransformerInverseDesignerTrainingConfiguration,
)
from multilayerai.model.abstract_inverse_designer import InverseDesignerDecodeOutput
from multilayerai.training.per_target.candidates import (
    CandidateEvaluation,
    evaluate_decoded_candidates,
)
from multilayerai.utils.tmm import compute_band_contrast_reward


class CandidateDataset:
    start_of_structure_idx = 1
    end_of_structure_idx = 2
    padding_idx = 0
    materials_to_indices = {"Air": 3, "Ge": 4, "Si": 5}
    indices_to_materials = {0: "PAD", 1: "SOS", 2: "EOS", 3: "Air", 4: "Ge", 5: "Si"}
    wavelengths_um = np.array([3.0, 4.0], dtype=np.float64)


def build_configuration(
    invalid_penalty: float = -0.8,
    unfinished_penalty: float = -0.9,
) -> TransformerInverseDesignerTrainingConfiguration:
    return TransformerInverseDesignerTrainingConfiguration(
        dataset_path="metadata.h5",
        refractive_indices_dir="indices",
        output_path="output",
        invalid_penalty=invalid_penalty,
        unfinished_penalty=unfinished_penalty,
        reward_mode="band_contrast",
        reward_l1_weight=0.2,
        reward_shape_weight=0.3,
        reward_band_weight=0.5,
        tmm_backend="vectorized",
    )


def build_decode_output() -> InverseDesignerDecodeOutput:
    materials = torch.tensor(
        [
            [
                [3, 4, 3, 2, 0],
                [3, 4, 3, 2, 0],
                [3, 4, 3, 2, 0],
                [3, 4, 3, 0, 0],
                [3, 4, 3, 0, 0],
                [5, 4, 3, 2, 0],
            ]
        ],
        dtype=torch.long,
    )
    thicknesses = torch.zeros_like(materials, dtype=torch.float32)
    thicknesses[0, 0, 1] = 0.2001
    thicknesses[0, 1, 1] = 0.2006
    thicknesses[0, 2, 1] = 0.3000
    thicknesses[0, 3, 1] = 0.4000
    thicknesses[0, 4, 1] = 0.5000
    thicknesses[0, 5, 1] = 0.6000
    is_valid = torch.zeros_like(thicknesses)
    is_valid[0, 0, 0] = 1.0
    is_valid[0, 1, :] = 1.0
    is_valid[0, 3, :] = 1.0
    is_valid[0, 5, :] = 1.0
    zeros = torch.zeros_like(thicknesses)
    return InverseDesignerDecodeOutput(
        materials=materials,
        thicknesses=thicknesses,
        thicknesses_state=thicknesses.clone(),
        log_prob_mat=zeros.clone(),
        log_prob_thick=zeros.clone(),
        log_prob_thick_state=zeros.clone(),
        entropy=zeros.clone(),
        entropy_state=zeros.clone(),
        is_valid=is_valid,
        batch_size=[1, 6],
    )


class TestCandidateEvaluationContract(unittest.TestCase):
    def test_evaluation_preserves_exact_simulation_scoring_and_structure_contract(
        self,
    ) -> None:
        # given
        dataset = CandidateDataset()
        configuration = build_configuration()
        decode_output = build_decode_output()
        target_rta = np.array([[0.1, 0.2, 0.7], [0.3, 0.4, 0.3]], dtype=np.float32)
        simulated_rta = np.array(
            [
                [[0.2, 0.3, 0.5], [0.4, 0.4, 0.2]],
                [[0.3, 0.2, 0.5], [0.2, 0.5, 0.3]],
            ],
            dtype=np.float32,
        )
        refractive_indices = [[MagicMock()], [MagicMock()]]
        thickness_lists = [[0.0, 0.2, 0.0], [0.0, 0.3, 0.0]]
        configured = np.array([0.4, 0.7], dtype=np.float64)
        negative_l1 = np.array([-0.2, -0.1], dtype=np.float64)
        refractive_map = {"Air": MagicMock(), "Ge": MagicMock()}

        # when
        with (
            patch(
                "multilayerai.training.per_target.candidates."
                "preprocess_model_outputs_for_tmm",
                return_value=(refractive_indices, thickness_lists),
            ) as preprocess,
            patch(
                "multilayerai.training.per_target.candidates.compute_rta_norm",
                return_value=simulated_rta,
            ) as simulator,
            patch(
                "multilayerai.training.per_target.candidates.compute_reward",
                return_value=configured,
            ) as reward,
            patch(
                "multilayerai.training.per_target.candidates.compute_l1_reward",
                return_value=negative_l1,
            ) as l1_reward,
        ):
            evaluation = evaluate_decoded_candidates(
                decode_output=decode_output,
                target_rta=target_rta,
                target_dataset=dataset,
                training_configuration=configuration,
                refractive_indices_by_alias=refractive_map,
                device="cpu",
            )

        # then
        self.assertEqual(
            evaluation.configured_rewards,
            (0.4, 0.7, -0.8, -0.9, -0.9, 0.0),
        )
        self.assertAlmostEqual(
            evaluation.configured_reward_mean,
            float(np.mean([0.4, 0.7, -0.8, -0.9, -0.9, 0.0])),
        )
        self.assertEqual(evaluation.configured_reward_max, 0.7)
        self.assertEqual(evaluation.unshaped_l1_best, 0.1)
        self.assertEqual(evaluation.unique_structure_fraction, 2.0 / 6.0)
        self.assertEqual(evaluation.number_of_valid_structures, 2)
        self.assertEqual(evaluation.sample_count, 6)
        self.assertEqual(len(evaluation.structures), 2)
        first, second = evaluation.structures
        self.assertEqual(first.structure_materials, ("Air", "Ge", "Air"))
        self.assertEqual(second.structure_materials, ("Air", "Ge", "Air"))
        self.assertEqual(
            first.structure_thicknesses_um,
            (float(decode_output.thicknesses[0, 0, 1].item()),),
        )
        self.assertEqual(
            second.structure_thicknesses_um,
            (float(decode_output.thicknesses[0, 1, 1].item()),),
        )
        self.assertEqual(first.configured_reward, 0.4)
        self.assertEqual(second.configured_reward, 0.7)
        self.assertEqual(first.training_grid_l1, 0.2)
        self.assertEqual(second.training_grid_l1, 0.1)
        np.testing.assert_array_equal(first.training_grid_rta, simulated_rta[0])
        np.testing.assert_array_equal(second.training_grid_rta, simulated_rta[1])
        self.assertEqual(first.training_grid_rta.dtype, np.float64)
        self.assertEqual(second.training_grid_rta.dtype, np.float64)
        self.assertNotEqual(first.identity, second.identity)
        preprocess_kwargs = preprocess.call_args.kwargs
        expected_materials = np.concatenate(
            (
                np.ones((2, 1), dtype=np.int64),
                decode_output.materials.detach().numpy().reshape(6, 5)[:2],
            ),
            axis=1,
        )
        expected_thicknesses = np.concatenate(
            (
                np.zeros((2, 1), dtype=np.float64),
                decode_output.thicknesses.detach()
                .numpy()
                .astype(np.float64)
                .reshape(6, 5)[:2],
            ),
            axis=1,
        )
        actual_materials = preprocess_kwargs.pop("materials_sequence")
        actual_thicknesses = preprocess_kwargs.pop("thicknesses_sequence")
        np.testing.assert_array_equal(actual_materials, expected_materials)
        np.testing.assert_array_equal(actual_thicknesses, expected_thicknesses)
        self.assertEqual(actual_materials.dtype, np.int64)
        self.assertEqual(actual_thicknesses.dtype, np.float64)
        self.assertEqual(
            preprocess_kwargs,
            {
                "start_of_structure_idx": 1,
                "end_of_structure_idx": 2,
                "padding_idx": 0,
                "indices_to_alias": dataset.indices_to_materials,
                "refractive_indices_by_alias": refractive_map,
            },
        )
        simulator.assert_called_once_with(
            n_funcs=refractive_indices,
            d_lists=thickness_lists,
            wavelengths_um=dataset.wavelengths_um,
            device="cpu",
            tmm_backend="vectorized",
        )
        reward_kwargs = reward.call_args.kwargs
        self.assertEqual(
            {
                key: reward_kwargs.pop(key)
                for key in (
                    "reward_mode",
                    "l1_weight",
                    "shape_weight",
                    "band_weight",
                )
            },
            {
                "reward_mode": "band_contrast",
                "l1_weight": 0.2,
                "shape_weight": 0.3,
                "band_weight": 0.5,
            },
        )
        expected_target_batch = np.repeat(
            target_rta.astype(np.float64)[None, ...], 2, axis=0
        )
        actual_target_batch = reward_kwargs.pop("target_rta")
        np.testing.assert_array_equal(actual_target_batch, expected_target_batch)
        self.assertEqual(actual_target_batch.dtype, np.float64)
        np.testing.assert_array_equal(reward_kwargs.pop("sim_rta"), simulated_rta)
        self.assertEqual(reward_kwargs, {})
        l1_args = l1_reward.call_args.args
        np.testing.assert_array_equal(l1_args[0], expected_target_batch)
        np.testing.assert_array_equal(l1_args[1], simulated_rta)
        simulated_rta.fill(-1.0)
        self.assertFalse(np.all(first.training_grid_rta == -1.0))

    def evaluate_with_simulations(
        self,
        simulated_rta: NDArray[np.float64],
        decode_output: InverseDesignerDecodeOutput,
    ) -> CandidateEvaluation:
        with (
            patch(
                "multilayerai.training.per_target.candidates."
                "preprocess_model_outputs_for_tmm",
                return_value=([[MagicMock()], [MagicMock()]], [[0.0], [0.0]]),
            ),
            patch(
                "multilayerai.training.per_target.candidates.compute_rta_norm",
                return_value=simulated_rta,
            ),
        ):
            return evaluate_decoded_candidates(
                decode_output=decode_output,
                target_rta=np.array([[0.1, 0.2, 0.7], [0.3, 0.4, 0.3]]),
                target_dataset=CandidateDataset(),
                training_configuration=build_configuration(),
                refractive_indices_by_alias={"Air": MagicMock(), "Ge": MagicMock()},
                device="cpu",
            )

    def test_evaluation_scores_non_finite_simulation_as_invalid_and_drops_it(
        self,
    ) -> None:
        # given
        target_rta = np.array([[0.1, 0.2, 0.7], [0.3, 0.4, 0.3]])
        finite_simulation = np.array([[0.2, 0.3, 0.5], [0.4, 0.4, 0.2]])
        simulated_rta = np.stack(
            [finite_simulation, np.full_like(finite_simulation, np.nan)], axis=0
        )
        expected_reward = float(
            compute_band_contrast_reward(
                target_rta[None, ...],
                finite_simulation[None, ...],
                l1_weight=0.2,
                shape_weight=0.3,
                band_weight=0.5,
            )[0]
        )
        expected_l1 = float(np.mean(np.abs(target_rta - finite_simulation)))

        # when
        evaluation = self.evaluate_with_simulations(
            simulated_rta, decode_output=build_decode_output()
        )

        # then
        self.assertEqual(len(evaluation.configured_rewards), 6)
        self.assertAlmostEqual(evaluation.configured_rewards[0], expected_reward)
        self.assertEqual(
            evaluation.configured_rewards[1:], (-0.8, -0.8, -0.9, -0.9, 0.0)
        )
        self.assertTrue(np.all(np.isfinite(evaluation.configured_rewards)))
        self.assertAlmostEqual(evaluation.unshaped_l1_best, expected_l1)
        self.assertEqual(evaluation.number_of_valid_structures, 1)
        self.assertEqual(len(evaluation.structures), 1)
        np.testing.assert_array_equal(
            evaluation.structures[0].training_grid_rta, finite_simulation
        )

    def test_evaluation_reports_no_l1_when_every_ready_simulation_is_non_finite(
        self,
    ) -> None:
        # given
        simulated_rta = np.full((2, 2, 3), np.inf)

        # when
        evaluation = self.evaluate_with_simulations(
            simulated_rta, decode_output=build_decode_output()
        )

        # then
        self.assertEqual(
            evaluation.configured_rewards, (-0.8, -0.8, -0.8, -0.9, -0.9, 0.0)
        )
        self.assertIsNone(evaluation.unshaped_l1_best)
        self.assertEqual(evaluation.structures, ())
        self.assertEqual(evaluation.number_of_valid_structures, 0)

    def test_evaluation_maps_non_finite_simulation_back_to_its_candidate(
        self,
    ) -> None:
        # given
        decode_output = build_decode_output()
        decode_output.materials[0, 0, 0] = 5
        decode_output.is_valid[0, 2, :] = 1.0
        target_rta = np.array([[0.1, 0.2, 0.7], [0.3, 0.4, 0.3]])
        finite_simulation = np.array([[0.2, 0.3, 0.5], [0.4, 0.4, 0.2]])
        simulated_rta = np.stack(
            [np.full_like(finite_simulation, np.nan), finite_simulation], axis=0
        )
        expected_reward = float(
            compute_band_contrast_reward(
                target_rta[None, ...],
                finite_simulation[None, ...],
                l1_weight=0.2,
                shape_weight=0.3,
                band_weight=0.5,
            )[0]
        )

        # when
        evaluation = self.evaluate_with_simulations(
            simulated_rta, decode_output=decode_output
        )

        # then
        self.assertEqual(evaluation.configured_rewards[:2], (0.0, -0.8))
        self.assertAlmostEqual(evaluation.configured_rewards[2], expected_reward)
        self.assertEqual(evaluation.configured_rewards[3:], (-0.9, -0.9, 0.0))
        self.assertEqual(len(evaluation.structures), 1)
        self.assertAlmostEqual(
            evaluation.structures[0].structure_thicknesses_um[0], 0.3, places=6
        )
        np.testing.assert_array_equal(
            evaluation.structures[0].training_grid_rta, finite_simulation
        )

    def test_evaluation_skips_simulation_when_no_candidate_is_ready(self) -> None:
        # given
        decode_output = build_decode_output()
        decode_output.is_valid.zero_()
        decode_output.materials[..., 3] = CandidateDataset.padding_idx

        # when
        with patch(
            "multilayerai.training.per_target.candidates.compute_rta_norm"
        ) as simulator:
            evaluation = evaluate_decoded_candidates(
                decode_output=decode_output,
                target_rta=np.zeros((2, 3), dtype=np.float32),
                target_dataset=CandidateDataset(),
                training_configuration=build_configuration(
                    invalid_penalty=0.0,
                    unfinished_penalty=0.0,
                ),
                refractive_indices_by_alias={},
                device="cpu",
            )

        # then
        simulator.assert_not_called()
        self.assertEqual(evaluation.structures, ())
        self.assertEqual(evaluation.configured_rewards, (0.0,) * 6)
        self.assertEqual(evaluation.configured_reward_mean, 0.0)
        self.assertEqual(evaluation.configured_reward_max, 0.0)
        self.assertIsNone(evaluation.unshaped_l1_best)
        self.assertEqual(evaluation.unique_structure_fraction, 0.0)
        self.assertEqual(evaluation.number_of_valid_structures, 0)
        self.assertEqual(evaluation.sample_count, 6)

    def test_evaluation_rejects_malformed_decode_shapes_before_simulation(self) -> None:
        # given
        decode_output = MagicMock()
        decode_output.materials = torch.zeros((2, 3), dtype=torch.long)
        decode_output.thicknesses = torch.zeros((2, 3), dtype=torch.float32)
        decode_output.is_valid = torch.zeros((2, 3), dtype=torch.float32)

        # when / then
        with self.assertRaisesRegex(ValueError, "matching 3D"):
            evaluate_decoded_candidates(
                decode_output,
                np.zeros((2, 3)),
                CandidateDataset(),
                build_configuration(),
                {},
                "cpu",
            )
        decode_output.materials = torch.zeros((1, 1, 3), dtype=torch.long)
        decode_output.thicknesses = torch.zeros((1, 1, 2), dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "matching 3D"):
            evaluate_decoded_candidates(
                decode_output,
                np.zeros((2, 3)),
                CandidateDataset(),
                build_configuration(),
                {},
                "cpu",
            )
        decode_output.thicknesses = torch.zeros((1, 1, 3), dtype=torch.float32)
        decode_output.is_valid = torch.zeros((1, 1, 2), dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "validity"):
            evaluate_decoded_candidates(
                decode_output,
                np.zeros((2, 3)),
                CandidateDataset(),
                build_configuration(),
                {},
                "cpu",
            )


if __name__ == "__main__":
    unittest.main()

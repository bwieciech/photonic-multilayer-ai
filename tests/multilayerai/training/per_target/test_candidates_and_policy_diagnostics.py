import copy
import unittest
from dataclasses import replace
from typing import Tuple
from unittest.mock import Mock

import numpy as np
import torch

from multilayerai.configuration.transformer_inverse_designer_training_configuration import (
    TransformerInverseDesignerTrainingConfiguration,
)
from multilayerai.dataset import DatasetType, RTADataset, RTADatasetMode
from multilayerai.model.abstract_inverse_designer import InverseDesignerDecodeOutput
from multilayerai.training.per_target.candidates import (
    VerifiedStructure,
    evaluate_decoded_candidates,
)
from multilayerai.training.per_target.dataset import SingleTargetDataset
from multilayerai.training.per_target.policy_diagnostics import (
    _build_thickness_token_mask,
    compute_policy_diagnostics,
)
from multilayerai.utils.inverse_designer_action_mask import (
    build_inverse_designer_action_mask,
)
from multilayerai.utils.refractiveindex_info import RefractiveIndexInfoCsvParser
from tests.multilayerai.training.per_target.test_dataset_and_temperature_policy import (
    build_temperature_model,
)
from tests.multilayerai.testutils.asset_paths import get_test_asset_paths


def build_decode_output(
    materials: torch.Tensor,
    thicknesses: torch.Tensor,
    is_valid: torch.Tensor,
) -> InverseDesignerDecodeOutput:
    batch_size, number_of_samples, sequence_length = materials.shape
    zeros = torch.zeros(
        (batch_size, number_of_samples, sequence_length), dtype=torch.float32
    )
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
        batch_size=[batch_size, number_of_samples],
    )


class TestDecodedCandidateEvaluation(unittest.TestCase):
    def setUp(self) -> None:
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        self.metadata_dataset = RTADataset(
            dataset_path,
            cache_data=False,
            dataset_type=DatasetType.TRAIN,
            mode=RTADatasetMode.TARGETS,
        )
        self.addCleanup(self.metadata_dataset.close)
        self.target_rta = self.metadata_dataset[0].target_rta.astype(np.float32)
        self.target_dataset = SingleTargetDataset(
            self.metadata_dataset, self.target_rta, number_of_rows=1
        )
        self.configuration = TransformerInverseDesignerTrainingConfiguration(
            dataset_path=dataset_path,
            refractive_indices_dir=refractive_indices_dir,
            output_path="output",
            invalid_penalty=-0.8,
            unfinished_penalty=-0.9,
            reward_mode="l1",
        )
        self.refractive_indices = (
            RefractiveIndexInfoCsvParser.build_refractive_index_map(
                refractive_indices_dir
            )
        )
        self.refractive_indices["Air"] = lambda wavelength_um: 1.00027
        self.air = self.target_dataset.materials_to_indices["Air"]
        self.germanium = self.target_dataset.materials_to_indices["Ge"]
        self.end = self.target_dataset.end_of_structure_idx
        self.pad = self.target_dataset.padding_idx

    def test_evaluation_resimulates_ready_candidates_and_counts_rounded_uniques(
        self,
    ) -> None:
        # given
        materials = torch.tensor(
            [
                [
                    [self.air, self.germanium, self.air, self.end, self.pad],
                    [self.air, self.germanium, self.air, self.end, self.pad],
                    [self.air, self.germanium, self.air, self.end, self.pad],
                    [self.air, self.germanium, self.air, self.pad, self.pad],
                ]
            ],
            dtype=torch.long,
        )
        thicknesses = torch.zeros_like(materials, dtype=torch.float32)
        thicknesses[0, 0, 1] = 0.2001
        thicknesses[0, 1, 1] = 0.2004
        thicknesses[0, 2, 1] = 0.301
        is_valid = torch.ones_like(materials, dtype=torch.float32)
        is_valid[0, 2, :] = 0.0
        decode_output = build_decode_output(materials, thicknesses, is_valid)

        # when
        evaluation = evaluate_decoded_candidates(
            decode_output=decode_output,
            target_rta=self.target_rta,
            target_dataset=self.target_dataset,
            training_configuration=self.configuration,
            refractive_indices_by_alias=self.refractive_indices,
            device="cpu",
        )

        # then
        self.assertEqual(evaluation.sample_count, 4)
        self.assertEqual(evaluation.number_of_valid_structures, 2)
        self.assertEqual(evaluation.unique_structure_fraction, 0.25)
        self.assertIsNotNone(evaluation.unshaped_l1_best)
        self.assertEqual(len(evaluation.configured_rewards), 4)
        self.assertEqual(evaluation.configured_rewards[2], -0.8)
        self.assertEqual(evaluation.configured_rewards[3], -0.9)
        self.assertAlmostEqual(
            evaluation.configured_reward_mean,
            sum(evaluation.configured_rewards) / 4.0,
        )
        self.assertEqual(
            evaluation.configured_reward_max, max(evaluation.configured_rewards)
        )
        first, second = evaluation.structures
        self.assertEqual(first.structure_materials, ("Air", "Ge", "Air"))
        self.assertEqual(
            first.structure_thicknesses_um,
            (float(thicknesses[0, 0, 1].item()),),
        )
        self.assertEqual(first.identity, second.identity)
        self.assertEqual(first.training_grid_rta.shape, (111, 3))
        np.testing.assert_allclose(
            first.training_grid_rta.sum(axis=1),
            np.ones(111),
            atol=1e-12,
            rtol=0.0,
        )
        expected_l1 = float(np.mean(np.abs(self.target_rta - first.training_grid_rta)))
        self.assertAlmostEqual(first.training_grid_l1, expected_l1)
        self.assertAlmostEqual(first.configured_reward, -expected_l1)

    def test_evaluation_keeps_shaped_reward_distinct_from_unshaped_l1(self) -> None:
        # given
        materials = torch.tensor(
            [[[self.air, self.germanium, self.air, self.end, self.pad]]],
            dtype=torch.long,
        )
        thicknesses = torch.zeros_like(materials, dtype=torch.float32)
        thicknesses[0, 0, 1] = 0.24
        is_valid = torch.ones_like(materials, dtype=torch.float32)
        configuration = replace(
            self.configuration,
            reward_mode="shape_aware",
            reward_l1_weight=0.25,
            reward_shape_weight=0.75,
        )

        # when
        evaluation = evaluate_decoded_candidates(
            decode_output=build_decode_output(materials, thicknesses, is_valid),
            target_rta=self.target_rta,
            target_dataset=self.target_dataset,
            training_configuration=configuration,
            refractive_indices_by_alias=self.refractive_indices,
            device="cpu",
        )

        # then
        structure = evaluation.structures[0]
        expected_l1 = float(
            np.mean(np.abs(self.target_rta - structure.training_grid_rta))
        )
        self.assertAlmostEqual(structure.training_grid_l1, expected_l1)
        self.assertNotAlmostEqual(structure.configured_reward, -expected_l1)
        self.assertEqual(evaluation.configured_rewards, (structure.configured_reward,))

    def test_evaluation_handles_a_batch_without_ready_candidates(self) -> None:
        # given
        materials = torch.tensor(
            [[[self.air, self.germanium, self.pad]]], dtype=torch.long
        )
        thicknesses = torch.zeros_like(materials, dtype=torch.float32)
        is_valid = torch.zeros_like(materials, dtype=torch.float32)

        # when
        evaluation = evaluate_decoded_candidates(
            decode_output=build_decode_output(materials, thicknesses, is_valid),
            target_rta=self.target_rta,
            target_dataset=self.target_dataset,
            training_configuration=self.configuration,
            refractive_indices_by_alias=self.refractive_indices,
            device="cpu",
        )

        # then
        self.assertEqual(evaluation.structures, ())
        self.assertIsNone(evaluation.unshaped_l1_best)
        self.assertEqual(evaluation.unique_structure_fraction, 0.0)
        self.assertEqual(evaluation.configured_rewards, (-0.9,))

    def test_evaluation_uses_zero_fallbacks_when_penalties_are_disabled(self) -> None:
        # given
        materials = torch.tensor(
            [[[self.air, self.germanium, self.pad]]], dtype=torch.long
        )
        thicknesses = torch.zeros_like(materials, dtype=torch.float32)
        is_valid = torch.zeros_like(materials, dtype=torch.float32)
        configuration = replace(
            self.configuration,
            invalid_penalty=0.0,
            unfinished_penalty=0.0,
        )

        # when
        evaluation = evaluate_decoded_candidates(
            decode_output=build_decode_output(materials, thicknesses, is_valid),
            target_rta=self.target_rta,
            target_dataset=self.target_dataset,
            training_configuration=configuration,
            refractive_indices_by_alias=self.refractive_indices,
            device="cpu",
        )

        # then
        self.assertEqual(evaluation.configured_rewards, (0.0,))
        self.assertEqual(evaluation.configured_reward_mean, 0.0)
        self.assertEqual(evaluation.configured_reward_max, 0.0)

    def test_evaluation_rejects_malformed_decode_shapes(self) -> None:
        # given
        malformed = Mock()
        malformed.materials = torch.zeros((2, 3), dtype=torch.long)
        malformed.thicknesses = torch.zeros((2, 3), dtype=torch.float32)
        malformed.is_valid = torch.zeros((2, 3), dtype=torch.float32)

        # when / then
        with self.assertRaisesRegex(ValueError, "matching 3D"):
            evaluate_decoded_candidates(
                malformed,
                self.target_rta,
                self.target_dataset,
                self.configuration,
                self.refractive_indices,
                "cpu",
            )
        malformed.materials = torch.zeros((1, 1, 3), dtype=torch.long)
        malformed.thicknesses = torch.zeros((1, 1, 2), dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "matching 3D"):
            evaluate_decoded_candidates(
                malformed,
                self.target_rta,
                self.target_dataset,
                self.configuration,
                self.refractive_indices,
                "cpu",
            )
        malformed.thicknesses = torch.zeros((1, 1, 3), dtype=torch.float32)
        malformed.is_valid = torch.zeros((1, 1, 2), dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "validity"):
            evaluate_decoded_candidates(
                malformed,
                self.target_rta,
                self.target_dataset,
                self.configuration,
                self.refractive_indices,
                "cpu",
            )

    def test_structure_identity_uses_materials_and_one_nanometer_rounding(
        self,
    ) -> None:
        # given
        training_grid_rta = np.zeros((2, 3))

        def structure(
            materials: Tuple[str, ...], thickness_um: float
        ) -> VerifiedStructure:
            return VerifiedStructure(
                structure_materials=materials,
                structure_thicknesses_um=(thickness_um,),
                training_grid_rta=training_grid_rta,
                configured_reward=0.0,
                training_grid_l1=0.0,
            )

        # when
        base = structure(("Air", "Ge", "Air"), 0.2001)
        sub_nanometer_noise = structure(("Air", "Ge", "Air"), 0.2004)
        next_nanometer = structure(("Air", "Ge", "Air"), 0.2006)
        different_material = structure(("Air", "Si", "Air"), 0.2001)

        # then
        self.assertEqual(base.identity, sub_nanometer_noise.identity)
        self.assertNotEqual(base.identity, next_nanometer.identity)
        self.assertNotEqual(base.identity, different_material.identity)


class TestPolicyDiagnostics(unittest.TestCase):
    def setUp(self) -> None:
        dataset_path, _ = get_test_asset_paths()
        self.metadata_dataset = RTADataset(
            dataset_path,
            cache_data=False,
            dataset_type=DatasetType.TRAIN,
            mode=RTADatasetMode.TARGETS,
        )
        self.addCleanup(self.metadata_dataset.close)
        target_rta = self.metadata_dataset[0].target_rta.astype(np.float32)
        self.target_dataset = SingleTargetDataset(
            self.metadata_dataset, target_rta, number_of_rows=1
        )
        self.target_rta = torch.as_tensor(target_rta)
        self.model = build_temperature_model(self.metadata_dataset)
        self.reference_model = copy.deepcopy(self.model).eval()
        self.decode_output = self.model.decode(
            self.target_rta.unsqueeze(0), greedy=False, max_steps=5, num_samples=2
        )

    def test_identical_policy_has_finite_entropy_and_zero_reference_kl(self) -> None:
        # given / when
        diagnostics = compute_policy_diagnostics(
            model=self.model,
            reference_model=self.reference_model,
            decode_output=self.decode_output,
            target_rta=self.target_rta,
            target_dataset=self.target_dataset,
            t_min_um=0.01,
            t_max_um=0.5,
        )

        # then
        self.assertTrue(np.isfinite(diagnostics.policy_entropy))
        self.assertAlmostEqual(diagnostics.reference_kl, 0.0, places=7)
        self.assertTrue(self.model.training)
        self.assertFalse(self.reference_model.training)

    def test_changed_reference_distribution_produces_positive_kl(self) -> None:
        # given
        with torch.no_grad():
            self.reference_model.material_output_head[2].b[0] += 2.0

        # when
        diagnostics = compute_policy_diagnostics(
            model=self.model,
            reference_model=self.reference_model,
            decode_output=self.decode_output,
            target_rta=self.target_rta,
            target_dataset=self.target_dataset,
            t_min_um=0.01,
            t_max_um=0.5,
        )

        # then
        self.assertGreater(diagnostics.reference_kl, 0.0)

    def test_thickness_only_reference_change_produces_positive_kl(self) -> None:
        # given
        material_state = {
            key: value.detach().clone()
            for key, value in self.reference_model.material_output_head.state_dict().items()
        }
        germanium_index = self.target_dataset.materials_to_indices["Ge"]
        with torch.no_grad():
            self.reference_model.thickness_output_head[2].b[2 * germanium_index] += 1.0

        # when
        diagnostics = compute_policy_diagnostics(
            model=self.model,
            reference_model=self.reference_model,
            decode_output=self.decode_output,
            target_rta=self.target_rta,
            target_dataset=self.target_dataset,
            t_min_um=0.01,
            t_max_um=0.5,
        )

        # then
        for key, value in material_state.items():
            torch.testing.assert_close(
                self.reference_model.material_output_head.state_dict()[key], value
            )
        self.assertGreater(diagnostics.reference_kl, 0.0)

    def test_policy_entropy_matches_material_plus_masked_beta_entropy(self) -> None:
        # given
        action_materials = self.decode_output.materials.reshape(
            -1, self.decode_output.materials.shape[-1]
        )
        action_thicknesses = self.decode_output.thicknesses_state.reshape(
            -1, self.decode_output.thicknesses_state.shape[-1]
        )
        start_column = torch.full(
            (action_materials.shape[0], 1),
            self.target_dataset.start_of_structure_idx,
            dtype=torch.long,
        )
        current_materials = torch.cat((start_column, action_materials[:, :-1]), dim=1)
        current_thicknesses = torch.cat(
            (
                torch.full((action_thicknesses.shape[0], 1), 0.255),
                action_thicknesses[:, :-1],
            ),
            dim=1,
        )
        action_mask = build_inverse_designer_action_mask(
            current_materials=current_materials,
            num_tokens=self.target_dataset.num_tokens,
            padding_idx=self.target_dataset.padding_idx,
            start_of_structure_idx=self.target_dataset.start_of_structure_idx,
            end_of_structure_idx=self.target_dataset.end_of_structure_idx,
            air_material_idx=self.target_dataset.materials_to_indices["Air"],
            min_eos_step=3,
            dtype=torch.float32,
        )
        target_batch = self.target_rta.unsqueeze(0).expand(
            action_materials.shape[0], -1, -1
        )
        self.model.eval()
        with torch.no_grad():
            output = self.model.forward(
                target_batch,
                current_materials,
                current_thicknesses,
                action_mask,
            )
        masked_logits = output.material_logits.masked_fill(
            ~action_mask.bool(), -torch.inf
        )
        material_distribution = torch.distributions.Categorical(logits=masked_logits)
        material_probabilities = material_distribution.probs
        alpha = output.thickness_mu * output.thickness_kappa
        beta = (1.0 - output.thickness_mu) * output.thickness_kappa
        beta_entropy = torch.distributions.Beta(alpha, beta).entropy()
        thickness_token_mask = torch.ones_like(material_probabilities)
        thickness_token_mask[..., self.target_dataset.padding_idx] = 0.0
        thickness_token_mask[..., self.target_dataset.start_of_structure_idx] = 0.0
        thickness_token_mask[..., self.target_dataset.end_of_structure_idx] = 0.0
        thickness_token_mask[:, 0, :] = 0.0
        expected_entropy = material_distribution.entropy() + torch.sum(
            material_probabilities * beta_entropy * thickness_token_mask,
            dim=-1,
        )
        active_mask = action_materials != self.target_dataset.padding_idx
        expected_mean = float(expected_entropy[active_mask].mean().item())

        # when
        diagnostics = compute_policy_diagnostics(
            model=self.model,
            reference_model=self.reference_model,
            decode_output=self.decode_output,
            target_rta=self.target_rta,
            target_dataset=self.target_dataset,
            t_min_um=0.01,
            t_max_um=0.5,
        )

        # then
        self.assertAlmostEqual(diagnostics.policy_entropy, expected_mean, places=6)

    def test_empty_active_mask_returns_zero_diagnostics(self) -> None:
        # given
        materials = torch.full(
            (1, 1, 3), self.target_dataset.padding_idx, dtype=torch.long
        )
        zeros = torch.zeros((1, 1, 3), dtype=torch.float32)
        decode_output = build_decode_output(materials, zeros, zeros)

        # when
        diagnostics = compute_policy_diagnostics(
            model=self.model,
            reference_model=self.reference_model,
            decode_output=decode_output,
            target_rta=self.target_rta,
            target_dataset=self.target_dataset,
            t_min_um=0.01,
            t_max_um=0.5,
        )

        # then
        self.assertEqual(diagnostics.policy_entropy, 0.0)
        self.assertEqual(diagnostics.reference_kl, 0.0)

    def test_zero_length_thickness_mask_is_empty(self) -> None:
        # given / when
        mask = _build_thickness_token_mask(
            sequence_length=0,
            number_of_tokens=self.target_dataset.num_tokens,
            padding_idx=self.target_dataset.padding_idx,
            start_of_structure_idx=self.target_dataset.start_of_structure_idx,
            end_of_structure_idx=self.target_dataset.end_of_structure_idx,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )

        # then
        self.assertEqual(mask.shape, (1, 0, self.target_dataset.num_tokens))


if __name__ == "__main__":
    unittest.main()

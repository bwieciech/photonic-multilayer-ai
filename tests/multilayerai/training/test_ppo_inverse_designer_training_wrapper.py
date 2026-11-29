import unittest
from typing import Callable, Dict, Optional

import numpy as np
import torch
from tensordict import TensorDict
from torch.utils.data import DataLoader

from multilayerai.dataset import DatasetType, RTADatasetMode, RTATargetSample
from multilayerai.dataset.rta_dataset import RTADataset
from multilayerai.model.abstract_inverse_designer import (
    AbstractInverseDesigner,
    InverseDesignerDecodeOutput,
    InverseDesignerStepOutput,
)
from multilayerai.training.wrappers.ppo_inverse_designer_training_wrapper import (
    PPOInverseDesignerTrainingWrapper,
)
from multilayerai.utils.refractiveindex_info import RefractiveIndexInfoCsvParser
from tests.multilayerai.testutils.asset_paths import get_test_asset_paths


class DummyConstantPolicyInverseDesigner(AbstractInverseDesigner):
    def __init__(
        self,
        num_tokens: int,
        padding_idx: int,
        start_of_structure_idx: int,
        end_of_structure_idx: int,
        material_bias: Optional[torch.Tensor] = None,
        thickness_mu: float = 0.5,
        thickness_kappa: float = 2.0,
        value_bias: float = 0.0,
    ) -> None:
        super().__init__()
        self._num_tokens = int(num_tokens)
        self._padding_idx = int(padding_idx)
        self._start_of_structure_idx = int(start_of_structure_idx)
        self._end_of_structure_idx = int(end_of_structure_idx)
        if material_bias is None:
            material_bias = torch.zeros((num_tokens,), dtype=torch.float32)
        self.material_bias = torch.nn.Parameter(material_bias.clone().detach().float())
        self._thickness_mu = float(thickness_mu)
        self._thickness_kappa = float(thickness_kappa)
        self.value_bias = torch.nn.Parameter(
            torch.tensor([value_bias], dtype=torch.float32)
        )

    def forward(
        self,
        rta_targets: torch.Tensor,
        current_materials: torch.Tensor,
        current_thicknesses: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        *,
        min_eos_step: int = 3,
    ) -> InverseDesignerStepOutput:
        batch_size, seq_len = current_materials.shape
        material_logits = self.material_bias.view(1, 1, -1).expand(
            batch_size, seq_len, -1
        )
        thickness_mu = torch.full(
            (batch_size, seq_len, self._num_tokens),
            self._thickness_mu,
            dtype=torch.float32,
            device=material_logits.device,
        )
        thickness_kappa = torch.full(
            (batch_size, seq_len, self._num_tokens),
            self._thickness_kappa,
            dtype=torch.float32,
            device=material_logits.device,
        )
        value = self.value_bias.view(1, 1, 1).expand(batch_size, seq_len, 1)
        return InverseDesignerStepOutput(
            material_logits=material_logits,
            thickness_mu=thickness_mu,
            thickness_kappa=thickness_kappa,
            value=value,
        )

    def decode(
        self,
        rta_targets: torch.Tensor,
        greedy: bool,
        max_steps: int,
        num_samples: int = 1,
        *,
        min_eos_step: int = 3,
    ) -> InverseDesignerDecodeOutput:
        raise NotImplementedError


class ThicknessCapturePolicyInverseDesigner(DummyConstantPolicyInverseDesigner):
    def __init__(
        self,
        num_tokens: int,
        padding_idx: int,
        start_of_structure_idx: int,
        end_of_structure_idx: int,
    ) -> None:
        super().__init__(
            num_tokens=num_tokens,
            padding_idx=padding_idx,
            start_of_structure_idx=start_of_structure_idx,
            end_of_structure_idx=end_of_structure_idx,
        )
        self.seen_sos_thickness: Optional[torch.Tensor] = None

    def forward(
        self,
        rta_targets: torch.Tensor,
        current_materials: torch.Tensor,
        current_thicknesses: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        *,
        min_eos_step: int = 3,
    ) -> InverseDesignerStepOutput:
        self.seen_sos_thickness = current_thicknesses[:, 0].detach().cpu()
        return super().forward(
            rta_targets=rta_targets,
            current_materials=current_materials,
            current_thicknesses=current_thicknesses,
            action_mask=action_mask,
        )


class DummyFixedTrajectoryInverseDesigner(AbstractInverseDesigner):
    def __init__(
        self,
        num_tokens: int,
        padding_idx: int,
        end_of_structure_idx: int,
        material_sequence: torch.Tensor,
        thickness_sequence: torch.Tensor,
    ) -> None:
        super().__init__()
        self._num_tokens = int(num_tokens)
        self._padding_idx = int(padding_idx)
        self._end_of_structure_idx = int(end_of_structure_idx)
        self._material_sequence = material_sequence.clone().detach().long()
        self._thickness_sequence = thickness_sequence.clone().detach().float()
        self._material_bias = torch.nn.Parameter(
            torch.zeros((num_tokens,), dtype=torch.float32)
        )

    def forward(
        self,
        rta_targets: torch.Tensor,
        current_materials: torch.Tensor,
        current_thicknesses: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        *,
        min_eos_step: int = 3,
    ) -> InverseDesignerStepOutput:
        batch_size, seq_len = current_materials.shape
        material_logits = self._material_bias.view(1, 1, -1).expand(
            batch_size, seq_len, -1
        )
        thickness_mu = torch.full(
            (batch_size, seq_len, self._num_tokens),
            0.5,
            dtype=torch.float32,
            device=material_logits.device,
        )
        thickness_kappa = torch.full(
            (batch_size, seq_len, self._num_tokens),
            2.0,
            dtype=torch.float32,
            device=material_logits.device,
        )
        value = torch.zeros(
            (batch_size, seq_len, 1), dtype=torch.float32, device=material_logits.device
        )
        return InverseDesignerStepOutput(
            material_logits=material_logits,
            thickness_mu=thickness_mu,
            thickness_kappa=thickness_kappa,
            value=value,
        )

    def decode(
        self,
        rta_targets: torch.Tensor,
        greedy: bool,
        max_steps: int,
        num_samples: int = 1,
        *,
        min_eos_step: int = 3,
    ) -> InverseDesignerDecodeOutput:
        batch_size = int(rta_targets.shape[0])
        max_steps = int(max_steps)
        num_samples = int(num_samples)
        materials = torch.full(
            (batch_size, num_samples, max_steps),
            self._padding_idx,
            dtype=torch.long,
            device=rta_targets.device,
        )
        thicknesses = torch.zeros(
            (batch_size, num_samples, max_steps),
            dtype=torch.float32,
            device=rta_targets.device,
        )
        sequence_length = min(max_steps, int(self._material_sequence.shape[0]))
        materials[:, :, :sequence_length] = self._material_sequence[
            :sequence_length
        ].view(1, 1, -1)
        thicknesses[:, :, :sequence_length] = self._thickness_sequence[
            :sequence_length
        ].view(1, 1, -1)
        has_eos = (materials == self._end_of_structure_idx).any(dim=-1, keepdim=True)
        is_valid = has_eos.expand(batch_size, num_samples, max_steps).float()
        zeros = torch.zeros(
            (batch_size, num_samples, max_steps),
            dtype=torch.float32,
            device=rta_targets.device,
        )
        return InverseDesignerDecodeOutput(
            materials=materials,
            thicknesses=thicknesses,
            thicknesses_state=thicknesses,
            log_prob_mat=zeros,
            log_prob_thick=zeros,
            log_prob_thick_state=zeros,
            entropy=zeros,
            entropy_state=zeros,
            is_valid=is_valid,
        )


class TestPPOInverseDesignerTrainingWrapper(unittest.TestCase):
    def test_init_rejects_invalid_configuration(self) -> None:
        # given
        optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(()))], lr=1e-3)

        # when / then
        with self.assertRaises(ValueError):
            _ = PPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                indices_to_alias={},
                refractive_indices_by_alias={},
                wavelengths_um=[1.0],
                t_min_um=0.0,
                t_max_um=1.0,
                padding_idx=0,
                start_of_structure_idx=1,
                end_of_structure_idx=2,
                air_material_idx=0,
                max_steps=3,
            )
        with self.assertRaises(ValueError):
            _ = PPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                indices_to_alias={},
                refractive_indices_by_alias={},
                wavelengths_um=[1.0],
                t_min_um=1.0,
                t_max_um=1.0,
                padding_idx=0,
                start_of_structure_idx=1,
                end_of_structure_idx=2,
                air_material_idx=0,
                max_steps=3,
            )
        with self.assertRaises(ValueError):
            _ = PPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                indices_to_alias={},
                refractive_indices_by_alias={},
                wavelengths_um=[1.0],
                t_min_um=0.1,
                t_max_um=1.0,
                padding_idx=0,
                start_of_structure_idx=1,
                end_of_structure_idx=2,
                air_material_idx=0,
                max_steps=0,
            )
        with self.assertRaises(ValueError):
            _ = PPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                indices_to_alias={},
                refractive_indices_by_alias={},
                wavelengths_um=[1.0],
                t_min_um=0.1,
                t_max_um=1.0,
                padding_idx=0,
                start_of_structure_idx=1,
                end_of_structure_idx=2,
                air_material_idx=0,
                max_steps=3,
                clip_eps=0.0,
            )
        with self.assertRaises(ValueError):
            _ = PPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                indices_to_alias={},
                refractive_indices_by_alias={},
                wavelengths_um=[1.0],
                t_min_um=0.1,
                t_max_um=1.0,
                padding_idx=0,
                start_of_structure_idx=1,
                end_of_structure_idx=2,
                air_material_idx=0,
                max_steps=3,
                gamma=2.0,
            )
        with self.assertRaises(ValueError):
            _ = PPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                indices_to_alias={},
                refractive_indices_by_alias={},
                wavelengths_um=[1.0],
                t_min_um=0.1,
                t_max_um=1.0,
                padding_idx=0,
                start_of_structure_idx=1,
                end_of_structure_idx=2,
                air_material_idx=0,
                max_steps=3,
                gae_lambda=-0.1,
            )
        with self.assertRaises(ValueError):
            _ = PPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                indices_to_alias={},
                refractive_indices_by_alias={},
                wavelengths_um=[1.0],
                t_min_um=0.1,
                t_max_um=1.0,
                padding_idx=0,
                start_of_structure_idx=1,
                end_of_structure_idx=2,
                air_material_idx=0,
                max_steps=3,
                epochs_per_iter=0,
            )
        with self.assertRaises(ValueError):
            _ = PPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                indices_to_alias={},
                refractive_indices_by_alias={},
                wavelengths_um=[1.0],
                t_min_um=0.1,
                t_max_um=1.0,
                padding_idx=0,
                start_of_structure_idx=1,
                end_of_structure_idx=2,
                air_material_idx=0,
                max_steps=3,
                entropy_coef=-0.1,
            )
        with self.assertRaises(ValueError):
            _ = PPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                indices_to_alias={},
                refractive_indices_by_alias={},
                wavelengths_um=[1.0],
                t_min_um=0.1,
                t_max_um=1.0,
                padding_idx=0,
                start_of_structure_idx=1,
                end_of_structure_idx=2,
                air_material_idx=0,
                max_steps=3,
                value_coef=-0.1,
            )
        with self.assertRaises(ValueError):
            _ = PPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                indices_to_alias={},
                refractive_indices_by_alias={},
                wavelengths_um=[1.0],
                t_min_um=0.1,
                t_max_um=1.0,
                padding_idx=0,
                start_of_structure_idx=1,
                end_of_structure_idx=2,
                air_material_idx=0,
                max_steps=3,
                target_kl=0.0,
            )
        with self.assertRaises(ValueError):
            _ = PPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                indices_to_alias={},
                refractive_indices_by_alias={},
                wavelengths_um=[1.0],
                t_min_um=0.1,
                t_max_um=1.0,
                padding_idx=0,
                start_of_structure_idx=1,
                end_of_structure_idx=2,
                air_material_idx=0,
                max_steps=3,
                min_eos_step=-1,
            )
        with self.assertRaises(ValueError):
            _ = PPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                indices_to_alias={},
                refractive_indices_by_alias={},
                wavelengths_um=[1.0],
                t_min_um=0.1,
                t_max_um=1.0,
                padding_idx=0,
                start_of_structure_idx=1,
                end_of_structure_idx=2,
                air_material_idx=0,
                max_steps=3,
                minibatch_size=0,
            )
        with self.assertRaises(ValueError):
            _ = PPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                indices_to_alias={},
                refractive_indices_by_alias={},
                wavelengths_um=[1.0],
                t_min_um=0.1,
                t_max_um=1.0,
                padding_idx=0,
                start_of_structure_idx=1,
                end_of_structure_idx=2,
                air_material_idx=0,
                max_steps=3,
                max_eval_batches=0,
            )
        with self.assertRaises(ValueError):
            _ = PPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                indices_to_alias={},
                refractive_indices_by_alias={},
                wavelengths_um=[1.0],
                t_min_um=0.1,
                t_max_um=1.0,
                padding_idx=0,
                start_of_structure_idx=1,
                end_of_structure_idx=2,
                air_material_idx=0,
                max_steps=3,
                normalization_epsilon=0.0,
            )
        with self.assertRaises(ValueError):
            _ = PPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                indices_to_alias={},
                refractive_indices_by_alias={},
                wavelengths_um=[1.0],
                t_min_um=0.1,
                t_max_um=1.0,
                padding_idx=0,
                start_of_structure_idx=1,
                end_of_structure_idx=2,
                air_material_idx=0,
                max_steps=3,
                normalized_thickness_epsilon=0.0,
            )

    def test_init_rejects_unsupported_tmm_backend(self) -> None:
        # given
        optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(()))], lr=1e-3)

        # when / then
        with self.assertRaises(ValueError):
            _ = PPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                indices_to_alias={},
                refractive_indices_by_alias={},
                wavelengths_um=[1.0],
                t_min_um=0.1,
                t_max_um=1.0,
                padding_idx=0,
                start_of_structure_idx=1,
                end_of_structure_idx=2,
                air_material_idx=0,
                max_steps=3,
                tmm_backend="unsupported",
            )

    def test_compute_returns_and_gae_advantages_matches_manual_calculation(
        self,
    ) -> None:
        # given
        optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(()))], lr=1e-3)
        wrapper = PPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=0.1,
            t_max_um=1.1,
            padding_idx=3,
            start_of_structure_idx=4,
            end_of_structure_idx=5,
            air_material_idx=0,
            max_steps=3,
            gamma=0.9,
            gae_lambda=0.5,
            epochs_per_iter=1,
            entropy_coef=0.0,
            value_coef=0.0,
        )
        rewards = torch.tensor([1.0], dtype=torch.float32)
        values = torch.zeros((1, 3), dtype=torch.float32)
        mask_active = torch.ones((1, 3), dtype=torch.bool)
        reward_steps = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32)

        # when
        gae_advantages = wrapper._compute_gae_advantages(
            rewards=reward_steps, values=values, mask_active=mask_active
        )
        returns, advantages = wrapper._compute_returns_and_advantages(
            rewards=rewards, values=values, mask_active=mask_active
        )

        # then
        expected_returns = torch.tensor([[0.81, 0.9, 1.0]], dtype=torch.float32)
        self.assertTrue(torch.allclose(returns, expected_returns, atol=1e-6))

        expected_gae = torch.tensor([[0.2025, 0.45, 1.0]], dtype=torch.float32)
        self.assertTrue(torch.allclose(gae_advantages, expected_gae, atol=1e-6))

        mean = expected_gae.mean()
        std = expected_gae.std(unbiased=False)
        expected_norm = (expected_gae - mean) / (std + 1e-8)
        self.assertTrue(torch.allclose(advantages, expected_norm, atol=1e-6))

        # given
        mask_active_short = torch.tensor([[True, True, False]], dtype=torch.bool)
        rewards_short = torch.tensor([2.0], dtype=torch.float32)
        values_short = torch.zeros((1, 3), dtype=torch.float32)

        # when
        returns_short, advantages_short = wrapper._compute_returns_and_advantages(
            rewards=rewards_short, values=values_short, mask_active=mask_active_short
        )

        # then
        expected_returns_short = torch.tensor([[1.8, 2.0, 0.0]], dtype=torch.float32)
        self.assertTrue(
            torch.allclose(returns_short, expected_returns_short, atol=1e-6)
        )
        self.assertEqual(float(advantages_short[0, 2]), 0.0)

        # when
        normalized_empty = wrapper._normalize_advantages(
            advantages=torch.zeros((1, 3), dtype=torch.float32),
            mask_active=torch.zeros((1, 3), dtype=torch.bool),
        )

        # then
        self.assertTrue(torch.equal(normalized_empty, torch.zeros((1, 3))))

    def test_compute_gae_advantages_respects_each_trajectory_terminal_step(
        self,
    ) -> None:
        # given
        optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(()))], lr=1e-3)
        wrapper = PPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=0.1,
            t_max_um=1.1,
            padding_idx=3,
            start_of_structure_idx=4,
            end_of_structure_idx=5,
            air_material_idx=0,
            max_steps=4,
            gamma=0.9,
            gae_lambda=0.5,
            epochs_per_iter=1,
        )
        rewards = torch.tensor(
            [[0.0, 0.0, 1.0, 7.0], [0.0, 2.0, 7.0, 7.0]],
            dtype=torch.float64,
        )
        values = torch.tensor(
            [[0.2, 0.3, 0.4, 9.0], [-0.1, 0.5, 8.0, 9.0]],
            dtype=torch.float64,
        )
        mask_active = torch.tensor(
            [[True, True, True, False], [True, True, False, False]]
        )
        expected_advantages = torch.tensor(
            [[0.2185, 0.33, 0.6, 0.0], [1.225, 1.5, 0.0, 0.0]],
            dtype=torch.float64,
        )

        # when
        with torch.device("meta"):
            advantages = wrapper._compute_gae_advantages(
                rewards=rewards,
                values=values,
                mask_active=mask_active,
            )

        # then
        torch.testing.assert_close(
            advantages, expected_advantages, rtol=0.0, atol=1e-12
        )
        self.assertEqual(advantages.dtype, torch.float64)
        self.assertEqual(advantages.device, rewards.device)

    def test_compute_ppo_losses_clips_and_reports_metrics(self) -> None:
        # given
        optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(()))], lr=1e-3)
        wrapper = PPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=0.1,
            t_max_um=1.1,
            padding_idx=3,
            start_of_structure_idx=4,
            end_of_structure_idx=5,
            air_material_idx=0,
            max_steps=2,
            clip_eps=0.2,
            epochs_per_iter=1,
            entropy_coef=0.0,
            value_coef=0.0,
        )
        advantages = torch.tensor([[1.0, -1.0]], dtype=torch.float32)
        log_prob_old = torch.zeros((1, 2), dtype=torch.float32)
        log_prob_new = torch.tensor([[np.log(1.5), np.log(0.5)]], dtype=torch.float32)
        values_new = torch.zeros((1, 2), dtype=torch.float32)
        returns = torch.zeros((1, 2), dtype=torch.float32)
        entropy_state = torch.zeros((1, 2), dtype=torch.float32)
        mask_active = torch.ones((1, 2), dtype=torch.bool)

        # when
        loss_output = wrapper._compute_ppo_losses(
            log_prob_new=log_prob_new,
            log_prob_old=log_prob_old,
            values_new=values_new,
            returns=returns,
            advantages=advantages,
            entropy_state=entropy_state,
            mask_active=mask_active,
        )

        # then
        expected_clip = (1.2 + (-0.8)) / 2.0
        expected_policy_loss = -expected_clip
        self.assertAlmostEqual(
            float(loss_output["policy_loss"].item()), expected_policy_loss, places=6
        )
        expected_kl = (-np.log(1.5) + -np.log(0.5)) / 2.0
        self.assertAlmostEqual(
            float(loss_output["approx_kl"].item()), expected_kl, places=6
        )
        self.assertAlmostEqual(
            float(loss_output["clip_fraction"].item()), 1.0, places=6
        )
        self.assertAlmostEqual(float(loss_output["value_loss"].item()), 0.0, places=6)
        self.assertAlmostEqual(float(loss_output["entropy"].item()), 0.0, places=6)
        self.assertAlmostEqual(
            float(loss_output["loss"].item()), expected_policy_loss, places=6
        )

        # when
        masked = wrapper._masked_mean(
            values=torch.tensor([[1.0, 2.0]], dtype=torch.float32),
            mask=torch.zeros((1, 2), dtype=torch.bool),
        )

        # then
        self.assertEqual(float(masked.item()), 0.0)

    def test_compute_ppo_losses_clamps_log_ratio_before_exponentiation(self) -> None:
        # given
        optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(()))], lr=1e-3)
        wrapper = PPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=0.1,
            t_max_um=1.1,
            padding_idx=3,
            start_of_structure_idx=4,
            end_of_structure_idx=5,
            air_material_idx=0,
            max_steps=1,
            clip_eps=0.2,
            epochs_per_iter=1,
            entropy_coef=0.0,
            value_coef=0.0,
        )
        log_prob_old = torch.zeros((1, 1), dtype=torch.float32)
        log_prob_new = torch.full(
            (1, 1), 1000.0, dtype=torch.float32, requires_grad=True
        )
        values_new = torch.zeros((1, 1), dtype=torch.float32, requires_grad=True)
        returns = torch.zeros((1, 1), dtype=torch.float32)
        advantages = torch.full((1, 1), -1.0, dtype=torch.float32)
        entropy_state = torch.zeros((1, 1), dtype=torch.float32)
        mask_active = torch.ones((1, 1), dtype=torch.bool)

        # when
        loss_output = wrapper._compute_ppo_losses(
            log_prob_new=log_prob_new,
            log_prob_old=log_prob_old,
            values_new=values_new,
            returns=returns,
            advantages=advantages,
            entropy_state=entropy_state,
            mask_active=mask_active,
        )
        loss_output["loss"].backward()

        # then
        self.assertTrue(torch.isfinite(loss_output["loss"]).item())
        ratio = torch.exp(torch.clamp(log_prob_new - log_prob_old, min=-20.0, max=20.0))
        self.assertTrue(torch.isfinite(ratio).all().item())
        self.assertTrue(torch.isfinite(log_prob_new.grad).all().item())
        self.assertTrue(torch.isfinite(values_new.grad).all().item())

    def test_compute_ppo_losses_is_finite_for_float16_log_probs(self) -> None:
        # given
        optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(()))], lr=1e-3)
        wrapper = PPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=0.1,
            t_max_um=1.1,
            padding_idx=3,
            start_of_structure_idx=4,
            end_of_structure_idx=5,
            air_material_idx=0,
            max_steps=1,
            clip_eps=0.2,
            epochs_per_iter=1,
            entropy_coef=0.0,
            value_coef=0.0,
        )
        log_prob_old = torch.zeros((1, 1), dtype=torch.float16)
        log_prob_new = torch.full(
            (1, 1), 1000.0, dtype=torch.float16, requires_grad=True
        )
        advantages = torch.full((1, 1), -1.0, dtype=torch.float32)
        values_new = torch.zeros((1, 1), dtype=torch.float32, requires_grad=True)
        returns = torch.zeros((1, 1), dtype=torch.float32)
        entropy_state = torch.zeros((1, 1), dtype=torch.float32)
        mask_active = torch.ones((1, 1), dtype=torch.bool)

        # when
        loss_output = wrapper._compute_ppo_losses(
            log_prob_new=log_prob_new,
            log_prob_old=log_prob_old,
            values_new=values_new,
            returns=returns,
            advantages=advantages,
            entropy_state=entropy_state,
            mask_active=mask_active,
        )
        loss_output["loss"].backward()

        # then
        self.assertTrue(torch.isfinite(loss_output["loss"]).item())
        self.assertIsNotNone(log_prob_new.grad)
        self.assertTrue(
            torch.isfinite(log_prob_new.grad.to(dtype=torch.float32)).all().item()
        )
        self.assertIsNotNone(values_new.grad)
        self.assertTrue(torch.isfinite(values_new.grad).all().item())

    def test_compute_policy_statistics_matches_uniform_logits_and_uniform_beta(
        self,
    ) -> None:
        # given
        padding_idx = 3
        start_of_structure_idx = 4
        end_of_structure_idx = 5
        air_material_idx = 0
        num_tokens = end_of_structure_idx + 1
        model = DummyConstantPolicyInverseDesigner(
            num_tokens=num_tokens,
            padding_idx=padding_idx,
            start_of_structure_idx=start_of_structure_idx,
            end_of_structure_idx=end_of_structure_idx,
            thickness_mu=0.5,
            thickness_kappa=2.0,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        wrapper = PPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=0.1,
            t_max_um=1.1,
            padding_idx=padding_idx,
            start_of_structure_idx=start_of_structure_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
            max_steps=4,
            epochs_per_iter=1,
            entropy_coef=0.0,
            value_coef=0.0,
        )

        action_materials = torch.tensor(
            [[air_material_idx, 1, 2, end_of_structure_idx]], dtype=torch.long
        )
        action_thicknesses = torch.tensor([[0.0, 0.55, 0.33, 0.0]], dtype=torch.float32)
        mask_active = torch.ones_like(action_materials, dtype=torch.bool)
        rta_targets = torch.zeros((1, 2, 3), dtype=torch.float32)

        # when
        stats = wrapper._compute_policy_statistics(
            model=model,
            rta_targets=rta_targets,
            action_materials=action_materials,
            action_thicknesses_state=action_thicknesses,
            mask_active=mask_active,
        )

        # then
        log_range = float(np.log(wrapper._t_max_um - wrapper._t_min_um))
        expected_step0 = 0.0
        expected_step1 = -float(np.log(2.0)) - log_range
        expected_step2 = -float(np.log(3.0)) - log_range
        expected_step3 = -float(np.log(4.0))
        expected_log_prob = torch.tensor(
            [[expected_step0, expected_step1, expected_step2, expected_step3]],
            dtype=torch.float32,
        )
        self.assertTrue(
            torch.allclose(stats.log_prob_joint, expected_log_prob, atol=1e-5)
        )

        expected_entropy = torch.tensor(
            [[0.0, float(np.log(2.0)), float(np.log(3.0)), float(np.log(4.0))]],
            dtype=torch.float32,
        )
        self.assertTrue(
            torch.allclose(stats.entropy_state, expected_entropy, atol=1e-5)
        )
        self.assertTrue(torch.equal(stats.values, torch.zeros_like(stats.values)))

    def test_compute_policy_statistics_uses_boundary_thickness_as_sos_state(
        self,
    ) -> None:
        # given
        padding_idx = 3
        start_of_structure_idx = 4
        end_of_structure_idx = 5
        air_material_idx = 0
        model = ThicknessCapturePolicyInverseDesigner(
            num_tokens=end_of_structure_idx + 1,
            padding_idx=padding_idx,
            start_of_structure_idx=start_of_structure_idx,
            end_of_structure_idx=end_of_structure_idx,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        wrapper = PPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=10.0,
            t_max_um=110.0,
            padding_idx=padding_idx,
            start_of_structure_idx=start_of_structure_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
            max_steps=4,
            epochs_per_iter=1,
            entropy_coef=0.0,
            value_coef=0.0,
        )
        action_materials = torch.tensor(
            [[air_material_idx, 1, 2, end_of_structure_idx]]
        )
        action_thicknesses = torch.tensor([[0.0, 20.0, 30.0, 0.0]], dtype=torch.float32)
        mask_active = torch.ones_like(action_materials, dtype=torch.bool)
        rta_targets = torch.zeros((1, 2, 3), dtype=torch.float32)

        # when
        _ = wrapper._compute_policy_statistics(
            model=model,
            rta_targets=rta_targets,
            action_materials=action_materials,
            action_thicknesses_state=action_thicknesses,
            mask_active=mask_active,
        )

        # then
        self.assertIsNotNone(model.seen_sos_thickness)
        expected = torch.tensor([60.0], dtype=torch.float32)
        torch.testing.assert_close(model.seen_sos_thickness, expected)

    def test_ppo_update_increases_log_prob_for_positive_advantage(self) -> None:
        # given
        rta_targets = torch.zeros((1, 2, 3), dtype=torch.float32)
        padding_idx = 3
        start_of_structure_idx = 4
        end_of_structure_idx = 5
        air_material_idx = 0
        num_tokens = end_of_structure_idx + 1

        model = DummyConstantPolicyInverseDesigner(
            num_tokens=num_tokens,
            padding_idx=padding_idx,
            start_of_structure_idx=start_of_structure_idx,
            end_of_structure_idx=end_of_structure_idx,
            thickness_mu=0.5,
            thickness_kappa=2.0,
            material_bias=torch.zeros((num_tokens,), dtype=torch.float32),
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=0.5)
        wrapper = PPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0, 2.0],
            t_min_um=0.1,
            t_max_um=1.1,
            padding_idx=padding_idx,
            start_of_structure_idx=start_of_structure_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
            max_steps=2,
            epochs_per_iter=1,
            entropy_coef=0.0,
            value_coef=0.0,
            target_kl=10.0,
        )
        action_materials = torch.tensor([[air_material_idx, 1]], dtype=torch.long)
        action_thicknesses = torch.zeros((1, 2), dtype=torch.float32)
        mask_active = torch.ones((1, 2), dtype=torch.bool)
        log_prob_old = wrapper._compute_policy_statistics(
            model=model,
            rta_targets=rta_targets,
            action_materials=action_materials,
            action_thicknesses_state=action_thicknesses,
            mask_active=mask_active,
        ).log_prob_joint.detach()

        returns = torch.zeros((1, 2), dtype=torch.float32)
        advantages = torch.tensor([[0.0, 1.0]], dtype=torch.float32)
        batch = TensorDict(
            {
                "rta_targets": rta_targets,
                "action_materials": action_materials,
                "action_thicknesses_state": action_thicknesses,
                "mask_active": mask_active,
                "log_prob_old": log_prob_old,
                "returns": returns,
                "advantages": advantages,
            },
            batch_size=[1],
        )
        policy_stats_before = wrapper._compute_policy_statistics(
            model=model,
            rta_targets=rta_targets,
            action_materials=action_materials,
            action_thicknesses_state=action_thicknesses,
            mask_active=mask_active,
        )
        log_prob_before = float(
            policy_stats_before.log_prob_joint[0, 1].detach().item()
        )

        # when
        stats = wrapper._ppo_update(model=model, rollout=batch)

        # then
        policy_stats_after = wrapper._compute_policy_statistics(
            model=model,
            rta_targets=rta_targets,
            action_materials=action_materials,
            action_thicknesses_state=action_thicknesses,
            mask_active=mask_active,
        )
        log_prob_after = float(policy_stats_after.log_prob_joint[0, 1].detach().item())
        self.assertTrue(np.isfinite(stats.policy_loss))
        self.assertGreater(log_prob_after, log_prob_before)

    def test_train_step_accepts_dataset_batch_and_logs_steps(self) -> None:
        # given
        device = torch.device("cpu")
        material_sequence = torch.tensor([0, 1, 0, 5], dtype=torch.long)
        thickness_sequence = torch.tensor([0.0, 0.2, 0.0, 0.0], dtype=torch.float32)
        model = DummyFixedTrajectoryInverseDesigner(
            num_tokens=6,
            padding_idx=3,
            end_of_structure_idx=5,
            material_sequence=material_sequence,
            thickness_sequence=thickness_sequence,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        wrapper = PPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            indices_to_alias={0: "Air", 1: "Film"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0, "Film": lambda wl: 1.4},
            wavelengths_um=[1.0],
            t_min_um=0.01,
            t_max_um=0.5,
            padding_idx=3,
            start_of_structure_idx=4,
            end_of_structure_idx=5,
            air_material_idx=0,
            max_steps=6,
            epochs_per_iter=2,
            minibatch_size=1,
            entropy_coef=0.0,
            value_coef=0.0,
            target_kl=10.0,
            max_grad_norm=None,
        )

        batch = {"target_rta": torch.zeros((2, 1, 3), dtype=torch.float32)}

        # when
        out = wrapper.train_step(model=model, batch=batch, global_step=7, epoch_index=0)

        # then
        self.assertEqual(out.global_step, 7)
        self.assertEqual(out.num_examples, 2)
        self.assertIn("training_reward", out.metrics)
        self.assertIn("policy_loss", out.metrics)
        self.assertIn("num_optimizer_steps", out.metrics)
        self.assertIn("batch_step", out.metrics)
        self.assertIn("optimizer_step", out.metrics)
        self.assertEqual(out.metrics["batch_step"], 7.0)
        self.assertGreaterEqual(
            out.metrics["optimizer_step"], out.metrics["num_optimizer_steps"]
        )

        # when / then
        with self.assertRaises(ValueError):
            _ = wrapper.train_step(
                model=model, batch=None, global_step=0, epoch_index=0
            )

    def test_train_step_accepts_targets_mode_dataset_batch(self) -> None:
        # given
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        dataset = RTADataset(
            dataset_path,
            cache_data=False,
            dataset_type=DatasetType.TRAIN,
            mode=RTADatasetMode.TARGETS,
        )
        batch = next(
            iter(DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0))
        )
        refractive_indices_by_alias: Dict[str, Callable[[float], complex]] = (
            RefractiveIndexInfoCsvParser.build_refractive_index_map(
                refractive_indices_dir
            )
        )
        refractive_indices_by_alias["Air"] = lambda wavelength_um: 1.00027
        model = DummyFixedTrajectoryInverseDesigner(
            num_tokens=dataset.num_tokens,
            padding_idx=dataset.padding_idx,
            end_of_structure_idx=dataset.end_of_structure_idx,
            material_sequence=torch.tensor(
                [
                    dataset.materials_to_indices["Air"],
                    dataset.materials_to_indices["Ge"],
                    dataset.materials_to_indices["Air"],
                    dataset.end_of_structure_idx,
                ],
                dtype=torch.long,
            ),
            thickness_sequence=torch.tensor([0.0, 0.2, 0.0, 0.0], dtype=torch.float32),
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
        wrapper = PPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            indices_to_alias=dataset.indices_to_materials,
            refractive_indices_by_alias=refractive_indices_by_alias,
            wavelengths_um=dataset.wavelengths_um,
            t_min_um=0.01,
            t_max_um=0.5,
            padding_idx=dataset.padding_idx,
            start_of_structure_idx=dataset.start_of_structure_idx,
            end_of_structure_idx=dataset.end_of_structure_idx,
            air_material_idx=dataset.materials_to_indices["Air"],
            max_steps=dataset.max_layers + 3,
            epochs_per_iter=1,
            minibatch_size=1,
            entropy_coef=0.0,
            value_coef=0.0,
            target_kl=10.0,
        )

        # when
        output = wrapper.train_step(
            model=model,
            batch=batch,
            global_step=0,
            epoch_index=0,
        )

        # then
        self.assertIsInstance(batch, RTATargetSample)
        self.assertTrue(np.isfinite(output.loss))
        self.assertEqual(output.num_examples, 2)
        self.assertIn("training_reward", output.metrics)

    def test_train_epoch_is_full_dataloader_pass(self) -> None:
        # given
        device = torch.device("cpu")
        material_sequence = torch.tensor([0, 1, 0, 5], dtype=torch.long)
        thickness_sequence = torch.tensor([0.0, 0.2, 0.0, 0.0], dtype=torch.float32)
        model = DummyFixedTrajectoryInverseDesigner(
            num_tokens=6,
            padding_idx=3,
            end_of_structure_idx=5,
            material_sequence=material_sequence,
            thickness_sequence=thickness_sequence,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        wrapper = PPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            indices_to_alias={0: "Air", 1: "Film"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0, "Film": lambda wl: 1.4},
            wavelengths_um=[1.0],
            t_min_um=0.01,
            t_max_um=0.5,
            padding_idx=3,
            start_of_structure_idx=4,
            end_of_structure_idx=5,
            air_material_idx=0,
            max_steps=6,
            epochs_per_iter=1,
            minibatch_size=1,
            entropy_coef=0.0,
            value_coef=0.0,
            target_kl=10.0,
            max_grad_norm=None,
        )

        dataloader = [
            {"target_rta": torch.zeros((1, 1, 3), dtype=torch.float32)},
            {"target_rta": torch.zeros((1, 1, 3), dtype=torch.float32)},
        ]

        # when
        epoch_out = wrapper.train_epoch(
            model=model, dataloader=dataloader, epoch_index=0
        )

        # then
        self.assertEqual(epoch_out.num_steps, 2)
        self.assertEqual(epoch_out.num_examples, 2)
        self.assertIn("training_reward", epoch_out.metrics)
        self.assertIn("optimizer_steps_total", epoch_out.metrics)

    def test_train_epoch_returns_empty_metrics_for_empty_dataloader(self) -> None:
        # given
        device = torch.device("cpu")
        model = DummyFixedTrajectoryInverseDesigner(
            num_tokens=6,
            padding_idx=3,
            end_of_structure_idx=5,
            material_sequence=torch.tensor([0, 1, 0, 5], dtype=torch.long),
            thickness_sequence=torch.tensor([0.0, 0.2, 0.0, 0.0], dtype=torch.float32),
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        wrapper = PPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            indices_to_alias={0: "Air", 1: "Film"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0, "Film": lambda wl: 1.4},
            wavelengths_um=[1.0],
            t_min_um=0.01,
            t_max_um=0.5,
            padding_idx=3,
            start_of_structure_idx=4,
            end_of_structure_idx=5,
            air_material_idx=0,
            max_steps=6,
            epochs_per_iter=1,
            minibatch_size=1,
            entropy_coef=0.0,
            value_coef=0.0,
            target_kl=10.0,
            max_grad_norm=None,
        )

        # when
        epoch_out = wrapper.train_epoch(model=model, dataloader=[], epoch_index=3)

        # then
        self.assertEqual(epoch_out.epoch_index, 3)
        self.assertEqual(epoch_out.num_steps, 0)
        self.assertEqual(epoch_out.num_examples, 0)
        self.assertEqual(epoch_out.metrics, {})

    def test_train_epoch_and_evaluate_produce_rewards_with_fixed_trajectory(
        self,
    ) -> None:
        # given
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        dataset = RTADataset(
            dataset_path, cache_data=False, dataset_type=DatasetType.TRAIN
        )
        materials, thicknesses, _num_layers, rta = dataset[0]
        rta_small = torch.as_tensor(rta[:2], dtype=torch.float32)
        dataloader = [
            (
                torch.as_tensor(materials, dtype=torch.long).unsqueeze(0),
                torch.as_tensor(thicknesses, dtype=torch.float32).unsqueeze(0),
                torch.tensor([0], dtype=torch.long),
                rta_small.unsqueeze(0),
            )
        ]

        refractive_indices_by_alias: Dict[str, Callable[[float], complex]] = (
            RefractiveIndexInfoCsvParser.build_refractive_index_map(
                refractive_indices_dir
            )
        )
        refractive_indices_by_alias["Air"] = lambda wavelength_um: 1.00027

        model = DummyFixedTrajectoryInverseDesigner(
            num_tokens=dataset.num_tokens,
            padding_idx=dataset.padding_idx,
            end_of_structure_idx=dataset.end_of_structure_idx,
            material_sequence=torch.as_tensor(materials[1:], dtype=torch.long),
            thickness_sequence=torch.as_tensor(thicknesses[1:], dtype=torch.float32),
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
        wrapper = PPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            indices_to_alias=dataset.indices_to_materials,
            refractive_indices_by_alias=refractive_indices_by_alias,
            wavelengths_um=dataset.wavelengths_um[:2],
            t_min_um=0.01,
            t_max_um=0.5,
            padding_idx=dataset.padding_idx,
            start_of_structure_idx=dataset.start_of_structure_idx,
            end_of_structure_idx=dataset.end_of_structure_idx,
            air_material_idx=dataset.materials_to_indices["Air"],
            max_steps=dataset.max_layers + 3,
            epochs_per_iter=2,
            entropy_coef=0.0,
            value_coef=0.0,
            target_kl=10.0,
            max_eval_batches=1,
        )

        # when
        epoch_output = wrapper.train_epoch(
            model=model, dataloader=dataloader, epoch_index=0
        )
        eval_output = wrapper.evaluate(
            model=model, dataloader=dataloader, split="validation"
        )

        # then
        self.assertEqual(epoch_output.epoch_index, 0)
        self.assertGreaterEqual(epoch_output.num_steps, 1)
        self.assertIn("training_reward", epoch_output.metrics)
        self.assertTrue(np.isfinite(epoch_output.metrics["training_reward"]))
        self.assertIsNotNone(eval_output.validation_reward)
        self.assertTrue(np.isfinite(eval_output.validation_reward))
        self.assertIn("validity_rate", eval_output.metrics)
        self.assertIn("finished_rate", eval_output.metrics)
        self.assertIn("spectrum_l1_mean", eval_output.metrics)

        # when
        state = wrapper.state_dict()
        wrapper.load_state_dict(state)

        # then
        self.assertIn("optimizer", state)

    def test_evaluate_respects_max_eval_batches(self) -> None:
        # given
        optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(()))], lr=1e-3)
        wrapper = PPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=0.1,
            t_max_um=1.1,
            padding_idx=3,
            start_of_structure_idx=4,
            end_of_structure_idx=5,
            air_material_idx=0,
            max_steps=4,
            epochs_per_iter=1,
            max_eval_batches=1,
        )
        model = DummyFixedTrajectoryInverseDesigner(
            num_tokens=6,
            padding_idx=3,
            end_of_structure_idx=5,
            material_sequence=torch.tensor([0, 1, 2, 2], dtype=torch.long),
            thickness_sequence=torch.zeros((4,), dtype=torch.float32),
        )
        dataloader = [
            {"target_rta": torch.zeros((2, 1, 3), dtype=torch.float32)},
            {"target_rta": torch.zeros((2, 1, 3), dtype=torch.float32)},
        ]

        # when
        output = wrapper.evaluate(
            model=model, dataloader=dataloader, split="validation"
        )

        # then
        self.assertIsNone(output.validation_reward)
        self.assertEqual(output.metrics["num_examples"], 2.0)
        self.assertNotIn("spectrum_l1_mean", output.metrics)

    def test_evaluate_with_penalties_uses_penalized_mean_path(self) -> None:
        # given
        optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(()))], lr=1e-3)
        wrapper = PPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            indices_to_alias={0: "Air", 1: "Film"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0, "Film": lambda wl: 1.4},
            wavelengths_um=[1.0],
            t_min_um=0.1,
            t_max_um=1.1,
            padding_idx=3,
            start_of_structure_idx=4,
            end_of_structure_idx=5,
            air_material_idx=0,
            max_steps=4,
            epochs_per_iter=1,
            invalid_penalty=-1.0,
            unfinished_penalty=-2.0,
            max_eval_batches=1,
        )
        model = DummyFixedTrajectoryInverseDesigner(
            num_tokens=6,
            padding_idx=3,
            end_of_structure_idx=5,
            material_sequence=torch.tensor([0, 1, 0, 5], dtype=torch.long),
            thickness_sequence=torch.tensor([0.0, 0.2, 0.0, 0.0], dtype=torch.float32),
        )
        dataloader = [{"target_rta": torch.zeros((2, 1, 3), dtype=torch.float32)}]

        # when
        output = wrapper.evaluate(
            model=model, dataloader=dataloader, split="validation"
        )

        # then
        self.assertIsNotNone(output.validation_reward)
        self.assertEqual(output.metrics["num_examples"], 2.0)
        self.assertIn("spectrum_l1_mean", output.metrics)

    def test_compute_terminal_rewards_applies_invalid_and_unfinished_penalties(
        self,
    ) -> None:
        # given
        optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(()))], lr=1e-3)
        wrapper = PPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=0.1,
            t_max_um=1.1,
            padding_idx=3,
            start_of_structure_idx=4,
            end_of_structure_idx=5,
            air_material_idx=0,
            max_steps=3,
            epochs_per_iter=1,
            invalid_penalty=-1.0,
            unfinished_penalty=-2.0,
        )
        rta_targets = torch.zeros((2, 1, 3), dtype=torch.float32)
        action_materials = torch.zeros((2, 3), dtype=torch.long)
        thicknesses_physical = torch.zeros((2, 3), dtype=torch.float32)
        finished_mask = torch.tensor([False, True], dtype=torch.bool)
        valid_mask = torch.tensor([False, False], dtype=torch.bool)

        # when
        rewards, stats = wrapper._compute_terminal_rewards(
            rta_targets=rta_targets,
            action_materials=action_materials,
            thicknesses_physical=thicknesses_physical,
            finished_mask=finished_mask,
            valid_mask=valid_mask,
            device=torch.device("cpu"),
        )

        # then
        self.assertTrue(torch.allclose(rewards, torch.tensor([-2.0, -1.0])))
        self.assertIsNone(stats.spectrum_l1_mean)

    def test_ppo_update_early_stops_when_kl_exceeds_target(self) -> None:
        # given
        padding_idx = 3
        start_of_structure_idx = 4
        end_of_structure_idx = 5
        air_material_idx = 0
        num_tokens = end_of_structure_idx + 1
        model = DummyConstantPolicyInverseDesigner(
            num_tokens=num_tokens,
            padding_idx=padding_idx,
            start_of_structure_idx=start_of_structure_idx,
            end_of_structure_idx=end_of_structure_idx,
            thickness_mu=0.5,
            thickness_kappa=2.0,
            material_bias=torch.zeros((num_tokens,), dtype=torch.float32),
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=5.0)
        wrapper = PPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=0.1,
            t_max_um=1.1,
            padding_idx=padding_idx,
            start_of_structure_idx=start_of_structure_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
            max_steps=2,
            epochs_per_iter=5,
            minibatch_size=1,
            entropy_coef=0.0,
            value_coef=0.0,
            target_kl=1e-12,
        )

        batch_size = 3
        rta_targets = torch.zeros((batch_size, 1, 3), dtype=torch.float32)
        action_materials = torch.full((batch_size, 2), 1, dtype=torch.long)
        action_materials[:, 0] = air_material_idx
        action_thicknesses = torch.zeros((batch_size, 2), dtype=torch.float32)
        mask_active = torch.ones((batch_size, 2), dtype=torch.bool)
        log_prob_old = wrapper._compute_policy_statistics(
            model=model,
            rta_targets=rta_targets,
            action_materials=action_materials,
            action_thicknesses_state=action_thicknesses,
            mask_active=mask_active,
        ).log_prob_joint.detach()

        rollout = TensorDict(
            {
                "rta_targets": rta_targets,
                "action_materials": action_materials,
                "action_thicknesses_state": action_thicknesses,
                "mask_active": mask_active,
                "log_prob_old": log_prob_old,
                "returns": torch.zeros((batch_size, 2), dtype=torch.float32),
                "advantages": torch.tensor([[0.0, -1.0]], dtype=torch.float32).expand(
                    batch_size, 2
                ),
            },
            batch_size=[batch_size],
        )

        # when
        update_stats = wrapper._ppo_update(model=model, rollout=rollout)

        # then
        self.assertLess(update_stats.num_optimizer_steps, batch_size)
        self.assertGreater(update_stats.approx_kl, 0.0)

    def test_misc_private_helpers_cover_edge_cases(self) -> None:
        # given
        optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(()))], lr=1e-3)
        wrapper = PPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=0.1,
            t_max_um=1.1,
            padding_idx=3,
            start_of_structure_idx=4,
            end_of_structure_idx=5,
            air_material_idx=0,
            max_steps=3,
            epochs_per_iter=1,
        )

        # when / then
        self.assertEqual(wrapper._resolve_model_device(torch.nn.Module()).type, "cpu")
        rta = wrapper._extract_rta_targets(
            batch={"target_rta": torch.zeros((1, 1, 3), dtype=torch.float32)},
            device=torch.device("cpu"),
        )
        self.assertEqual(tuple(rta.shape), (1, 1, 3))
        with self.assertRaises(TypeError):
            _ = wrapper._extract_rta_targets(batch=object(), device=torch.device("cpu"))
        rta_tuple = wrapper._extract_rta_targets(
            batch=(torch.zeros((1,)), torch.zeros((1,)), 0, torch.zeros((1, 1, 3))),
            device=torch.device("cpu"),
        )
        self.assertEqual(tuple(rta_tuple.shape), (1, 1, 3))

        with self.assertRaises(ValueError):
            _ = wrapper._prepend_start_token_if_missing(
                materials=np.zeros((2, 3), dtype=np.int64),
                thicknesses=np.zeros((2, 4), dtype=np.float64),
            )
        with self.assertRaises(ValueError):
            _ = wrapper._prepend_start_token_if_missing(
                materials=np.zeros((2, 3, 4), dtype=np.int64),
                thicknesses=np.zeros((2, 3, 4), dtype=np.float64),
            )
        with self.assertRaises(ValueError):
            _ = wrapper._prepend_start_token_if_missing(
                materials=np.zeros((2, 0), dtype=np.int64),
                thicknesses=np.zeros((2, 0), dtype=np.float64),
            )
        materials = np.array([[4, 0, 5, 3]], dtype=np.int64)
        thicknesses = np.zeros_like(materials, dtype=np.float64)
        materials_out, thicknesses_out = wrapper._prepend_start_token_if_missing(
            materials=materials,
            thicknesses=thicknesses,
        )
        np.testing.assert_array_equal(materials_out, materials)
        np.testing.assert_array_equal(thicknesses_out, thicknesses)

        materials_without_start = np.array(
            [
                [0, 1, 5, 3],
                [1, 2, 5, 3],
            ],
            dtype=np.int64,
        )
        thicknesses_without_start = np.array(
            [
                [0.2, 0.3, 0.0, 0.0],
                [0.4, 0.5, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        out_materials_no_start, out_thicknesses_no_start = (
            wrapper._prepend_start_token_if_missing(
                materials=materials_without_start,
                thicknesses=thicknesses_without_start,
            )
        )
        expected_no_start_materials = np.array(
            [
                [wrapper._start_of_structure_idx, 0, 1, 5, 3],
                [wrapper._start_of_structure_idx, 1, 2, 5, 3],
            ],
            dtype=np.int64,
        )
        expected_no_start_thicknesses = np.array(
            [
                [0.0, 0.2, 0.3, 0.0, 0.0],
                [0.0, 0.4, 0.5, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        np.testing.assert_array_equal(
            out_materials_no_start, expected_no_start_materials
        )
        np.testing.assert_array_equal(
            out_thicknesses_no_start, expected_no_start_thicknesses
        )

        materials_mixed = np.array(
            [
                [wrapper._start_of_structure_idx, 0, 5, 3],
                [0, 1, 5, 3],
            ],
            dtype=np.int64,
        )
        thicknesses_mixed = np.array(
            [
                [0.0, 0.1, 0.0, 0.0],
                [0.2, 0.3, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        out_materials_mixed, out_thicknesses_mixed = (
            wrapper._prepend_start_token_if_missing(
                materials=materials_mixed,
                thicknesses=thicknesses_mixed,
            )
        )
        expected_materials = np.array(
            [
                [wrapper._start_of_structure_idx, 0, 5, 3, wrapper._padding_idx],
                [wrapper._start_of_structure_idx, 0, 1, 5, 3],
            ],
            dtype=np.int64,
        )
        expected_thicknesses = np.array(
            [
                [0.0, 0.1, 0.0, 0.0, 0.0],
                [0.0, 0.2, 0.3, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        np.testing.assert_array_equal(out_materials_mixed, expected_materials)
        np.testing.assert_array_equal(out_thicknesses_mixed, expected_thicknesses)
        self.assertTrue(
            np.all(
                np.sum(out_materials_mixed == wrapper._start_of_structure_idx, axis=1)
                == 1
            )
        )

        mask_action_empty = wrapper._build_action_mask(
            model=DummyConstantPolicyInverseDesigner(
                num_tokens=6,
                padding_idx=3,
                start_of_structure_idx=4,
                end_of_structure_idx=5,
            ),
            current_materials=torch.empty((1, 0), dtype=torch.long),
            dtype=torch.float32,
        )
        self.assertEqual(tuple(mask_action_empty.shape), (1, 0, 6))
        thickness_mask_empty = wrapper._build_thickness_state_mask(
            action_materials=torch.zeros((1, 0), dtype=torch.long),
            mask_active=torch.zeros((1, 0), dtype=torch.bool),
        )
        self.assertEqual(tuple(thickness_mask_empty.shape), (1, 0))

        rollout = TensorDict(
            {
                "rta_targets": torch.zeros((1, 1, 3), dtype=torch.float32),
                "action_materials": torch.full(
                    (1, 3), wrapper._padding_idx, dtype=torch.long
                ),
                "action_thicknesses_state": torch.zeros((1, 3), dtype=torch.float32),
                "mask_active": torch.zeros((1, 3), dtype=torch.bool),
                "log_prob_old": torch.zeros((1, 3), dtype=torch.float32),
                "returns": torch.zeros((1, 3), dtype=torch.float32),
                "advantages": torch.zeros((1, 3), dtype=torch.float32),
            },
            batch_size=[1],
        )
        update_stats = wrapper._ppo_update(model=torch.nn.Linear(1, 1), rollout=rollout)
        self.assertTrue(np.isnan(update_stats.policy_loss))


if __name__ == "__main__":
    unittest.main()

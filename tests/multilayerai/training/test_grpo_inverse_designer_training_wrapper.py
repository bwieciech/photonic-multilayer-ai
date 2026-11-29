import copy
import math
import unittest
from typing import Callable, Dict, Optional

import numpy as np
import torch
from tensordict import TensorDict

from multilayerai.dataset import DatasetType, RTATargetSample
from multilayerai.dataset.rta_dataset import RTADataset
from multilayerai.model.abstract_inverse_designer import (
    AbstractInverseDesigner,
    InverseDesignerDecodeOutput,
    InverseDesignerStepOutput,
)
from multilayerai.training.wrappers.grpo_inverse_designer_training_wrapper import (
    GRPOInverseDesignerTrainingWrapper,
)
from multilayerai.utils.refractiveindex_info import RefractiveIndexInfoCsvParser
from tests.multilayerai.testutils.asset_paths import get_test_asset_paths


class DummyConstantPolicyInverseDesigner(AbstractInverseDesigner):
    def __init__(
        self,
        num_tokens: int,
        material_bias: Optional[torch.Tensor] = None,
        thickness_mu_by_token: Optional[torch.Tensor] = None,
        thickness_kappa_by_token: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self._num_tokens = int(num_tokens)
        if material_bias is None:
            material_bias = torch.zeros((num_tokens,), dtype=torch.float32)
        self.material_bias = torch.nn.Parameter(material_bias.clone().detach().float())
        if thickness_mu_by_token is None:
            thickness_mu_by_token = torch.full((num_tokens,), 0.5, dtype=torch.float32)
        if thickness_kappa_by_token is None:
            thickness_kappa_by_token = torch.full(
                (num_tokens,), 2.0, dtype=torch.float32
            )
        self.thickness_mu_by_token = torch.nn.Parameter(
            thickness_mu_by_token.clone().detach().float()
        )
        self.thickness_kappa_by_token = torch.nn.Parameter(
            thickness_kappa_by_token.clone().detach().float()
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
        thickness_mu = self.thickness_mu_by_token.view(1, 1, -1).expand(
            batch_size, seq_len, -1
        )
        thickness_kappa = self.thickness_kappa_by_token.view(1, 1, -1).expand(
            batch_size, seq_len, -1
        )
        value = torch.zeros((batch_size, seq_len, 1), dtype=torch.float32)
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


class ThicknessCaptureGRPOInverseDesigner(DummyConstantPolicyInverseDesigner):
    def __init__(self, num_tokens: int) -> None:
        super().__init__(num_tokens=num_tokens)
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


class DummyInvalidDecodeInverseDesigner(AbstractInverseDesigner):
    def __init__(self, num_tokens: int, padding_idx: int) -> None:
        super().__init__()
        self._num_tokens = int(num_tokens)
        self._padding_idx = int(padding_idx)
        self._bias = torch.nn.Parameter(torch.zeros((num_tokens,), dtype=torch.float32))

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
        material_logits = self._bias.view(1, 1, -1).expand(batch_size, seq_len, -1)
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
        zeros = torch.zeros(
            (batch_size, num_samples, max_steps),
            dtype=torch.float32,
            device=rta_targets.device,
        )
        is_valid = torch.zeros(
            (batch_size, num_samples, max_steps),
            dtype=torch.float32,
            device=rta_targets.device,
        )
        return InverseDesignerDecodeOutput(
            materials=materials,
            thicknesses=zeros,
            thicknesses_state=zeros,
            log_prob_mat=zeros,
            log_prob_thick=zeros,
            log_prob_thick_state=zeros,
            entropy=zeros,
            entropy_state=zeros,
            is_valid=is_valid,
        )


class TestGRPOInverseDesignerTrainingWrapper(unittest.TestCase):
    def test_init_rejects_invalid_configuration(self) -> None:
        # given
        model = DummyConstantPolicyInverseDesigner(num_tokens=5)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        # when / then
        with self.assertRaises(ValueError):
            _ = GRPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                reference_model=None,  # type: ignore[arg-type]
                indices_to_alias={0: "Air"},
                refractive_indices_by_alias={"Air": lambda wl: 1.0},
                wavelengths_um=[1.0],
                t_min_um=0.01,
                t_max_um=0.5,
                padding_idx=2,
                start_of_structure_idx=3,
                end_of_structure_idx=4,
                air_material_idx=0,
                max_steps=4,
            )
        with self.assertRaises(ValueError):
            _ = GRPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                reference_model=model,
                indices_to_alias={0: "Air"},
                refractive_indices_by_alias={"Air": lambda wl: 1.0},
                wavelengths_um=[1.0],
                t_min_um=0.0,
                t_max_um=0.5,
                padding_idx=2,
                start_of_structure_idx=3,
                end_of_structure_idx=4,
                air_material_idx=0,
                max_steps=4,
            )
        with self.assertRaises(ValueError):
            _ = GRPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                reference_model=model,
                indices_to_alias={0: "Air"},
                refractive_indices_by_alias={"Air": lambda wl: 1.0},
                wavelengths_um=[1.0],
                t_min_um=0.01,
                t_max_um=0.01,
                padding_idx=2,
                start_of_structure_idx=3,
                end_of_structure_idx=4,
                air_material_idx=0,
                max_steps=4,
            )
        with self.assertRaises(ValueError):
            _ = GRPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                reference_model=model,
                indices_to_alias={0: "Air"},
                refractive_indices_by_alias={"Air": lambda wl: 1.0},
                wavelengths_um=[1.0],
                t_min_um=0.01,
                t_max_um=0.5,
                padding_idx=2,
                start_of_structure_idx=3,
                end_of_structure_idx=4,
                air_material_idx=0,
                max_steps=0,
            )
        with self.assertRaises(ValueError):
            _ = GRPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                reference_model=model,
                indices_to_alias={0: "Air"},
                refractive_indices_by_alias={"Air": lambda wl: 1.0},
                wavelengths_um=[1.0],
                t_min_um=0.01,
                t_max_um=0.5,
                padding_idx=2,
                start_of_structure_idx=3,
                end_of_structure_idx=4,
                air_material_idx=0,
                max_steps=4,
                group_size=0,
            )
        with self.assertRaises(ValueError):
            _ = GRPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                reference_model=model,
                indices_to_alias={0: "Air"},
                refractive_indices_by_alias={"Air": lambda wl: 1.0},
                wavelengths_um=[1.0],
                t_min_um=0.01,
                t_max_um=0.5,
                padding_idx=2,
                start_of_structure_idx=3,
                end_of_structure_idx=4,
                air_material_idx=0,
                max_steps=4,
                group_size=1,
            )
        with self.assertRaises(ValueError):
            _ = GRPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                reference_model=model,
                indices_to_alias={0: "Air"},
                refractive_indices_by_alias={"Air": lambda wl: 1.0},
                wavelengths_um=[1.0],
                t_min_um=0.01,
                t_max_um=0.5,
                padding_idx=2,
                start_of_structure_idx=3,
                end_of_structure_idx=4,
                air_material_idx=0,
                max_steps=4,
                beta=-0.1,
            )
        with self.assertRaises(ValueError):
            _ = GRPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                reference_model=model,
                indices_to_alias={0: "Air"},
                refractive_indices_by_alias={"Air": lambda wl: 1.0},
                wavelengths_um=[1.0],
                t_min_um=0.01,
                t_max_um=0.5,
                padding_idx=2,
                start_of_structure_idx=3,
                end_of_structure_idx=4,
                air_material_idx=0,
                max_steps=4,
                clip_eps=0.0,
            )
        with self.assertRaises(ValueError):
            _ = GRPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                reference_model=model,
                indices_to_alias={0: "Air"},
                refractive_indices_by_alias={"Air": lambda wl: 1.0},
                wavelengths_um=[1.0],
                t_min_um=0.01,
                t_max_um=0.5,
                padding_idx=2,
                start_of_structure_idx=3,
                end_of_structure_idx=4,
                air_material_idx=0,
                max_steps=4,
                epochs_per_iter=0,
            )
        with self.assertRaises(ValueError):
            _ = GRPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                reference_model=model,
                indices_to_alias={0: "Air"},
                refractive_indices_by_alias={"Air": lambda wl: 1.0},
                wavelengths_um=[1.0],
                t_min_um=0.01,
                t_max_um=0.5,
                padding_idx=2,
                start_of_structure_idx=3,
                end_of_structure_idx=4,
                air_material_idx=0,
                max_steps=4,
                entropy_coef=-0.01,
            )
        with self.assertRaises(ValueError):
            _ = GRPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                reference_model=model,
                indices_to_alias={0: "Air"},
                refractive_indices_by_alias={"Air": lambda wl: 1.0},
                wavelengths_um=[1.0],
                t_min_um=0.01,
                t_max_um=0.5,
                padding_idx=2,
                start_of_structure_idx=3,
                end_of_structure_idx=4,
                air_material_idx=0,
                max_steps=4,
                min_eos_step=-1,
            )
        with self.assertRaises(ValueError):
            _ = GRPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                reference_model=model,
                indices_to_alias={0: "Air"},
                refractive_indices_by_alias={"Air": lambda wl: 1.0},
                wavelengths_um=[1.0],
                t_min_um=0.01,
                t_max_um=0.5,
                padding_idx=2,
                start_of_structure_idx=3,
                end_of_structure_idx=4,
                air_material_idx=0,
                max_steps=4,
                minibatch_size=0,
            )
        with self.assertRaises(ValueError):
            _ = GRPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                reference_model=model,
                indices_to_alias={0: "Air"},
                refractive_indices_by_alias={"Air": lambda wl: 1.0},
                wavelengths_um=[1.0],
                t_min_um=0.01,
                t_max_um=0.5,
                padding_idx=2,
                start_of_structure_idx=3,
                end_of_structure_idx=4,
                air_material_idx=0,
                max_steps=4,
                max_eval_batches=0,
            )
        with self.assertRaises(ValueError):
            _ = GRPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                reference_model=model,
                indices_to_alias={0: "Air"},
                refractive_indices_by_alias={"Air": lambda wl: 1.0},
                wavelengths_um=[1.0],
                t_min_um=0.01,
                t_max_um=0.5,
                padding_idx=2,
                start_of_structure_idx=3,
                end_of_structure_idx=4,
                air_material_idx=0,
                max_steps=4,
                normalization_epsilon=0.0,
            )
        with self.assertRaises(ValueError):
            _ = GRPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                reference_model=model,
                indices_to_alias={0: "Air"},
                refractive_indices_by_alias={"Air": lambda wl: 1.0},
                wavelengths_um=[1.0],
                t_min_um=0.01,
                t_max_um=0.5,
                padding_idx=2,
                start_of_structure_idx=3,
                end_of_structure_idx=4,
                air_material_idx=0,
                max_steps=4,
                normalized_thickness_epsilon=0.0,
            )
        with self.assertRaises(ValueError):
            _ = GRPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                reference_model=model,
                indices_to_alias={0: "Air"},
                refractive_indices_by_alias={"Air": lambda wl: 1.0},
                wavelengths_um=[1.0],
                t_min_um=0.01,
                t_max_um=0.5,
                padding_idx=2,
                start_of_structure_idx=3,
                end_of_structure_idx=4,
                air_material_idx=0,
                max_steps=4,
                group_reward_epsilon=0.0,
            )

    def test_init_rejects_unsupported_tmm_backend(self) -> None:
        # given
        model = DummyConstantPolicyInverseDesigner(num_tokens=5)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        # when / then
        with self.assertRaises(ValueError):
            _ = GRPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                reference_model=model,
                indices_to_alias={0: "Air"},
                refractive_indices_by_alias={"Air": lambda wl: 1.0},
                wavelengths_um=[1.0],
                t_min_um=0.01,
                t_max_um=0.5,
                padding_idx=2,
                start_of_structure_idx=3,
                end_of_structure_idx=4,
                air_material_idx=0,
                max_steps=4,
                tmm_backend="unsupported",
            )

    def test_init_accepts_group_size_two(self) -> None:
        # given
        model = DummyConstantPolicyInverseDesigner(num_tokens=5)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        # when
        wrapper = GRPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=model,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=0.01,
            t_max_um=0.5,
            padding_idx=2,
            start_of_structure_idx=3,
            end_of_structure_idx=4,
            air_material_idx=0,
            max_steps=4,
            group_size=2,
        )

        # then
        self.assertEqual(wrapper._group_size, 2)

    def test_train_step_rejects_none_batch(self) -> None:
        # given
        model = DummyConstantPolicyInverseDesigner(num_tokens=5)
        reference = DummyConstantPolicyInverseDesigner(num_tokens=5)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        wrapper = GRPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=reference,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=0.01,
            t_max_um=0.5,
            padding_idx=2,
            start_of_structure_idx=3,
            end_of_structure_idx=4,
            air_material_idx=0,
            max_steps=4,
        )

        # when / then
        with self.assertRaises(ValueError):
            _ = wrapper.train_step(
                model=model, batch=None, global_step=0, epoch_index=0
            )

    def test_grpo_update_returns_nan_when_no_active_steps(self) -> None:
        # given
        model = DummyConstantPolicyInverseDesigner(num_tokens=5)
        reference = DummyConstantPolicyInverseDesigner(num_tokens=5)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        wrapper = GRPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=reference,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=0.01,
            t_max_um=0.5,
            padding_idx=2,
            start_of_structure_idx=3,
            end_of_structure_idx=4,
            air_material_idx=0,
            max_steps=4,
        )
        rollout = TensorDict(
            {
                "rta_targets": torch.zeros((2, 2, 3), dtype=torch.float32),
                "action_materials": torch.zeros((2, 4), dtype=torch.long),
                "action_thicknesses_state": torch.zeros((2, 4), dtype=torch.float32),
                "mask_active": torch.zeros((2, 4), dtype=torch.bool),
                "log_prob_old": torch.zeros((2, 4), dtype=torch.float32),
                "advantages": torch.zeros((2, 4), dtype=torch.float32),
            },
            batch_size=[2],
        )

        # when
        stats = wrapper._grpo_update(model=model, rollout=rollout)

        # then
        self.assertTrue(np.isnan(stats.policy_loss))
        self.assertEqual(stats.num_optimizer_steps, 0)

    def test_normalize_group_rewards_standardizes_with_population_std(self) -> None:
        # given
        num_tokens = 5
        current = DummyConstantPolicyInverseDesigner(num_tokens=num_tokens)
        reference = DummyConstantPolicyInverseDesigner(num_tokens=num_tokens)
        optimizer = torch.optim.Adam(current.parameters(), lr=1e-3)
        wrapper = GRPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=reference,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=0.01,
            t_max_um=0.5,
            padding_idx=2,
            start_of_structure_idx=3,
            end_of_structure_idx=4,
            air_material_idx=0,
            max_steps=4,
            group_reward_epsilon=0.25,
        )
        rewards = torch.tensor(
            [[1.0, 2.0, 3.0], [10.0, 10.0, 10.0]], dtype=torch.float64
        )
        expected_population_std = math.sqrt(2.0 / 3.0)
        expected = torch.tensor(
            [
                [
                    -1.0 / (expected_population_std + 0.25),
                    0.0,
                    1.0 / (expected_population_std + 0.25),
                ],
                [0.0, 0.0, 0.0],
            ],
            dtype=torch.float64,
        )
        expected_group_std = torch.tensor(
            [expected_population_std, 0.0], dtype=torch.float64
        )

        # when
        normalized, group_std = wrapper._normalize_group_rewards(rewards)

        # then
        torch.testing.assert_close(normalized, expected, rtol=0.0, atol=1e-12)
        torch.testing.assert_close(group_std, expected_group_std, rtol=0.0, atol=1e-12)
        self.assertEqual(normalized.dtype, torch.float64)
        self.assertEqual(normalized.device, rewards.device)

    def test_normalize_group_rewards_rejects_wrong_shape(self) -> None:
        # given
        model = DummyConstantPolicyInverseDesigner(num_tokens=5)
        reference = DummyConstantPolicyInverseDesigner(num_tokens=5)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        wrapper = GRPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=reference,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=0.01,
            t_max_um=0.5,
            padding_idx=2,
            start_of_structure_idx=3,
            end_of_structure_idx=4,
            air_material_idx=0,
            max_steps=4,
        )

        # when / then
        with self.assertRaises(ValueError) as context:
            _ = wrapper._normalize_group_rewards(torch.zeros((3,), dtype=torch.float32))
        self.assertEqual(
            str(context.exception),
            "rewards must be a 2D tensor of shape (batch, group).",
        )

    def test_compute_grpo_losses_clamps_log_ratio_before_exponentiation(self) -> None:
        # given
        model = DummyConstantPolicyInverseDesigner(num_tokens=5)
        reference = DummyConstantPolicyInverseDesigner(num_tokens=5)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        wrapper = GRPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=reference,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=0.01,
            t_max_um=0.5,
            padding_idx=2,
            start_of_structure_idx=3,
            end_of_structure_idx=4,
            air_material_idx=0,
            max_steps=4,
            group_size=2,
            beta=0.0,
            entropy_coef=0.0,
        )
        log_prob_old = torch.zeros((1, 1), dtype=torch.float32)
        log_prob_new = torch.full(
            (1, 1), 1000.0, dtype=torch.float32, requires_grad=True
        )
        advantages = torch.full((1, 1), -1.0, dtype=torch.float32)
        entropy_state = torch.zeros((1, 1), dtype=torch.float32)
        joint_kl_ref = torch.zeros((1, 1), dtype=torch.float32)
        mask_active = torch.ones((1, 1), dtype=torch.bool)

        # when
        loss_output = wrapper._compute_grpo_losses(
            log_prob_new=log_prob_new,
            log_prob_old=log_prob_old,
            advantages=advantages,
            entropy_state=entropy_state,
            joint_kl_ref=joint_kl_ref,
            mask_active=mask_active,
        )
        loss_output["loss"].backward()

        # then
        self.assertTrue(torch.isfinite(loss_output["loss"]).item())
        ratio = torch.exp(torch.clamp(log_prob_new - log_prob_old, min=-20.0, max=20.0))
        self.assertTrue(torch.isfinite(ratio).all().item())
        self.assertTrue(torch.isfinite(log_prob_new.grad).all().item())

    def test_compute_grpo_losses_is_finite_for_float16_log_probs(self) -> None:
        # given
        model = DummyConstantPolicyInverseDesigner(num_tokens=5)
        reference = DummyConstantPolicyInverseDesigner(num_tokens=5)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        wrapper = GRPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=reference,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=0.01,
            t_max_um=0.5,
            padding_idx=2,
            start_of_structure_idx=3,
            end_of_structure_idx=4,
            air_material_idx=0,
            max_steps=4,
            group_size=2,
            beta=0.0,
            entropy_coef=0.0,
        )
        log_prob_old = torch.zeros((1, 1), dtype=torch.float16)
        log_prob_new = torch.full(
            (1, 1), 1000.0, dtype=torch.float16, requires_grad=True
        )
        advantages = torch.full((1, 1), -1.0, dtype=torch.float32)
        entropy_state = torch.zeros((1, 1), dtype=torch.float32)
        joint_kl_ref = torch.zeros((1, 1), dtype=torch.float32)
        mask_active = torch.ones((1, 1), dtype=torch.bool)

        # when
        loss_output = wrapper._compute_grpo_losses(
            log_prob_new=log_prob_new,
            log_prob_old=log_prob_old,
            advantages=advantages,
            entropy_state=entropy_state,
            joint_kl_ref=joint_kl_ref,
            mask_active=mask_active,
        )
        loss_output["loss"].backward()

        # then
        self.assertTrue(torch.isfinite(loss_output["loss"]).item())
        self.assertIsNotNone(log_prob_new.grad)
        self.assertTrue(
            torch.isfinite(log_prob_new.grad.to(dtype=torch.float32)).all().item()
        )

    def test_build_current_state_uses_boundary_thickness_for_sos(self) -> None:
        # given
        model = DummyConstantPolicyInverseDesigner(num_tokens=5)
        reference = DummyConstantPolicyInverseDesigner(num_tokens=5)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        wrapper = GRPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=reference,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=10.0,
            t_max_um=110.0,
            padding_idx=2,
            start_of_structure_idx=3,
            end_of_structure_idx=4,
            air_material_idx=0,
            max_steps=4,
            group_size=2,
            beta=0.0,
            entropy_coef=0.0,
        )
        action_materials = torch.tensor([[0, 1, 4], [0, 2, 4]], dtype=torch.long)
        action_thicknesses_state = torch.tensor(
            [[0.0, 20.0, 0.0], [0.0, 30.0, 0.0]], dtype=torch.float64
        )

        # when
        current_materials, current_thicknesses = wrapper._build_current_state(
            action_materials=action_materials,
            action_thicknesses_state=action_thicknesses_state,
        )

        # then
        expected_current_materials = torch.tensor(
            [[3, 0, 1], [3, 0, 2]], dtype=torch.long
        )
        torch.testing.assert_close(current_materials, expected_current_materials)
        torch.testing.assert_close(
            current_thicknesses[:, 0],
            torch.full((2,), 60.0, dtype=torch.float64),
        )
        torch.testing.assert_close(
            current_thicknesses[:, 1:],
            action_thicknesses_state[:, :-1],
        )

    def test_compute_policy_statistics_uses_boundary_thickness_as_sos_state(
        self,
    ) -> None:
        # given
        model = ThicknessCaptureGRPOInverseDesigner(num_tokens=5)
        reference = DummyConstantPolicyInverseDesigner(num_tokens=5)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        wrapper = GRPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=reference,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=10.0,
            t_max_um=110.0,
            padding_idx=2,
            start_of_structure_idx=3,
            end_of_structure_idx=4,
            air_material_idx=0,
            max_steps=4,
            group_size=2,
            beta=0.0,
            entropy_coef=0.0,
        )
        rta_targets = torch.zeros((2, 1, 3), dtype=torch.float32)
        action_materials = torch.tensor([[0, 1, 4], [0, 2, 4]], dtype=torch.long)
        action_thicknesses_state = torch.tensor(
            [[0.0, 20.0, 0.0], [0.0, 30.0, 0.0]], dtype=torch.float32
        )
        mask_active = torch.ones_like(action_materials, dtype=torch.bool)

        # when
        _ = wrapper._compute_policy_statistics(
            model=model,
            rta_targets=rta_targets,
            action_materials=action_materials,
            action_thicknesses_state=action_thicknesses_state,
            mask_active=mask_active,
        )

        # then
        self.assertIsNotNone(model.seen_sos_thickness)
        torch.testing.assert_close(
            model.seen_sos_thickness,
            torch.full((2,), 60.0, dtype=torch.float32),
        )

    def test_compute_terminal_rewards_applies_penalties(self) -> None:
        # given
        model = DummyConstantPolicyInverseDesigner(num_tokens=5)
        reference = DummyConstantPolicyInverseDesigner(num_tokens=5)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        wrapper = GRPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=reference,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=0.01,
            t_max_um=0.5,
            padding_idx=2,
            start_of_structure_idx=3,
            end_of_structure_idx=4,
            air_material_idx=0,
            max_steps=4,
            invalid_penalty=-1.0,
            unfinished_penalty=-2.0,
        )
        rta_targets = torch.zeros((2, 2, 3), dtype=torch.float32)
        materials = torch.zeros((2, 4), dtype=torch.long)
        thicknesses = torch.zeros((2, 4), dtype=torch.float32)
        finished_mask = torch.tensor([False, False], dtype=torch.bool)
        valid_mask = torch.tensor([False, False], dtype=torch.bool)

        # when
        rewards, spectrum_l1_mean, validity_rate = wrapper._compute_terminal_rewards(
            rta_targets=rta_targets,
            action_materials=materials,
            thicknesses_physical=thicknesses,
            finished_mask=finished_mask,
            valid_mask=valid_mask,
            device=torch.device("cpu"),
        )

        # then
        torch.testing.assert_close(rewards, torch.full((2,), -2.0))
        self.assertIsNone(spectrum_l1_mean)
        self.assertEqual(validity_rate, 0.0)

    def test_compute_terminal_rewards_applies_invalid_penalty_to_finished_rows(
        self,
    ) -> None:
        # given
        model = DummyConstantPolicyInverseDesigner(num_tokens=5)
        reference = DummyConstantPolicyInverseDesigner(num_tokens=5)
        wrapper = GRPOInverseDesignerTrainingWrapper(
            optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
            reference_model=reference,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=0.01,
            t_max_um=0.5,
            padding_idx=2,
            start_of_structure_idx=3,
            end_of_structure_idx=4,
            air_material_idx=0,
            max_steps=4,
            invalid_penalty=-1.0,
            unfinished_penalty=-2.0,
        )

        # when
        rewards, spectrum_l1_mean, validity_rate = wrapper._compute_terminal_rewards(
            rta_targets=torch.zeros((2, 2, 3), dtype=torch.float32),
            action_materials=torch.zeros((2, 4), dtype=torch.long),
            thicknesses_physical=torch.zeros((2, 4), dtype=torch.float32),
            finished_mask=torch.tensor([True, True], dtype=torch.bool),
            valid_mask=torch.tensor([False, False], dtype=torch.bool),
            device=torch.device("cpu"),
        )

        # then
        torch.testing.assert_close(rewards, torch.full((2,), -1.0))
        self.assertIsNone(spectrum_l1_mean)
        self.assertEqual(validity_rate, 0.0)

    def test_compute_beta_kl_matches_closed_form(self) -> None:
        # given
        alpha_theta = torch.tensor([2.0], dtype=torch.float32)
        beta_theta = torch.tensor([5.0], dtype=torch.float32)
        alpha_ref = torch.tensor([3.0], dtype=torch.float32)
        beta_ref = torch.tensor([4.0], dtype=torch.float32)

        # when
        kl = GRPOInverseDesignerTrainingWrapper._compute_beta_kl(
            alpha_theta=alpha_theta,
            beta_theta=beta_theta,
            alpha_ref=alpha_ref,
            beta_ref=beta_ref,
        )

        # then
        log_beta_theta = (
            torch.lgamma(alpha_theta)
            + torch.lgamma(beta_theta)
            - torch.lgamma(alpha_theta + beta_theta)
        )
        log_beta_ref = (
            torch.lgamma(alpha_ref)
            + torch.lgamma(beta_ref)
            - torch.lgamma(alpha_ref + beta_ref)
        )
        expected = (
            (log_beta_ref - log_beta_theta)
            + (alpha_theta - alpha_ref)
            * (torch.digamma(alpha_theta) - torch.digamma(alpha_theta + beta_theta))
            + (beta_theta - beta_ref)
            * (torch.digamma(beta_theta) - torch.digamma(alpha_theta + beta_theta))
        )
        torch.testing.assert_close(kl, expected)

    def test_joint_kl_to_reference_matches_manual_computation(self) -> None:
        # given
        num_tokens = 5
        padding_idx = 2
        start_of_structure_idx = 3
        end_of_structure_idx = 4
        air_material_idx = 0
        current = DummyConstantPolicyInverseDesigner(num_tokens=num_tokens)
        reference = DummyConstantPolicyInverseDesigner(num_tokens=num_tokens)
        optimizer = torch.optim.Adam(current.parameters(), lr=1e-3)
        wrapper = GRPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=reference,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=0.01,
            t_max_um=0.5,
            padding_idx=padding_idx,
            start_of_structure_idx=start_of_structure_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
            max_steps=2,
            min_eos_step=0,
        )
        device = torch.device("cpu")
        material_logits_theta = torch.tensor(
            [[[0.0, 1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]]],
            dtype=torch.float32,
            device=device,
        )
        material_logits_ref = torch.tensor(
            [[[0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]]],
            dtype=torch.float32,
            device=device,
        )
        thickness_mu_theta = torch.tensor(
            [[[0.4, 0.6, 0.5, 0.5, 0.5], [0.4, 0.6, 0.5, 0.5, 0.5]]],
            dtype=torch.float32,
            device=device,
        )
        thickness_kappa_theta = torch.tensor(
            [[[2.0, 3.0, 2.0, 2.0, 2.0], [2.0, 3.0, 2.0, 2.0, 2.0]]],
            dtype=torch.float32,
            device=device,
        )
        thickness_mu_ref = torch.tensor(
            [[[0.5, 0.4, 0.5, 0.5, 0.5], [0.5, 0.4, 0.5, 0.5, 0.5]]],
            dtype=torch.float32,
            device=device,
        )
        thickness_kappa_ref = torch.tensor(
            [[[2.0, 4.0, 2.0, 2.0, 2.0], [2.0, 4.0, 2.0, 2.0, 2.0]]],
            dtype=torch.float32,
            device=device,
        )
        action_mask = wrapper._build_action_mask(
            model=current,
            current_materials=torch.zeros((1, 2), dtype=torch.long, device=device),
            dtype=torch.float32,
        )

        # when
        kl = wrapper._compute_joint_kl_to_reference(
            material_logits_theta=material_logits_theta,
            thickness_mu_theta=thickness_mu_theta,
            thickness_kappa_theta=thickness_kappa_theta,
            material_logits_ref=material_logits_ref,
            thickness_mu_ref=thickness_mu_ref,
            thickness_kappa_ref=thickness_kappa_ref,
            action_mask=action_mask,
        )

        # then
        masked_theta = material_logits_theta.masked_fill(action_mask == 0, -torch.inf)
        masked_ref = material_logits_ref.masked_fill(action_mask == 0, -torch.inf)
        log_probs_theta = torch.nn.functional.log_softmax(masked_theta, dim=-1)
        log_probs_ref = torch.nn.functional.log_softmax(masked_ref, dim=-1)
        probs_theta = torch.exp(log_probs_theta)
        action_mask_bool = action_mask.to(dtype=torch.bool)
        log_probs_theta = torch.where(
            action_mask_bool, log_probs_theta, torch.zeros_like(log_probs_theta)
        )
        log_probs_ref = torch.where(
            action_mask_bool, log_probs_ref, torch.zeros_like(log_probs_ref)
        )
        probs_theta = torch.where(
            action_mask_bool, probs_theta, torch.zeros_like(probs_theta)
        )
        kl_mat = torch.sum(probs_theta * (log_probs_theta - log_probs_ref), dim=-1)

        alpha_theta = thickness_mu_theta * thickness_kappa_theta
        beta_theta = (1.0 - thickness_mu_theta) * thickness_kappa_theta
        alpha_ref = thickness_mu_ref * thickness_kappa_ref
        beta_ref = (1.0 - thickness_mu_ref) * thickness_kappa_ref
        beta_kl = GRPOInverseDesignerTrainingWrapper._compute_beta_kl(
            alpha_theta=alpha_theta,
            beta_theta=beta_theta,
            alpha_ref=alpha_ref,
            beta_ref=beta_ref,
        )
        thickness_token_mask = wrapper._build_thickness_token_mask(
            seq_len=2, num_tokens=num_tokens, device=device, dtype=torch.float32
        )
        expected_beta_kl = torch.sum(
            probs_theta * beta_kl * thickness_token_mask, dim=-1
        )
        expected = kl_mat + expected_beta_kl
        torch.testing.assert_close(kl, expected)
        self.assertEqual(float(kl[0, 0].item()), 0.0)

    def test_train_epoch_and_evaluate_run_with_dataset_asset(self) -> None:
        # given
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        dataset = RTADataset(
            dataset_path, cache_data=False, dataset_type=DatasetType.TRAIN
        )
        _materials, _thicknesses, _num_layers, rta = dataset[0]
        rta_small = torch.as_tensor(rta[:2], dtype=torch.float32).unsqueeze(0)
        dataloader = [{"target_rta": rta_small}]

        refractive_indices_by_alias: Dict[str, Callable[[float], complex]] = (
            RefractiveIndexInfoCsvParser.build_refractive_index_map(
                refractive_indices_dir
            )
        )
        refractive_indices_by_alias["Air"] = lambda wavelength_um: 1.00027

        materials, thicknesses, _num_layers, _rta = dataset[0]
        model = DummyFixedTrajectoryInverseDesigner(
            num_tokens=dataset.num_tokens,
            padding_idx=dataset.padding_idx,
            end_of_structure_idx=dataset.end_of_structure_idx,
            material_sequence=torch.as_tensor(materials[1:], dtype=torch.long),
            thickness_sequence=torch.as_tensor(thicknesses[1:], dtype=torch.float32),
        )
        reference_model = copy.deepcopy(model).eval()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
        wrapper = GRPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=reference_model,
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
            group_size=2,
            beta=0.0,
            entropy_coef=0.0,
            epochs_per_iter=1,
            minibatch_size=1,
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
        self.assertIn("reference_model_state_dict", state)

    def test_train_epoch_returns_empty_metrics_for_empty_dataloader(self) -> None:
        # given
        num_tokens = 6
        current = DummyFixedTrajectoryInverseDesigner(
            num_tokens=num_tokens,
            padding_idx=3,
            end_of_structure_idx=5,
            material_sequence=torch.tensor([0, 1, 0, 5], dtype=torch.long),
            thickness_sequence=torch.tensor([0.0, 0.2, 0.0, 0.0], dtype=torch.float32),
        )
        reference = copy.deepcopy(current).eval()
        optimizer = torch.optim.Adam(current.parameters(), lr=1e-3)
        wrapper = GRPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=reference,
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
            group_size=2,
            beta=0.0,
            entropy_coef=0.0,
            epochs_per_iter=1,
            minibatch_size=1,
        )

        # when
        epoch_out = wrapper.train_epoch(model=current, dataloader=[], epoch_index=3)

        # then
        self.assertEqual(epoch_out.epoch_index, 3)
        self.assertEqual(epoch_out.num_steps, 0)
        self.assertEqual(epoch_out.num_examples, 0)
        self.assertEqual(epoch_out.metrics, {})

    def test_evaluate_includes_penalties_in_reward_mean_when_configured(self) -> None:
        # given
        num_tokens = 6
        padding_idx = 3
        model = DummyInvalidDecodeInverseDesigner(
            num_tokens=num_tokens, padding_idx=padding_idx
        )
        reference = copy.deepcopy(model).eval()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        wrapper = GRPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=reference,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=0.01,
            t_max_um=0.5,
            padding_idx=padding_idx,
            start_of_structure_idx=4,
            end_of_structure_idx=5,
            air_material_idx=0,
            max_steps=4,
            group_size=2,
            beta=0.0,
            entropy_coef=0.0,
            epochs_per_iter=1,
            max_eval_batches=1,
            invalid_penalty=-1.0,
            unfinished_penalty=-2.0,
        )
        dataloader = [{"target_rta": torch.zeros((1, 2, 3), dtype=torch.float32)}]

        # when
        eval_output = wrapper.evaluate(
            model=model, dataloader=dataloader, split="validation"
        )

        # then
        self.assertIsNotNone(eval_output.validation_reward)
        self.assertAlmostEqual(float(eval_output.validation_reward), -2.0, places=6)
        self.assertEqual(eval_output.metrics["validity_rate"], 0.0)
        self.assertEqual(eval_output.metrics["finished_rate"], 0.0)
        self.assertNotIn("spectrum_l1_mean", eval_output.metrics)

    def test_evaluate_returns_none_when_no_ready_trajectories_and_no_penalties(
        self,
    ) -> None:
        # given
        num_tokens = 6
        padding_idx = 3
        model = DummyInvalidDecodeInverseDesigner(
            num_tokens=num_tokens, padding_idx=padding_idx
        )
        reference = copy.deepcopy(model).eval()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        wrapper = GRPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=reference,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=0.01,
            t_max_um=0.5,
            padding_idx=padding_idx,
            start_of_structure_idx=4,
            end_of_structure_idx=5,
            air_material_idx=0,
            max_steps=4,
            group_size=2,
            beta=0.0,
            entropy_coef=0.0,
            epochs_per_iter=1,
        )
        dataloader = [{"target_rta": torch.zeros((1, 2, 3), dtype=torch.float32)}]

        # when
        eval_output = wrapper.evaluate(
            model=model, dataloader=dataloader, split="validation"
        )

        # then
        self.assertIsNone(eval_output.validation_reward)
        self.assertNotIn("spectrum_l1_mean", eval_output.metrics)

    def test_evaluate_respects_max_eval_batches(self) -> None:
        # given
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        dataset = RTADataset(
            dataset_path, cache_data=False, dataset_type=DatasetType.TRAIN
        )
        materials, thicknesses, _num_layers, rta = dataset[0]
        rta_small = torch.as_tensor(rta[:2], dtype=torch.float32).unsqueeze(0)
        dataloader = [{"target_rta": rta_small}, {"target_rta": rta_small}]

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
        reference_model = copy.deepcopy(model).eval()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
        wrapper = GRPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=reference_model,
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
            group_size=2,
            beta=0.0,
            entropy_coef=0.0,
            epochs_per_iter=1,
            max_eval_batches=1,
        )

        # when
        eval_output = wrapper.evaluate(
            model=model, dataloader=dataloader, split="validation"
        )

        # then
        self.assertEqual(eval_output.metrics["num_examples"], 1.0)

    def test_evaluate_with_ready_trajectories_includes_simulation_when_penalties_enabled(
        self,
    ) -> None:
        # given
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        dataset = RTADataset(
            dataset_path, cache_data=False, dataset_type=DatasetType.TRAIN
        )
        materials, thicknesses, _num_layers, rta = dataset[0]
        rta_small = torch.as_tensor(rta[:2], dtype=torch.float32).unsqueeze(0)
        dataloader = [{"target_rta": rta_small}]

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
        reference_model = copy.deepcopy(model).eval()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
        wrapper = GRPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=reference_model,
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
            group_size=2,
            beta=0.0,
            entropy_coef=0.0,
            epochs_per_iter=1,
            invalid_penalty=-1.0,
        )

        # when
        eval_output = wrapper.evaluate(
            model=model, dataloader=dataloader, split="validation"
        )

        # then
        self.assertIsNotNone(eval_output.validation_reward)
        self.assertIn("spectrum_l1_mean", eval_output.metrics)

    def test_zero_length_masks_return_empty_tensors(self) -> None:
        # given
        model = DummyConstantPolicyInverseDesigner(num_tokens=5)
        reference = DummyConstantPolicyInverseDesigner(num_tokens=5)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        wrapper = GRPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=reference,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=0.01,
            t_max_um=0.5,
            padding_idx=2,
            start_of_structure_idx=3,
            end_of_structure_idx=4,
            air_material_idx=0,
            max_steps=4,
        )

        # when
        action_mask = wrapper._build_action_mask(
            model=model,
            current_materials=torch.empty((2, 0), dtype=torch.long),
            dtype=torch.float32,
        )
        thickness_mask = wrapper._build_thickness_state_mask(
            action_materials=torch.zeros((2, 0), dtype=torch.long),
            mask_active=torch.zeros((2, 0), dtype=torch.bool),
        )

        # then
        self.assertEqual(action_mask.shape, (2, 0, 5))
        self.assertEqual(thickness_mask.shape, (2, 0))

    def test_resolve_model_device_defaults_to_cpu_when_no_parameters(self) -> None:
        # given
        module = torch.nn.Identity()

        # when
        device = GRPOInverseDesignerTrainingWrapper._resolve_model_device(module)

        # then
        self.assertEqual(device.type, "cpu")

    def test_extract_rta_targets_supports_tuple_and_rejects_unknown(self) -> None:
        # given
        model = DummyConstantPolicyInverseDesigner(num_tokens=5)
        reference = DummyConstantPolicyInverseDesigner(num_tokens=5)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        wrapper = GRPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=reference,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=0.01,
            t_max_um=0.5,
            padding_idx=2,
            start_of_structure_idx=3,
            end_of_structure_idx=4,
            air_material_idx=0,
            max_steps=4,
        )
        device = torch.device("cpu")
        tuple_batch = (
            torch.zeros((1, 4), dtype=torch.long),
            torch.zeros((1, 4), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.long),
            torch.zeros((1, 2, 3), dtype=torch.float32),
        )

        # when
        rta_targets = wrapper._extract_rta_targets(batch=tuple_batch, device=device)

        # then
        self.assertEqual(rta_targets.shape, (1, 2, 3))

        # when
        rta_target_sample = wrapper._extract_rta_targets(
            batch=RTATargetSample(
                target_rta=torch.zeros((1, 2, 3), dtype=torch.float32)
            ),
            device=device,
        )

        # then
        self.assertEqual(rta_target_sample.shape, (1, 2, 3))

        # when / then
        with self.assertRaises(TypeError):
            _ = wrapper._extract_rta_targets(batch=object(), device=device)

    def test_prepend_start_token_if_missing_validates_inputs_and_is_noop_when_present(
        self,
    ) -> None:
        # given
        model = DummyConstantPolicyInverseDesigner(num_tokens=5)
        reference = DummyConstantPolicyInverseDesigner(num_tokens=5)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        wrapper = GRPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=reference,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=0.01,
            t_max_um=0.5,
            padding_idx=2,
            start_of_structure_idx=3,
            end_of_structure_idx=4,
            air_material_idx=0,
            max_steps=4,
        )

        # when / then
        with self.assertRaises(ValueError):
            _ = wrapper._prepend_start_token_if_missing(
                np.zeros((1, 2), dtype=np.int64),
                np.zeros((1, 3), dtype=np.float64),
            )
        with self.assertRaises(ValueError):
            _ = wrapper._prepend_start_token_if_missing(
                np.zeros((2,), dtype=np.int64),
                np.zeros((2,), dtype=np.float64),
            )
        with self.assertRaises(ValueError):
            _ = wrapper._prepend_start_token_if_missing(
                np.zeros((2, 0), dtype=np.int64),
                np.zeros((2, 0), dtype=np.float64),
            )

        # when
        materials = np.full((2, 3), wrapper._start_of_structure_idx, dtype=np.int64)
        thicknesses = np.zeros((2, 3), dtype=np.float64)
        out_materials, out_thicknesses = wrapper._prepend_start_token_if_missing(
            materials, thicknesses
        )

        # then
        np.testing.assert_array_equal(out_materials, materials)
        np.testing.assert_array_equal(out_thicknesses, thicknesses)

        # when
        no_start_materials = np.array(
            [
                [0, 1, 4, 2],
                [1, 0, 4, 2],
            ],
            dtype=np.int64,
        )
        no_start_thicknesses = np.array(
            [
                [0.2, 0.3, 0.0, 0.0],
                [0.4, 0.5, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        out_materials, out_thicknesses = wrapper._prepend_start_token_if_missing(
            no_start_materials, no_start_thicknesses
        )

        # then
        expected_materials = np.array(
            [
                [wrapper._start_of_structure_idx, 0, 1, 4, 2],
                [wrapper._start_of_structure_idx, 1, 0, 4, 2],
            ],
            dtype=np.int64,
        )
        expected_thicknesses = np.array(
            [
                [0.0, 0.2, 0.3, 0.0, 0.0],
                [0.0, 0.4, 0.5, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        np.testing.assert_array_equal(out_materials, expected_materials)
        np.testing.assert_array_equal(out_thicknesses, expected_thicknesses)

        # when
        mixed_materials = np.array(
            [
                [wrapper._start_of_structure_idx, 0, 4, 2],
                [0, 1, 4, 2],
            ],
            dtype=np.int64,
        )
        mixed_thicknesses = np.array(
            [
                [0.0, 0.1, 0.0, 0.0],
                [0.2, 0.3, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        out_materials, out_thicknesses = wrapper._prepend_start_token_if_missing(
            mixed_materials, mixed_thicknesses
        )

        # then
        expected_materials = np.array(
            [
                [wrapper._start_of_structure_idx, 0, 4, 2, wrapper._padding_idx],
                [wrapper._start_of_structure_idx, 0, 1, 4, 2],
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
        np.testing.assert_array_equal(out_materials, expected_materials)
        np.testing.assert_array_equal(out_thicknesses, expected_thicknesses)
        self.assertTrue(
            np.all(
                np.sum(out_materials == wrapper._start_of_structure_idx, axis=1) == 1
            )
        )


if __name__ == "__main__":
    unittest.main()

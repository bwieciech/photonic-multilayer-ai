import copy
import math
import unittest
from typing import Callable, Dict, Optional
from unittest.mock import Mock, call, patch

import numpy as np
import torch

from multilayerai.dataset import DatasetType, RTATargetSample
from multilayerai.dataset.rta_dataset import RTADataset
from multilayerai.model.abstract_inverse_designer import (
    AbstractInverseDesigner,
    InverseDesignerDecodeOutput,
    InverseDesignerStepOutput,
)
from multilayerai.training.reward_scores import RewardScores
from multilayerai.training.wrappers.dpo_inverse_designer_training_wrapper import (
    DPOInverseDesignerTrainingWrapper,
    DPOPreferencePairs,
)
from multilayerai.utils.refractiveindex_info import RefractiveIndexInfoCsvParser
from tests.multilayerai.testutils.asset_paths import get_test_asset_paths


class DummyLogitBiasInverseDesigner(AbstractInverseDesigner):
    def __init__(
        self,
        num_tokens: int,
        thickness_mu: float = 0.5,
        thickness_kappa: float = 2.0,
    ) -> None:
        super().__init__()
        self._num_tokens = int(num_tokens)
        self.material_bias = torch.nn.Parameter(torch.zeros((num_tokens,)))
        self._thickness_mu = float(thickness_mu)
        self._thickness_kappa = float(thickness_kappa)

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


class ThicknessCaptureDPOInverseDesigner(DummyLogitBiasInverseDesigner):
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


class TokenDependentLikelihoodInverseDesigner(DummyLogitBiasInverseDesigner):
    def __init__(
        self,
        material_logits: torch.Tensor,
        thickness_mu: torch.Tensor,
        thickness_kappa: torch.Tensor,
    ) -> None:
        super().__init__(num_tokens=int(material_logits.numel()))
        self.material_bias.data.copy_(material_logits)
        self.register_buffer("_thickness_mu_by_token", thickness_mu)
        self.register_buffer("_thickness_kappa_by_token", thickness_kappa)
        self.seen_rta_targets: Optional[torch.Tensor] = None
        self.seen_current_materials: Optional[torch.Tensor] = None
        self.seen_current_thicknesses: Optional[torch.Tensor] = None
        self.seen_action_mask: Optional[torch.Tensor] = None

    def forward(
        self,
        rta_targets: torch.Tensor,
        current_materials: torch.Tensor,
        current_thicknesses: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        *,
        min_eos_step: int = 3,
    ) -> InverseDesignerStepOutput:
        self.seen_rta_targets = rta_targets
        self.seen_current_materials = current_materials
        self.seen_current_thicknesses = current_thicknesses
        self.seen_action_mask = action_mask
        batch_size, seq_len = current_materials.shape
        material_logits = self.material_bias.view(1, 1, -1).expand(
            batch_size, seq_len, -1
        )
        thickness_mu = self._thickness_mu_by_token.view(1, 1, -1).expand(
            batch_size, seq_len, -1
        )
        thickness_kappa = self._thickness_kappa_by_token.view(1, 1, -1).expand(
            batch_size, seq_len, -1
        )
        value = torch.zeros(
            (batch_size, seq_len, 1),
            dtype=material_logits.dtype,
            device=material_logits.device,
        )
        return InverseDesignerStepOutput(
            material_logits=material_logits,
            thickness_mu=thickness_mu,
            thickness_kappa=thickness_kappa,
            value=value,
        )


class DummyTwoCandidateInverseDesigner(DummyLogitBiasInverseDesigner):
    def __init__(
        self,
        num_tokens: int,
        padding_idx: int,
        end_of_structure_idx: int,
        candidates_materials: torch.Tensor,
        candidates_thicknesses: torch.Tensor,
    ) -> None:
        super().__init__(num_tokens=num_tokens)
        self._padding_idx = int(padding_idx)
        self._end_of_structure_idx = int(end_of_structure_idx)
        self._candidates_materials = candidates_materials.clone().detach().long()
        self._candidates_thicknesses = candidates_thicknesses.clone().detach().float()

    def decode(
        self,
        rta_targets: torch.Tensor,
        greedy: bool,
        max_steps: int,
        num_samples: int = 1,
        *,
        min_eos_step: int = 3,
    ) -> InverseDesignerDecodeOutput:
        if max_steps != int(self._candidates_materials.shape[-1]):
            raise ValueError("Unexpected max_steps in dummy decode.")
        if greedy:
            candidates_materials = self._candidates_materials[:1]
            candidates_thicknesses = self._candidates_thicknesses[:1]
            num_samples = 1
        else:
            if num_samples != int(self._candidates_materials.shape[0]):
                raise ValueError("Unexpected num_samples in dummy decode.")
            candidates_materials = self._candidates_materials
            candidates_thicknesses = self._candidates_thicknesses

        batch_size = int(rta_targets.shape[0])
        materials = candidates_materials.unsqueeze(0).expand(batch_size, -1, -1).clone()
        thicknesses = (
            candidates_thicknesses.unsqueeze(0).expand(batch_size, -1, -1).clone()
        )

        step_positions = (
            torch.arange(max_steps, device=materials.device)
            .view(1, 1, -1)
            .expand(batch_size, num_samples, -1)
        )
        eos_mask = materials == self._end_of_structure_idx
        eos_positions = eos_mask.float().argmax(dim=-1)
        has_eos = eos_mask.any(dim=-1)
        is_valid = (step_positions <= eos_positions.unsqueeze(-1)) & has_eos.unsqueeze(
            -1
        )
        is_valid = is_valid.to(dtype=torch.float32)

        zeros = torch.zeros_like(thicknesses, dtype=torch.float32)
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


def build_configured_synthetic_ranking_wrapper(
    model: DummyTwoCandidateInverseDesigner,
    reward_mode: str,
    reward_l1_weight: float,
    reward_shape_weight: float,
    reward_band_weight: float,
    num_candidates: int = 2,
) -> DPOInverseDesignerTrainingWrapper:
    return DPOInverseDesignerTrainingWrapper(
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
        num_candidates=num_candidates,
        reward_mode=reward_mode,
        reward_l1_weight=reward_l1_weight,
        reward_shape_weight=reward_shape_weight,
        reward_band_weight=reward_band_weight,
    )


class TestDPOInverseDesignerTrainingWrapper(unittest.TestCase):
    def test_init_raises_for_invalid_hyperparameters(self) -> None:
        # given
        model = DummyLogitBiasInverseDesigner(num_tokens=6)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        reference_model = copy.deepcopy(model).eval()

        # when & then
        with self.assertRaises(ValueError):
            _ = DPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                reference_model=None,  # type: ignore[arg-type]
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
            )

        with self.assertRaises(ValueError):
            _ = DPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                reference_model=reference_model,
                indices_to_alias={0: "Air"},
                refractive_indices_by_alias={"Air": lambda wl: 1.0},
                wavelengths_um=[1.0],
                t_min_um=0.0,
                t_max_um=1.1,
                padding_idx=3,
                start_of_structure_idx=4,
                end_of_structure_idx=5,
                air_material_idx=0,
                max_steps=4,
            )

        with self.assertRaises(ValueError):
            _ = DPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                reference_model=reference_model,
                indices_to_alias={0: "Air"},
                refractive_indices_by_alias={"Air": lambda wl: 1.0},
                wavelengths_um=[1.0],
                t_min_um=0.1,
                t_max_um=0.1,
                padding_idx=3,
                start_of_structure_idx=4,
                end_of_structure_idx=5,
                air_material_idx=0,
                max_steps=4,
            )

        with self.assertRaises(ValueError):
            _ = DPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                reference_model=reference_model,
                indices_to_alias={0: "Air"},
                refractive_indices_by_alias={"Air": lambda wl: 1.0},
                wavelengths_um=[1.0],
                t_min_um=0.1,
                t_max_um=1.1,
                padding_idx=3,
                start_of_structure_idx=4,
                end_of_structure_idx=5,
                air_material_idx=0,
                max_steps=0,
            )

        with self.assertRaises(ValueError):
            _ = DPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                reference_model=reference_model,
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
                beta=0.0,
            )

        with self.assertRaises(ValueError):
            _ = DPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                reference_model=reference_model,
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
                num_candidates=1,
            )

        with self.assertRaises(ValueError):
            _ = DPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                reference_model=reference_model,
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
                epochs_per_iter=0,
            )

        with self.assertRaises(ValueError):
            _ = DPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                reference_model=reference_model,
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
                min_eos_step=-1,
            )

        with self.assertRaises(ValueError):
            _ = DPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                reference_model=reference_model,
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
                max_eval_batches=0,
            )

        with self.assertRaises(ValueError):
            _ = DPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                reference_model=reference_model,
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
                normalized_thickness_epsilon=0.0,
            )

        with self.assertRaises(ValueError):
            _ = DPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                reference_model=reference_model,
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
                reward_mode="unsupported",
            )

    def test_init_rejects_unsupported_tmm_backend(self) -> None:
        # given
        model = DummyLogitBiasInverseDesigner(num_tokens=6)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        reference_model = copy.deepcopy(model).eval()

        # when & then
        with self.assertRaises(ValueError):
            _ = DPOInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                reference_model=reference_model,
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
                tmm_backend="unsupported",
            )

    def test_init_preserves_positional_tmm_backend_argument(self) -> None:
        # given
        model = DummyLogitBiasInverseDesigner(num_tokens=6)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        reference_model = copy.deepcopy(model).eval()

        # when
        wrapper = DPOInverseDesignerTrainingWrapper(
            optimizer,
            reference_model,
            {0: "Air"},
            {"Air": lambda wavelength_um: 1.0},
            [1.0],
            0.1,
            1.1,
            3,
            4,
            5,
            0,
            4,
            0.1,
            2,
            1,
            1.0,
            3,
            0.0,
            0.0,
            None,
            1e-6,
            "differentiable",
        )

        # then
        self.assertEqual(wrapper._tmm_backend, "differentiable")

    def test_dpo_loss_decreases_after_optimizer_step_towards_winner(self) -> None:
        # given
        air_idx = 0
        winner_idx = 1
        substrate_idx = 2
        padding_idx = 3
        start_of_structure_idx = 4
        end_of_structure_idx = 5
        num_tokens = 6

        model = DummyLogitBiasInverseDesigner(num_tokens=num_tokens)
        reference_model = copy.deepcopy(model).eval()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
        wrapper = DPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=reference_model,
            indices_to_alias={0: "Air", 1: "Mat1", 2: "Mat2"},
            refractive_indices_by_alias={
                "Air": lambda wl: 1.0,
                "Mat1": lambda wl: 1.0,
                "Mat2": lambda wl: 1.0,
            },
            wavelengths_um=[1.0],
            t_min_um=0.1,
            t_max_um=1.1,
            padding_idx=padding_idx,
            start_of_structure_idx=start_of_structure_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_idx,
            max_steps=4,
            beta=1.0,
            num_candidates=2,
            epochs_per_iter=1,
            max_grad_norm=None,
        )

        rta_targets = torch.zeros((1, 1, 3), dtype=torch.float32)
        winner_materials = torch.tensor(
            [[air_idx, winner_idx, substrate_idx, end_of_structure_idx]],
            dtype=torch.long,
        )
        loser_materials = torch.tensor(
            [[air_idx, substrate_idx, air_idx, end_of_structure_idx]],
            dtype=torch.long,
        )
        thicknesses_state = torch.tensor([[0.0, 0.6, 0.0, 0.0]], dtype=torch.float32)
        pairs = DPOPreferencePairs(
            rta_targets=rta_targets,
            winner_materials=winner_materials,
            winner_thicknesses_state=thicknesses_state,
            loser_materials=loser_materials,
            loser_thicknesses_state=thicknesses_state,
            winner_rewards=torch.tensor([0.0], dtype=torch.float32),
            loser_rewards=torch.tensor([-1.0], dtype=torch.float32),
        )

        ll_w_before = wrapper._compute_average_log_likelihood(
            model=model,
            rta_targets=rta_targets,
            action_materials=winner_materials,
            action_thicknesses_state=thicknesses_state,
        )
        ll_l_before = wrapper._compute_average_log_likelihood(
            model=model,
            rta_targets=rta_targets,
            action_materials=loser_materials,
            action_thicknesses_state=thicknesses_state,
        )
        with torch.no_grad():
            ll_ref_w = wrapper._compute_average_log_likelihood(
                model=reference_model,
                rta_targets=rta_targets,
                action_materials=winner_materials,
                action_thicknesses_state=thicknesses_state,
            )
            ll_ref_l = wrapper._compute_average_log_likelihood(
                model=reference_model,
                rta_targets=rta_targets,
                action_materials=loser_materials,
                action_thicknesses_state=thicknesses_state,
            )
        g_before = (ll_w_before - ll_ref_w - ll_l_before + ll_ref_l).item()
        loss_before = float(
            torch.nn.functional.softplus(torch.tensor([-g_before])).item()
        )

        # when
        _ = wrapper._dpo_update(model=model, pairs=pairs)

        ll_w_after = wrapper._compute_average_log_likelihood(
            model=model,
            rta_targets=rta_targets,
            action_materials=winner_materials,
            action_thicknesses_state=thicknesses_state,
        )
        ll_l_after = wrapper._compute_average_log_likelihood(
            model=model,
            rta_targets=rta_targets,
            action_materials=loser_materials,
            action_thicknesses_state=thicknesses_state,
        )
        g_after = (ll_w_after - ll_ref_w - ll_l_after + ll_ref_l).item()
        loss_after = float(
            torch.nn.functional.softplus(torch.tensor([-g_after])).item()
        )

        # then
        self.assertGreater(g_after, g_before)
        self.assertLess(loss_after, loss_before)

    def test_train_step_constructs_pairs_from_tmm_scores(self) -> None:
        # given
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        dataset = RTADataset(
            dataset_path, cache_data=False, dataset_type=DatasetType.TRAIN
        )
        materials, thicknesses, _num_layers, rta = dataset[0]
        rta_small = torch.as_tensor(rta[:2], dtype=torch.float32).unsqueeze(0)

        action_materials = torch.as_tensor(materials[1:], dtype=torch.long)
        action_thicknesses = torch.as_tensor(thicknesses[1:], dtype=torch.float32)
        max_steps = int(action_materials.shape[0])

        candidate_good = action_materials.clone()
        candidate_bad = action_materials.clone()
        if int((candidate_bad != dataset.padding_idx).sum().item()) < 5:
            raise RuntimeError("Dataset sample too short for DPO test.")
        candidate_bad[1] = candidate_bad[2]

        candidates_materials = torch.stack([candidate_good, candidate_bad], dim=0)
        candidates_thicknesses = torch.stack(
            [action_thicknesses, action_thicknesses], dim=0
        )

        refractive_indices_by_alias: Dict[str, Callable[[float], complex]] = (
            RefractiveIndexInfoCsvParser.build_refractive_index_map(
                refractive_indices_dir
            )
        )
        refractive_indices_by_alias["Air"] = lambda wavelength_um: 1.00027

        model = DummyTwoCandidateInverseDesigner(
            num_tokens=dataset.num_tokens,
            padding_idx=dataset.padding_idx,
            end_of_structure_idx=dataset.end_of_structure_idx,
            candidates_materials=candidates_materials,
            candidates_thicknesses=candidates_thicknesses,
        )
        reference_model = copy.deepcopy(model).eval()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
        wrapper = DPOInverseDesignerTrainingWrapper(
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
            max_steps=max_steps,
            beta=1.0,
            num_candidates=2,
            epochs_per_iter=1,
            max_grad_norm=None,
        )

        batch = {"target_rta": rta_small}

        # when
        output = wrapper.train_step(
            model=model, batch=batch, global_step=0, epoch_index=0
        )

        # then
        self.assertEqual(output.num_examples, 1)
        self.assertIn("num_pairs", output.metrics)
        self.assertEqual(output.metrics["num_pairs"], 1.0)
        self.assertTrue(np.isfinite(output.loss))
        self.assertIn("winner_reward_mean", output.metrics)
        self.assertIn("loser_reward_mean", output.metrics)
        self.assertGreater(
            output.metrics["winner_reward_mean"], output.metrics["loser_reward_mean"]
        )

    def test_train_step_returns_zero_when_no_pairs_available(self) -> None:
        # given
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        dataset = RTADataset(
            dataset_path, cache_data=False, dataset_type=DatasetType.TRAIN
        )
        materials, thicknesses, _num_layers, rta = dataset[0]
        rta_small = torch.as_tensor(rta[:2], dtype=torch.float32).unsqueeze(0)

        action_materials = torch.as_tensor(materials[1:], dtype=torch.long)
        action_thicknesses = torch.as_tensor(thicknesses[1:], dtype=torch.float32)
        max_steps = int(action_materials.shape[0])

        candidate_ok = action_materials.clone()
        candidate_invalid = torch.full_like(action_materials, dataset.padding_idx)
        candidates_materials = torch.stack([candidate_ok, candidate_invalid], dim=0)
        candidates_thicknesses = torch.stack(
            [action_thicknesses, torch.zeros_like(action_thicknesses)], dim=0
        )

        refractive_indices_by_alias: Dict[str, Callable[[float], complex]] = (
            RefractiveIndexInfoCsvParser.build_refractive_index_map(
                refractive_indices_dir
            )
        )
        refractive_indices_by_alias["Air"] = lambda wavelength_um: 1.00027

        model = DummyTwoCandidateInverseDesigner(
            num_tokens=dataset.num_tokens,
            padding_idx=dataset.padding_idx,
            end_of_structure_idx=dataset.end_of_structure_idx,
            candidates_materials=candidates_materials,
            candidates_thicknesses=candidates_thicknesses,
        )
        reference_model = copy.deepcopy(model).eval()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
        wrapper = DPOInverseDesignerTrainingWrapper(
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
            max_steps=max_steps,
            beta=1.0,
            num_candidates=2,
            epochs_per_iter=1,
        )

        batch = {"target_rta": rta_small}
        optimizer_step_before = int(wrapper.state_dict()["optimizer_step"])
        parameter_before = model.material_bias.detach().clone()

        # when
        output = wrapper.train_step(
            model=model, batch=batch, global_step=0, epoch_index=0
        )

        # then
        self.assertEqual(output.num_examples, 0)
        self.assertEqual(output.metrics["num_pairs"], 0.0)
        self.assertEqual(output.metrics["dpo_skipped"], 1.0)
        self.assertEqual(output.loss, 0.0)
        self.assertEqual(
            int(wrapper.state_dict()["optimizer_step"]), optimizer_step_before
        )
        torch.testing.assert_close(model.material_bias.detach(), parameter_before)

    def test_train_epoch_aggregates_metrics(self) -> None:
        # given
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        dataset = RTADataset(
            dataset_path, cache_data=False, dataset_type=DatasetType.TRAIN
        )
        materials, thicknesses, _num_layers, rta = dataset[0]
        rta_small = torch.as_tensor(rta[:2], dtype=torch.float32).unsqueeze(0)

        action_materials = torch.as_tensor(materials[1:], dtype=torch.long)
        action_thicknesses = torch.as_tensor(thicknesses[1:], dtype=torch.float32)
        max_steps = int(action_materials.shape[0])

        candidate_good = action_materials.clone()
        candidate_bad = action_materials.clone()
        candidate_bad[1] = candidate_bad[2]

        candidates_materials = torch.stack([candidate_good, candidate_bad], dim=0)
        candidates_thicknesses = torch.stack(
            [action_thicknesses, action_thicknesses], dim=0
        )

        refractive_indices_by_alias: Dict[str, Callable[[float], complex]] = (
            RefractiveIndexInfoCsvParser.build_refractive_index_map(
                refractive_indices_dir
            )
        )
        refractive_indices_by_alias["Air"] = lambda wavelength_um: 1.00027

        model = DummyTwoCandidateInverseDesigner(
            num_tokens=dataset.num_tokens,
            padding_idx=dataset.padding_idx,
            end_of_structure_idx=dataset.end_of_structure_idx,
            candidates_materials=candidates_materials,
            candidates_thicknesses=candidates_thicknesses,
        )
        reference_model = copy.deepcopy(model).eval()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
        wrapper = DPOInverseDesignerTrainingWrapper(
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
            max_steps=max_steps,
            beta=1.0,
            num_candidates=2,
            epochs_per_iter=1,
        )
        dataloader = [{"target_rta": rta_small}, {"target_rta": rta_small}]

        # when
        output = wrapper.train_epoch(model=model, dataloader=dataloader, epoch_index=2)

        # then
        self.assertEqual(output.epoch_index, 2)
        self.assertEqual(output.num_steps, 2)
        self.assertEqual(output.num_examples, 2)
        self.assertIn("num_pairs", output.metrics)
        self.assertEqual(output.metrics["num_pairs"], 1.0)

        # when
        output_empty = wrapper.train_epoch(model=model, dataloader=[], epoch_index=3)

        # then
        self.assertEqual(output_empty.epoch_index, 3)
        self.assertEqual(output_empty.num_examples, 0)
        self.assertEqual(output_empty.metrics, {})

    def test_evaluate_returns_reward_for_valid_trajectory(self) -> None:
        # given
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        dataset = RTADataset(
            dataset_path, cache_data=False, dataset_type=DatasetType.TRAIN
        )
        materials, thicknesses, _num_layers, rta = dataset[0]
        rta_small = torch.as_tensor(rta[:2], dtype=torch.float32).unsqueeze(0)

        action_materials = torch.as_tensor(materials[1:], dtype=torch.long)
        action_thicknesses = torch.as_tensor(thicknesses[1:], dtype=torch.float32)
        max_steps = int(action_materials.shape[0])

        candidates_materials = torch.stack([action_materials, action_materials], dim=0)
        candidates_thicknesses = torch.stack(
            [action_thicknesses, action_thicknesses], dim=0
        )

        refractive_indices_by_alias: Dict[str, Callable[[float], complex]] = (
            RefractiveIndexInfoCsvParser.build_refractive_index_map(
                refractive_indices_dir
            )
        )
        refractive_indices_by_alias["Air"] = lambda wavelength_um: 1.00027

        model = DummyTwoCandidateInverseDesigner(
            num_tokens=dataset.num_tokens,
            padding_idx=dataset.padding_idx,
            end_of_structure_idx=dataset.end_of_structure_idx,
            candidates_materials=candidates_materials,
            candidates_thicknesses=candidates_thicknesses,
        )
        reference_model = copy.deepcopy(model).eval()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
        wrapper = DPOInverseDesignerTrainingWrapper(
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
            max_steps=max_steps,
            beta=1.0,
            num_candidates=2,
            epochs_per_iter=1,
            max_eval_batches=1,
        )
        dataloader = [{"target_rta": rta_small}, {"target_rta": rta_small}]

        # when
        output = wrapper.evaluate(
            model=model, dataloader=dataloader, split="validation"
        )

        # then
        self.assertIsNotNone(output.validation_reward)
        self.assertEqual(output.metrics["num_examples"], 1.0)
        self.assertIn("spectrum_l1_mean", output.metrics)
        self.assertIn("validity_rate", output.metrics)
        self.assertIn("finished_rate", output.metrics)

    def test_evaluate_returns_none_when_no_ready_trajectories(self) -> None:
        # given
        model = DummyTwoCandidateInverseDesigner(
            num_tokens=6,
            padding_idx=3,
            end_of_structure_idx=5,
            candidates_materials=torch.tensor([[0, 0, 0, 0], [0, 0, 0, 0]]),
            candidates_thicknesses=torch.zeros((2, 4), dtype=torch.float32),
        )
        reference_model = copy.deepcopy(model).eval()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
        wrapper = DPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=reference_model,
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
            beta=1.0,
            num_candidates=2,
            epochs_per_iter=1,
            max_eval_batches=1,
        )
        dataloader = [{"target_rta": torch.zeros((1, 1, 3), dtype=torch.float32)}]

        # when
        output = wrapper.evaluate(
            model=model, dataloader=dataloader, split="validation"
        )

        # then
        self.assertIsNone(output.validation_reward)
        self.assertNotIn("spectrum_l1_mean", output.metrics)

    def test_evaluate_applies_invalid_and_unfinished_penalties(self) -> None:
        # given
        model = DummyTwoCandidateInverseDesigner(
            num_tokens=6,
            padding_idx=3,
            end_of_structure_idx=5,
            candidates_materials=torch.tensor([[0, 0, 0, 0], [0, 0, 0, 0]]),
            candidates_thicknesses=torch.zeros((2, 4), dtype=torch.float32),
        )
        reference_model = copy.deepcopy(model).eval()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
        wrapper = DPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=reference_model,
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
            beta=1.0,
            num_candidates=2,
            epochs_per_iter=1,
            invalid_penalty=-1.0,
            unfinished_penalty=-2.0,
        )
        dataloader = [{"target_rta": torch.zeros((2, 1, 3), dtype=torch.float32)}]

        # when
        output = wrapper.evaluate(
            model=model, dataloader=dataloader, split="validation"
        )

        # then
        self.assertIsNotNone(output.validation_reward)
        self.assertAlmostEqual(output.validation_reward, -2.0, places=6)
        self.assertNotIn("spectrum_l1_mean", output.metrics)

    def test_state_dict_and_load_state_dict_restore_reference_model(self) -> None:
        # given
        model = DummyLogitBiasInverseDesigner(num_tokens=6)
        reference_model = DummyLogitBiasInverseDesigner(num_tokens=6).eval()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
        wrapper = DPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=reference_model,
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
            beta=1.0,
            num_candidates=2,
            epochs_per_iter=1,
        )
        rta_targets = torch.zeros((1, 1, 3), dtype=torch.float32)
        pairs = DPOPreferencePairs(
            rta_targets=rta_targets,
            winner_materials=torch.tensor([[0, 1, 2, 5]], dtype=torch.long),
            winner_thicknesses_state=torch.tensor([[0.0, 0.5, 0.0, 0.0]]),
            loser_materials=torch.tensor([[0, 0, 2, 5]], dtype=torch.long),
            loser_thicknesses_state=torch.tensor([[0.0, 0.5, 0.0, 0.0]]),
            winner_rewards=torch.tensor([0.0]),
            loser_rewards=torch.tensor([-1.0]),
        )

        _ = wrapper._dpo_update(model=model, pairs=pairs)
        state = wrapper.state_dict()

        fresh_reference = DummyLogitBiasInverseDesigner(num_tokens=6).eval()
        fresh_reference.material_bias.data.fill_(123.0)
        fresh_wrapper = DPOInverseDesignerTrainingWrapper(
            optimizer=torch.optim.Adam(model.parameters(), lr=0.1),
            reference_model=fresh_reference,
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
            beta=1.0,
            num_candidates=2,
            epochs_per_iter=1,
        )

        # when
        fresh_wrapper.load_state_dict(state)

        # then
        self.assertIn("reference_model_state_dict", state)
        self.assertEqual(
            int(fresh_wrapper.state_dict()["optimizer_step"]),
            int(state["optimizer_step"]),
        )
        for param in fresh_wrapper._reference_model.parameters():
            self.assertFalse(param.requires_grad)
        bias_loaded = next(fresh_wrapper._reference_model.parameters()).detach().clone()
        bias_state = next(wrapper._reference_model.parameters()).detach().clone()
        torch.testing.assert_close(bias_loaded, bias_state)

    def test_compute_average_log_likelihood_empty_sequence_and_helper_branches(
        self,
    ) -> None:
        # given
        model = DummyLogitBiasInverseDesigner(num_tokens=6)
        reference_model = copy.deepcopy(model).eval()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        wrapper = DPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=reference_model,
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
            beta=1.0,
            num_candidates=2,
            epochs_per_iter=1,
        )
        forward_mock = Mock(
            side_effect=AssertionError("Zero-length likelihood called the model.")
        )
        model.forward = forward_mock

        # when
        avg_ll = wrapper._compute_average_log_likelihood(
            model=model,
            rta_targets=torch.zeros((2, 1, 3), dtype=torch.float32),
            action_materials=torch.empty((2, 0), dtype=torch.long),
            action_thicknesses_state=torch.empty((2, 0), dtype=torch.float32),
        )

        # then
        torch.testing.assert_close(avg_ll, torch.zeros((2,), dtype=torch.float32))

        # when
        avg_ll_meta = wrapper._compute_average_log_likelihood(
            model=model,
            rta_targets=torch.empty((2, 1, 3), device="meta"),
            action_materials=torch.empty((2, 0), dtype=torch.long, device="meta"),
            action_thicknesses_state=torch.empty(
                (2, 0), dtype=torch.float32, device="meta"
            ),
        )

        # then
        self.assertEqual(avg_ll_meta.shape, (2,))
        self.assertEqual(avg_ll_meta.dtype, torch.float32)
        self.assertEqual(avg_ll_meta.device.type, "meta")
        forward_mock.assert_not_called()

        # when
        action_mask = wrapper._build_action_mask(
            model=model,
            current_materials=torch.empty((2, 0), dtype=torch.long),
        )

        # then
        self.assertEqual(action_mask.shape, (2, 0, 6))

        # when
        thickness_mask = wrapper._build_thickness_mask(
            action_materials=torch.empty((2, 0), dtype=torch.long),
            mask_valid=torch.empty((2, 0), dtype=torch.bool),
        )

        # then
        self.assertEqual(thickness_mask.shape, (2, 0))

        # when / then
        with self.assertRaises(ValueError):
            wrapper._prepend_start_token_if_missing(
                materials=np.zeros((2, 3), dtype=np.int64),
                thicknesses=np.zeros((2, 4), dtype=np.float64),
            )

        with self.assertRaises(ValueError):
            wrapper._prepend_start_token_if_missing(
                materials=np.zeros((2, 3, 1), dtype=np.int64),
                thicknesses=np.zeros((2, 3, 1), dtype=np.float64),
            )
        with self.assertRaises(ValueError):
            wrapper._prepend_start_token_if_missing(
                materials=np.zeros((2, 0), dtype=np.int64),
                thicknesses=np.zeros((2, 0), dtype=np.float64),
            )

        materials_np = np.full((2, 3), 4, dtype=np.int64)
        thicknesses_np = np.zeros((2, 3), dtype=np.float64)
        mats_out, th_out = wrapper._prepend_start_token_if_missing(
            materials=materials_np, thicknesses=thicknesses_np
        )
        self.assertIs(mats_out, materials_np)
        self.assertIs(th_out, thicknesses_np)

        materials_np = np.zeros((2, 3), dtype=np.int64)
        thicknesses_np = np.zeros((2, 3), dtype=np.float64)
        mats_out, th_out = wrapper._prepend_start_token_if_missing(
            materials=materials_np, thicknesses=thicknesses_np
        )
        self.assertEqual(mats_out.shape[1], 4)
        self.assertEqual(th_out.shape[1], 4)
        self.assertTrue(np.all(mats_out[:, 0] == 4))

        mixed_materials_np = np.array([[4, 0, 5], [0, 1, 5]], dtype=np.int64)
        mixed_thicknesses_np = np.array([[0.0, 0.1, 0.0], [0.2, 0.3, 0.0]])
        mats_out, th_out = wrapper._prepend_start_token_if_missing(
            materials=mixed_materials_np, thicknesses=mixed_thicknesses_np
        )
        expected_materials = np.array([[4, 0, 5, 3], [4, 0, 1, 5]], dtype=np.int64)
        expected_thicknesses = np.array(
            [[0.0, 0.1, 0.0, 0.0], [0.0, 0.2, 0.3, 0.0]],
            dtype=np.float64,
        )
        np.testing.assert_array_equal(mats_out, expected_materials)
        np.testing.assert_array_equal(th_out, expected_thicknesses)
        self.assertTrue(np.all(np.sum(mats_out == 4, axis=1) == 1))

        # when
        device = wrapper._resolve_model_device(torch.nn.Module())

        # then
        self.assertEqual(device.type, "cpu")

        # when
        rta = wrapper._extract_rta_targets(
            batch=(
                torch.zeros((2, 3), dtype=torch.long),
                torch.zeros((2, 3), dtype=torch.float32),
                torch.tensor([0, 0], dtype=torch.long),
                torch.zeros((2, 1, 3), dtype=torch.float32),
            ),
            device=torch.device("cpu"),
        )

        # then
        self.assertEqual(rta.shape, (2, 1, 3))

        # when
        rta_target_sample = wrapper._extract_rta_targets(
            batch=RTATargetSample(
                target_rta=torch.zeros((2, 1, 3), dtype=torch.float32)
            ),
            device=torch.device("cpu"),
        )

        # then
        self.assertEqual(rta_target_sample.shape, (2, 1, 3))

        # when & then
        with self.assertRaises(TypeError):
            _ = wrapper._extract_rta_targets(batch=object(), device=torch.device("cpu"))

    def test_compute_average_log_likelihood_uses_boundary_thickness_for_sos(
        self,
    ) -> None:
        # given
        model = ThicknessCaptureDPOInverseDesigner(num_tokens=6)
        reference_model = copy.deepcopy(model).eval()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        wrapper = DPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=reference_model,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=10.0,
            t_max_um=110.0,
            padding_idx=3,
            start_of_structure_idx=4,
            end_of_structure_idx=5,
            air_material_idx=0,
            max_steps=4,
            beta=1.0,
            num_candidates=2,
            epochs_per_iter=1,
        )
        rta_targets = torch.zeros((2, 1, 3), dtype=torch.float32)
        action_materials = torch.tensor([[0, 1, 5, 3], [0, 2, 5, 3]], dtype=torch.long)
        action_thicknesses_state = torch.tensor(
            [[0.0, 20.0, 0.0, 0.0], [0.0, 30.0, 0.0, 0.0]], dtype=torch.float32
        )

        # when
        _ = wrapper._compute_average_log_likelihood(
            model=model,
            rta_targets=rta_targets,
            action_materials=action_materials,
            action_thicknesses_state=action_thicknesses_state,
        )

        # then
        self.assertIsNotNone(model.seen_sos_thickness)
        torch.testing.assert_close(
            model.seen_sos_thickness,
            torch.full((2,), 60.0, dtype=torch.float32),
        )

    def test_compute_average_log_likelihood_matches_manual_variable_length_values(
        self,
    ) -> None:
        # given
        material_logits = torch.tensor(
            [-0.4, 0.1, 0.7, -9.0, 4.0, 1.2], dtype=torch.float32
        )
        thickness_mu = torch.tensor([0.2, 0.3, 0.6, 0.4, 0.5, 0.7], dtype=torch.float32)
        thickness_kappa = torch.tensor(
            [2.0, 3.0, 4.0, 5.0, 6.0, 7.0], dtype=torch.float32
        )
        model = TokenDependentLikelihoodInverseDesigner(
            material_logits=material_logits,
            thickness_mu=thickness_mu,
            thickness_kappa=thickness_kappa,
        )
        reference_model = copy.deepcopy(model).eval()
        wrapper = DPOInverseDesignerTrainingWrapper(
            optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
            reference_model=reference_model,
            indices_to_alias={0: "Air", 1: "Mat1", 2: "Mat2"},
            refractive_indices_by_alias={
                "Air": lambda wavelength: 1.0,
                "Mat1": lambda wavelength: 1.0,
                "Mat2": lambda wavelength: 1.0,
            },
            wavelengths_um=[1.0],
            t_min_um=0.1,
            t_max_um=1.1,
            padding_idx=3,
            start_of_structure_idx=4,
            end_of_structure_idx=5,
            air_material_idx=0,
            max_steps=6,
            beta=1.0,
            num_candidates=2,
            epochs_per_iter=1,
        )
        rta_targets = torch.zeros((3, 1, 3), dtype=torch.float32)
        action_materials = torch.tensor(
            [
                [0, 1, 2, 1, 5, 3],
                [0, 2, 1, 5, 3, 3],
                [3, 3, 3, 3, 3, 3],
            ],
            dtype=torch.long,
        )
        action_thicknesses_state = torch.tensor(
            [
                [0.0, 0.35, 0.8, 0.45, 0.0, 0.0],
                [0.0, 0.7, 0.2, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )

        def beta_log_probability(
            normalized_thickness: float, mean: float, concentration: float
        ) -> float:
            alpha = mean * concentration
            beta_parameter = (1.0 - mean) * concentration
            log_beta = (
                math.lgamma(alpha)
                + math.lgamma(beta_parameter)
                - math.lgamma(alpha + beta_parameter)
            )
            return (
                (alpha - 1.0) * math.log(normalized_thickness)
                + (beta_parameter - 1.0) * math.log1p(-normalized_thickness)
                - log_beta
            )

        film_partition = math.exp(0.1) + math.exp(0.7)
        early_partition = math.exp(-0.4) + film_partition
        late_partition = early_partition + math.exp(1.2)
        row_one_material_log_probability = (
            0.1
            - math.log(film_partition)
            + 0.7
            - math.log(early_partition)
            + 0.1
            - math.log(late_partition)
            + 1.2
            - math.log(late_partition)
        )
        row_one_thickness_log_probability = beta_log_probability(
            normalized_thickness=0.25, mean=0.3, concentration=3.0
        ) + beta_log_probability(normalized_thickness=0.7, mean=0.6, concentration=4.0)
        row_two_material_log_probability = (
            0.7
            - math.log(film_partition)
            + 0.1
            - math.log(early_partition)
            + 1.2
            - math.log(late_partition)
        )
        row_two_thickness_log_probability = beta_log_probability(
            normalized_thickness=0.6, mean=0.6, concentration=4.0
        )
        expected = torch.tensor(
            [
                (row_one_material_log_probability + row_one_thickness_log_probability)
                / 5.0,
                (row_two_material_log_probability + row_two_thickness_log_probability)
                / 4.0,
                0.0,
            ],
            dtype=torch.float32,
        )
        expected_current_materials = torch.tensor(
            [
                [4, 0, 1, 2, 1, 5],
                [4, 0, 2, 1, 5, 3],
                [4, 3, 3, 3, 3, 3],
            ],
            dtype=torch.long,
        )
        expected_current_thicknesses = torch.tensor(
            [
                [0.6, 0.0, 0.35, 0.8, 0.45, 0.0],
                [0.6, 0.0, 0.7, 0.2, 0.0, 0.0],
                [0.6, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
        expected_action_mask = torch.tensor(
            [
                [
                    [1, 0, 0, 0, 0, 0],
                    [0, 1, 1, 0, 0, 0],
                    [1, 1, 1, 0, 0, 0],
                    [1, 1, 1, 0, 0, 1],
                    [1, 1, 1, 0, 0, 1],
                    [1, 1, 1, 0, 0, 1],
                ],
            ],
            dtype=torch.float32,
        ).repeat(3, 1, 1)
        expected_action_mask[0, 5:, 5] = 0
        expected_action_mask[1, 4:, 5] = 0
        expected_action_mask[2, 3:, 5] = 0

        # when
        result = wrapper._compute_average_log_likelihood(
            model=model,
            rta_targets=rta_targets,
            action_materials=action_materials,
            action_thicknesses_state=action_thicknesses_state,
        )

        # then
        self.assertEqual(result.dtype, torch.float32)
        self.assertEqual(result.device.type, "cpu")
        torch.testing.assert_close(result, expected, rtol=1e-6, atol=1e-6)
        self.assertIs(model.seen_rta_targets, rta_targets)
        torch.testing.assert_close(
            model.seen_current_materials, expected_current_materials
        )
        torch.testing.assert_close(
            model.seen_current_thicknesses, expected_current_thicknesses
        )
        torch.testing.assert_close(model.seen_action_mask, expected_action_mask)

    def test_train_step_raises_when_batch_is_none(self) -> None:
        # given
        model = DummyLogitBiasInverseDesigner(num_tokens=6)
        reference_model = copy.deepcopy(model).eval()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        wrapper = DPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=reference_model,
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
            beta=1.0,
            num_candidates=2,
            epochs_per_iter=1,
        )

        # when / then
        with self.assertRaises(ValueError):
            _ = wrapper.train_step(
                model=model, batch=None, global_step=0, epoch_index=0
            )

    def test_construct_preference_pairs_raises_for_invalid_decode_shapes(self) -> None:
        # given
        class DummyBadDecodeInverseDesigner(DummyLogitBiasInverseDesigner):
            def __init__(self) -> None:
                super().__init__(num_tokens=6)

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
                materials = torch.zeros((batch_size, max_steps), dtype=torch.long)
                thicknesses = torch.zeros((batch_size, max_steps), dtype=torch.float32)
                zeros = torch.zeros_like(thicknesses)
                is_valid = torch.zeros_like(thicknesses)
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

        class DummyWrongCandidateCountInverseDesigner(DummyTwoCandidateInverseDesigner):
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
                materials = (
                    self._candidates_materials[:1]
                    .unsqueeze(0)
                    .expand(batch_size, 1, -1)
                    .clone()
                )
                thicknesses = (
                    self._candidates_thicknesses[:1]
                    .unsqueeze(0)
                    .expand(batch_size, 1, -1)
                    .clone()
                )
                step_positions = (
                    torch.arange(max_steps, device=materials.device)
                    .view(1, 1, -1)
                    .expand(batch_size, 1, -1)
                )
                eos_mask = materials == self._end_of_structure_idx
                eos_positions = eos_mask.float().argmax(dim=-1)
                has_eos = eos_mask.any(dim=-1)
                is_valid = (
                    step_positions <= eos_positions.unsqueeze(-1)
                ) & has_eos.unsqueeze(-1)
                is_valid = is_valid.to(dtype=torch.float32)
                zeros = torch.zeros_like(thicknesses, dtype=torch.float32)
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

        model = DummyBadDecodeInverseDesigner()
        reference_model = copy.deepcopy(model).eval()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        wrapper = DPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=reference_model,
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
            beta=1.0,
            num_candidates=2,
            epochs_per_iter=1,
        )

        # when / then
        with self.assertRaises(ValueError) as invalid_shape_context:
            _ = wrapper._construct_preference_pairs(
                model=model, rta_targets=torch.zeros((1, 1, 3), dtype=torch.float32)
            )
        self.assertEqual(
            str(invalid_shape_context.exception),
            "Invalid materials shape: torch.Size([1, 4])",
        )

        # given
        good_materials = torch.tensor([[0, 1, 2, 5]], dtype=torch.long)
        good_thicknesses = torch.zeros_like(good_materials, dtype=torch.float32)
        model_wrong = DummyWrongCandidateCountInverseDesigner(
            num_tokens=6,
            padding_idx=3,
            end_of_structure_idx=5,
            candidates_materials=torch.cat([good_materials, good_materials], dim=0),
            candidates_thicknesses=torch.cat(
                [good_thicknesses, good_thicknesses], dim=0
            ),
        )
        wrapper_wrong = DPOInverseDesignerTrainingWrapper(
            optimizer=torch.optim.Adam(model_wrong.parameters(), lr=1e-3),
            reference_model=copy.deepcopy(model_wrong).eval(),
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
            beta=1.0,
            num_candidates=2,
            epochs_per_iter=1,
        )

        # when / then
        with self.assertRaises(ValueError) as wrong_settings_context:
            _ = wrapper_wrong._construct_preference_pairs(
                model=model_wrong,
                rta_targets=torch.zeros((1, 1, 3), dtype=torch.float32),
            )
        self.assertEqual(
            str(wrong_settings_context.exception),
            "decode output shape does not match wrapper settings.",
        )

    def test_train_step_skips_pairs_when_rewards_equal(self) -> None:
        # given
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        dataset = RTADataset(
            dataset_path, cache_data=False, dataset_type=DatasetType.TRAIN
        )
        materials, thicknesses, _num_layers, rta = dataset[0]
        rta_small = torch.as_tensor(rta[:2], dtype=torch.float32).unsqueeze(0)

        action_materials = torch.as_tensor(materials[1:], dtype=torch.long)
        action_thicknesses = torch.as_tensor(thicknesses[1:], dtype=torch.float32)
        max_steps = int(action_materials.shape[0])

        candidates_materials = torch.stack([action_materials, action_materials], dim=0)
        candidates_thicknesses = torch.stack(
            [action_thicknesses, action_thicknesses], dim=0
        )

        refractive_indices_by_alias: Dict[str, Callable[[float], complex]] = (
            RefractiveIndexInfoCsvParser.build_refractive_index_map(
                refractive_indices_dir
            )
        )
        refractive_indices_by_alias["Air"] = lambda wavelength_um: 1.00027

        model = DummyTwoCandidateInverseDesigner(
            num_tokens=dataset.num_tokens,
            padding_idx=dataset.padding_idx,
            end_of_structure_idx=dataset.end_of_structure_idx,
            candidates_materials=candidates_materials,
            candidates_thicknesses=candidates_thicknesses,
        )
        wrapper = DPOInverseDesignerTrainingWrapper(
            optimizer=torch.optim.Adam(model.parameters(), lr=0.1),
            reference_model=copy.deepcopy(model).eval(),
            indices_to_alias=dataset.indices_to_materials,
            refractive_indices_by_alias=refractive_indices_by_alias,
            wavelengths_um=dataset.wavelengths_um[:2],
            t_min_um=0.01,
            t_max_um=0.5,
            padding_idx=dataset.padding_idx,
            start_of_structure_idx=dataset.start_of_structure_idx,
            end_of_structure_idx=dataset.end_of_structure_idx,
            air_material_idx=dataset.materials_to_indices["Air"],
            max_steps=max_steps,
            beta=1.0,
            num_candidates=2,
            epochs_per_iter=1,
        )

        # when
        output = wrapper.train_step(
            model=model, batch={"target_rta": rta_small}, global_step=0, epoch_index=0
        )

        # then
        self.assertEqual(output.num_examples, 0)
        self.assertEqual(output.metrics["num_pairs"], 0.0)

    def test_construct_preference_pairs_filters_identical_candidates(self) -> None:
        # given
        model = DummyTwoCandidateInverseDesigner(
            num_tokens=6,
            padding_idx=3,
            end_of_structure_idx=5,
            candidates_materials=torch.tensor([[0, 1, 2, 5], [0, 1, 2, 5]]),
            candidates_thicknesses=torch.zeros((2, 4), dtype=torch.float32),
        )
        reference_model = copy.deepcopy(model).eval()
        wrapper = DPOInverseDesignerTrainingWrapper(
            optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
            reference_model=reference_model,
            indices_to_alias={0: "Air", 1: "Mat1", 2: "Mat2"},
            refractive_indices_by_alias={
                "Air": lambda wl: 1.0,
                "Mat1": lambda wl: 1.0,
                "Mat2": lambda wl: 1.0,
            },
            wavelengths_um=[1.0],
            t_min_um=0.1,
            t_max_um=1.1,
            padding_idx=3,
            start_of_structure_idx=4,
            end_of_structure_idx=5,
            air_material_idx=0,
            max_steps=4,
            beta=1.0,
            num_candidates=2,
            epochs_per_iter=1,
        )

        def mocked_simulate_and_score_both(
            materials: torch.Tensor,
            thicknesses: torch.Tensor,
            rta_targets: torch.Tensor,
            device: torch.device,
        ) -> RewardScores:
            return RewardScores(
                configured_rewards=torch.tensor([0.0, -1.0], dtype=torch.float32),
                l1_rewards=torch.tensor([0.0, -1.0], dtype=torch.float32),
                is_finite=torch.tensor([True, True]),
                batch_size=[2],
            )

        wrapper._simulate_and_score_both = mocked_simulate_and_score_both

        # when
        pairs = wrapper._construct_preference_pairs(
            model=model, rta_targets=torch.zeros((1, 1, 3), dtype=torch.float32)
        )

        # then
        self.assertEqual(int(pairs.rta_targets.shape[0]), 0)

    def test_construct_preference_pairs_returns_empty_when_no_candidate_is_usable(
        self,
    ) -> None:
        # given
        model = DummyTwoCandidateInverseDesigner(
            num_tokens=6,
            padding_idx=3,
            end_of_structure_idx=5,
            candidates_materials=torch.tensor(
                [[1, 2, 5, 3], [2, 1, 5, 3]], dtype=torch.long
            ),
            candidates_thicknesses=torch.zeros((2, 4), dtype=torch.float32),
        )
        wrapper = build_configured_synthetic_ranking_wrapper(
            model=model,
            reward_mode="l1",
            reward_l1_weight=1.0,
            reward_shape_weight=0.5,
            reward_band_weight=0.5,
        )
        simulate_and_score_mock = Mock(
            side_effect=AssertionError("Unusable candidates must not be simulated.")
        )
        wrapper._simulate_and_score_both = simulate_and_score_mock
        rta_targets = torch.zeros((1, 6, 3), dtype=torch.float32)
        model.decode = Mock(wraps=model.decode)

        # when
        with patch(
            "multilayerai.training.wrappers."
            "dpo_inverse_designer_training_wrapper.torch.full",
            wraps=torch.full,
        ) as full_mock:
            pairs = wrapper._construct_preference_pairs(
                model=model, rta_targets=rta_targets
            )

        # then
        self.assertEqual(int(pairs.rta_targets.shape[0]), 0)
        model.decode.assert_called_once_with(
            rta_targets=rta_targets,
            greedy=False,
            max_steps=4,
            num_samples=2,
            min_eos_step=3,
        )
        full_mock.assert_called_once_with(
            (1, 2),
            -torch.inf,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        simulate_and_score_mock.assert_not_called()

    def test_construct_preference_pairs_never_selects_non_finite_candidate(
        self,
    ) -> None:
        # given
        candidate_materials = torch.tensor(
            [[0, 1, 2, 5], [0, 2, 1, 5], [0, 1, 1, 5]], dtype=torch.long
        )
        candidate_thicknesses = torch.tensor(
            [[0.0, 0.2, 0.4, 0.0], [0.0, 0.7, 0.9, 0.0], [0.0, 0.5, 0.5, 0.0]],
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
            reward_mode="l1",
            reward_l1_weight=1.0,
            reward_shape_weight=0.5,
            reward_band_weight=0.5,
            num_candidates=3,
        )
        absorptivity = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
        target = np.stack(
            [1.0 - absorptivity, np.zeros_like(absorptivity), absorptivity], axis=-1
        )
        worse_simulation = np.full_like(target, 1.0 / 3.0)
        simulations = np.stack(
            [target, worse_simulation, np.full_like(target, np.nan)], axis=0
        )
        expected_loser_reward = float(np.mean(np.abs(target - worse_simulation)) * -1.0)

        with patch(
            "multilayerai.training.wrappers."
            "dpo_inverse_designer_training_wrapper.compute_rta_norm",
            return_value=simulations,
        ):
            # when
            pairs = wrapper._construct_preference_pairs(
                model=model,
                rta_targets=torch.as_tensor(target[None, :, :], dtype=torch.float32),
            )

        # then
        self.assertEqual(int(pairs.rta_targets.shape[0]), 1)
        torch.testing.assert_close(pairs.winner_materials[0], candidate_materials[0])
        torch.testing.assert_close(pairs.loser_materials[0], candidate_materials[1])
        torch.testing.assert_close(
            pairs.winner_rewards, torch.tensor([0.0], dtype=torch.float32)
        )
        torch.testing.assert_close(
            pairs.loser_rewards,
            torch.tensor([expected_loser_reward], dtype=torch.float32),
        )

    def test_construct_preference_pairs_maps_non_finite_scores_to_their_candidates(
        self,
    ) -> None:
        # given
        candidate_materials = torch.tensor(
            [[1, 2, 5, 3], [0, 1, 2, 5], [0, 2, 1, 5], [0, 1, 1, 5]],
            dtype=torch.long,
        )
        candidate_thicknesses = torch.tensor(
            [
                [0.0, 0.2, 0.0, 0.0],
                [0.0, 0.2, 0.4, 0.0],
                [0.0, 0.7, 0.9, 0.0],
                [0.0, 0.5, 0.5, 0.0],
            ],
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
            reward_mode="l1",
            reward_l1_weight=1.0,
            reward_shape_weight=0.5,
            reward_band_weight=0.5,
            num_candidates=4,
        )
        target_absorptivity = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        finite_absorptivity = np.array([0.25, 0.25, 0.25, 0.5, 0.5, 0.5])
        target = np.stack(
            [
                1.0 - target_absorptivity,
                np.zeros_like(target_absorptivity),
                target_absorptivity,
            ],
            axis=-1,
        )
        finite_simulation = np.stack(
            [
                1.0 - finite_absorptivity,
                np.zeros_like(finite_absorptivity),
                finite_absorptivity,
            ],
            axis=-1,
        )
        simulations = np.stack(
            [np.full_like(target, np.nan), target, finite_simulation], axis=0
        )

        with patch(
            "multilayerai.training.wrappers."
            "dpo_inverse_designer_training_wrapper.compute_rta_norm",
            return_value=simulations,
        ):
            # when
            pairs = wrapper._construct_preference_pairs(
                model=model,
                rta_targets=torch.as_tensor(target[None, :, :], dtype=torch.float32),
            )

        # then
        self.assertEqual(int(pairs.rta_targets.shape[0]), 1)
        torch.testing.assert_close(pairs.winner_materials[0], candidate_materials[2])
        torch.testing.assert_close(pairs.loser_materials[0], candidate_materials[3])
        torch.testing.assert_close(
            pairs.winner_rewards, torch.tensor([0.0], dtype=torch.float32)
        )
        torch.testing.assert_close(
            pairs.loser_rewards, torch.tensor([-0.25], dtype=torch.float32)
        )

    def test_construct_preference_pairs_retains_same_materials_with_new_thicknesses(
        self,
    ) -> None:
        # given
        candidate_materials = torch.tensor(
            [[0, 1, 2, 5], [0, 1, 2, 5]], dtype=torch.long
        )
        candidate_thicknesses = torch.tensor(
            [[0.0, 0.2, 0.4, 0.0], [0.0, 0.7, 0.9, 0.0]],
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
            reward_mode="l1",
            reward_l1_weight=1.0,
            reward_shape_weight=0.5,
            reward_band_weight=0.5,
        )

        def mocked_simulate_and_score_both(
            materials: torch.Tensor,
            thicknesses: torch.Tensor,
            rta_targets: torch.Tensor,
            device: torch.device,
        ) -> RewardScores:
            return RewardScores(
                configured_rewards=torch.tensor([0.0, -1.0], dtype=torch.float32),
                l1_rewards=torch.tensor([0.0, -1.0], dtype=torch.float32),
                is_finite=torch.tensor([True, True]),
                batch_size=[2],
            )

        wrapper._simulate_and_score_both = mocked_simulate_and_score_both

        # when
        with patch(
            "multilayerai.training.wrappers."
            "dpo_inverse_designer_training_wrapper.torch.as_tensor",
            wraps=torch.as_tensor,
        ) as as_tensor_mock:
            pairs = wrapper._construct_preference_pairs(
                model=model, rta_targets=torch.zeros((1, 6, 3), dtype=torch.float32)
            )

        # then
        self.assertEqual(int(pairs.rta_targets.shape[0]), 1)
        torch.testing.assert_close(
            pairs.winner_thicknesses_state[0], candidate_thicknesses[0]
        )
        torch.testing.assert_close(
            pairs.loser_thicknesses_state[0], candidate_thicknesses[1]
        )
        self.assertIn(
            call([0.0], dtype=torch.float32, device=torch.device("cpu")),
            as_tensor_mock.call_args_list,
        )
        self.assertIn(
            call([-1.0], dtype=torch.float32, device=torch.device("cpu")),
            as_tensor_mock.call_args_list,
        )

    def test_evaluate_with_penalties_still_simulates_when_ready(self) -> None:
        # given
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        dataset = RTADataset(
            dataset_path, cache_data=False, dataset_type=DatasetType.TRAIN
        )
        materials, thicknesses, _num_layers, rta = dataset[0]
        rta_small = torch.as_tensor(rta[:2], dtype=torch.float32).unsqueeze(0)

        action_materials = torch.as_tensor(materials[1:], dtype=torch.long)
        action_thicknesses = torch.as_tensor(thicknesses[1:], dtype=torch.float32)
        max_steps = int(action_materials.shape[0])

        candidates_materials = torch.stack([action_materials, action_materials], dim=0)
        candidates_thicknesses = torch.stack(
            [action_thicknesses, action_thicknesses], dim=0
        )

        refractive_indices_by_alias: Dict[str, Callable[[float], complex]] = (
            RefractiveIndexInfoCsvParser.build_refractive_index_map(
                refractive_indices_dir
            )
        )
        refractive_indices_by_alias["Air"] = lambda wavelength_um: 1.00027

        model = DummyTwoCandidateInverseDesigner(
            num_tokens=dataset.num_tokens,
            padding_idx=dataset.padding_idx,
            end_of_structure_idx=dataset.end_of_structure_idx,
            candidates_materials=candidates_materials,
            candidates_thicknesses=candidates_thicknesses,
        )
        wrapper = DPOInverseDesignerTrainingWrapper(
            optimizer=torch.optim.Adam(model.parameters(), lr=0.1),
            reference_model=copy.deepcopy(model).eval(),
            indices_to_alias=dataset.indices_to_materials,
            refractive_indices_by_alias=refractive_indices_by_alias,
            wavelengths_um=dataset.wavelengths_um[:2],
            t_min_um=0.01,
            t_max_um=0.5,
            padding_idx=dataset.padding_idx,
            start_of_structure_idx=dataset.start_of_structure_idx,
            end_of_structure_idx=dataset.end_of_structure_idx,
            air_material_idx=dataset.materials_to_indices["Air"],
            max_steps=max_steps,
            beta=1.0,
            num_candidates=2,
            epochs_per_iter=1,
            invalid_penalty=-1.0,
        )

        # when
        output = wrapper.evaluate(
            model=model, dataloader=[{"target_rta": rta_small}], split="validation"
        )

        # then
        self.assertIsNotNone(output.validation_reward)
        self.assertIn("spectrum_l1_mean", output.metrics)


if __name__ == "__main__":
    unittest.main()

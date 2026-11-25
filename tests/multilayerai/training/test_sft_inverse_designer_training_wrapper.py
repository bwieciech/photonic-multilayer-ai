import unittest
from typing import Callable, Dict, List, Optional
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from multilayerai.dataset import DatasetType, RTADatasetMode, RTASample
from multilayerai.dataset.rta_dataset import RTADataset
from multilayerai.model.abstract_inverse_designer import (
    AbstractInverseDesigner,
    InverseDesignerDecodeOutput,
    InverseDesignerStepOutput,
)
from multilayerai.training.wrappers.sft_inverse_designer_training_wrapper import (
    SFTInverseDesignerTrainingWrapper,
)
from multilayerai.utils.refractiveindex_info import RefractiveIndexInfoCsvParser
from tests.multilayerai.testutils.asset_paths import get_test_asset_paths
from tests.multilayerai.training.rl_reward_test_support import (
    FixedValidationInverseDesigner,
    build_rta_from_absorptivity,
)


class DummySFTInverseDesigner(AbstractInverseDesigner):
    def __init__(
        self,
        num_tokens: int,
        material_sequence: torch.Tensor,
        thickness_sequence: torch.Tensor,
        end_of_structure_idx: int,
        padding_idx: int,
    ) -> None:
        super().__init__()
        self._num_tokens = int(num_tokens)
        self._material_bias = torch.nn.Parameter(torch.zeros(num_tokens))
        self._thickness_mu_bias = torch.nn.Parameter(torch.zeros(num_tokens))
        self._thickness_kappa_bias = torch.nn.Parameter(torch.zeros(num_tokens))
        self._material_sequence = material_sequence.clone().detach().long()
        self._thickness_sequence = thickness_sequence.clone().detach().float()
        self._end_of_structure_idx = int(end_of_structure_idx)
        self._padding_idx = int(padding_idx)

    def forward(
        self,
        rta_targets: torch.Tensor,
        current_materials: torch.Tensor,
        current_thicknesses: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
    ) -> InverseDesignerStepOutput:
        batch_size, seq_len = current_materials.shape
        material_logits = self._material_bias.view(1, 1, -1).expand(
            batch_size, seq_len, -1
        )
        thickness_mu = (
            torch.sigmoid(self._thickness_mu_bias)
            .view(1, 1, -1)
            .expand(batch_size, seq_len, -1)
        )
        thickness_kappa = (
            (torch.nn.functional.softplus(self._thickness_kappa_bias) + 0.5)
            .view(1, 1, -1)
            .expand(batch_size, seq_len, -1)
        )
        value = torch.zeros((batch_size, seq_len, 1), device=material_logits.device)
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
    ) -> InverseDesignerDecodeOutput:
        batch_size = int(rta_targets.shape[0])
        num_samples = int(num_samples)
        max_steps = int(max_steps)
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
            (batch_size, num_samples, max_steps), device=rta_targets.device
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


class TestSFTInverseDesignerTrainingWrapper(unittest.TestCase):
    def test_init_rejects_invalid_configuration(self) -> None:
        # given
        optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(()))], lr=1e-3)

        # when / then
        with self.assertRaises(ValueError):
            _ = SFTInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                indices_to_alias={},
                refractive_indices_by_alias={},
                wavelengths_um=[1.0],
                t_min_um=0.0,
                t_max_um=1.0,
                padding_idx=0,
                start_of_structure_idx=1,
                end_of_structure_idx=2,
                air_material_idx=3,
                max_steps=4,
            )
        with self.assertRaises(ValueError):
            _ = SFTInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                indices_to_alias={},
                refractive_indices_by_alias={},
                wavelengths_um=[1.0],
                t_min_um=1.0,
                t_max_um=1.0,
                padding_idx=0,
                start_of_structure_idx=1,
                end_of_structure_idx=2,
                air_material_idx=3,
                max_steps=4,
            )
        with self.assertRaises(ValueError):
            _ = SFTInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                indices_to_alias={},
                refractive_indices_by_alias={},
                wavelengths_um=[1.0],
                t_min_um=0.1,
                t_max_um=1.0,
                padding_idx=0,
                start_of_structure_idx=1,
                end_of_structure_idx=2,
                air_material_idx=3,
                max_steps=0,
            )
        with self.assertRaises(ValueError):
            _ = SFTInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                indices_to_alias={},
                refractive_indices_by_alias={},
                wavelengths_um=[1.0],
                t_min_um=0.1,
                t_max_um=1.0,
                padding_idx=0,
                start_of_structure_idx=1,
                end_of_structure_idx=2,
                air_material_idx=3,
                max_steps=4,
                thickness_loss_weight=-0.1,
            )
        with self.assertRaises(ValueError):
            _ = SFTInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                indices_to_alias={},
                refractive_indices_by_alias={},
                wavelengths_um=[1.0],
                t_min_um=0.1,
                t_max_um=1.0,
                padding_idx=0,
                start_of_structure_idx=1,
                end_of_structure_idx=2,
                air_material_idx=3,
                max_steps=4,
                min_eos_step=-1,
            )
        with self.assertRaises(ValueError):
            _ = SFTInverseDesignerTrainingWrapper(
                optimizer=optimizer,
                indices_to_alias={},
                refractive_indices_by_alias={},
                wavelengths_um=[1.0],
                t_min_um=0.1,
                t_max_um=1.0,
                padding_idx=0,
                start_of_structure_idx=1,
                end_of_structure_idx=2,
                air_material_idx=3,
                max_steps=4,
                tmm_backend="unsupported",
            )

    def test_train_step_returns_finite_loss_and_metrics(self) -> None:
        # given
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        train_dataset = RTADataset(
            dataset_path,
            cache_data=False,
            dataset_type=DatasetType.TRAIN,
            mode=RTADatasetMode.FULL,
        )
        batch = next(
            iter(DataLoader(train_dataset, batch_size=2, shuffle=False, num_workers=0))
        )

        indices_to_alias = train_dataset.indices_to_materials
        refractive_indices_by_alias: Dict[str, Callable[[float], complex]] = (
            RefractiveIndexInfoCsvParser.build_refractive_index_map(
                refractive_indices_dir
            )
        )
        refractive_indices_by_alias["Air"] = lambda wavelength_um: 1.00027

        sample_materials, sample_thicknesses, _, _ = batch
        model = DummySFTInverseDesigner(
            num_tokens=train_dataset.num_tokens,
            material_sequence=sample_materials[0, 1:],
            thickness_sequence=sample_thicknesses[0, 1:],
            end_of_structure_idx=train_dataset.end_of_structure_idx,
            padding_idx=train_dataset.padding_idx,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
        wrapper = SFTInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            indices_to_alias=indices_to_alias,
            refractive_indices_by_alias=refractive_indices_by_alias,
            wavelengths_um=train_dataset.wavelengths_um,
            t_min_um=0.01,
            t_max_um=0.5,
            padding_idx=train_dataset.padding_idx,
            start_of_structure_idx=train_dataset.start_of_structure_idx,
            end_of_structure_idx=train_dataset.end_of_structure_idx,
            air_material_idx=train_dataset.materials_to_indices["Air"],
            max_steps=train_dataset.max_layers + 3,
            thickness_loss_weight=1.0,
            max_grad_norm=1.0,
        )

        # when
        output = wrapper.train_step(
            model=model,
            batch=batch,
            global_step=0,
            epoch_index=0,
        )

        # then
        self.assertIsInstance(batch, RTASample)
        self.assertTrue(np.isfinite(output.loss))
        self.assertIn("loss_material", output.metrics)
        self.assertIn("loss_thickness", output.metrics)
        self.assertIn("material_accuracy", output.metrics)
        self.assertEqual(output.num_examples, 2)

    def test_sanitize_teacher_forcing_thicknesses_replaces_boundary_values(
        self,
    ) -> None:
        # given
        optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(()))], lr=1e-3)
        t_min_um = 0.1
        t_max_um = 0.5
        padding_idx = 0
        start_of_structure_idx = 1
        end_of_structure_idx = 2
        air_material_idx = 3
        boundary_thickness_um = 0.5 * (t_min_um + t_max_um)
        wrapper = SFTInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            indices_to_alias={},
            refractive_indices_by_alias={},
            wavelengths_um=[1.0],
            t_min_um=t_min_um,
            t_max_um=t_max_um,
            padding_idx=padding_idx,
            start_of_structure_idx=start_of_structure_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
            max_steps=8,
        )
        substrate_idx = 5
        layer_idx = 4
        materials = torch.tensor(
            [
                [
                    start_of_structure_idx,
                    air_material_idx,
                    layer_idx,
                    substrate_idx,
                    end_of_structure_idx,
                    padding_idx,
                ]
            ],
            dtype=torch.long,
        )
        thicknesses = torch.tensor(
            [[0.0, 0.0, 0.2, 0.0, 0.0, 0.0]], dtype=torch.float32
        )
        current_materials = materials[:, :-1]
        current_thicknesses = thicknesses[:, :-1]
        target_materials = materials[:, 1:]
        target_thicknesses = thicknesses[:, 1:]

        # when
        current_sanitized, target_sanitized = (
            wrapper._sanitize_teacher_forcing_thicknesses(
                current_materials=current_materials,
                current_thicknesses=current_thicknesses,
                target_materials=target_materials,
                target_thicknesses=target_thicknesses,
            )
        )

        # then
        expected_current = torch.tensor(
            [
                [
                    boundary_thickness_um,
                    boundary_thickness_um,
                    0.2,
                    boundary_thickness_um,
                    boundary_thickness_um,
                ]
            ],
            dtype=torch.float32,
        )
        expected_target = torch.tensor(
            [
                [
                    boundary_thickness_um,
                    0.2,
                    boundary_thickness_um,
                    boundary_thickness_um,
                    boundary_thickness_um,
                ]
            ],
            dtype=torch.float32,
        )
        self.assertTrue(torch.allclose(current_sanitized, expected_current))
        self.assertTrue(torch.allclose(target_sanitized, expected_target))

    def test_build_thickness_mask_includes_substrate_token(self) -> None:
        # given
        optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(()))], lr=1e-3)
        wrapper = SFTInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            indices_to_alias={},
            refractive_indices_by_alias={},
            wavelengths_um=[1.0],
            t_min_um=0.1,
            t_max_um=0.5,
            padding_idx=0,
            start_of_structure_idx=1,
            end_of_structure_idx=2,
            air_material_idx=3,
            max_steps=8,
        )
        substrate_idx = 5
        layer_idx = 4
        target_materials = torch.tensor(
            [[3, layer_idx, substrate_idx, 2, 0]], dtype=torch.long
        )

        # when
        mask = wrapper._build_thickness_mask(target_materials)

        # then
        expected = torch.tensor([[False, True, True, False, False]], dtype=torch.bool)
        self.assertTrue(torch.equal(mask, expected))

    def test_train_epoch_aggregates_metrics(self) -> None:
        # given
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        train_dataset = RTADataset(
            dataset_path, cache_data=False, dataset_type=DatasetType.TRAIN
        )
        dataloader = DataLoader(
            train_dataset, batch_size=3, shuffle=False, num_workers=0
        )

        indices_to_alias = train_dataset.indices_to_materials
        refractive_indices_by_alias = (
            RefractiveIndexInfoCsvParser.build_refractive_index_map(
                refractive_indices_dir
            )
        )
        refractive_indices_by_alias["Air"] = lambda wavelength_um: 1.00027

        first_batch = next(iter(dataloader))
        sample_materials, sample_thicknesses, _, _ = first_batch
        model = DummySFTInverseDesigner(
            num_tokens=train_dataset.num_tokens,
            material_sequence=sample_materials[0, 1:],
            thickness_sequence=sample_thicknesses[0, 1:],
            end_of_structure_idx=train_dataset.end_of_structure_idx,
            padding_idx=train_dataset.padding_idx,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
        wrapper = SFTInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            indices_to_alias=indices_to_alias,
            refractive_indices_by_alias=refractive_indices_by_alias,
            wavelengths_um=train_dataset.wavelengths_um,
            t_min_um=0.01,
            t_max_um=0.5,
            padding_idx=train_dataset.padding_idx,
            start_of_structure_idx=train_dataset.start_of_structure_idx,
            end_of_structure_idx=train_dataset.end_of_structure_idx,
            air_material_idx=train_dataset.materials_to_indices["Air"],
            max_steps=train_dataset.max_layers + 3,
            thickness_loss_weight=1.0,
            max_grad_norm=1.0,
        )

        # when
        epoch_output = wrapper.train_epoch(
            model=model, dataloader=dataloader, epoch_index=1
        )

        # then
        self.assertEqual(epoch_output.epoch_index, 1)
        self.assertGreater(epoch_output.num_steps, 0)
        self.assertGreater(epoch_output.num_examples, 0)
        self.assertIn("loss", epoch_output.metrics)
        self.assertIn("loss_material", epoch_output.metrics)
        self.assertIn("loss_thickness", epoch_output.metrics)

    def test_evaluate_runs_tmm_and_returns_validation_reward(self) -> None:
        # given
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        train_dataset = RTADataset(
            dataset_path, cache_data=False, dataset_type=DatasetType.TRAIN
        )
        val_dataset = RTADataset(
            dataset_path, cache_data=False, dataset_type=DatasetType.VALIDATION
        )

        val_dataloader = DataLoader(
            val_dataset, batch_size=2, shuffle=False, num_workers=0
        )
        train_batch = next(
            iter(DataLoader(train_dataset, batch_size=1, shuffle=False, num_workers=0))
        )
        sample_materials, sample_thicknesses, _, _ = train_batch

        indices_to_alias = train_dataset.indices_to_materials
        refractive_indices_by_alias = (
            RefractiveIndexInfoCsvParser.build_refractive_index_map(
                refractive_indices_dir
            )
        )
        refractive_indices_by_alias["Air"] = lambda wavelength_um: 1.00027

        model = DummySFTInverseDesigner(
            num_tokens=train_dataset.num_tokens,
            material_sequence=sample_materials[0, 1:],
            thickness_sequence=sample_thicknesses[0, 1:],
            end_of_structure_idx=train_dataset.end_of_structure_idx,
            padding_idx=train_dataset.padding_idx,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
        wrapper = SFTInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            indices_to_alias=indices_to_alias,
            refractive_indices_by_alias=refractive_indices_by_alias,
            wavelengths_um=train_dataset.wavelengths_um,
            t_min_um=0.01,
            t_max_um=0.5,
            padding_idx=train_dataset.padding_idx,
            start_of_structure_idx=train_dataset.start_of_structure_idx,
            end_of_structure_idx=train_dataset.end_of_structure_idx,
            air_material_idx=train_dataset.materials_to_indices["Air"],
            max_steps=train_dataset.max_layers + 3,
            thickness_loss_weight=1.0,
            max_grad_norm=1.0,
        )

        # when
        evaluation_output = wrapper.evaluate(
            model=model,
            dataloader=val_dataloader,
            split="validation",
        )

        # then
        self.assertEqual(evaluation_output.split, "validation")
        self.assertIsNotNone(evaluation_output.loss)
        self.assertIsNotNone(evaluation_output.validation_reward)
        self.assertIn("validity_rate", evaluation_output.metrics)
        self.assertIn("finished_rate", evaluation_output.metrics)
        self.assertIn("spectrum_l1_mean", evaluation_output.metrics)

    def test_evaluate_includes_penalties_and_simulates_ready_structures(self) -> None:
        # given
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        train_dataset = RTADataset(
            dataset_path, cache_data=False, dataset_type=DatasetType.TRAIN
        )
        dataloader = DataLoader(
            train_dataset, batch_size=1, shuffle=False, num_workers=0
        )
        batch = next(iter(dataloader))

        indices_to_alias = train_dataset.indices_to_materials
        refractive_indices_by_alias: Dict[str, Callable[[float], complex]] = (
            RefractiveIndexInfoCsvParser.build_refractive_index_map(
                refractive_indices_dir
            )
        )
        refractive_indices_by_alias["Air"] = lambda wavelength_um: 1.00027

        sample_materials, sample_thicknesses, _, _ = batch
        model = DummySFTInverseDesigner(
            num_tokens=train_dataset.num_tokens,
            material_sequence=sample_materials[0, 1:],
            thickness_sequence=sample_thicknesses[0, 1:],
            end_of_structure_idx=train_dataset.end_of_structure_idx,
            padding_idx=train_dataset.padding_idx,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
        wrapper = SFTInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            indices_to_alias=indices_to_alias,
            refractive_indices_by_alias=refractive_indices_by_alias,
            wavelengths_um=train_dataset.wavelengths_um,
            t_min_um=0.01,
            t_max_um=0.5,
            padding_idx=train_dataset.padding_idx,
            start_of_structure_idx=train_dataset.start_of_structure_idx,
            end_of_structure_idx=train_dataset.end_of_structure_idx,
            air_material_idx=train_dataset.materials_to_indices["Air"],
            max_steps=train_dataset.max_layers + 3,
            invalid_penalty=-1.0,
            unfinished_penalty=-1.0,
        )

        # when
        evaluation_output = wrapper.evaluate(
            model=model,
            dataloader=dataloader,
            split="validation",
        )

        # then
        self.assertIsNotNone(evaluation_output.validation_reward)
        self.assertGreater(evaluation_output.validation_reward, -1.0)

    def test_state_dict_round_trip_restores_optimizer_state(self) -> None:
        # given
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        train_dataset = RTADataset(
            dataset_path, cache_data=False, dataset_type=DatasetType.TRAIN
        )
        indices_to_alias = train_dataset.indices_to_materials
        refractive_indices_by_alias = (
            RefractiveIndexInfoCsvParser.build_refractive_index_map(
                refractive_indices_dir
            )
        )
        refractive_indices_by_alias["Air"] = lambda wavelength_um: 1.00027

        model = DummySFTInverseDesigner(
            num_tokens=train_dataset.num_tokens,
            material_sequence=torch.full(
                (train_dataset.max_layers + 3,), train_dataset.end_of_structure_idx
            ),
            thickness_sequence=torch.zeros((train_dataset.max_layers + 3,)),
            end_of_structure_idx=train_dataset.end_of_structure_idx,
            padding_idx=train_dataset.padding_idx,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
        wrapper = SFTInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            indices_to_alias=indices_to_alias,
            refractive_indices_by_alias=refractive_indices_by_alias,
            wavelengths_um=train_dataset.wavelengths_um,
            t_min_um=0.01,
            t_max_um=0.5,
            padding_idx=train_dataset.padding_idx,
            start_of_structure_idx=train_dataset.start_of_structure_idx,
            end_of_structure_idx=train_dataset.end_of_structure_idx,
            air_material_idx=train_dataset.materials_to_indices["Air"],
            max_steps=train_dataset.max_layers + 3,
        )
        state = wrapper.state_dict()
        restored_optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        restored_wrapper = SFTInverseDesignerTrainingWrapper(
            optimizer=restored_optimizer,
            indices_to_alias=indices_to_alias,
            refractive_indices_by_alias=refractive_indices_by_alias,
            wavelengths_um=train_dataset.wavelengths_um,
            t_min_um=0.01,
            t_max_um=0.5,
            padding_idx=train_dataset.padding_idx,
            start_of_structure_idx=train_dataset.start_of_structure_idx,
            end_of_structure_idx=train_dataset.end_of_structure_idx,
            air_material_idx=train_dataset.materials_to_indices["Air"],
            max_steps=train_dataset.max_layers + 3,
        )

        # when
        restored_wrapper.load_state_dict(state)

        # then
        self.assertIn("param_groups", restored_wrapper.state_dict()["optimizer"])

    def test_private_helpers_cover_error_branches(self) -> None:
        # given
        optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(()))], lr=1e-3)
        wrapper = SFTInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            indices_to_alias={0: "Air"},
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
            wavelengths_um=[1.0],
            t_min_um=0.01,
            t_max_um=0.5,
            padding_idx=2,
            start_of_structure_idx=3,
            end_of_structure_idx=4,
            air_material_idx=0,
            max_steps=3,
        )
        model = DummySFTInverseDesigner(
            num_tokens=5,
            material_sequence=torch.tensor([1, 2, 3]),
            thickness_sequence=torch.tensor([0.0, 0.1, 0.0]),
            end_of_structure_idx=4,
            padding_idx=2,
        )

        # when / then
        self.assertEqual(wrapper._resolve_model_device(torch.nn.Module()).type, "cpu")
        with self.assertRaises(ValueError):
            _ = wrapper.train_step(
                model=model,
                batch=None,
                global_step=0,
                epoch_index=0,
            )
        with self.assertRaises(TypeError):
            _ = wrapper.train_step(
                model=model,
                batch=object(),
                global_step=0,
                epoch_index=0,
            )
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
        materials_with_start = np.array([[3, 0, 1]], dtype=np.int64)
        thicknesses_with_start = np.zeros_like(materials_with_start, dtype=np.float64)
        materials_out, thicknesses_out = wrapper._prepend_start_token_if_missing(
            materials=materials_with_start,
            thicknesses=thicknesses_with_start,
        )
        np.testing.assert_array_equal(materials_out, materials_with_start)
        np.testing.assert_array_equal(thicknesses_out, thicknesses_with_start)
        empty_action_mask = wrapper._build_action_mask(
            num_tokens=5,
            current_materials=torch.empty((1, 0), dtype=torch.long),
            dtype=torch.float32,
        )
        self.assertEqual(tuple(empty_action_mask.shape), (1, 0, 5))
        empty_thickness_mask = wrapper._build_thickness_mask(
            torch.zeros((1, 0), dtype=torch.long)
        )
        self.assertEqual(tuple(empty_thickness_mask.shape), (1, 0))

        mapping_batch = {
            "materials": torch.zeros((1, 3), dtype=torch.long),
            "thicknesses": torch.zeros((1, 3), dtype=torch.float32),
            "target_rta": torch.zeros((1, 1, 3), dtype=torch.float32),
        }
        materials_parsed, thicknesses_parsed, rta_parsed = wrapper._parse_batch(
            mapping_batch, device=torch.device("cpu")
        )
        self.assertEqual(tuple(materials_parsed.shape), (1, 3))
        self.assertEqual(tuple(thicknesses_parsed.shape), (1, 3))
        self.assertEqual(tuple(rta_parsed.shape), (1, 1, 3))
        with self.assertRaises(TypeError):
            _ = wrapper._parse_batch(
                {"target_rta": torch.zeros((1, 1, 3), dtype=torch.float32)},
                device=torch.device("cpu"),
            )

        no_eos_model = DummySFTInverseDesigner(
            num_tokens=5,
            material_sequence=torch.tensor([0, 1, 2]),
            thickness_sequence=torch.tensor([0.0, 0.0, 0.0]),
            end_of_structure_idx=4,
            padding_idx=2,
        )
        reward, reward_metrics = wrapper._evaluate_with_tmm(
            model=no_eos_model,
            dataloader=[mapping_batch],
            device=torch.device("cpu"),
        )
        self.assertIsNone(reward)
        self.assertIn("validity_rate", reward_metrics)
        self.assertIn("finished_rate", reward_metrics)


SFT_SIMULATOR_PATH = (
    "multilayerai.training.wrappers."
    "sft_inverse_designer_training_wrapper.compute_rta_norm"
)


class TestSFTTmmValidationRewards(unittest.TestCase):
    def setUp(self) -> None:
        self.target = build_rta_from_absorptivity(
            np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
        )
        self.simulation = build_rta_from_absorptivity(
            np.array([0.25, 0.25, 0.25, 0.5, 0.5, 0.5], dtype=np.float64)
        )
        non_finite_simulation = self.simulation.copy()
        non_finite_simulation[1, 1] = np.nan
        self.simulations = np.stack([self.simulation, non_finite_simulation], axis=0)
        self.expected_finite_reward = float(
            -np.mean(np.abs(self.target - self.simulation))
        )
        self.model = FixedValidationInverseDesigner(
            materials_by_example=torch.tensor(
                [[0, 1, 2, 5], [0, 2, 1, 5]], dtype=torch.long
            ),
            thicknesses_by_example=torch.tensor(
                [[0.0, 0.4, 0.6, 0.0], [0.0, 0.6, 0.4, 0.0]], dtype=torch.float32
            ),
            valid_by_example=torch.tensor([True, True]),
        )
        targets = torch.as_tensor(
            np.repeat(self.target[None, :, :], repeats=2, axis=0),
            dtype=torch.float32,
        )
        self.dataloader: List[Dict[str, torch.Tensor]] = [
            {
                "materials": torch.zeros((2, 4), dtype=torch.long),
                "thicknesses": torch.zeros((2, 4), dtype=torch.float32),
                "target_rta": targets,
            }
        ]

    def build_wrapper(
        self,
        invalid_penalty: float,
        unfinished_penalty: float,
        max_eval_batches: Optional[int] = None,
    ) -> SFTInverseDesignerTrainingWrapper:
        return SFTInverseDesignerTrainingWrapper(
            optimizer=torch.optim.Adam(self.model.parameters(), lr=1e-3),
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
            invalid_penalty=invalid_penalty,
            unfinished_penalty=unfinished_penalty,
            max_eval_batches=max_eval_batches,
        )

    def test_tmm_validation_with_penalties_scores_non_finite_spectrum_as_invalid(
        self,
    ) -> None:
        # given
        wrapper = self.build_wrapper(invalid_penalty=-1.0, unfinished_penalty=-1.0)

        # when
        with patch(SFT_SIMULATOR_PATH, return_value=self.simulations):
            reward_mean, metrics = wrapper._evaluate_with_tmm(
                model=self.model,
                dataloader=self.dataloader,
                device=torch.device("cpu"),
            )

        # then
        self.assertAlmostEqual(
            float(reward_mean), (self.expected_finite_reward - 1.0) / 2.0, places=6
        )
        self.assertEqual(metrics["validity_rate"], 0.5)
        self.assertAlmostEqual(
            metrics["spectrum_l1_mean"], -self.expected_finite_reward
        )

    def test_reward_weights_the_short_final_batch_by_example(self):
        wrapper = self.build_wrapper(-1.0, -1.0)
        batch = self.dataloader[0]
        last = {key: value[:1] for key, value in batch.items()}
        with patch(
            SFT_SIMULATOR_PATH,
            side_effect=[
                np.stack([self.target, self.target]),
                np.full_like(self.simulations[:1], np.nan),
            ],
        ):
            reward, metrics = wrapper._evaluate_with_tmm(
                self.model, [batch, last], torch.device("cpu")
            )
        self.assertAlmostEqual(reward, -1 / 3)
        self.assertAlmostEqual(metrics["spectrum_l1_mean"], 0.0)

    def test_validation_losses_do_not_depend_on_batching_variable_length_stacks(self):
        wrapper = self.build_wrapper(-1.0, -1.0)
        materials = torch.tensor([[4, 0, 1, 2, 5, 3], [4, 0, 1, 2, 0, 5]])
        batch = dict(
            self.dataloader[0],
            materials=materials,
            thicknesses=torch.full_like(materials, 0.5, dtype=torch.float32),
        )
        singles = [{k: v[i : i + 1] for k, v in batch.items()} for i in range(2)]
        with patch.object(wrapper, "_evaluate_with_tmm", return_value=(None, {})):
            combined = wrapper.evaluate(self.model, [batch])
            separate = wrapper.evaluate(self.model, singles)
        self.assertAlmostEqual(combined.loss, separate.loss, places=6)
        for metric in ("material_accuracy", "loss_material", "loss_thickness"):
            self.assertAlmostEqual(
                combined.metrics[metric], separate.metrics[metric], places=6
            )

    def test_tmm_validation_with_penalties_gives_every_non_finite_row_the_penalty(
        self,
    ) -> None:
        # given
        wrapper = self.build_wrapper(invalid_penalty=-1.0, unfinished_penalty=-1.0)

        # when
        with patch(
            SFT_SIMULATOR_PATH, return_value=np.full_like(self.simulations, np.inf)
        ):
            reward_mean, metrics = wrapper._evaluate_with_tmm(
                model=self.model,
                dataloader=self.dataloader,
                device=torch.device("cpu"),
            )

        # then
        self.assertAlmostEqual(float(reward_mean), -1.0)
        self.assertEqual(metrics["validity_rate"], 0.0)
        self.assertNotIn("spectrum_l1_mean", metrics)

    def test_tmm_validation_without_penalties_excludes_non_finite_spectrum(
        self,
    ) -> None:
        # given
        wrapper = self.build_wrapper(invalid_penalty=0.0, unfinished_penalty=0.0)

        # when
        with patch(SFT_SIMULATOR_PATH, return_value=self.simulations):
            reward_mean, metrics = wrapper._evaluate_with_tmm(
                model=self.model,
                dataloader=self.dataloader,
                device=torch.device("cpu"),
            )

        # then
        self.assertAlmostEqual(float(reward_mean), self.expected_finite_reward)
        self.assertEqual(metrics["validity_rate"], 0.5)

    def test_tmm_validation_without_penalties_has_no_reward_when_all_non_finite(
        self,
    ) -> None:
        # given
        wrapper = self.build_wrapper(invalid_penalty=0.0, unfinished_penalty=0.0)

        # when
        with patch(
            SFT_SIMULATOR_PATH, return_value=np.full_like(self.simulations, np.nan)
        ):
            reward_mean, metrics = wrapper._evaluate_with_tmm(
                model=self.model,
                dataloader=self.dataloader,
                device=torch.device("cpu"),
            )

        # then
        self.assertIsNone(reward_mean)
        self.assertEqual(metrics["validity_rate"], 0.0)

    def test_tmm_validation_with_only_invalid_penalty_scores_non_finite_row_with_it(
        self,
    ) -> None:
        # given
        wrapper = self.build_wrapper(invalid_penalty=-0.5, unfinished_penalty=0.0)

        # when
        with patch(SFT_SIMULATOR_PATH, return_value=self.simulations):
            reward_mean, _ = wrapper._evaluate_with_tmm(
                model=self.model,
                dataloader=self.dataloader,
                device=torch.device("cpu"),
            )

        # then
        self.assertAlmostEqual(
            float(reward_mean), (self.expected_finite_reward - 0.5) / 2.0, places=6
        )

    def test_tmm_validation_with_only_unfinished_penalty_gives_non_finite_row_zero(
        self,
    ) -> None:
        # given
        wrapper = self.build_wrapper(invalid_penalty=0.0, unfinished_penalty=-0.5)

        # when
        with patch(SFT_SIMULATOR_PATH, return_value=self.simulations):
            reward_mean, _ = wrapper._evaluate_with_tmm(
                model=self.model,
                dataloader=self.dataloader,
                device=torch.device("cpu"),
            )

        # then
        self.assertAlmostEqual(
            float(reward_mean), self.expected_finite_reward / 2.0, places=6
        )

    def test_tmm_validation_stops_after_max_eval_batches(self) -> None:
        # given
        wrapper = self.build_wrapper(
            invalid_penalty=0.0, unfinished_penalty=0.0, max_eval_batches=1
        )
        dataloader = self.dataloader + self.dataloader

        # when
        with patch(SFT_SIMULATOR_PATH, return_value=self.simulations) as simulator_mock:
            reward_mean, metrics = wrapper._evaluate_with_tmm(
                model=self.model,
                dataloader=dataloader,
                device=torch.device("cpu"),
            )

        # then
        simulator_mock.assert_called_once()
        self.assertEqual(metrics["decode_num_examples"], 2.0)
        self.assertAlmostEqual(float(reward_mean), self.expected_finite_reward)


if __name__ == "__main__":
    unittest.main()

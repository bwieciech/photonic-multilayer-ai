import unittest
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as torch_functional

from multilayerai.model.abstract_inverse_designer import InverseDesignerStepOutput
from multilayerai.model.transformer.transformer_inverse_designer import (
    TransformerInverseDesigner,
)


class TestTransformerInverseDesignerBuffers(unittest.TestCase):
    def test_initialization_registers_normalization_stats_and_bounds(self) -> None:
        # given
        num_tokens = 6
        embedding_size = 16
        padding_token_idx = 0
        start_of_structure_token_idx = 1
        end_of_structure_idx = 2
        air_material_idx = 3
        decoder_num_heads = 2
        decoder_ff_hidden_dim = 32
        num_decoder_blocks = 1
        num_wavelengths = 4
        rta_mean = np.array([0.2, 0.2, 0.2], dtype=np.float32)
        rta_std = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        thickness_mean = 0.3
        thickness_std = 0.1
        t_min_um = 0.01
        t_max_um = 0.5

        # when
        model = TransformerInverseDesigner(
            num_tokens=num_tokens,
            embedding_size=embedding_size,
            padding_token_idx=padding_token_idx,
            start_of_structure_token_idx=start_of_structure_token_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
            decoder_num_heads=decoder_num_heads,
            decoder_ff_hidden_dim=decoder_ff_hidden_dim,
            num_decoder_blocks=num_decoder_blocks,
            num_wavelengths=num_wavelengths,
            is_fanformer=False,
            rta_mean=rta_mean,
            rta_std=rta_std,
            thickness_mean=thickness_mean,
            thickness_std=thickness_std,
            t_min_um=t_min_um,
            t_max_um=t_max_um,
        )

        # then
        state_dict_keys = model.state_dict().keys()
        self.assertIn("rta_mean", state_dict_keys)
        self.assertIn("rta_std", state_dict_keys)
        self.assertIn("thickness_mean", state_dict_keys)
        self.assertIn("thickness_std", state_dict_keys)
        self.assertIn("t_min_um", state_dict_keys)
        self.assertIn("t_max_um", state_dict_keys)

        self.assertEqual(model.rta_mean.dtype, torch.float32)
        self.assertEqual(model.rta_std.dtype, torch.float32)
        self.assertEqual(model.thickness_mean.dtype, torch.float32)
        self.assertEqual(model.thickness_std.dtype, torch.float32)
        self.assertEqual(model.t_min_um.dtype, torch.float32)
        self.assertEqual(model.t_max_um.dtype, torch.float32)
        self.assertEqual(tuple(model.rta_mean.shape), (3,))
        self.assertEqual(tuple(model.rta_std.shape), (3,))

        self.assertFalse(model.rta_mean.requires_grad)
        self.assertFalse(model.rta_std.requires_grad)
        self.assertFalse(model.thickness_mean.requires_grad)
        self.assertFalse(model.thickness_std.requires_grad)
        self.assertFalse(model.t_min_um.requires_grad)
        self.assertFalse(model.t_max_um.requires_grad)

        self.assertEqual(model.thickness_mean.dim(), 0)
        self.assertEqual(model.thickness_std.dim(), 0)
        self.assertEqual(model.t_min_um.dim(), 0)
        self.assertEqual(model.t_max_um.dim(), 0)

        self.assertTrue(torch.allclose(model.rta_mean, torch.as_tensor(rta_mean)))
        self.assertTrue(torch.allclose(model.rta_std, torch.as_tensor(rta_std)))
        self.assertTrue(
            torch.allclose(
                model.thickness_mean, torch.tensor(thickness_mean, dtype=torch.float32)
            )
        )
        self.assertTrue(
            torch.allclose(
                model.thickness_std, torch.tensor(thickness_std, dtype=torch.float32)
            )
        )
        self.assertTrue(
            torch.allclose(model.t_min_um, torch.tensor(t_min_um, dtype=torch.float32))
        )
        self.assertTrue(
            torch.allclose(model.t_max_um, torch.tensor(t_max_um, dtype=torch.float32))
        )
        self.assertIs(model.material_embeddings.weight, model.material_embeddings.W)
        self.assertEqual(
            tuple(model.material_embeddings.weight.shape), (num_tokens, embedding_size)
        )


class TestTransformerInverseDesignerBetaHead(unittest.TestCase):
    def _create_model(self) -> TransformerInverseDesigner:
        num_tokens: int = 4
        embedding_size: int = 8
        padding_token_idx: int = 0
        start_of_structure_token_idx: int = 1
        end_of_structure_idx: int = 2
        air_material_idx: int = 3
        decoder_num_heads: int = 2
        decoder_ff_hidden_dim: int = 16
        num_decoder_blocks: int = 1
        num_wavelengths: int = 4
        rta_mean: np.ndarray = np.zeros(3, dtype=np.float32)
        rta_std: np.ndarray = np.ones(3, dtype=np.float32)
        thickness_mean: float = 0.2
        thickness_std: float = 0.1
        t_min_um: float = 0.01
        t_max_um: float = 0.5

        return TransformerInverseDesigner(
            num_tokens=num_tokens,
            embedding_size=embedding_size,
            padding_token_idx=padding_token_idx,
            start_of_structure_token_idx=start_of_structure_token_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
            decoder_num_heads=decoder_num_heads,
            decoder_ff_hidden_dim=decoder_ff_hidden_dim,
            num_decoder_blocks=num_decoder_blocks,
            num_wavelengths=num_wavelengths,
            is_fanformer=False,
            rta_mean=rta_mean,
            rta_std=rta_std,
            thickness_mean=thickness_mean,
            thickness_std=thickness_std,
            t_min_um=t_min_um,
            t_max_um=t_max_um,
        )

    def test_map_thickness_head_outputs_clamps_mu_and_kappa(self) -> None:
        # given
        model = self._create_model()
        thickness_raw: torch.Tensor = torch.tensor(
            [[[[-1000.0, -1000.0], [0.0, 0.0], [1000.0, 30000.0], [0.0, 0.0]]]],
            dtype=torch.float32,
        )

        # when
        thickness_mu, thickness_kappa = model._map_thickness_head_outputs(thickness_raw)

        # then
        self.assertEqual(thickness_mu.shape, (1, 1, 4))
        self.assertEqual(thickness_kappa.shape, (1, 1, 4))
        self.assertTrue(
            torch.allclose(
                thickness_mu[0, 0, 0],
                torch.tensor(model.mu_minimum_epsilon, dtype=torch.float32),
            )
        )
        self.assertTrue(
            torch.allclose(
                thickness_mu[0, 0, 1],
                torch.tensor(0.5, dtype=torch.float32),
            )
        )
        self.assertTrue(
            torch.allclose(
                thickness_mu[0, 0, 2],
                torch.tensor(1.0 - model.mu_minimum_epsilon, dtype=torch.float32),
            )
        )

        expected_kappa_min: torch.Tensor = torch.tensor(
            model.kappa_floor, dtype=torch.float32
        )
        expected_kappa_mid: torch.Tensor = torch.nn.functional.softplus(
            torch.tensor(0.0)
        ) + torch.tensor(model.kappa_floor, dtype=torch.float32)
        expected_kappa_max: torch.Tensor = torch.tensor(
            model.kappa_maximum, dtype=torch.float32
        )
        self.assertTrue(
            torch.allclose(thickness_kappa[0, 0, 0], expected_kappa_min, atol=1e-6)
        )
        self.assertTrue(
            torch.allclose(thickness_kappa[0, 0, 1], expected_kappa_mid, atol=1e-6)
        )
        self.assertTrue(
            torch.allclose(thickness_kappa[0, 0, 2], expected_kappa_max, atol=1e-6)
        )

    def test_compute_beta_log_prob_matches_torch_beta_log_prob(self) -> None:
        # given
        model = self._create_model()
        normalized_thickness: torch.Tensor = torch.tensor([0.2, 0.7])
        alpha: torch.Tensor = torch.tensor([2.5, 5.0])
        beta: torch.Tensor = torch.tensor([3.5, 1.5])

        # when
        log_prob = model._compute_beta_log_prob(
            normalized_thickness=normalized_thickness, alpha=alpha, beta=beta
        )
        expected = torch.distributions.Beta(alpha, beta).log_prob(normalized_thickness)

        # then
        self.assertTrue(torch.allclose(log_prob, expected, atol=1e-6, rtol=1e-5))

    def test_compute_beta_log_prob_physical_matches_jacobian_adjusted(self) -> None:
        # given
        model = self._create_model()
        thickness: torch.Tensor = torch.tensor([0.2, 0.35])
        alpha: torch.Tensor = torch.tensor([1.8, 3.2])
        beta: torch.Tensor = torch.tensor([2.4, 4.1])
        thickness_range: torch.Tensor = model.t_max_um - model.t_min_um
        normalized_thickness: torch.Tensor = (
            thickness - model.t_min_um
        ) / thickness_range

        # when
        log_prob = model._compute_beta_log_prob_physical(
            thickness=thickness, alpha=alpha, beta=beta
        )
        expected = torch.distributions.Beta(alpha, beta).log_prob(
            normalized_thickness
        ) - torch.log(thickness_range)

        # then
        self.assertTrue(torch.allclose(log_prob, expected, atol=1e-6, rtol=1e-5))

    def test_compute_beta_entropy_matches_torch_beta_entropy(self) -> None:
        # given
        model = self._create_model()
        alpha: torch.Tensor = torch.tensor([2.0, 5.5])
        beta: torch.Tensor = torch.tensor([3.0, 1.25])

        # when
        entropy = model._compute_beta_entropy(alpha=alpha, beta=beta)
        expected = torch.distributions.Beta(alpha, beta).entropy()

        # then
        self.assertTrue(torch.allclose(entropy, expected, atol=1e-6, rtol=1e-5))

    def test_beta_log_prob_entropy_and_grads_are_finite_for_extreme_mu_and_large_kappa(
        self,
    ) -> None:
        # given
        model = self._create_model()
        thickness_raw = torch.tensor(
            [[[[-13.1, 20000.0], [13.1, 20000.0]]]],
            dtype=torch.float32,
            requires_grad=True,
        )
        thickness = torch.tensor(
            [float(model.t_min_um.item()), float(model.t_max_um.item())],
            dtype=torch.float32,
        )

        # when
        thickness_mu, thickness_kappa = model._map_thickness_head_outputs(thickness_raw)
        alpha = (thickness_mu * thickness_kappa).squeeze(0).squeeze(0)
        beta = ((1.0 - thickness_mu) * thickness_kappa).squeeze(0).squeeze(0)
        log_prob = model._compute_beta_log_prob_physical(
            thickness=thickness, alpha=alpha, beta=beta
        )
        entropy = model._compute_beta_entropy(alpha=alpha, beta=beta)
        loss = -(log_prob + entropy).sum()
        loss.backward()

        # then
        self.assertTrue(torch.isfinite(thickness_mu).all())
        self.assertTrue(torch.isfinite(thickness_kappa).all())
        self.assertTrue(torch.isfinite(alpha).all())
        self.assertTrue(torch.isfinite(beta).all())
        self.assertTrue(torch.isfinite(log_prob).all())
        self.assertTrue(torch.isfinite(entropy).all())
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(thickness_raw.grad)
        self.assertTrue(torch.isfinite(thickness_raw.grad).all())

    def test_beta_log_prob_and_entropy_are_finite_when_clamping_is_active(self) -> None:
        # given
        model = self._create_model()
        thickness_raw = torch.tensor(
            [[[[-1000.0, -1e9], [1000.0, 1e9]]]],
            dtype=torch.float32,
        )
        thickness = torch.tensor(
            [float(model.t_min_um.item()), float(model.t_max_um.item())],
            dtype=torch.float32,
        )

        # when
        thickness_mu, thickness_kappa = model._map_thickness_head_outputs(thickness_raw)
        alpha = (thickness_mu * thickness_kappa).squeeze(0).squeeze(0)
        beta = ((1.0 - thickness_mu) * thickness_kappa).squeeze(0).squeeze(0)
        log_prob = model._compute_beta_log_prob_physical(
            thickness=thickness, alpha=alpha, beta=beta
        )
        entropy = model._compute_beta_entropy(alpha=alpha, beta=beta)

        # then
        self.assertTrue(torch.isfinite(log_prob).all())
        self.assertTrue(torch.isfinite(entropy).all())


class TestTransformerInverseDesignerNormalization(unittest.TestCase):
    def _create_model(self) -> TransformerInverseDesigner:
        num_tokens: int = 4
        embedding_size: int = 8
        padding_token_idx: int = 0
        start_of_structure_token_idx: int = 1
        end_of_structure_idx: int = 2
        air_material_idx: int = 3
        decoder_num_heads: int = 2
        decoder_ff_hidden_dim: int = 16
        num_decoder_blocks: int = 1
        num_wavelengths: int = 4
        rta_mean: np.ndarray = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        rta_std: np.ndarray = np.array([0.25, 0.25, 0.25], dtype=np.float32)
        thickness_mean: float = 0.2
        thickness_std: float = 0.1
        t_min_um: float = 0.01
        t_max_um: float = 0.5

        return TransformerInverseDesigner(
            num_tokens=num_tokens,
            embedding_size=embedding_size,
            padding_token_idx=padding_token_idx,
            start_of_structure_token_idx=start_of_structure_token_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
            decoder_num_heads=decoder_num_heads,
            decoder_ff_hidden_dim=decoder_ff_hidden_dim,
            num_decoder_blocks=num_decoder_blocks,
            num_wavelengths=num_wavelengths,
            is_fanformer=False,
            rta_mean=rta_mean,
            rta_std=rta_std,
            thickness_mean=thickness_mean,
            thickness_std=thickness_std,
            t_min_um=t_min_um,
            t_max_um=t_max_um,
        )

    def test_normalize_rta_targets_handles_flattened_input(self) -> None:
        # given
        model = self._create_model()
        rta_targets = torch.full((2, 12), 0.75, dtype=torch.float32)

        # when
        normalized = model._normalize_rta_targets(rta_targets)

        # then
        self.assertEqual(normalized.shape, (2, 4, 3))
        self.assertTrue(torch.allclose(normalized, torch.full((2, 4, 3), 1.0)))

    def test_normalize_rta_targets_handles_3d_input(self) -> None:
        # given
        model = self._create_model()
        rta_targets = torch.full((2, 4, 3), 0.25, dtype=torch.float32)

        # when
        normalized = model._normalize_rta_targets(rta_targets)

        # then
        self.assertEqual(normalized.shape, (2, 4, 3))
        self.assertTrue(torch.allclose(normalized, torch.full((2, 4, 3), -1.0)))

    def test_normalize_rta_targets_raises_on_invalid_shape(self) -> None:
        # given
        model = self._create_model()

        # when & then
        with self.assertRaises(ValueError):
            _ = model._normalize_rta_targets(torch.zeros((2, 5)))

    def test_normalize_rta_targets_raises_on_invalid_last_dim(self) -> None:
        # given
        model = self._create_model()

        # when & then
        with self.assertRaises(ValueError):
            _ = model._normalize_rta_targets(torch.zeros((2, 4, 2)))

    def test_normalize_rta_targets_raises_on_invalid_rank(self) -> None:
        # given
        model = self._create_model()

        # when & then
        with self.assertRaises(ValueError):
            _ = model._normalize_rta_targets(torch.zeros((4,)))

    def test_normalize_thicknesses_applies_stats(self) -> None:
        # given
        model = self._create_model()
        thicknesses = torch.tensor([0.2, 0.3, 0.1], dtype=torch.float32)

        # when
        normalized = model._normalize_thicknesses(thicknesses)

        # then
        expected = torch.tensor([0.0, 1.0, -1.0], dtype=torch.float32)
        self.assertTrue(torch.allclose(normalized, expected))

    def test_normalize_with_tiny_std_is_finite(self) -> None:
        # given
        num_tokens: int = 4
        embedding_size: int = 8
        padding_token_idx: int = 0
        start_of_structure_token_idx: int = 1
        end_of_structure_idx: int = 2
        air_material_idx: int = 3
        decoder_num_heads: int = 2
        decoder_ff_hidden_dim: int = 16
        num_decoder_blocks: int = 1
        num_wavelengths: int = 4
        rta_mean: np.ndarray = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        rta_std: np.ndarray = np.full((3,), 1e-12, dtype=np.float32)
        thickness_mean: float = 0.2
        thickness_std: float = 1e-12
        t_min_um: float = 0.01
        t_max_um: float = 0.5
        model = TransformerInverseDesigner(
            num_tokens=num_tokens,
            embedding_size=embedding_size,
            padding_token_idx=padding_token_idx,
            start_of_structure_token_idx=start_of_structure_token_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
            decoder_num_heads=decoder_num_heads,
            decoder_ff_hidden_dim=decoder_ff_hidden_dim,
            num_decoder_blocks=num_decoder_blocks,
            num_wavelengths=num_wavelengths,
            is_fanformer=False,
            rta_mean=rta_mean,
            rta_std=rta_std,
            thickness_mean=thickness_mean,
            thickness_std=thickness_std,
            t_min_um=t_min_um,
            t_max_um=t_max_um,
        )
        rta_targets = torch.full((2, num_wavelengths, 3), 0.5, dtype=torch.float32)
        thicknesses = torch.tensor([0.2, 0.3, 0.1], dtype=torch.float32)

        # when
        normalized_rta = model._normalize_rta_targets(rta_targets)
        normalized_thickness = model._normalize_thicknesses(thicknesses)

        # then
        self.assertTrue(torch.isfinite(normalized_rta).all())
        self.assertTrue(torch.isfinite(normalized_thickness).all())


class TestTransformerInverseDesignerForward(unittest.TestCase):
    def _create_model(self) -> TransformerInverseDesigner:
        num_tokens: int = 5
        embedding_size: int = 8
        padding_token_idx: int = 0
        start_of_structure_token_idx: int = 1
        end_of_structure_idx: int = 2
        air_material_idx: int = 3
        decoder_num_heads: int = 2
        decoder_ff_hidden_dim: int = 16
        num_decoder_blocks: int = 1
        num_wavelengths: int = 4
        rta_mean: np.ndarray = np.zeros(3, dtype=np.float32)
        rta_std: np.ndarray = np.ones(3, dtype=np.float32)
        thickness_mean: float = 0.25
        thickness_std: float = 0.05
        t_min_um: float = 0.01
        t_max_um: float = 0.5

        return TransformerInverseDesigner(
            num_tokens=num_tokens,
            embedding_size=embedding_size,
            padding_token_idx=padding_token_idx,
            start_of_structure_token_idx=start_of_structure_token_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
            decoder_num_heads=decoder_num_heads,
            decoder_ff_hidden_dim=decoder_ff_hidden_dim,
            num_decoder_blocks=num_decoder_blocks,
            num_wavelengths=num_wavelengths,
            is_fanformer=False,
            rta_mean=rta_mean,
            rta_std=rta_std,
            thickness_mean=thickness_mean,
            thickness_std=thickness_std,
            t_min_um=t_min_um,
            t_max_um=t_max_um,
        )

    def test_forward_returns_step_output_and_masks_special_tokens(self) -> None:
        # given
        model = self._create_model()
        batch_size: int = 2
        sequence_length: int = 3
        num_wavelengths: int = 4
        rta_targets = torch.full(
            (batch_size, num_wavelengths, 3), 0.4, dtype=torch.float32
        )
        current_materials = torch.tensor([[1, 3, 0], [1, 4, 0]], dtype=torch.long)
        current_thicknesses = torch.full(
            (batch_size, sequence_length), 0.2, dtype=torch.float32
        )

        # when
        output = model.forward(
            rta_targets=rta_targets,
            current_materials=current_materials,
            current_thicknesses=current_thicknesses,
        )

        # then
        self.assertIsInstance(output, InverseDesignerStepOutput)
        self.assertEqual(output.batch_size, torch.Size((batch_size, sequence_length)))
        self.assertEqual(output.material_logits.shape, (batch_size, sequence_length, 5))
        self.assertEqual(output.thickness_mu.shape, (batch_size, sequence_length, 5))
        self.assertEqual(output.thickness_kappa.shape, (batch_size, sequence_length, 5))
        self.assertEqual(output.value.shape, (batch_size, sequence_length, 1))
        self.assertTrue(torch.isneginf(output.material_logits[..., 0]).all())
        self.assertTrue(torch.isneginf(output.material_logits[..., 1]).all())
        self.assertTrue(torch.isfinite(output.material_logits[..., 3]).all())
        self.assertTrue(torch.isfinite(output.thickness_mu).all())
        self.assertTrue(torch.isfinite(output.thickness_kappa).all())
        self.assertTrue(torch.isfinite(output.value).all())

    def test_forward_applies_action_mask(self) -> None:
        # given
        model = self._create_model()
        batch_size: int = 2
        sequence_length: int = 3
        num_wavelengths: int = 4
        rta_targets = torch.full(
            (batch_size, num_wavelengths, 3), 0.1, dtype=torch.float32
        )
        current_materials = torch.tensor([[1, 3, 0], [1, 4, 0]], dtype=torch.long)
        current_thicknesses = torch.full(
            (batch_size, sequence_length), 0.3, dtype=torch.float32
        )
        action_mask = torch.ones((batch_size, 5), dtype=torch.float32)
        action_mask[:, 4] = 0.0

        # when
        output = model.forward(
            rta_targets=rta_targets,
            current_materials=current_materials,
            current_thicknesses=current_thicknesses,
            action_mask=action_mask,
        )

        # then
        self.assertTrue(torch.isneginf(output.material_logits[..., 4]).all())

    def test_forward_applies_3d_action_mask_per_step(self) -> None:
        # given
        model = self._create_model()
        batch_size: int = 1
        sequence_length: int = 2
        num_wavelengths: int = 4
        rta_targets = torch.full(
            (batch_size, num_wavelengths, 3), 0.2, dtype=torch.float32
        )
        current_materials = torch.tensor([[1, 3]], dtype=torch.long)
        current_thicknesses = torch.full(
            (batch_size, sequence_length), 0.2, dtype=torch.float32
        )
        action_mask = torch.ones((batch_size, sequence_length, 5), dtype=torch.float32)
        action_mask[0, 0, 4] = 0.0
        action_mask[0, 1, 3] = 0.0

        # when
        output = model.forward(
            rta_targets=rta_targets,
            current_materials=current_materials,
            current_thicknesses=current_thicknesses,
            action_mask=action_mask,
        )

        # then
        self.assertTrue(torch.isneginf(output.material_logits[0, 0, 4]))
        self.assertTrue(torch.isneginf(output.material_logits[0, 1, 3]))
        self.assertTrue(torch.isfinite(output.material_logits[0, 0, 3]))
        self.assertTrue(torch.isfinite(output.material_logits[0, 1, 4]))

    def test_encode_rta_context_raises_on_invalid_shape(self) -> None:
        # given
        model = self._create_model()

        # when & then
        for shape in ((2, 3), (2, 4, 2), (2, 4)):
            with (
                self.subTest(shape=shape),
                self.assertRaisesRegex(ValueError, "Invalid RTA shape"),
            ):
                model._encode_rta_context(torch.zeros(shape))


class TestTransformerInverseDesignerRtaContextEncoder(unittest.TestCase):
    def _create_model(
        self,
        *,
        embedding_size: int = 8,
        decoder_num_heads: int = 2,
        decoder_ff_hidden_dim: int = 16,
        num_encoder_blocks: Optional[int] = 0,
        encoder_num_heads: Optional[int] = None,
        encoder_ff_hidden_dim: Optional[int] = None,
    ) -> TransformerInverseDesigner:
        num_tokens: int = 5
        padding_token_idx: int = 0
        start_of_structure_token_idx: int = 1
        end_of_structure_idx: int = 2
        air_material_idx: int = 3
        num_decoder_blocks: int = 1
        num_wavelengths: int = 4
        rta_mean: np.ndarray = np.zeros(3, dtype=np.float32)
        rta_std: np.ndarray = np.ones(3, dtype=np.float32)
        thickness_mean: float = 0.25
        thickness_std: float = 0.05
        t_min_um: float = 0.01
        t_max_um: float = 0.5

        return TransformerInverseDesigner(
            num_tokens=num_tokens,
            embedding_size=embedding_size,
            padding_token_idx=padding_token_idx,
            start_of_structure_token_idx=start_of_structure_token_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
            decoder_num_heads=decoder_num_heads,
            decoder_ff_hidden_dim=decoder_ff_hidden_dim,
            num_decoder_blocks=num_decoder_blocks,
            num_wavelengths=num_wavelengths,
            is_fanformer=False,
            rta_mean=rta_mean,
            rta_std=rta_std,
            thickness_mean=thickness_mean,
            thickness_std=thickness_std,
            t_min_um=t_min_um,
            t_max_um=t_max_um,
            num_encoder_blocks=num_encoder_blocks,
            encoder_num_heads=encoder_num_heads,
            encoder_ff_hidden_dim=encoder_ff_hidden_dim,
        )

    def test_rotary_decoding_is_causal_and_distinguishes_wavelength_order_with_or_without_an_encoder(
        self,
    ) -> None:
        # given
        spectrum = torch.tensor(
            [[[0.7, 0.1, 0.2], [0.4, 0.4, 0.2], [0.1, 0.2, 0.7], [0.1, 0.6, 0.3]]]
        )
        materials = torch.tensor([[1, 3, 4]])
        thicknesses = torch.tensor([[0.12, 0.23, 0.31]])
        for depth in (0, 1):
            with self.subTest(encoder_depth=depth):
                model = self._create_model(
                    num_encoder_blocks=depth,
                    encoder_num_heads=2,
                    encoder_ff_hidden_dim=12,
                )
                generator = torch.Generator().manual_seed(91)
                with torch.no_grad():
                    for parameter in model.parameters():
                        parameter.normal_(std=0.4, generator=generator)

                # when
                full = model(spectrum, materials, thicknesses)
                prefix = model(spectrum, materials[:, :2], thicknesses[:, :2])
                reversed_spectrum = model(spectrum.flip(1), materials, thicknesses)

                # then
                torch.testing.assert_close(
                    model._encode_rta_context_pre(spectrum), model.rta_encoder(spectrum)
                )
                for encoder in model.rta_encoder_blocks:
                    self.assertTrue(encoder.self_attention.mha.use_rotary_embeddings)
                for decoder in model.decoder_blocks:
                    self.assertTrue(
                        decoder._causal_self_attention.mha.use_rotary_embeddings
                    )
                    self.assertTrue(decoder._cross_attention.mha.use_rotary_embeddings)
                torch.testing.assert_close(
                    prefix.material_logits, full.material_logits[:, :2]
                )
                self.assertFalse(
                    torch.allclose(
                        full.material_logits, reversed_spectrum.material_logits
                    )
                )

    def test_encode_rta_context_returns_context_pre_when_encoder_disabled(self) -> None:
        # given
        torch.manual_seed(0)
        model = self._create_model(num_encoder_blocks=0)
        rta_targets = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3) / 10.0

        # when
        context_pre = model._encode_rta_context_pre(rta_targets)
        context = model._encode_rta_context(rta_targets)

        # then
        self.assertTrue(torch.allclose(context, context_pre))

    def test_encode_rta_context_applies_encoder_blocks_when_enabled(self) -> None:
        # given
        torch.manual_seed(0)
        model = self._create_model(
            num_encoder_blocks=2, encoder_num_heads=2, encoder_ff_hidden_dim=16
        )
        rta_targets = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3) / 10.0

        # when
        context_pre = model._encode_rta_context_pre(rta_targets)
        encoder_mask = model._create_rta_encoder_attention_mask(context_pre)
        context = model._encode_rta_context(rta_targets)

        # then
        self.assertEqual(context_pre.shape, (2, 4, model.embedding_size))
        self.assertEqual(context.shape, (2, 4, model.embedding_size))
        self.assertEqual(encoder_mask.shape, (2, 2, 4, 4))
        self.assertEqual(encoder_mask.dtype, context_pre.dtype)
        self.assertTrue(torch.allclose(encoder_mask, torch.zeros_like(encoder_mask)))
        self.assertFalse(torch.allclose(context, context_pre))

    def test_create_rta_encoder_attention_mask_raises_when_encoder_num_heads_is_not_set(
        self,
    ) -> None:
        # given
        model = self._create_model(num_encoder_blocks=0)
        rta_targets = torch.zeros((1, 4, 3), dtype=torch.float32)
        context_pre = model._encode_rta_context_pre(rta_targets)

        # when & then
        with self.assertRaises(ValueError):
            _ = model._create_rta_encoder_attention_mask(context_pre)

    def test_init_raises_when_num_encoder_blocks_is_negative(self) -> None:
        # given
        torch.manual_seed(0)

        # when & then
        with self.assertRaises(ValueError):
            _ = self._create_model(num_encoder_blocks=-1)

    def test_init_raises_when_encoder_enabled_and_encoder_num_heads_is_missing(
        self,
    ) -> None:
        # given
        torch.manual_seed(0)

        # when & then
        with self.assertRaises(ValueError):
            _ = self._create_model(
                num_encoder_blocks=1, encoder_num_heads=None, encoder_ff_hidden_dim=16
            )

    def test_init_raises_when_encoder_enabled_and_encoder_ff_hidden_dim_is_missing(
        self,
    ) -> None:
        # given
        torch.manual_seed(0)

        # when & then
        with self.assertRaises(ValueError):
            _ = self._create_model(
                num_encoder_blocks=1, encoder_num_heads=2, encoder_ff_hidden_dim=None
            )

    def test_init_raises_when_embedding_size_is_not_divisible_by_encoder_num_heads(
        self,
    ) -> None:
        # given
        torch.manual_seed(0)

        # when & then
        with self.assertRaises(ValueError):
            _ = self._create_model(
                embedding_size=10,
                num_encoder_blocks=1,
                encoder_num_heads=4,
                encoder_ff_hidden_dim=16,
            )

    def test_create_padding_mask_uses_decoder_num_heads(self) -> None:
        # given
        model = self._create_model(embedding_size=12, decoder_num_heads=3)
        materials = torch.tensor([[1, 0, 2]], dtype=torch.long)

        # when
        mask = model._create_padding_mask(materials)

        # then
        self.assertEqual(mask.shape, (1, 3, 3, 3))
        self.assertTrue(torch.isinf(mask[:, :, :, 1]).all())
        self.assertTrue(torch.all(mask[:, :, :, 0] == 0).all())
        self.assertTrue(torch.all(mask[:, :, :, 2] == 0).all())


class DummyTransformerInverseDesigner(TransformerInverseDesigner):
    def __init__(
        self,
        num_tokens: int,
        padding_token_idx: int,
        start_of_structure_token_idx: int,
        end_of_structure_idx: int,
        air_material_idx: int,
        logit_schedule: Optional[Dict[int, int]] = None,
        thickness_mu_by_token: Optional[torch.Tensor] = None,
        thickness_kappa_by_token: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__(
            num_tokens=num_tokens,
            embedding_size=8,
            padding_token_idx=padding_token_idx,
            start_of_structure_token_idx=start_of_structure_token_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
            decoder_num_heads=2,
            decoder_ff_hidden_dim=16,
            num_decoder_blocks=1,
            num_wavelengths=4,
            is_fanformer=False,
            rta_mean=np.zeros(3, dtype=np.float32),
            rta_std=np.ones(3, dtype=np.float32),
            thickness_mean=0.25,
            thickness_std=0.05,
            t_min_um=0.01,
            t_max_um=0.5,
        )
        self.logit_schedule = logit_schedule or {}
        if thickness_mu_by_token is None:
            thickness_mu_by_token = torch.full((num_tokens,), 0.5, dtype=torch.float32)
        if thickness_kappa_by_token is None:
            thickness_kappa_by_token = torch.full(
                (num_tokens,), 2.0, dtype=torch.float32
            )
        self.thickness_mu_by_token = thickness_mu_by_token
        self.thickness_kappa_by_token = thickness_kappa_by_token

    def forward(
        self,
        rta_targets: torch.Tensor,
        current_materials: torch.Tensor,
        current_thicknesses: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
    ) -> InverseDesignerStepOutput:
        batch_size, seq_len = current_materials.shape
        device = current_materials.device
        logits = torch.zeros(
            (batch_size, seq_len, self.num_tokens), dtype=torch.float32, device=device
        )
        step_idx = seq_len - 1
        if step_idx in self.logit_schedule:
            logits[:, -1, self.logit_schedule[step_idx]] = 2.0
        logits[..., self.padding_token_idx] = -torch.inf
        logits[..., self.start_of_structure_token_idx] = -torch.inf
        if action_mask is not None:
            if action_mask.ndim == 2:
                action_mask = action_mask.unsqueeze(1)
            logits = logits.masked_fill(action_mask == 0, -torch.inf)
        thickness_mu = (
            self.thickness_mu_by_token.to(device)
            .view(1, 1, -1)
            .expand(batch_size, seq_len, -1)
        )
        thickness_kappa = (
            self.thickness_kappa_by_token.to(device)
            .view(1, 1, -1)
            .expand(batch_size, seq_len, -1)
        )
        value = torch.zeros(
            (batch_size, seq_len, 1), dtype=torch.float32, device=device
        )
        return InverseDesignerStepOutput(
            material_logits=logits,
            thickness_mu=thickness_mu,
            thickness_kappa=thickness_kappa,
            value=value,
        )


class ThicknessDependentEosDummyTransformerInverseDesigner(TransformerInverseDesigner):
    def __init__(
        self,
        num_tokens: int,
        padding_token_idx: int,
        start_of_structure_token_idx: int,
        end_of_structure_idx: int,
        air_material_idx: int,
        logit_schedule: Optional[Dict[int, int]] = None,
        thickness_mu_by_token: Optional[torch.Tensor] = None,
        thickness_kappa_by_token: Optional[torch.Tensor] = None,
        eos_step_idx: int = 3,
        eos_logit_base: float = 1.0,
        eos_logit_thickness_coef: float = 10.0,
    ) -> None:
        super().__init__(
            num_tokens=num_tokens,
            embedding_size=8,
            padding_token_idx=padding_token_idx,
            start_of_structure_token_idx=start_of_structure_token_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
            decoder_num_heads=2,
            decoder_ff_hidden_dim=16,
            num_decoder_blocks=1,
            num_wavelengths=4,
            is_fanformer=False,
            rta_mean=np.zeros(3, dtype=np.float32),
            rta_std=np.ones(3, dtype=np.float32),
            thickness_mean=0.25,
            thickness_std=0.05,
            t_min_um=0.01,
            t_max_um=0.5,
        )
        self.logit_schedule = logit_schedule or {}
        self.eos_step_idx = eos_step_idx
        self.eos_logit_base = float(eos_logit_base)
        self.eos_logit_thickness_coef = float(eos_logit_thickness_coef)
        if thickness_mu_by_token is None:
            thickness_mu_by_token = torch.full((num_tokens,), 0.5, dtype=torch.float32)
        if thickness_kappa_by_token is None:
            thickness_kappa_by_token = torch.full(
                (num_tokens,), 2.0, dtype=torch.float32
            )
        self.thickness_mu_by_token = thickness_mu_by_token
        self.thickness_kappa_by_token = thickness_kappa_by_token

    def forward(
        self,
        rta_targets: torch.Tensor,
        current_materials: torch.Tensor,
        current_thicknesses: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
    ) -> InverseDesignerStepOutput:
        batch_size, seq_len = current_materials.shape
        device = current_materials.device
        logits = torch.zeros(
            (batch_size, seq_len, self.num_tokens), dtype=torch.float32, device=device
        )
        step_idx = seq_len - 1
        if step_idx in self.logit_schedule:
            logits[:, -1, self.logit_schedule[step_idx]] = 2.0
        if step_idx == self.eos_step_idx:
            last_thickness = current_thicknesses[:, -1].to(dtype=torch.float32)
            logits[:, -1, self.end_of_structure_idx] = (
                self.eos_logit_base + self.eos_logit_thickness_coef * last_thickness
            )
        logits[..., self.padding_token_idx] = -torch.inf
        logits[..., self.start_of_structure_token_idx] = -torch.inf
        if action_mask is not None:
            if action_mask.ndim == 2:
                action_mask = action_mask.unsqueeze(1)
            logits = logits.masked_fill(action_mask == 0, -torch.inf)
        thickness_mu = (
            self.thickness_mu_by_token.to(device)
            .view(1, 1, -1)
            .expand(batch_size, seq_len, -1)
        )
        thickness_kappa = (
            self.thickness_kappa_by_token.to(device)
            .view(1, 1, -1)
            .expand(batch_size, seq_len, -1)
        )
        value = torch.zeros(
            (batch_size, seq_len, 1), dtype=torch.float32, device=device
        )
        return InverseDesignerStepOutput(
            material_logits=logits,
            thickness_mu=thickness_mu,
            thickness_kappa=thickness_kappa,
            value=value,
        )


class TestTransformerInverseDesignerDecode(unittest.TestCase):
    def test_decode_does_not_track_gradients(self) -> None:
        # given
        model = TransformerInverseDesigner(
            num_tokens=6,
            embedding_size=8,
            padding_token_idx=0,
            start_of_structure_token_idx=1,
            end_of_structure_idx=2,
            air_material_idx=3,
            decoder_num_heads=2,
            decoder_ff_hidden_dim=16,
            num_decoder_blocks=1,
            num_wavelengths=4,
            is_fanformer=False,
            rta_mean=np.zeros(3, dtype=np.float32),
            rta_std=np.ones(3, dtype=np.float32),
            thickness_mean=0.0,
            thickness_std=1.0,
            t_min_um=0.01,
            t_max_um=0.5,
        )
        rta_targets = torch.zeros((2, 4, 3), dtype=torch.float32)

        # when
        with torch.enable_grad():
            output = model.decode(
                rta_targets=rta_targets,
                greedy=True,
                max_steps=5,
                num_samples=1,
            )

        # then
        self.assertTrue(torch.is_grad_enabled())
        self.assertFalse(output.thicknesses.requires_grad)
        self.assertFalse(output.thicknesses_state.requires_grad)
        self.assertFalse(output.log_prob_mat.requires_grad)
        self.assertFalse(output.log_prob_thick.requires_grad)
        self.assertFalse(output.log_prob_thick_state.requires_grad)
        self.assertFalse(output.entropy.requires_grad)
        self.assertFalse(output.entropy_state.requires_grad)

    def test_decode_enforces_air_and_eos_min_step(self) -> None:
        # given
        padding_token_idx = 0
        start_of_structure_token_idx = 1
        end_of_structure_idx = 2
        air_material_idx = 3
        logit_schedule = {
            1: 4,
            2: end_of_structure_idx,
            3: end_of_structure_idx,
        }
        model = DummyTransformerInverseDesigner(
            num_tokens=6,
            padding_token_idx=padding_token_idx,
            start_of_structure_token_idx=start_of_structure_token_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
            logit_schedule=logit_schedule,
        )
        rta_targets = torch.zeros((1, 4, 3), dtype=torch.float32)

        # when
        output = model.decode(
            rta_targets=rta_targets,
            greedy=True,
            max_steps=5,
            num_samples=2,
        )

        # then
        self.assertEqual(output.materials.shape, (1, 1, 5))
        self.assertEqual(int(output.materials[0, 0, 0]), air_material_idx)
        self.assertNotEqual(int(output.materials[0, 0, 1]), end_of_structure_idx)
        self.assertNotEqual(int(output.materials[0, 0, 2]), end_of_structure_idx)
        self.assertEqual(int(output.materials[0, 0, 3]), end_of_structure_idx)
        self.assertEqual(float(output.thicknesses[0, 0, 0]), 0.0)
        self.assertEqual(float(output.thicknesses[0, 0, 2]), 0.0)
        self.assertGreater(float(output.thicknesses_state[0, 0, 2]), 0.0)
        self.assertEqual(float(output.log_prob_thick[0, 0, 2]), 0.0)
        self.assertTrue(torch.isfinite(output.log_prob_thick_state[0, 0, 2]))
        self.assertTrue(torch.equal(output.is_valid[0, 0, :4], torch.ones(4)))
        self.assertEqual(float(output.is_valid[0, 0, 4]), 0.0)

    def test_decode_forces_eos_after_air(self) -> None:
        # given
        padding_token_idx = 0
        start_of_structure_token_idx = 1
        end_of_structure_idx = 2
        air_material_idx = 3
        logit_schedule = {1: air_material_idx, 2: 4, 3: 4}
        model = DummyTransformerInverseDesigner(
            num_tokens=6,
            padding_token_idx=padding_token_idx,
            start_of_structure_token_idx=start_of_structure_token_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
            logit_schedule=logit_schedule,
        )
        rta_targets = torch.zeros((1, 4, 3), dtype=torch.float32)

        # when
        output = model.decode(
            rta_targets=rta_targets,
            greedy=True,
            max_steps=5,
            num_samples=1,
        )

        # then
        self.assertEqual(int(output.materials[0, 0, 0]), air_material_idx)
        self.assertEqual(int(output.materials[0, 0, 1]), air_material_idx)
        self.assertEqual(int(output.materials[0, 0, 2]), end_of_structure_idx)
        self.assertEqual(int(output.materials[0, 0, 3]), padding_token_idx)
        self.assertTrue(torch.allclose(output.log_prob_mat[0, 0, 2], torch.tensor(0.0)))
        self.assertTrue(
            torch.allclose(output.entropy_state[0, 0, 2], torch.tensor(0.0))
        )

    def test_decode_marks_invalid_when_no_eos(self) -> None:
        # given
        model = DummyTransformerInverseDesigner(
            num_tokens=6,
            padding_token_idx=0,
            start_of_structure_token_idx=1,
            end_of_structure_idx=2,
            air_material_idx=3,
            logit_schedule={1: 4, 2: 4},
        )
        rta_targets = torch.zeros((1, 4, 3), dtype=torch.float32)

        # when
        output = model.decode(
            rta_targets=rta_targets,
            greedy=True,
            max_steps=3,
            num_samples=1,
        )

        # then
        self.assertEqual(float(output.is_valid.sum()), 0.0)

    def test_decode_entropy_uses_expected_thickness_entropy(self) -> None:
        # given
        thickness_mu_by_token = torch.tensor(
            [0.5, 0.5, 0.5, 0.2, 0.4, 0.7], dtype=torch.float32
        )
        thickness_kappa_by_token = torch.full((6,), 2.0, dtype=torch.float32)
        model = DummyTransformerInverseDesigner(
            num_tokens=6,
            padding_token_idx=0,
            start_of_structure_token_idx=1,
            end_of_structure_idx=2,
            air_material_idx=5,
            logit_schedule={},
            thickness_mu_by_token=thickness_mu_by_token,
            thickness_kappa_by_token=thickness_kappa_by_token,
        )
        rta_targets = torch.zeros((1, 4, 3), dtype=torch.float32)

        # when
        output = model.decode(
            rta_targets=rta_targets,
            greedy=True,
            max_steps=4,
            num_samples=1,
        )

        # then
        allowed_mu = thickness_mu_by_token[3:6]
        allowed_kappa = thickness_kappa_by_token[3:6]
        alpha = allowed_mu * allowed_kappa
        beta = (1.0 - allowed_mu) * allowed_kappa
        expected_beta_entropy = model._compute_beta_entropy(alpha, beta).mean()
        expected_entropy_mat = torch.log(torch.tensor(3.0))
        expected_total = expected_entropy_mat + expected_beta_entropy
        self.assertTrue(
            torch.allclose(output.entropy[0, 0, 1], expected_total, atol=1e-5)
        )

    def test_decode_padding_after_eos_is_padding_and_invalid(self) -> None:
        # given
        model = DummyTransformerInverseDesigner(
            num_tokens=6,
            padding_token_idx=0,
            start_of_structure_token_idx=1,
            end_of_structure_idx=2,
            air_material_idx=3,
            logit_schedule={1: 4, 2: 5, 3: 2},
        )
        rta_targets = torch.zeros((1, 4, 3), dtype=torch.float32)

        # when
        output = model.decode(
            rta_targets=rta_targets,
            greedy=True,
            max_steps=6,
            num_samples=1,
        )

        # then
        self.assertEqual(int(output.materials[0, 0, 3]), 2)
        self.assertEqual(int(output.materials[0, 0, 4]), 0)
        self.assertEqual(int(output.materials[0, 0, 5]), 0)
        self.assertTrue(torch.equal(output.is_valid[0, 0, :4], torch.ones(4)))
        self.assertTrue(torch.equal(output.is_valid[0, 0, 4:], torch.zeros(2)))
        self.assertEqual(float(output.thicknesses[0, 0, 4]), 0.0)
        self.assertEqual(float(output.log_prob_thick[0, 0, 4]), 0.0)
        self.assertEqual(float(output.entropy[0, 0, 4]), 0.0)

    def test_decode_handles_extreme_mu_and_kappa(self) -> None:
        # given
        large_kappa = float(torch.exp(torch.tensor(10.0)))
        thickness_mu_by_token = torch.tensor(
            [0.5, 0.5, 0.5, 1e-6, 1.0 - 1e-6, 0.4], dtype=torch.float32
        )
        thickness_kappa_by_token = torch.full((6,), large_kappa, dtype=torch.float32)
        model = DummyTransformerInverseDesigner(
            num_tokens=6,
            padding_token_idx=0,
            start_of_structure_token_idx=1,
            end_of_structure_idx=2,
            air_material_idx=3,
            logit_schedule={1: 4, 2: 5, 3: 4, 4: 2},
            thickness_mu_by_token=thickness_mu_by_token,
            thickness_kappa_by_token=thickness_kappa_by_token,
        )
        rta_targets = torch.zeros((1, 4, 3), dtype=torch.float32)

        # when
        torch.manual_seed(7)
        output = model.decode(
            rta_targets=rta_targets,
            greedy=False,
            max_steps=5,
            num_samples=1,
        )

        # then
        thickness_value = float(output.thicknesses[0, 0, 1])
        self.assertGreaterEqual(thickness_value, float(model.t_min_um))
        self.assertLessEqual(thickness_value, float(model.t_max_um))
        self.assertTrue(torch.isfinite(output.log_prob_thick[0, 0, 1]))
        self.assertTrue(torch.isfinite(output.entropy[0, 0, 1]))

    def test_decode_retroactively_clears_entropy_for_substrate(self) -> None:
        # given
        end_of_structure_idx = 2
        air_material_idx = 3
        material_idx = 4
        logit_schedule = {
            0: air_material_idx,
            1: material_idx,
            2: material_idx,
            3: end_of_structure_idx,
        }
        thickness_mu = torch.full((6,), 0.5, dtype=torch.float32)
        thickness_kappa = torch.full((6,), 4.0, dtype=torch.float32)
        model = DummyTransformerInverseDesigner(
            num_tokens=6,
            padding_token_idx=0,
            start_of_structure_token_idx=1,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
            logit_schedule=logit_schedule,
            thickness_mu_by_token=thickness_mu,
            thickness_kappa_by_token=thickness_kappa,
        )

        # when
        output = model.decode(
            rta_targets=torch.zeros((1, 4, 3), dtype=torch.float32),
            greedy=True,
            max_steps=5,
            num_samples=1,
        )

        # then
        entropy_finite_layer = output.entropy[0, 0, 1]
        entropy_substrate = output.entropy[0, 0, 2]
        action_mask = model._build_action_mask(
            step_idx=1,
            batch_size=1,
            device=torch.device("cpu"),
            min_eos_step=3,
        )
        forward_output = model.forward(
            rta_targets=torch.zeros((1, 4, 3), dtype=torch.float32),
            current_materials=torch.tensor([[1, air_material_idx]], dtype=torch.long),
            current_thicknesses=torch.zeros((1, 2), dtype=torch.float32),
            action_mask=action_mask,
        )
        logits = forward_output.material_logits[:, -1, :]
        _, probs, entropy_mat = model._compute_material_distribution_stats(logits)
        thickness_token_mask = model._build_thickness_token_mask(
            step_idx=1, shape=probs.shape, device=probs.device, dtype=probs.dtype
        )
        thickness_entropy = model._compute_expected_thickness_entropy(
            thickness_mu_all=forward_output.thickness_mu[:, -1, :],
            thickness_kappa_all=forward_output.thickness_kappa[:, -1, :],
            probs=probs,
            thickness_token_mask=thickness_token_mask,
        )
        expected_finite_entropy = entropy_mat + thickness_entropy
        self.assertTrue(
            torch.allclose(entropy_finite_layer, expected_finite_entropy.squeeze(0))
        )
        self.assertTrue(torch.allclose(entropy_substrate, entropy_mat.squeeze(0)))
        self.assertEqual(float(output.thicknesses[0, 0, 2]), 0.0)
        self.assertGreater(float(output.thicknesses_state[0, 0, 2]), 0.0)
        self.assertEqual(float(output.log_prob_thick[0, 0, 2]), 0.0)
        self.assertTrue(torch.isfinite(output.log_prob_thick_state[0, 0, 2]))
        expected_state_entropy = entropy_mat + thickness_entropy
        self.assertTrue(
            torch.allclose(
                output.entropy_state[0, 0, 2],
                expected_state_entropy.squeeze(0),
                atol=1e-5,
            )
        )


class TestTransformerInverseDesignerSampling(unittest.TestCase):
    def test_sample_material_indices_matches_categorical_sampling(self) -> None:
        # given
        logits = torch.tensor([[0.1, 1.2, -0.4], [2.0, 0.5, -1.0]], dtype=torch.float32)

        # when
        torch.manual_seed(123)
        sampled = TransformerInverseDesigner._sample_material_indices(
            logits, greedy=False
        )

        # then
        torch.manual_seed(123)
        expected = torch.distributions.Categorical(logits=logits).sample()
        self.assertTrue(torch.equal(sampled, expected))

    def test_sample_thickness_values_matches_beta_sampling(self) -> None:
        # given
        model = DummyTransformerInverseDesigner(
            num_tokens=6,
            padding_token_idx=0,
            start_of_structure_token_idx=1,
            end_of_structure_idx=2,
            air_material_idx=3,
        )
        thickness_mu = torch.tensor([0.3, 0.7], dtype=torch.float32)
        thickness_kappa = torch.tensor([2.0, 3.0], dtype=torch.float32)

        # when
        torch.manual_seed(321)
        thickness, log_prob = model._sample_thickness_values(
            thickness_mu, thickness_kappa, greedy=False
        )

        # then
        torch.manual_seed(321)
        alpha = thickness_mu * thickness_kappa
        beta = (1.0 - thickness_mu) * thickness_kappa
        normalized = torch.distributions.Beta(alpha, beta).sample()
        normalized = torch.clamp(
            normalized,
            min=model.normalized_thickness_epsilon,
            max=1.0 - model.normalized_thickness_epsilon,
        )
        expected_thickness = model.t_min_um + normalized * (
            model.t_max_um - model.t_min_um
        )
        expected_log_prob = model._compute_beta_log_prob_physical(
            expected_thickness, alpha, beta
        )
        self.assertTrue(torch.allclose(thickness, expected_thickness, atol=1e-6))
        self.assertTrue(torch.allclose(log_prob, expected_log_prob, atol=1e-6))

    def test_decode_non_greedy_respects_num_samples(self) -> None:
        # given
        model = DummyTransformerInverseDesigner(
            num_tokens=6,
            padding_token_idx=0,
            start_of_structure_token_idx=1,
            end_of_structure_idx=2,
            air_material_idx=3,
        )
        rta_targets = torch.zeros((2, 4, 3), dtype=torch.float32)

        # when
        output = model.decode(
            rta_targets=rta_targets,
            greedy=False,
            max_steps=4,
            num_samples=3,
        )

        # then
        self.assertEqual(output.materials.shape, (2, 3, 4))
        self.assertEqual(output.thicknesses_state.shape, (2, 3, 4))
        self.assertEqual(output.log_prob_thick_state.shape, (2, 3, 4))
        self.assertEqual(output.entropy_state.shape, (2, 3, 4))


class TestTransformerInverseDesignerDecodeNumerics(unittest.TestCase):
    def test_decode_greedy_log_probs_and_entropy_match_manual_values(self) -> None:
        # given
        padding_token_idx = 0
        start_of_structure_token_idx = 1
        end_of_structure_idx = 2
        air_material_idx = 3
        num_tokens = 6
        logit_schedule = {1: 4, 2: 5, 3: end_of_structure_idx}
        thickness_mu_by_token = torch.tensor(
            [0.5, 0.5, 0.5, 0.2, 0.3, 0.7], dtype=torch.float32
        )
        thickness_kappa_by_token = torch.full((num_tokens,), 2.0, dtype=torch.float32)
        model = DummyTransformerInverseDesigner(
            num_tokens=num_tokens,
            padding_token_idx=padding_token_idx,
            start_of_structure_token_idx=start_of_structure_token_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
            logit_schedule=logit_schedule,
            thickness_mu_by_token=thickness_mu_by_token,
            thickness_kappa_by_token=thickness_kappa_by_token,
        )
        rta_targets = torch.zeros((1, 4, 3), dtype=torch.float32)

        # when
        output = model.decode(
            rta_targets=rta_targets,
            greedy=True,
            max_steps=4,
            num_samples=1,
        )

        # then
        self.assertEqual(int(output.materials[0, 0, 0]), air_material_idx)
        self.assertEqual(int(output.materials[0, 0, 1]), 4)
        self.assertEqual(int(output.materials[0, 0, 3]), end_of_structure_idx)
        self.assertTrue(torch.allclose(output.log_prob_mat[0, 0, 0], torch.tensor(0.0)))
        self.assertTrue(
            torch.allclose(output.log_prob_thick[0, 0, 0], torch.tensor(0.0))
        )
        self.assertTrue(torch.allclose(output.entropy[0, 0, 0], torch.tensor(0.0)))

        step1_logits = torch.tensor(
            [-torch.inf, -torch.inf, -torch.inf, 0.0, 2.0, 0.0], dtype=torch.float32
        )
        step1_log_probs = torch_functional.log_softmax(step1_logits, dim=-1)
        step1_probs = torch.exp(step1_log_probs)
        expected_log_prob_mat = step1_log_probs[4]
        self.assertTrue(
            torch.allclose(
                output.log_prob_mat[0, 0, 1], expected_log_prob_mat, atol=1e-6
            )
        )

        mu_token4 = thickness_mu_by_token[4]
        kappa_token4 = thickness_kappa_by_token[4]
        alpha_token4 = mu_token4 * kappa_token4
        beta_token4 = (1.0 - mu_token4) * kappa_token4
        thickness_range = model.t_max_um - model.t_min_um
        expected_thickness = model.t_min_um + mu_token4 * thickness_range
        expected_log_prob_thick = model._compute_beta_log_prob_physical(
            expected_thickness, alpha_token4, beta_token4
        )

        self.assertTrue(
            torch.allclose(output.thicknesses[0, 0, 1], expected_thickness, atol=1e-6)
        )
        self.assertTrue(
            torch.allclose(
                output.log_prob_thick[0, 0, 1],
                expected_log_prob_thick,
                atol=1e-6,
                rtol=1e-5,
            )
        )

        expected_entropy_mat = -torch.sum(
            torch.where(
                step1_probs > 0,
                step1_probs * step1_log_probs,
                torch.zeros_like(step1_log_probs),
            )
        )
        alpha_all = thickness_mu_by_token * thickness_kappa_by_token
        beta_all = (1.0 - thickness_mu_by_token) * thickness_kappa_by_token
        beta_entropy = model._compute_beta_entropy(alpha_all, beta_all)
        probs_batch = step1_probs.unsqueeze(0)
        thickness_token_mask = model._build_thickness_token_mask(
            step_idx=1,
            shape=probs_batch.shape,
            device=probs_batch.device,
            dtype=probs_batch.dtype,
        )
        expected_entropy_thick = torch.sum(
            probs_batch * beta_entropy.unsqueeze(0) * thickness_token_mask, dim=-1
        ).squeeze(0)
        expected_entropy = expected_entropy_mat + expected_entropy_thick
        self.assertTrue(
            torch.allclose(
                output.entropy[0, 0, 1], expected_entropy, atol=1e-5, rtol=1e-5
            )
        )


class TestTransformerInverseDesignerDecodeThicknessIgnoredBeforeEos(unittest.TestCase):
    def test_eos_log_prob_is_consistent_with_thickness_state_prefix(self) -> None:
        # given
        padding_token_idx = 0
        start_of_structure_token_idx = 1
        end_of_structure_idx = 2
        air_material_idx = 3
        num_tokens = 6
        logit_schedule = {1: 4, 2: 5}
        thickness_mu_by_token = torch.tensor(
            [0.5, 0.5, 0.5, 0.2, 0.3, 0.9], dtype=torch.float32
        )
        thickness_kappa_by_token = torch.full((num_tokens,), 2.0, dtype=torch.float32)
        model = ThicknessDependentEosDummyTransformerInverseDesigner(
            num_tokens=num_tokens,
            padding_token_idx=padding_token_idx,
            start_of_structure_token_idx=start_of_structure_token_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
            logit_schedule=logit_schedule,
            thickness_mu_by_token=thickness_mu_by_token,
            thickness_kappa_by_token=thickness_kappa_by_token,
            eos_step_idx=3,
            eos_logit_base=1.0,
            eos_logit_thickness_coef=10.0,
        )
        rta_targets = torch.zeros((1, 4, 3), dtype=torch.float32)

        # when
        output = model.decode(
            rta_targets=rta_targets,
            greedy=True,
            max_steps=4,
            num_samples=1,
        )

        # then
        eos_step = 3
        self.assertEqual(int(output.materials[0, 0, eos_step]), end_of_structure_idx)
        self.assertEqual(float(output.thicknesses[0, 0, 2]), 0.0)
        self.assertGreater(float(output.thicknesses_state[0, 0, 2]), 0.0)

        prefix_materials = torch.cat(
            [
                torch.tensor(
                    [[start_of_structure_token_idx]],
                    dtype=torch.long,
                    device=rta_targets.device,
                ),
                output.materials[0, 0, :eos_step].unsqueeze(0),
            ],
            dim=1,
        )
        prefix_thicknesses_state = torch.cat(
            [
                torch.zeros((1, 1), dtype=torch.float32, device=rta_targets.device),
                output.thicknesses_state[0, 0, :eos_step].unsqueeze(0),
            ],
            dim=1,
        )
        action_mask = model._build_action_mask(
            step_idx=eos_step,
            batch_size=1,
            device=rta_targets.device,
            min_eos_step=3,
        )
        state_step_output = model.forward(
            rta_targets=rta_targets,
            current_materials=prefix_materials,
            current_thicknesses=prefix_thicknesses_state,
            action_mask=action_mask,
        )
        state_logits = state_step_output.material_logits[:, -1, :]
        state_log_probs = torch_functional.log_softmax(state_logits, dim=-1)
        expected_log_prob = state_log_probs[0, end_of_structure_idx]
        self.assertTrue(
            torch.allclose(
                output.log_prob_mat[0, 0, eos_step], expected_log_prob, atol=1e-6
            )
        )

        prefix_thicknesses_physical = torch.cat(
            [
                torch.zeros((1, 1), dtype=torch.float32, device=rta_targets.device),
                output.thicknesses[0, 0, :eos_step].unsqueeze(0),
            ],
            dim=1,
        )
        physical_step_output = model.forward(
            rta_targets=rta_targets,
            current_materials=prefix_materials,
            current_thicknesses=prefix_thicknesses_physical,
            action_mask=action_mask,
        )
        physical_logits = physical_step_output.material_logits[:, -1, :]
        physical_log_probs = torch_functional.log_softmax(physical_logits, dim=-1)
        physical_log_prob = physical_log_probs[0, end_of_structure_idx]
        self.assertNotAlmostEqual(
            float(physical_log_prob),
            float(output.log_prob_mat[0, 0, eos_step]),
            places=5,
        )

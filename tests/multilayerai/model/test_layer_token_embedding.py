import copy
import math
import unittest

import torch

from multilayerai.model.layers.layer_token_embedding import (
    LayerRole,
    LayerTokenEmbedding,
)
from multilayerai.model.transformer.transformer_inverse_designer import (
    TransformerInverseDesigner,
)


def make_embedding(count: int, activation: str = "gelu") -> LayerTokenEmbedding:
    return LayerTokenEmbedding(
        num_tokens=7,
        embedding_size=2,
        num_thickness_frequencies=count,
        activation=activation,
        padding_idx=6,
        start_of_structure_idx=2,
        end_of_structure_idx=4,
        air_material_idx=1,
    )


class TestLayerTokenEmbedding(unittest.TestCase):

    def test_embeddings_start_small_and_material_scales_start_near_one(self) -> None:
        # given / when
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(37)
            embedding = LayerTokenEmbedding(
                num_tokens=64,
                embedding_size=128,
                num_thickness_frequencies=8,
                activation="gelu",
                padding_idx=61,
                start_of_structure_idx=62,
                end_of_structure_idx=63,
                air_material_idx=0,
            )

        # then
        for table, center in (
            (embedding.material_embeddings, 0.0),
            (embedding.role_embeddings, 0.0),
            (embedding.material_scales, 1.0),
        ):
            weights = table.weight.detach()
            self.assertAlmostEqual(weights.mean().item(), center, delta=0.005)
            self.assertAlmostEqual(weights.std().item(), 0.02, delta=0.005)
        self.assertNotIn("frequency_exponents", embedding.state_dict())

    def test_float64_thickness_projects_to_the_model_dtype_with_consistent_gradients(
        self,
    ) -> None:
        # given
        embedding = make_embedding(3, "tanh")
        reference = copy.deepcopy(embedding).double()
        materials = torch.tensor([[2, 1, 0, 3]])
        thickness = torch.tensor(
            [[0.0, 0.0, 0.137, 0.459]], dtype=torch.float64, requires_grad=True
        )

        # when
        result = embedding(materials, thickness)
        expected = reference(materials, thickness)
        (gradient,) = torch.autograd.grad(result.sum(), thickness)
        (expected_gradient,) = torch.autograd.grad(expected.sum(), thickness)

        # then
        torch.testing.assert_close(result, expected.float())
        torch.testing.assert_close(gradient, expected_gradient, rtol=1e-5, atol=1e-7)

    def test_fourier_features_and_derivatives_match_the_scalar_formula(self) -> None:
        # given
        values = (0.0, 0.125, 0.372, 0.5, 1.0)
        for count in (1, 3, 8):
            with self.subTest(count=count):
                embedding = make_embedding(count)
                thickness = torch.tensor(
                    values, dtype=torch.float64, requires_grad=True
                )
                expected_features = []
                expected_derivatives = []
                for value in values:
                    row = [value]
                    derivative = 1.0
                    for exponent in range(count):
                        angular_frequency = math.tau * 2**exponent
                        phase = angular_frequency * value
                        row.extend((math.sin(phase), math.cos(phase)))
                        derivative += angular_frequency * (
                            math.cos(phase) - math.sin(phase)
                        )
                    expected_features.append(row)
                    expected_derivatives.append(derivative)

                # when
                features = embedding.fourier_features(thickness)
                (gradient,) = torch.autograd.grad(features.sum(), thickness)

                # then
                torch.testing.assert_close(
                    features, torch.tensor(expected_features, dtype=torch.float64)
                )
                torch.testing.assert_close(
                    gradient, torch.tensor(expected_derivatives, dtype=torch.float64)
                )
                torch.testing.assert_close(
                    features[0, 1:], features[-1, 1:], atol=0, rtol=0
                )
                self.assertEqual(features[-1, 0] - features[0, 0], 1.0)

    def test_reduced_precision_inputs_keep_float32_fourier_phases(self) -> None:
        # given
        embedding = make_embedding(8).bfloat16()
        thickness = torch.tensor([[0.123]], dtype=torch.bfloat16)
        expected = embedding.fourier_features(thickness.double())

        # when
        features = embedding.fourier_features(thickness)

        # then
        torch.testing.assert_close(features, expected.float(), atol=1e-6, rtol=1e-6)

    def test_each_activation_projects_concatenated_material_role_and_scaled_fourier_features(
        self,
    ) -> None:
        # given
        materials = torch.tensor([[2, 1, 0, 3, 1, 4, 6]])
        roles = torch.tensor(
            [
                [
                    LayerRole.SPECIAL,
                    LayerRole.INCIDENT,
                    LayerRole.LAYER,
                    LayerRole.LAYER,
                    LayerRole.SUBSTRATE,
                    LayerRole.SPECIAL,
                    LayerRole.SPECIAL,
                ]
            ]
        )
        material_values = torch.arange(14, dtype=torch.float64).reshape(7, 2) / 10
        role_values = torch.arange(8, dtype=torch.float64).reshape(4, 2) / 5
        scale_values = torch.arange(1, 22, dtype=torch.float64).reshape(7, 3) / 5
        weights = torch.tensor(
            [
                [0.4, -0.3, 0.7, 0.15, 0.1, -0.45, 0.2],
                [-0.2, 0.6, 0.35, -0.3, -0.25, 0.1, 0.6],
            ],
            dtype=torch.float64,
        )
        bias = torch.tensor([0.55, -0.25], dtype=torch.float64)
        film_features = torch.tensor(
            [0.375, math.sqrt(0.5), -math.sqrt(0.5)], dtype=torch.float64
        )
        for name, activation in (
            ("gelu", torch.nn.functional.gelu),
            ("relu", torch.relu),
            ("sigmoid", torch.sigmoid),
            ("tanh", torch.tanh),
        ):
            with self.subTest(activation=name):
                embedding = make_embedding(1, name).double()
                thickness = torch.tensor(
                    [[math.nan, math.inf, 0.375, 0.375, -math.inf, 0.0, math.nan]],
                    dtype=torch.float64,
                    requires_grad=True,
                )
                with torch.no_grad():
                    embedding.material_embeddings.weight.copy_(material_values)
                    embedding.role_embeddings.weight.copy_(role_values)
                    embedding.material_scales.weight.copy_(scale_values)
                    embedding.token_projection[0].W.copy_(weights.T)
                    embedding.token_projection[0].b.copy_(bias)

                reference_scales = scale_values.clone().requires_grad_()
                expected_thickness = torch.zeros(1, 7, 3, dtype=torch.float64)
                expected_thickness[0, 2:4] = reference_scales[[0, 3]] * film_features
                expected_components = torch.cat(
                    (
                        material_values[materials],
                        role_values[roles],
                        expected_thickness,
                    ),
                    dim=-1,
                )
                expected = activation(
                    torch.nn.functional.linear(expected_components, weights, bias)
                )
                (expected_scale_gradient,) = torch.autograd.grad(
                    expected.sum(), reference_scales
                )

                # when
                actual = embedding(materials, thickness)
                actual.sum().backward()

                # then
                torch.testing.assert_close(embedding.layer_roles(materials), roles)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(
                    embedding.material_scales.weight.grad, expected_scale_gradient
                )
                torch.testing.assert_close(
                    thickness.grad[roles != LayerRole.LAYER],
                    torch.zeros(5, dtype=torch.float64),
                )
                for parameter in embedding.parameters():
                    self.assertTrue(parameter.grad.isfinite().all())


class TestInverseLayerPrefixes(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = dict(
            num_tokens=7,
            embedding_size=8,
            padding_token_idx=6,
            start_of_structure_token_idx=2,
            end_of_structure_idx=4,
            air_material_idx=1,
            decoder_num_heads=2,
            decoder_ff_hidden_dim=12,
            num_decoder_blocks=1,
            num_wavelengths=3,
            rta_mean=torch.zeros(3),
            rta_std=torch.ones(3),
            t_min_um=0.125,
            t_max_um=0.625,
            num_thickness_frequencies=3,
        )

    def test_all_decoder_predictions_agree_with_each_prefix_of_a_teacher_forced_batch(
        self,
    ) -> None:
        # given
        torch.manual_seed(23)
        materials = torch.tensor([[2, 1, 0, 3, 4, 6], [2, 1, 0, 3, 1, 4]])
        thickness = torch.tensor([[0, 0, 0.23, 0.41, 0, 0], [0, 0, 0.23, 0.41, 0.3, 0]])
        spectra = torch.rand(1, 3, 3).expand(2, -1, -1)
        for mode in ("rope", "learned_absolute", "sinusoidal"):
            with self.subTest(mode=mode), torch.no_grad():
                model = TransformerInverseDesigner(
                    **self.settings, position_embedding_type=mode
                ).eval()

                # when
                full = model(spectra, materials, thickness)
                for length in range(1, materials.size(1) + 1):
                    prefix = model(
                        spectra, materials[:, :length], thickness[:, :length]
                    )

                    # then
                    for field in (
                        "material_logits",
                        "thickness_mu",
                        "thickness_kappa",
                        "value",
                    ):
                        torch.testing.assert_close(
                            getattr(prefix, field), getattr(full, field)[:, :length]
                        )
                torch.testing.assert_close(
                    full.material_logits[0, :4], full.material_logits[1, :4]
                )

    def test_configured_token_ids_determine_roles_on_the_input_device(self) -> None:
        # given
        model = TransformerInverseDesigner(**self.settings)
        materials = torch.tensor([[2, 1, 1, 4, 6], [2, 3, 0, 1, 4]])
        special, incident, layer, substrate = (
            LayerRole.SPECIAL,
            LayerRole.INCIDENT,
            LayerRole.LAYER,
            LayerRole.SUBSTRATE,
        )
        expected = torch.tensor(
            [
                [special, incident, substrate, special, special],
                [special, layer, layer, substrate, special],
            ]
        )

        # when
        with torch.device("meta"):
            roles = model.layer_embedding.layer_roles(materials)

        # then
        self.assertEqual(len({special, incident, layer, substrate}), 4)
        torch.testing.assert_close(roles, expected)

    def test_invalid_or_collapsed_physical_ranges_are_rejected(self) -> None:
        # given
        for lower, upper in (
            (0.5, 0.5),
            (0.6, 0.5),
            (math.nan, 0.5),
            (0.1, math.inf),
            (0.5, 0.5 + 1e-10),
        ):
            # when / then
            with (
                self.subTest(lower=lower, upper=upper),
                self.assertRaisesRegex(ValueError, "thickness bounds"),
            ):
                TransformerInverseDesigner(
                    **dict(self.settings, t_min_um=lower, t_max_um=upper)
                )

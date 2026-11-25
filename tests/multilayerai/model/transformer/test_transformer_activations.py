import unittest

import torch

from multilayerai.activation import get_activation_instance
from multilayerai.model.transformer.transformer_inverse_designer import (
    TransformerInverseDesigner,
)
from multilayerai.model.transformer.transformer_rta_predictor import (
    TransformerRTAPredictor,
)


class TestTransformerActivations(unittest.TestCase):
    def test_gelu_matches_the_gaussian_cdf_on_positive_and_negative_inputs(
        self,
    ) -> None:
        # given
        inputs = torch.tensor([-2, -1, 0, 1, 2], dtype=torch.float64)
        expected = torch.tensor(
            [
                -0.04550026389636,
                -0.15865525393146,
                0,
                0.84134474606854,
                1.95449973610364,
            ],
            dtype=torch.float64,
        )

        # when
        actual = get_activation_instance("gelu")(inputs)

        # then
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

    def test_explicit_activations_remain_selectable_and_sine_is_rejected(self) -> None:
        # given
        inputs = torch.tensor([-1.0, 0.0, 1.0])
        expected = {
            "relu": inputs.relu(),
            "sigmoid": inputs.sigmoid(),
            "tanh": inputs.tanh(),
        }

        # when / then
        for name, values in expected.items():
            with self.subTest(activation=name):
                torch.testing.assert_close(
                    get_activation_instance(name, in_features=3)(inputs), values
                )
        with self.assertRaises(ValueError) as error:
            get_activation_instance("sine")
        self.assertEqual(
            str(error.exception),
            "Unknown activation function: sine, available activations are: gelu, relu, sigmoid, tanh",
        )

    def test_both_models_use_gelu_in_feed_forward_blocks_and_heads_by_default(
        self,
    ) -> None:
        # given
        shared = dict(
            num_tokens=6,
            embedding_size=4,
            padding_token_idx=3,
            num_wavelengths=2,
            is_fan=False,
            fan_p_ratio=None,
        )

        # when
        inverse = TransformerInverseDesigner(
            **shared,
            start_of_structure_token_idx=4,
            end_of_structure_idx=5,
            air_material_idx=0,
            decoder_num_heads=1,
            decoder_ff_hidden_dim=8,
            num_decoder_blocks=1,
            num_encoder_blocks=1,
            encoder_num_heads=1,
            encoder_ff_hidden_dim=8,
            rta_mean=torch.zeros(3),
            rta_std=torch.ones(3),
            thickness_mean=0.0,
            thickness_std=1.0,
            t_min_um=0.01,
            t_max_um=0.5,
        )
        forward = TransformerRTAPredictor(
            **shared,
            num_heads=1,
            ff_hidden_dim=8,
            num_encoder_blocks=1,
        )

        # then
        for activation in (
            inverse.rta_encoder_blocks[0].feed_forward.activation,
            inverse.decoder_blocks[0]._feed_forward.activation,
            inverse.material_output_head[1],
            inverse.thickness_output_head[1],
            inverse.value_head[1],
            forward.encoder_blocks[0].feed_forward.activation,
            forward.output_head[1],
        ):
            self.assertIsInstance(activation, torch.nn.GELU)

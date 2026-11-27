import math
import unittest
from unittest.mock import patch

import torch

from multilayerai.model.layers.positional_encoding import (
    build_absolute_position_encoding,
)
from multilayerai.model.transformer.transformer_inverse_designer import (
    TransformerInverseDesigner,
)
from multilayerai.model.transformer.transformer_rta_predictor import (
    TransformerRTAPredictor,
)


class TestAbsolutePositionEncoding(unittest.TestCase):
    def test_parallel_learned_tables_match_independent_models_at_each_depth_with_a_shared_padding_mask(
        self,
    ) -> None:
        # given
        depths = [0, 1, 2]
        settings = dict(
            num_tokens=6,
            embedding_size=6,
            padding_token_idx=0,
            num_heads=2,
            ff_hidden_dim=8,
            num_wavelengths=4,
            position_embedding_type="learned_absolute",
        )
        parallel = TransformerRTAPredictor(**settings, num_encoder_blocks=depths)
        generator = torch.Generator().manual_seed(542)
        with torch.no_grad():
            for parameter in parallel.parameters():
                parameter.normal_(std=0.4, generator=generator)
        materials = torch.tensor([[1, 3, 2, 0], [1, 4, 5, 2]])
        thicknesses = torch.tensor([[0.05, 0.21, 0.05, 0.0], [0.05, 0.24, 0.32, 0.05]])
        shared_mask = parallel._create_padding_mask(materials)[:, 0]

        # when
        ordinary = parallel(materials, thicknesses)
        with patch.object(parallel, "_create_padding_mask", return_value=shared_mask):
            shared = parallel(materials, thicknesses)
        global_mask = torch.zeros(4, 4)
        global_mask[:, 1] = -torch.inf
        with patch.object(parallel, "_create_padding_mask", return_value=global_mask):
            shared_across_batches = parallel(materials, thicknesses)
        with patch.object(
            parallel,
            "_create_padding_mask",
            return_value=global_mask.expand(2, 3, 2, 4, 4),
        ):
            expanded = parallel(materials, thicknesses)

        # then
        torch.testing.assert_close(shared, ordinary)
        torch.testing.assert_close(shared_across_batches, expanded)
        self.assertEqual(parallel.positional_embedder.weight.shape, (3, 32, 6))
        lookups = parallel.positional_embedder(torch.tensor([[[3], [1], [2]]]))
        torch.testing.assert_close(
            lookups[0, :, 0], parallel.positional_embedder.weight[[0, 1, 2], [3, 1, 2]]
        )
        for instance, depth in enumerate(depths):
            single = TransformerRTAPredictor(**settings, num_encoder_blocks=depth)
            with torch.no_grad():
                for name, parameter in single.named_parameters():
                    row = instance
                    if name.startswith("encoder_blocks."):
                        block = int(name.split(".")[1])
                        row = [
                            i for i, count in enumerate(depths) if count > block
                        ].index(instance)
                    parameter.copy_(parallel.get_parameter(name)[row])
            torch.testing.assert_close(
                ordinary[:, instance], single(materials, thicknesses)
            )

    def test_sinusoidal_phase_uses_base_10000_and_preserves_input_precision(
        self,
    ) -> None:
        # given
        previous_dtype = torch.get_default_dtype()
        self.addCleanup(torch.set_default_dtype, previous_dtype)
        torch.set_default_dtype(torch.float64)
        table = build_absolute_position_encoding("sinusoidal", 512, 4)
        value = torch.zeros(1, 512, 4, dtype=torch.bfloat16)
        expected = torch.tensor(
            [math.sin(511), math.cos(511), math.sin(5.11), math.cos(5.11)],
            dtype=torch.float32,
        )

        # when
        encoded = table(value)

        # then
        torch.testing.assert_close(table.weight[-1], expected, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(encoded[0, -1], expected.bfloat16())

    def test_sinusoidal_predictor_inputs_match_the_formula_for_single_and_parallel_models(
        self,
    ) -> None:
        # given
        materials = torch.tensor([[1, 3, 4, 2], [2, 4, 1, 3]])
        thicknesses = torch.tensor([[0.1, 0.3, 0.4, 0.2], [0.2, 0.4, 0.1, 0.3]])
        width = 5
        sinusoid = torch.tensor(
            [
                [
                    (math.sin if c % 2 == 0 else math.cos)(
                        p / 10000 ** (2 * (c // 2) / width)
                    )
                    for c in range(width)
                ]
                for p in range(4)
            ]
        )
        for depth in (1, [1, 1, 2]):
            with self.subTest(depth=depth):
                model = TransformerRTAPredictor(
                    6,
                    width,
                    0,
                    1,
                    7,
                    depth,
                    3,
                    max_seq_len=7,
                    position_embedding_type="sinusoidal",
                )
                captured = []
                model.encoder_blocks[0].register_forward_pre_hook(
                    lambda _, args: captured.append(args[0].detach().clone())
                )
                tokens, lengths = materials, thicknesses
                if isinstance(depth, list):
                    tokens = tokens[:, None].expand(-1, len(depth), -1)
                    lengths = lengths[:, None].expand_as(tokens)
                expected = (
                    model.material_embedder(tokens)
                    + model.thickness_embedder(lengths.unsqueeze(-1))
                    + sinusoid
                )

                # when
                model(materials, thicknesses)

                # then
                torch.testing.assert_close(captured[0], expected)
                self.assertEqual(
                    tuple(model.positional_embedder.weight.shape), (7, width)
                )
                self.assertFalse(model.positional_embedder.weight.requires_grad)
                self.assertEqual(model.position_embedding_type, "sinusoidal")
                self.assertFalse(
                    any(
                        block.self_attention.mha.use_rotary_embeddings
                        for block in model.encoder_blocks
                    )
                )

    def test_learned_inverse_tables_condition_each_sequence_and_receive_separate_gradients(
        self,
    ) -> None:
        # given
        model = TransformerInverseDesigner(
            7,
            6,
            0,
            1,
            2,
            3,
            2,
            12,
            1,
            5,
            torch.zeros(3),
            torch.ones(3),
            0.2,
            0.1,
            0.01,
            0.5,
            max_seq_len=4,
            num_encoder_blocks=1,
            encoder_num_heads=2,
            encoder_ff_hidden_dim=12,
            position_embedding_type="learned_absolute",
        )
        spectrum = torch.arange(15, dtype=torch.float32).reshape(1, 5, 3) / 15
        materials = torch.tensor([[1, 3, 4]])
        thicknesses = torch.tensor([[0.2, 0.1, 0.4]])
        wavelengths = model.rta_positional_encoder.weight
        layers = model.positional_encoder.weight
        with torch.no_grad():
            wavelengths.copy_(torch.arange(15).reshape(5, 3) / 31)
            layers.copy_(torch.arange(24).reshape(4, 6) / 19)
        spectral_inputs, decoder_inputs = [], []
        model.rta_encoder.register_forward_pre_hook(
            lambda _, args: spectral_inputs.append(args[0])
        )
        model.decoder_blocks[0].register_forward_pre_hook(
            lambda _, args: decoder_inputs.append(args[0])
        )
        expected_spectrum = (spectrum - model.rta_mean) / (
            model.rta_std + model.normalization_epsilon
        ) + wavelengths
        normalized_thicknesses = (thicknesses - model.thickness_mean) / (
            model.thickness_std + model.normalization_epsilon
        )
        expected_layers = (
            model.material_embeddings(materials)
            + layers[:3]
            + model.thickness_encoder(normalized_thicknesses.unsqueeze(-1))
        )

        # when
        output = model(spectrum, materials, thicknesses)
        spectral_gradient, layer_gradient = torch.autograd.grad(
            output.value.sum(), (wavelengths, layers)
        )

        # then
        torch.testing.assert_close(spectral_inputs[0], expected_spectrum)
        self.assertEqual(model.position_embedding_type, "learned_absolute")
        torch.testing.assert_close(decoder_inputs[0], expected_layers)
        self.assertTrue((spectral_gradient.abs().sum(-1) > 0).all())
        self.assertTrue((layer_gradient[:3].abs().sum(-1) > 0).all())
        torch.testing.assert_close(layer_gradient[3], torch.zeros(6))
        attentions = (
            model.rta_encoder_blocks[0].self_attention,
            model.decoder_blocks[0]._causal_self_attention,
            model.decoder_blocks[0]._cross_attention,
        )
        self.assertFalse(any(block.mha.use_rotary_embeddings for block in attentions))

    def test_absolute_tables_accept_exact_capacity_and_reject_overflow(self) -> None:
        # given
        for mode in ("sinusoidal", "learned_absolute"):
            with self.subTest(mode=mode):
                table = build_absolute_position_encoding(mode, 1, 4)
                value = torch.ones(2, 1, 4, dtype=torch.float64)

                # when / then
                torch.testing.assert_close(table(value), value + table.weight.double())
                with self.assertRaisesRegex(
                    ValueError, "Sequence length 2 exceeds positional capacity 1"
                ):
                    table(value.expand(-1, 2, -1))

    def test_direct_model_construction_rejects_an_unknown_position_type(self) -> None:
        # given / when / then
        with self.assertRaisesRegex(ValueError, "position_embedding_type"):
            TransformerRTAPredictor(
                5, 4, 0, 2, 6, 0, 3, position_embedding_type="unknown"
            )

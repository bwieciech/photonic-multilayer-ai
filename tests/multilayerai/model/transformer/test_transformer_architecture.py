import unittest
import math

import torch
import numpy as np

from multilayerai.model.layers import LayerNorm
from multilayerai.model.transformer.blocks.feed_forward import FeedForward, SwiGLU
from multilayerai.model.transformer.transformer_inverse_designer import (
    TransformerInverseDesigner,
)
from multilayerai.model.transformer.transformer_rta_predictor import (
    TransformerRTAPredictor,
)


class TestPredictorArchitecture(unittest.TestCase):

    def test_parallel_predictors_reproduce_each_independent_fanformer(self) -> None:
        # given
        settings = dict(
            num_tokens=5,
            embedding_size=6,
            padding_token_idx=4,
            num_heads=2,
            ff_hidden_dim=8,
            num_wavelengths=3,
            is_fanformer=True,
            fan_p_ratio=0.375,
            transformer_norm_style="pre",
        )
        depths = [1, 2]
        parallel = TransformerRTAPredictor(**settings, num_encoder_blocks=depths)
        materials = torch.tensor([[1, 2, 4], [2, 0, 3]])
        thicknesses = torch.tensor([[0.2, 0.1, 0], [0.05, 0.3, 0.1]])

        # when
        with torch.no_grad():
            output = parallel(materials, thicknesses)

        # then
        for index, depth in enumerate(depths):
            single = TransformerRTAPredictor(**settings, num_encoder_blocks=depth)
            for model in (single, parallel):
                self.assertEqual(model.embedding_size, 6)
                self.assertEqual(model.transformer_norm_style, "pre")
                block = model.encoder_blocks[0].feed_forward
                self.assertEqual(block.transformer_norm_style, "pre")
                self.assertIsInstance(block.layer_norm, LayerNorm)
                self.assertIsInstance(block.activation, SwiGLU)
                attention = model.encoder_blocks[0].self_attention
                self.assertEqual(attention.fourier_features.phase.out_features, 2)
            self.assertIsNone(single.instance_groups)
            self.assertEqual(tuple(single.thickness_embedder.W.shape), (1, 6))
            state = single.state_dict()
            parallel_state = parallel.state_dict()
            for key, parameter in state.items():
                if key == "num_encoder_blocks":
                    continue
                active = [0, 1]
                if key.startswith("encoder_blocks."):
                    block_index = int(key.split(".")[1])
                    active = [
                        i for i, blocks in enumerate(depths) if blocks > block_index
                    ]
                value = parallel_state[key]
                self.assertEqual(value.shape, (len(active), *parameter.shape), key)
                state[key] = value[active.index(index)]
            single.load_state_dict(state)
            with torch.no_grad():
                torch.testing.assert_close(
                    output[:, index], single(materials, thicknesses)
                )

    def test_cached_head_outputs_are_available_before_the_first_forward_and_reset_per_batch(
        self,
    ) -> None:
        # given
        model = TransformerRTAPredictor(
            num_tokens=4,
            embedding_size=4,
            padding_token_idx=3,
            num_heads=1,
            ff_hidden_dim=6,
            num_encoder_blocks=0,
            num_wavelengths=2,
            is_fanformer=False,
            cache=True,
        )
        self.assertIs(model.cache, True)
        head_input = torch.ones(1, 4)

        # when
        raw = model.output_head(head_input)
        initial_cache = model.cached_values
        prediction = model(torch.tensor([[1, 2]]), torch.tensor([[0.1, 0.2]]))

        # then
        torch.testing.assert_close(initial_cache["outputs"]["output_head"], raw)
        self.assertIsNot(initial_cache, model.cached_values)
        self.assertEqual(prediction.shape, (1, 2, 3))

    def test_default_predictor_reproduces_standard_transformer_predictions(
        self,
    ) -> None:
        # given
        settings = dict(
            num_tokens=4,
            embedding_size=4,
            padding_token_idx=3,
            num_heads=2,
            ff_hidden_dim=6,
            num_encoder_blocks=1,
            num_wavelengths=2,
        )
        baseline = TransformerRTAPredictor(**settings, is_fanformer=False)
        materials = torch.tensor([[1, 0, 3]])
        thicknesses = torch.tensor([[0.1, 0.3, 0.0]])

        # when
        default = TransformerRTAPredictor(**settings)
        default.load_state_dict(baseline.state_dict())

        # then
        self.assertEqual(default.transformer_norm_style, "post")
        torch.testing.assert_close(
            default(materials, thicknesses), baseline(materials, thicknesses)
        )

    def test_invalid_norm_style_names_the_two_supported_styles(self) -> None:
        # given / when
        with self.assertRaises(ValueError) as error:
            TransformerRTAPredictor(
                num_tokens=4,
                embedding_size=4,
                padding_token_idx=3,
                num_heads=1,
                ff_hidden_dim=6,
                num_encoder_blocks=1,
                num_wavelengths=2,
                is_fanformer=False,
                transformer_norm_style="sideways",
            )
        # then
        self.assertEqual(
            str(error.exception), "transformer_norm_style must be 'post' or 'pre'."
        )


class TestFeedForwardArchitecture(unittest.TestCase):

    def test_parallel_feed_forward_matches_independent_transformer_and_fanformer_blocks(
        self,
    ) -> None:
        # given
        inputs = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4) / 7
        for is_fanformer in (False, True):
            with self.subTest(is_fanformer=is_fanformer):
                settings = dict(
                    input_embedding_size=4,
                    output_embedding_size=4,
                    ff_hidden_dim=8,
                    activation="tanh",
                    is_fanformer=is_fanformer,
                    use_layer_norm=True,
                )
                parallel = FeedForward(**settings, n_instances=2)
                single = FeedForward(**settings)
                self.assertEqual(
                    single.transformer_norm_style, "pre" if is_fanformer else "post"
                )

                # when
                with torch.no_grad():
                    output = parallel(inputs)

                # then
                for i in range(2):
                    state = single.state_dict()
                    for name, value in parallel.state_dict().items():
                        self.assertEqual(value.shape, (2, *state[name].shape), name)
                        state[name] = value[i]
                    single.load_state_dict(state)
                    with torch.no_grad():
                        torch.testing.assert_close(output[:, i], single(inputs[:, i]))


class TestInverseArchitecture(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = dict(
            num_tokens=7,
            embedding_size=6,
            padding_token_idx=4,
            start_of_structure_token_idx=5,
            end_of_structure_idx=6,
            air_material_idx=3,
            decoder_num_heads=2,
            decoder_ff_hidden_dim=16,
            num_decoder_blocks=2,
            num_wavelengths=4,
            num_encoder_blocks=1,
            encoder_num_heads=3,
            encoder_ff_hidden_dim=8,
            is_fanformer=True,
            fan_p_ratio=0.375,
            rta_mean=torch.zeros(3, dtype=torch.float64),
            rta_std=torch.ones(3, dtype=torch.float64),
            thickness_mean=0,
            thickness_std=1,
            t_min_um=np.float64(0.02),
            t_max_um=np.float64(0.48),
        )

    def test_fourier_width_depends_on_embedding_size_in_every_attention_block(
        self,
    ) -> None:
        # given / when
        model = TransformerInverseDesigner(**self.settings)

        # then
        self.assertEqual(model.transformer_norm_style, "pre")
        self.assertEqual(model.max_seq_len, 32)
        self.assertEqual(
            tuple(model.thickness_encoder.W.shape), (1, self.settings["embedding_size"])
        )
        for name in (
            "embedding_size",
            "decoder_num_heads",
            "decoder_ff_hidden_dim",
            "padding_token_idx",
            "start_of_structure_token_idx",
            "end_of_structure_idx",
            "air_material_idx",
        ):
            self.assertEqual(getattr(model, name), self.settings[name])
        self.assertEqual(len(model.decoder_blocks), 2)
        encoder = model.rta_encoder_blocks[0]
        attention_blocks = [encoder.self_attention]
        for decoder in model.decoder_blocks:
            attention_blocks.extend(
                [decoder._causal_self_attention, decoder._cross_attention]
            )
        for attention in attention_blocks:
            self.assertIsInstance(attention.layer_norm, LayerNorm)
            self.assertEqual(attention.transformer_norm_style, "pre")
            self.assertEqual(attention.fourier_features.phase.out_features, 2)
            self.assertEqual(attention.fourier_features.nonperiodic.out_features, 2)
        for feed_forward in [
            encoder.feed_forward,
            *(block._feed_forward for block in model.decoder_blocks),
        ]:
            self.assertIsInstance(feed_forward.activation, SwiGLU)
            self.assertEqual(feed_forward.transformer_norm_style, "pre")
        for name in (
            "rta_mean",
            "rta_std",
            "thickness_mean",
            "thickness_std",
            "t_min_um",
            "t_max_um",
        ):
            self.assertEqual(model.state_dict()[name].dtype, torch.float32)

    def test_material_predictions_depend_on_the_target_spectrum(self) -> None:
        # given
        torch.manual_seed(197)
        model = TransformerInverseDesigner(**self.settings)
        spectra = torch.tensor([[[0.2, 0.7, 0.1]] * 4], requires_grad=True)
        materials = torch.tensor([[5, 3, 0]])
        thicknesses = torch.tensor([[0.0, 0.0, 0.25]])

        # when
        logits = model(spectra, materials, thicknesses).material_logits
        (gradient,) = torch.autograd.grad(logits[0, -1, 1], spectra, allow_unused=True)

        # then
        self.assertIsNotNone(gradient)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.abs().sum().item(), 0.0)

    def test_default_inverse_designer_loads_standard_transformer_weights(self) -> None:
        # given
        settings = dict(self.settings)
        del settings["is_fanformer"]
        del settings["fan_p_ratio"]
        baseline = TransformerInverseDesigner(**settings, is_fanformer=False)

        # when
        default = TransformerInverseDesigner(**settings)
        default.load_state_dict(baseline.state_dict())

        # then
        self.assertEqual(default.transformer_norm_style, "post")
        spectra = torch.zeros(1, 4, 3)
        prefix = torch.tensor([[5, 3]])
        thicknesses = torch.zeros(1, 2)
        torch.testing.assert_close(
            default(spectra, prefix, thicknesses).material_logits,
            baseline(spectra, prefix, thicknesses).material_logits,
        )

    def test_beta_head_honors_its_probability_and_concentration_limits(self) -> None:
        # given
        model = TransformerInverseDesigner(**self.settings)
        raw = torch.tensor([[-1e5, -1e5], [1e5, 1e5]], dtype=torch.float64)

        # when
        mean, concentration = model._map_thickness_head_outputs(raw)

        # then
        torch.testing.assert_close(
            mean,
            torch.tensor([1e-6, 1 - 1e-6], dtype=torch.float64),
            rtol=0,
            atol=1e-15,
        )
        torch.testing.assert_close(
            concentration,
            torch.tensor([1e-3, math.exp(10)], dtype=torch.float64),
            rtol=1e-14,
            atol=1e-15,
        )
        self.assertEqual(model.normalization_epsilon, 1e-8)
        self.assertEqual(model.normalized_thickness_epsilon, 1e-6)

    def test_inverse_designer_rejects_a_ratio_too_small_for_its_embedding(self) -> None:
        # given
        settings = dict(self.settings, fan_p_ratio=0.125)

        # when / then
        with self.assertRaisesRegex(ValueError, "at least one periodic feature"):
            TransformerInverseDesigner(**settings)

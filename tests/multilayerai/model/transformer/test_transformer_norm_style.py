import unittest

import torch

from multilayerai.configuration.transformer_inverse_designer_training_configuration import (
    TransformerInverseDesignerTrainingConfiguration,
)
from multilayerai.configuration.transformer_rta_predictor_training_configuration import (
    TransformerRTAPredictorTrainingConfiguration,
)
from multilayerai.model.transformer.blocks.attention import (
    CausalSelfAttention,
    CrossAttention,
    GlobalSelfAttention,
)
from multilayerai.model.transformer.blocks.decoder import DecoderBlock
from multilayerai.model.transformer.blocks.encoder import EncoderBlock
from multilayerai.model.transformer.blocks.feed_forward import FeedForward
from multilayerai.model.transformer.transformer_inverse_designer import (
    TransformerInverseDesigner,
)
from multilayerai.model.transformer.transformer_rta_predictor import (
    TransformerRTAPredictor,
)


class ZeroMHA(torch.nn.Module):
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return torch.zeros_like(query)


class TestTransformerNormStyleAttention(unittest.TestCase):
    def test_cross_attention_pre_norm_and_post_norm_behave_as_expected(self) -> None:
        # given
        torch.manual_seed(0)
        batch_size = 2
        seq_len = 3
        context_len = 5
        embedding_size = 4
        num_heads = 2
        x = torch.randn(batch_size, seq_len, embedding_size)
        context = torch.randn(batch_size, context_len, embedding_size)
        attn_mask = torch.zeros(batch_size, num_heads, seq_len, context_len)

        # when / then
        for use_layer_norm in [True, False]:
            for transformer_norm_style in ["post", "pre"]:
                with self.subTest(
                    use_layer_norm=use_layer_norm,
                    transformer_norm_style=transformer_norm_style,
                ):
                    attention = CrossAttention(
                        embedding_size=embedding_size,
                        num_heads=num_heads,
                        use_layer_norm=use_layer_norm,
                        transformer_norm_style=transformer_norm_style,
                    )
                    attention.mha = ZeroMHA()
                    output = attention(x=x, context=context, attn_mask=attn_mask)
                    expected = (
                        x
                        if transformer_norm_style == "pre"
                        else attention.layer_norm(x)
                    )
                    self.assertTrue(torch.allclose(output, expected))

    def test_global_self_attention_pre_norm_and_post_norm_behave_as_expected(
        self,
    ) -> None:
        # given
        torch.manual_seed(0)
        batch_size = 2
        seq_len = 3
        embedding_size = 4
        num_heads = 2
        x = torch.randn(batch_size, seq_len, embedding_size)
        attn_mask = torch.zeros(batch_size, num_heads, seq_len, seq_len)

        # when / then
        for use_layer_norm in [True, False]:
            for transformer_norm_style in ["post", "pre"]:
                with self.subTest(
                    use_layer_norm=use_layer_norm,
                    transformer_norm_style=transformer_norm_style,
                ):
                    attention = GlobalSelfAttention(
                        embedding_size=embedding_size,
                        num_heads=num_heads,
                        use_layer_norm=use_layer_norm,
                        transformer_norm_style=transformer_norm_style,
                    )
                    attention.mha = ZeroMHA()
                    output = attention(x=x, attn_mask=attn_mask)
                    expected = (
                        x
                        if transformer_norm_style == "pre"
                        else attention.layer_norm(x)
                    )
                    self.assertTrue(torch.allclose(output, expected))

    def test_causal_self_attention_pre_norm_and_post_norm_behave_as_expected(
        self,
    ) -> None:
        # given
        torch.manual_seed(0)
        batch_size = 2
        seq_len = 3
        embedding_size = 4
        num_heads = 2
        x = torch.randn(batch_size, seq_len, embedding_size)
        padding_mask = torch.zeros(batch_size, num_heads, seq_len, seq_len)

        # when / then
        for use_layer_norm in [True, False]:
            for transformer_norm_style in ["post", "pre"]:
                with self.subTest(
                    use_layer_norm=use_layer_norm,
                    transformer_norm_style=transformer_norm_style,
                ):
                    attention = CausalSelfAttention(
                        embedding_size=embedding_size,
                        num_heads=num_heads,
                        use_layer_norm=use_layer_norm,
                        transformer_norm_style=transformer_norm_style,
                    )
                    attention.mha = ZeroMHA()
                    output = attention(x=x, padding_mask=padding_mask)
                    expected = (
                        x
                        if transformer_norm_style == "pre"
                        else attention.layer_norm(x)
                    )
                    self.assertTrue(torch.allclose(output, expected))


class TestTransformerNormStyleFeedForward(unittest.TestCase):
    def test_feed_forward_pre_norm_and_post_norm_behave_as_expected(self) -> None:
        # given
        torch.manual_seed(0)
        batch_size = 2
        seq_len = 3
        input_embedding_size = 4
        ff_hidden_dim = 8
        x = torch.randn(batch_size, seq_len, input_embedding_size)

        # when / then
        for use_layer_norm in [True, False]:
            for transformer_norm_style in ["post", "pre"]:
                with self.subTest(
                    use_layer_norm=use_layer_norm,
                    transformer_norm_style=transformer_norm_style,
                ):
                    ff = FeedForward(
                        input_embedding_size=input_embedding_size,
                        output_embedding_size=input_embedding_size,
                        ff_hidden_dim=ff_hidden_dim,
                        activation="relu",
                        is_fanformer=False,
                        use_layer_norm=use_layer_norm,
                        transformer_norm_style=transformer_norm_style,
                    )
                    ff.fc_2.W.data.zero_()
                    ff.fc_2.b.data.zero_()
                    output = ff(x=x)
                    expected = (
                        x if transformer_norm_style == "pre" else ff.layer_norm(x)
                    )
                    self.assertTrue(torch.allclose(output, expected))

    def test_feed_forward_rejects_unknown_norm_styles_at_construction(self) -> None:
        # given / when / then
        with self.assertRaisesRegex(ValueError, "transformer_norm_style"):
            FeedForward(4, 4, 8, "relu", False, True, transformer_norm_style="invalid")


class TestTransformerNormStyleWiring(unittest.TestCase):
    def test_encoder_block_propagates_transformer_norm_style(self) -> None:
        # given
        transformer_norm_style = "pre"

        # when
        encoder_block = EncoderBlock(
            input_embedding_size=8,
            output_embedding_size=8,
            num_heads=2,
            ff_hidden_dim=16,
            activation="relu",
            is_fanformer=False,
            use_layer_norm=True,
            transformer_norm_style=transformer_norm_style,
            n_instances=None,
        )

        # then
        self.assertEqual(
            encoder_block.self_attention.transformer_norm_style, transformer_norm_style
        )
        self.assertEqual(
            encoder_block.feed_forward.transformer_norm_style, transformer_norm_style
        )

    def test_decoder_block_propagates_transformer_norm_style(self) -> None:
        # given
        transformer_norm_style = "pre"

        # when
        decoder_block = DecoderBlock(
            input_embedding_size=8,
            output_embedding_size=8,
            num_heads=2,
            ff_hidden_dim=16,
            activation="relu",
            is_fanformer=False,
            use_layer_norm=True,
            transformer_norm_style=transformer_norm_style,
            n_instances=None,
        )

        # then
        self.assertEqual(
            decoder_block._causal_self_attention.transformer_norm_style,
            transformer_norm_style,
        )
        self.assertEqual(
            decoder_block._cross_attention.transformer_norm_style,
            transformer_norm_style,
        )
        self.assertEqual(
            decoder_block._feed_forward.transformer_norm_style,
            transformer_norm_style,
        )

    def test_transformer_inverse_designer_passes_transformer_norm_style_to_blocks(
        self,
    ) -> None:
        # given
        transformer_norm_style = "pre"

        # when
        model = TransformerInverseDesigner(
            num_tokens=6,
            embedding_size=8,
            padding_token_idx=0,
            start_of_structure_token_idx=1,
            end_of_structure_idx=2,
            air_material_idx=3,
            decoder_num_heads=2,
            decoder_ff_hidden_dim=16,
            num_decoder_blocks=2,
            num_wavelengths=4,
            is_fanformer=False,
            rta_mean=torch.zeros(3),
            rta_std=torch.ones(3),
            thickness_mean=0.0,
            thickness_std=1.0,
            t_min_um=0.01,
            t_max_um=0.5,
            num_encoder_blocks=1,
            encoder_num_heads=2,
            encoder_ff_hidden_dim=16,
            transformer_norm_style=transformer_norm_style,
        )

        # then
        self.assertEqual(len(model.rta_encoder_blocks), 1)
        for encoder_block in model.rta_encoder_blocks:
            self.assertEqual(
                encoder_block.self_attention.transformer_norm_style,
                transformer_norm_style,
            )
            self.assertEqual(
                encoder_block.feed_forward.transformer_norm_style,
                transformer_norm_style,
            )
        for decoder_block in model.decoder_blocks:
            self.assertEqual(
                decoder_block._causal_self_attention.transformer_norm_style,
                transformer_norm_style,
            )
            self.assertEqual(
                decoder_block._cross_attention.transformer_norm_style,
                transformer_norm_style,
            )
            self.assertEqual(
                decoder_block._feed_forward.transformer_norm_style,
                transformer_norm_style,
            )

    def test_transformer_rta_predictor_passes_transformer_norm_style_to_blocks(
        self,
    ) -> None:
        # given
        for depths in (1, [1, 2]):
            with self.subTest(depths=depths):
                # when
                model = TransformerRTAPredictor(
                    num_tokens=6,
                    embedding_size=8,
                    padding_token_idx=0,
                    num_heads=2,
                    ff_hidden_dim=16,
                    num_encoder_blocks=depths,
                    num_wavelengths=4,
                    transformer_norm_style="pre",
                )

                # then
                self.assertEqual(len(model.encoder_blocks), 1 if depths == 1 else 2)
                for block in model.encoder_blocks:
                    self.assertEqual(block.self_attention.transformer_norm_style, "pre")
                    self.assertEqual(block.feed_forward.transformer_norm_style, "pre")

    def test_inverse_designer_training_config_rejects_invalid_transformer_norm_style(
        self,
    ) -> None:
        # given
        valid_kwargs = {
            "dataset_path": "dataset.hdf5",
            "refractive_indices_dir": "refractive_indices",
            "output_path": "output",
            "cache_data": False,
            "train_batch_size": 1,
            "eval_batch_size": 1,
            "num_epochs": 1,
            "num_workers": 0,
            "model_type": "transformer",
            "embedding_size": 1,
            "decoder_ff_hidden_dim": 1,
            "decoder_num_heads": 1,
            "num_decoder_blocks": 1,
            "max_seq_len": 1,
            "activation": "relu",
            "use_layer_norm": True,
            "transformer_norm_style": "invalid",
            "is_fanformer": False,
            "t_min_um": 0.01,
            "t_max_um": 0.02,
            "training_method": "sft",
            "learning_rate": 1e-4,
            "weight_decay": 0.0,
            "max_grad_norm": 1.0,
            "invalid_penalty": -1.0,
            "unfinished_penalty": -1.0,
            "sft_thickness_loss_weight": 1.0,
            "checkpoint_interval_epochs": 1.0,
        }

        # when / then
        with self.assertRaises(ValueError):
            _ = TransformerInverseDesignerTrainingConfiguration(**valid_kwargs)

    def test_rta_predictor_training_config_has_default_transformer_norm_style(
        self,
    ) -> None:
        # given / when
        config = TransformerRTAPredictorTrainingConfiguration(
            dataset_path="dataset.hdf5", output_path="output"
        )

        # then
        self.assertEqual(config.transformer_norm_style, "post")

    def test_attention_blocks_reject_unknown_norm_styles_at_construction(self) -> None:
        # given
        for attention in (CrossAttention, GlobalSelfAttention, CausalSelfAttention):
            # when / then
            with (
                self.subTest(attention=attention),
                self.assertRaisesRegex(ValueError, "transformer_norm_style"),
            ):
                attention(4, 2, transformer_norm_style="invalid")

    def test_transformer_inverse_designer_rejects_invalid_transformer_norm_style(
        self,
    ) -> None:
        # given / when / then
        with self.assertRaises(ValueError):
            _ = TransformerInverseDesigner(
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
                rta_mean=torch.zeros(3),
                rta_std=torch.ones(3),
                thickness_mean=0.0,
                thickness_std=1.0,
                t_min_um=0.01,
                t_max_um=0.5,
                transformer_norm_style="invalid",
            )

    def test_transformer_rta_predictor_rejects_invalid_transformer_norm_style(
        self,
    ) -> None:
        # given / when / then
        with self.assertRaises(ValueError):
            _ = TransformerRTAPredictor(
                num_tokens=6,
                embedding_size=8,
                padding_token_idx=0,
                num_heads=2,
                ff_hidden_dim=16,
                num_encoder_blocks=1,
                num_wavelengths=4,
                is_fanformer=False,
                transformer_norm_style="invalid",
            )


class TestTransformerRTAPredictorCoverage(unittest.TestCase):
    def test_transformer_rta_predictor_cache_populates_cached_values(self) -> None:
        # given
        torch.manual_seed(0)
        model = TransformerRTAPredictor(
            num_tokens=6,
            embedding_size=8,
            padding_token_idx=0,
            num_heads=2,
            ff_hidden_dim=16,
            num_encoder_blocks=1,
            num_wavelengths=4,
            is_fanformer=False,
            cache=True,
        )
        materials = torch.tensor([[1, 2, 0], [3, 4, 5]], dtype=torch.long)
        thicknesses = torch.tensor(
            [[0.1, 0.2, 0.0], [0.3, 0.4, 0.5]], dtype=torch.float32
        )

        # when
        _ = model(materials=materials, thicknesses=thicknesses)

        # then
        self.assertIn("outputs", model.cached_values)
        self.assertIn("output_head", model.cached_values["outputs"])

    def test_transformer_rta_predictor_uses_shared_padding_mask_when_dim_is_not_5(
        self,
    ) -> None:
        # given
        torch.manual_seed(0)
        batch_size = 2
        seq_len = 3
        embedding_size = 8
        num_heads = 2
        num_wavelengths = 4
        model = TransformerRTAPredictor(
            num_tokens=6,
            embedding_size=embedding_size,
            padding_token_idx=0,
            num_heads=num_heads,
            ff_hidden_dim=16,
            num_encoder_blocks=[0, 1, 2],
            num_wavelengths=num_wavelengths,
            is_fanformer=False,
        )
        observed_mask_dims: list[int] = []

        def create_padding_mask_stub(materials: torch.Tensor) -> torch.Tensor:
            mask = torch.zeros(batch_size, num_heads, seq_len, seq_len)
            observed_mask_dims.append(mask.dim())
            return mask

        class DummyEncoderBlock(torch.nn.Module):
            def forward(
                self, x: torch.Tensor, padding_mask: torch.Tensor
            ) -> torch.Tensor:
                return x

        model._create_padding_mask = create_padding_mask_stub  # type: ignore[method-assign]
        model.encoder_blocks = torch.nn.ModuleList(
            [DummyEncoderBlock(), DummyEncoderBlock()]
        )

        materials = torch.tensor([[1, 2, 0], [3, 4, 5]], dtype=torch.long)
        thicknesses = torch.tensor(
            [[0.1, 0.2, 0.0], [0.3, 0.4, 0.5]], dtype=torch.float32
        )

        # when
        output = model(materials=materials, thicknesses=thicknesses)

        # then
        self.assertEqual(observed_mask_dims, [4])
        self.assertEqual(output.shape, (batch_size, 3, num_wavelengths, 3))


if __name__ == "__main__":
    unittest.main()

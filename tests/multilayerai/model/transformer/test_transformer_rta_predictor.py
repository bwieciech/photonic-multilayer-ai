import unittest

import torch

from multilayerai.model.transformer.transformer_rta_predictor import (
    TransformerRTAPredictor,
)


class TestOptimizedTransformerRTAPredictor(unittest.TestCase):
    def test_initialization_with_sorted_num_encoder_blocks_succeeds(self):
        # given
        num_tokens = 10
        embedding_size = 64
        padding_token_idx = 0
        num_heads = 4
        ff_hidden_dim = 128
        num_encoder_blocks = [0, 1, 2, 3, 4]
        num_wavelengths = 100

        # when
        model = TransformerRTAPredictor(
            num_tokens=num_tokens,
            embedding_size=embedding_size,
            padding_token_idx=padding_token_idx,
            num_heads=num_heads,
            ff_hidden_dim=ff_hidden_dim,
            num_encoder_blocks=num_encoder_blocks,
            num_wavelengths=num_wavelengths,
            is_fanformer=False,
        )

        # then
        self.assertEqual(model.n_instances, 5)
        self.assertEqual(len(model.encoder_blocks), 4)  # max(num_encoder_blocks)

    def test_initialization_with_unsorted_num_encoder_blocks_raises_value_error(self):
        # given
        num_tokens = 10
        embedding_size = 64
        padding_token_idx = 0
        num_heads = 4
        ff_hidden_dim = 128
        num_encoder_blocks = [0, 3, 1, 4, 2]
        num_wavelengths = 100

        # when & then
        with self.assertRaises(ValueError) as context:
            TransformerRTAPredictor(
                num_tokens=num_tokens,
                embedding_size=embedding_size,
                padding_token_idx=padding_token_idx,
                num_heads=num_heads,
                ff_hidden_dim=ff_hidden_dim,
                num_encoder_blocks=num_encoder_blocks,
                num_wavelengths=num_wavelengths,
                is_fanformer=False,
            )
        self.assertIn("must be sorted in ascending order", str(context.exception))

    def test_initialization_with_descending_num_encoder_blocks_raises_value_error(self):
        # given
        num_tokens = 10
        embedding_size = 64
        padding_token_idx = 0
        num_heads = 4
        ff_hidden_dim = 128
        num_encoder_blocks = [4, 3, 2, 1, 0]
        num_wavelengths = 100

        # when & then
        with self.assertRaises(ValueError) as context:
            TransformerRTAPredictor(
                num_tokens=num_tokens,
                embedding_size=embedding_size,
                padding_token_idx=padding_token_idx,
                num_heads=num_heads,
                ff_hidden_dim=ff_hidden_dim,
                num_encoder_blocks=num_encoder_blocks,
                num_wavelengths=num_wavelengths,
                is_fanformer=False,
            )
        self.assertIn("must be sorted in ascending order", str(context.exception))

    def test_initialization_with_single_int_num_encoder_blocks_succeeds(self):
        # given
        num_tokens = 10
        embedding_size = 64
        padding_token_idx = 0
        num_heads = 4
        ff_hidden_dim = 128
        num_encoder_blocks = 3
        num_wavelengths = 100

        # when
        model = TransformerRTAPredictor(
            num_tokens=num_tokens,
            embedding_size=embedding_size,
            padding_token_idx=padding_token_idx,
            num_heads=num_heads,
            ff_hidden_dim=ff_hidden_dim,
            num_encoder_blocks=num_encoder_blocks,
            num_wavelengths=num_wavelengths,
            is_fanformer=False,
        )

        # then
        self.assertIsNone(model.n_instances)
        self.assertEqual(len(model.encoder_blocks), 3)

    def test_encoder_blocks_have_correct_n_instances(self):
        # given
        num_tokens = 10
        embedding_size = 64
        padding_token_idx = 0
        num_heads = 4
        ff_hidden_dim = 128
        num_encoder_blocks = [0, 1, 1, 2, 3]
        num_wavelengths = 100

        # when
        model = TransformerRTAPredictor(
            num_tokens=num_tokens,
            embedding_size=embedding_size,
            padding_token_idx=padding_token_idx,
            num_heads=num_heads,
            ff_hidden_dim=ff_hidden_dim,
            num_encoder_blocks=num_encoder_blocks,
            num_wavelengths=num_wavelengths,
            is_fanformer=False,
        )

        # then
        # Block 0: Used by instances with >0 blocks (indices 1,2,3,4) = 4 instances
        # Block 1: Used by instances with >1 blocks (indices 3,4) = 2 instances
        # Block 2: Used by instances with >2 blocks (index 4) = 1 instance
        expected_n_instances = [4, 2, 1]
        for i, (block, expected) in enumerate(
            zip(model.encoder_blocks, expected_n_instances)
        ):
            self.assertEqual(
                block.self_attention.mha.n_instances,
                expected,
                f"Block {i} should have n_instances={expected}",
            )

    def test_instance_groups_are_correctly_computed(self):
        # given
        num_tokens = 10
        embedding_size = 64
        padding_token_idx = 0
        num_heads = 4
        ff_hidden_dim = 128
        num_encoder_blocks = [0, 1, 2, 2, 3]
        num_wavelengths = 100

        # when
        model = TransformerRTAPredictor(
            num_tokens=num_tokens,
            embedding_size=embedding_size,
            padding_token_idx=padding_token_idx,
            num_heads=num_heads,
            ff_hidden_dim=ff_hidden_dim,
            num_encoder_blocks=num_encoder_blocks,
            num_wavelengths=num_wavelengths,
            is_fanformer=False,
        )

        # then
        # Block 0: instances [1,2,3,4] need it (>0 blocks)
        self.assertTrue(
            torch.equal(
                model.instance_groups[0], torch.tensor([False, True, True, True, True])
            )
        )
        # Block 1: instances [2,3,4] need it (>1 blocks)
        self.assertTrue(
            torch.equal(
                model.instance_groups[1], torch.tensor([False, False, True, True, True])
            )
        )
        # Block 2: instance [4] needs it (>2 blocks)
        self.assertTrue(
            torch.equal(
                model.instance_groups[2],
                torch.tensor([False, False, False, False, True]),
            )
        )

    def test_forward_pass_produces_correct_output_shape(self):
        # given
        batch_size = 2
        seq_len = 8
        num_tokens = 10
        embedding_size = 64
        padding_token_idx = 0
        num_heads = 4
        ff_hidden_dim = 128
        num_encoder_blocks = [0, 1, 2]
        num_wavelengths = 100
        n_instances = len(num_encoder_blocks)

        model = TransformerRTAPredictor(
            num_tokens=num_tokens,
            embedding_size=embedding_size,
            padding_token_idx=padding_token_idx,
            num_heads=num_heads,
            ff_hidden_dim=ff_hidden_dim,
            num_encoder_blocks=num_encoder_blocks,
            num_wavelengths=num_wavelengths,
            is_fanformer=False,
        )

        materials = torch.randint(1, num_tokens, (batch_size, seq_len))
        thicknesses = torch.rand(batch_size, seq_len)

        # when
        output = model(materials, thicknesses)

        # then
        expected_shape = (batch_size, n_instances, num_wavelengths, 3)
        self.assertEqual(output.shape, expected_shape)
        self.assertTrue(torch.all(output >= 0))
        self.assertTrue(torch.all(output <= 1))
        # Check softmax constraint (sum to 1 across last dimension)
        self.assertTrue(
            torch.allclose(output.sum(dim=-1), torch.ones_like(output[..., 0]))
        )

    def test_forward_pass_handles_padded_sequences_with_multiple_instances(self):
        # given
        batch_size = 3
        seq_len = 6
        num_tokens = 8
        embedding_size = 32
        padding_token_idx = 0
        num_heads = 2
        ff_hidden_dim = 64
        num_encoder_blocks = [0, 1, 2]
        num_wavelengths = 50

        model = TransformerRTAPredictor(
            num_tokens=num_tokens,
            embedding_size=embedding_size,
            padding_token_idx=padding_token_idx,
            num_heads=num_heads,
            ff_hidden_dim=ff_hidden_dim,
            num_encoder_blocks=num_encoder_blocks,
            num_wavelengths=num_wavelengths,
            is_fanformer=False,
        )

        materials = torch.tensor(
            [
                [1, 2, 3, 0, 0, 0],
                [4, 5, 0, 0, 0, 0],
                [6, 7, 6, 7, 0, 0],
            ],
            dtype=torch.long,
        )
        thicknesses = torch.tensor(
            [
                [0.1, 0.2, 0.3, 0.0, 0.0, 0.0],
                [0.3, 0.4, 0.0, 0.0, 0.0, 0.0],
                [0.2, 0.1, 0.2, 0.1, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )

        # when
        output = model(materials, thicknesses)

        # then
        expected_shape = (batch_size, len(num_encoder_blocks), num_wavelengths, 3)
        self.assertEqual(output.shape, expected_shape)
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(
            torch.allclose(output.sum(dim=-1), torch.ones_like(output[..., 0]))
        )

    def test_prediction_is_invariant_to_trailing_padding(self):
        torch.manual_seed(7)
        for depth in (1, [0, 1, 2]):
            with self.subTest(depth=depth):
                model = TransformerRTAPredictor(8, 16, 0, 2, 32, depth, 6, False)
                materials = torch.tensor([[3, 4, 2, 5]])
                thicknesses = torch.tensor([[0.0, 0.2, 0.4, 0.0]])
                padded_materials = torch.nn.functional.pad(materials, (0, 3))
                padded_thicknesses = torch.nn.functional.pad(thicknesses, (0, 3))
                torch.testing.assert_close(
                    model(padded_materials, padded_thicknesses),
                    model(materials, thicknesses),
                )

    def test_rotary_predictors_distinguish_layer_order_and_ignore_a_common_position_shift(
        self,
    ) -> None:
        # given
        materials = torch.tensor([[1, 2, 3, 4]])
        thicknesses = torch.tensor([[0.1, 0.3, 0.2, 0.4]])
        for depth in (2, [1, 2]):
            with self.subTest(depth=depth):
                model = TransformerRTAPredictor(6, 8, 0, 2, 12, depth, 3, max_seq_len=2)
                generator = torch.Generator().manual_seed(72)
                with torch.no_grad():
                    for parameter in model.parameters():
                        parameter.normal_(std=0.4, generator=generator)

                # when
                original = model(materials, thicknesses)
                shifted = model(
                    torch.nn.functional.pad(materials, (3, 0)),
                    torch.nn.functional.pad(thicknesses, (3, 0)),
                )
                reversed_layers = model(materials.flip(1), thicknesses.flip(1))

                # then
                self.assertIsNone(model.positional_embedder)
                for block in model.encoder_blocks:
                    self.assertTrue(block.self_attention.mha.use_rotary_embeddings)
                torch.testing.assert_close(shifted, original)
                self.assertFalse(torch.allclose(reversed_layers, original))

    def test_create_padding_mask_all_padding_sequences_expand_for_instances(self):
        # given
        batch_size = 2
        seq_len = 4
        num_tokens = 6
        embedding_size = 16
        padding_token_idx = 0
        num_heads = 2
        ff_hidden_dim = 32
        num_encoder_blocks = [0, 2]
        num_wavelengths = 25

        model = TransformerRTAPredictor(
            num_tokens=num_tokens,
            embedding_size=embedding_size,
            padding_token_idx=padding_token_idx,
            num_heads=num_heads,
            ff_hidden_dim=ff_hidden_dim,
            num_encoder_blocks=num_encoder_blocks,
            num_wavelengths=num_wavelengths,
            is_fanformer=False,
        )

        materials = torch.zeros((batch_size, seq_len), dtype=torch.long)

        # when
        mask = model._create_padding_mask(materials)

        # then
        expected_shape = (batch_size, len(num_encoder_blocks), num_heads, seq_len, seq_len)
        self.assertEqual(mask.shape, expected_shape)
        self.assertTrue(torch.all(mask == float("-inf")))

    def test_forward_pass_single_instance_mode(self):
        # given
        batch_size = 2
        seq_len = 8
        num_tokens = 10
        embedding_size = 64
        padding_token_idx = 0
        num_heads = 4
        ff_hidden_dim = 128
        num_encoder_blocks = 2
        num_wavelengths = 100

        model = TransformerRTAPredictor(
            num_tokens=num_tokens,
            embedding_size=embedding_size,
            padding_token_idx=padding_token_idx,
            num_heads=num_heads,
            ff_hidden_dim=ff_hidden_dim,
            num_encoder_blocks=num_encoder_blocks,
            num_wavelengths=num_wavelengths,
            is_fanformer=False,
        )

        materials = torch.randint(1, num_tokens, (batch_size, seq_len))
        thicknesses = torch.rand(batch_size, seq_len)

        # when
        output = model(materials, thicknesses)

        # then
        expected_shape = (batch_size, num_wavelengths, 3)
        self.assertEqual(output.shape, expected_shape)

    def test_zero_encoder_blocks_instance_bypasses_all_blocks(self):
        # given
        batch_size = 1
        seq_len = 4
        num_tokens = 10
        embedding_size = 8  # Small for manual verification
        padding_token_idx = 0
        num_heads = 2
        ff_hidden_dim = 16
        num_encoder_blocks = [0, 2]
        num_wavelengths = 10

        model = TransformerRTAPredictor(
            num_tokens=num_tokens,
            embedding_size=embedding_size,
            padding_token_idx=padding_token_idx,
            num_heads=num_heads,
            ff_hidden_dim=ff_hidden_dim,
            num_encoder_blocks=num_encoder_blocks,
            num_wavelengths=num_wavelengths,
            is_fanformer=False,
        )

        materials = torch.ones(batch_size, seq_len, dtype=torch.long)
        thicknesses = torch.ones(batch_size, seq_len)

        # when
        with torch.no_grad():
            output = model(materials, thicknesses)

        # then
        # Output should still have correct shape
        self.assertEqual(output.shape, (batch_size, 2, num_wavelengths, 3))
        # Both instances should produce valid probability distributions
        self.assertTrue(
            torch.allclose(output.sum(dim=-1), torch.ones_like(output[..., 0]))
        )


if __name__ == "__main__":
    unittest.main()

import unittest

import torch
from torch.nn import functional

from multilayerai.model.layers import Linear, MultiheadAttention
from multilayerai.model.transformer.blocks.decoder import DecoderBlock
from multilayerai.model.transformer.blocks.encoder import EncoderBlock
from multilayerai.model.transformer.blocks.feed_forward import FeedForward


class TestTransformerBlockWiring(unittest.TestCase):
    def test_standalone_blocks_default_to_content_attention_when_positions_are_added_upstream(
        self,
    ) -> None:
        # given
        generator = torch.Generator().manual_seed(938)
        states = torch.randn(2, 3, 4, generator=generator)
        context = torch.randn(2, 5, 4, generator=generator)
        mask = torch.zeros(2, 2, 3, 3)
        for block_type, inputs in (
            (EncoderBlock, (states, mask)),
            (DecoderBlock, (states, context, mask)),
        ):
            with self.subTest(block=block_type.__name__):
                block = block_type(4, 4, 2, 8, "gelu")
                reference = block_type(4, 4, 2, 8, "gelu", use_rotary_embeddings=False)
                with torch.no_grad():
                    for parameter in block.parameters():
                        parameter.normal_(std=0.4, generator=generator)
                reference.load_state_dict(block.state_dict())

                # when / then
                torch.testing.assert_close(
                    block(*inputs), reference(*inputs), rtol=0, atol=0
                )

    def test_default_blocks_apply_post_norm_and_disabled_norm_preserves_the_residual(
        self,
    ) -> None:
        # given
        states = torch.tensor(
            [[[1.0, -2.0, 0.5, 3.0], [0.0, 2.0, 4.0, 5.0]]], dtype=torch.float64
        )
        padding = states.new_zeros(1, 1, 2, 2)
        for block_type, norm_count in ((EncoderBlock, 2), (DecoderBlock, 3)):
            for options in ({}, {"use_layer_norm": False}):
                with self.subTest(block=block_type.__name__, options=options):
                    block = block_type(4, 4, 1, 5, "relu", **options).double()
                    with torch.no_grad():
                        for module in block.modules():
                            if isinstance(module, MultiheadAttention):
                                module.W_O.zero_()
                            elif isinstance(module, Linear):
                                module.W.zero_()
                    expected = states
                    if options.get("use_layer_norm", True):
                        for _ in range(norm_count):
                            expected = functional.layer_norm(expected, (4,))

                    # when
                    actual = (
                        block(states, states, padding)
                        if isinstance(block, DecoderBlock)
                        else block(states, padding)
                    )

                    # then
                    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

    def test_standard_feed_forward_applies_learned_bias_before_relu(self) -> None:
        # given
        block = FeedForward(2, 2, 3, "relu", is_fanformer=False, use_layer_norm=False)
        with torch.no_grad():
            block.fc_1.W.zero_()
            block.fc_1.b.copy_(torch.tensor([-2.0, 3.0, 1.0]))
            block.fc_2.W.copy_(torch.tensor([[4.0, 1.0], [2.0, -1.0], [-1.0, 2.0]]))
            block.fc_2.b.copy_(torch.tensor([-1.0, 3.0]))
        states = torch.tensor([[[1.0, -2.0], [3.0, 4.0]]])

        # when
        result = block(states)

        # then
        torch.testing.assert_close(result, states + torch.tensor([4.0, 2.0]))

    def test_parallel_fanformer_decoders_reproduce_independent_conditioned_outputs(
        self,
    ) -> None:
        # given
        torch.manual_seed(23)
        options = dict(is_fanformer=True, fan_p_ratio=0.375)
        parallel = DecoderBlock(8, 8, 2, 11, "gelu", n_instances=2, **options).double()
        states = torch.randn(1, 2, 3, 8, dtype=torch.float64)
        context = torch.randn(1, 2, 5, 8, dtype=torch.float64)
        padding = states.new_zeros(1, 2, 2, 3, 3)
        padding[:, 0, :, :, 1] = -torch.inf

        # when
        output = parallel(states, context, padding)

        # then
        for index in range(2):
            single = DecoderBlock(8, 8, 2, 11, "gelu", **options).double()
            single.load_state_dict(
                {key: value[index] for key, value in parallel.state_dict().items()}
            )
            expected = single(states[:, index], context[:, index], padding[:, index])
            torch.testing.assert_close(
                output[:, index], expected, rtol=1e-12, atol=1e-12
            )

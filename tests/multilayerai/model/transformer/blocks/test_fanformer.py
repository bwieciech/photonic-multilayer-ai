import math
import unittest

import torch
from torch import Tensor
from torch.nn import functional

from multilayerai.model.layers.fan import AttentionFourierFeatures
from multilayerai.model.transformer.blocks.attention import (
    CausalSelfAttention,
    CrossAttention,
    GlobalSelfAttention,
    ResidualAttention,
)
from multilayerai.model.transformer.blocks.feed_forward import FeedForward


def fourier_reference(x: Tensor, features: AttentionFourierFeatures) -> Tensor:
    phase = x @ features.phase.W
    affine = x @ features.nonperiodic.W + features.nonperiodic.b
    return torch.cat((phase.cos(), phase.sin(), affine), dim=-1)


def attention_reference(
    block: ResidualAttention, query: Tensor, keys: Tensor, mask: Tensor
) -> Tensor:
    heads = []
    attention = block.mha
    for head in range(attention.n_heads):
        q = query @ attention.W_Q[head]
        k = keys @ attention.W_K[head]
        v = keys @ attention.W_V[head]
        scores = q @ k.transpose(-1, -2) / math.sqrt(attention.head_dim)
        heads.append((scores + mask[:, head]).softmax(-1) @ v)
    return torch.cat(heads, dim=-1) @ attention.W_O.flatten(0, 1)


class TestAttentionFourierFeatures(unittest.TestCase):
    def test_projection_pairs_cosine_and_sine_and_preserves_negative_affine_values(
        self,
    ) -> None:
        # given
        features = AttentionFourierFeatures(5, 0.4).double()
        inputs = torch.tensor(
            [[math.pi / 2, -math.pi, 1, 2, 3], [0, math.pi / 2, -2, 4, 0]],
            dtype=torch.float64,
        )
        with torch.no_grad():
            features.phase.W.copy_(torch.eye(5)[:, :2])
            features.nonperiodic.W.copy_(torch.tensor([[0, 0, 2, -1, 0]]).T)
            features.nonperiodic.b.fill_(-1)

        # when
        outputs = features(inputs)

        # then
        self.assertIsNone(features.phase.b)
        expected = inputs.new_tensor([[0, -1, 1, 0, -1], [1, 0, 0, 1, -9]])
        torch.testing.assert_close(outputs, expected, rtol=0, atol=1e-14)

    def test_half_ratio_uses_only_periodic_channels_for_an_even_embedding_width(
        self,
    ) -> None:
        # given
        features = AttentionFourierFeatures(4, 0.5)
        inputs = torch.tensor([[0.5, -1.0, 2.0, 0.0]])

        # when
        outputs = features(inputs)

        # then
        phase = inputs @ features.phase.W
        torch.testing.assert_close(
            outputs, torch.cat((phase.cos(), phase.sin()), dim=-1)
        )


class TestFANFormerBlocks(unittest.TestCase):
    def test_causal_mask_follows_the_states_device_and_precision(self) -> None:
        # given
        torch.manual_seed(14)
        block = CausalSelfAttention(8, 2, is_fanformer=True)
        states = torch.randn(1, 4, 8)
        padding = torch.zeros(1, 2, 4, 4)
        padding[..., 1] = -torch.inf
        expected = block(states, padding)

        # when
        reduced = block.to(torch.bfloat16)(states.bfloat16(), padding)
        on_meta = block.to("meta")(states.to("meta", torch.bfloat16), padding)

        # then
        self.assertEqual(reduced.dtype, torch.bfloat16)
        torch.testing.assert_close(reduced.float(), expected, rtol=0.01, atol=0.005)
        self.assertEqual(on_meta.device.type, "meta")
        self.assertEqual(on_meta.shape, states.shape)

    def test_captured_heads_reconstruct_parallel_attention_with_and_without_projection_bias(
        self,
    ) -> None:
        # given
        generator = torch.Generator().manual_seed(35)
        x = torch.randn(2, 3, 5, 4, generator=generator, dtype=torch.float64)
        mask = x.new_zeros((2, 3, 2, 5, 5))
        for is_fanformer in (False, True):
            with self.subTest(is_fanformer=is_fanformer):
                block = GlobalSelfAttention(
                    4, 2, 3, transformer_norm_style="pre", is_fanformer=is_fanformer
                ).double()
                with torch.no_grad():
                    for weight in block.parameters():
                        weight.normal_(std=0.5, generator=generator)

                # when
                expected = block(x, mask)
                block.mha.capture_head_tensors = True
                captured = block(x, mask)

                # then
                reconstructed = x + block.mha.last_head_out.sum(dim=2)
                if not is_fanformer:
                    reconstructed = reconstructed + block.mha.b_O.unsqueeze(-2)
                torch.testing.assert_close(captured, expected, rtol=1e-12, atol=1e-12)
                torch.testing.assert_close(
                    captured, reconstructed, rtol=1e-12, atol=1e-12
                )

    def test_masked_multihead_atf_matches_the_paper_for_self_and_cross_attention(
        self,
    ) -> None:
        # given
        generator = torch.Generator().manual_seed(75)
        x = torch.randn(2, 3, 4, generator=generator, dtype=torch.float64)
        context = torch.randn(2, 5, 4, generator=generator, dtype=torch.float64)
        for attention_type in (
            CausalSelfAttention,
            GlobalSelfAttention,
            CrossAttention,
        ):
            with self.subTest(attention=attention_type):
                block = attention_type(4, 2, is_fanformer=True).double()
                with torch.no_grad():
                    for weight in block.parameters():
                        weight.normal_(std=0.7, generator=generator)
                normalized = functional.layer_norm(
                    x, (4,), block.layer_norm.W, block.layer_norm.b
                )
                query = fourier_reference(normalized, block.fourier_features)
                keys = (
                    fourier_reference(context, block.fourier_features)
                    if attention_type is CrossAttention
                    else query
                )
                padding = x.new_zeros((2, 2, 3, keys.size(-2)))
                padding[..., -1] = -torch.inf
                mask = padding
                if attention_type is CausalSelfAttention:
                    mask = padding + x.new_full((3, 3), -torch.inf).triu(1)
                expected = x + attention_reference(block, query, keys, mask)

                # when / then
                for capture_heads in (False, True):
                    block.mha.capture_head_tensors = capture_heads
                    actual = (
                        block(x, context, padding)
                        if attention_type is CrossAttention
                        else block(x, padding)
                    )
                    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

    def test_causal_atf_backpropagates_through_visible_tokens_only(self) -> None:
        # given
        torch.manual_seed(7)
        block = CausalSelfAttention(8, 2, is_fanformer=True).double()
        states = torch.randn(1, 4, 8, dtype=torch.float64, requires_grad=True)
        padding = states.new_zeros((1, 2, 4, 4))
        padding[..., 1] = -torch.inf

        # when
        output = block(states, padding)
        output[0, 2].square().sum().backward()

        # then
        for position in (1, 3):
            torch.testing.assert_close(
                states.grad[0, position],
                torch.zeros(8, dtype=states.dtype),
                rtol=0,
                atol=0,
            )
        self.assertGreater(states.grad[0, 0].abs().sum().item(), 0)
        for parameter in block.fourier_features.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)

    def test_swiglu_residual_and_gradients_match_the_two_independent_input_projections(
        self,
    ) -> None:
        # given
        generator = torch.Generator().manual_seed(19)
        block = FeedForward(4, 4, 3, "tanh", True, True).double()
        x = torch.randn(
            2, 3, 4, generator=generator, dtype=torch.float64, requires_grad=True
        )
        with torch.no_grad():
            for weight in block.parameters():
                weight.normal_(std=0.6, generator=generator)
        normalized = functional.layer_norm(
            x, (4,), block.layer_norm.W, block.layer_norm.b
        )
        gate = normalized @ block.fc_1.W[:, :3]
        values = normalized @ block.fc_1.W[:, 3:]
        expected = x + ((gate * gate.sigmoid()) * values) @ block.fc_2.W
        differentiated = (x, block.fc_1.W, block.fc_2.W)

        # when
        actual = block(x)
        gradients = torch.autograd.grad(actual.square().sum(), differentiated)

        # then
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        for gradient, reference in zip(
            gradients, torch.autograd.grad(expected.square().sum(), differentiated)
        ):
            torch.testing.assert_close(gradient, reference, rtol=1e-12, atol=1e-12)

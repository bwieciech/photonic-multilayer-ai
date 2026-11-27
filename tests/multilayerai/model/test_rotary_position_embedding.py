import math
import unittest

import torch
from torch import Tensor

from multilayerai.model.layers.mha import MultiheadAttention
from multilayerai.model.layers.rotary_position_embedding import (
    apply_rotary_position_embedding,
    rotary_position_factors,
)


def rotation_matrix(position: int, width: int) -> Tensor:
    matrix = torch.eye(width, dtype=torch.float64)
    for channel in range(0, width - 1, 2):
        angle = position / 10000 ** (channel / width)
        cosine, sine = math.cos(angle), math.sin(angle)
        matrix[channel : channel + 2, channel : channel + 2] = matrix.new_tensor(
            [[cosine, -sine], [sine, cosine]]
        )
    return matrix


class TestRotaryPositionEmbedding(unittest.TestCase):
    def test_rotations_are_created_on_the_projection_device(self) -> None:
        # given
        projected = torch.empty(2, 7, 3, 2, 6, device="meta", dtype=torch.bfloat16)

        # when
        factors = rotary_position_factors(projected, 7)
        rotated = apply_rotary_position_embedding(projected, factors)

        # then
        self.assertEqual(factors.device, projected.device)
        self.assertEqual(rotated.device, projected.device)
        self.assertEqual(rotated.dtype, projected.dtype)
        self.assertEqual(rotated.shape, projected.shape)

    def test_parallel_heads_rotate_by_token_position_and_preserve_unpaired_channels(
        self,
    ) -> None:
        # given
        for width in (1, 5, 6):
            with self.subTest(width=width):
                shape = (2, 7, 3, 2, width)
                values = torch.arange(math.prod(shape), dtype=torch.float64).reshape(
                    shape
                )
                matrices = torch.stack([rotation_matrix(i, width) for i in range(7)])
                expected = torch.einsum("pdc,bpihc->bpihd", matrices, values)

                # when
                rotated = apply_rotary_position_embedding(
                    values, rotary_position_factors(values, 7)
                )

                # then
                torch.testing.assert_close(rotated, expected, rtol=1e-12, atol=1e-12)
                torch.testing.assert_close(rotated.norm(dim=-1), values.norm(dim=-1))

    def test_low_precision_projections_distinguish_adjacent_long_sequence_positions(
        self,
    ) -> None:
        # given
        positions = (2050, 2051)
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                values = torch.tensor([1, 0], dtype=dtype).expand(1, 2052, 1, 2)
                expected = torch.tensor(
                    [[math.cos(p), math.sin(p)] for p in positions], dtype=dtype
                )

                # when
                rotated = apply_rotary_position_embedding(
                    values, rotary_position_factors(values, 2052)
                )

                # then
                torch.testing.assert_close(rotated[0, -2:, 0], expected, rtol=0, atol=0)

    def test_masked_cross_attention_and_gradients_match_relative_rotation_matrices(
        self,
    ) -> None:
        # given
        generator = torch.Generator().manual_seed(103)
        attention = MultiheadAttention(8, 2, use_rotary_embeddings=True).double()
        attention.capture_attention_pattern = True
        attention.capture_head_tensors = True
        with torch.no_grad():
            for parameter in attention.parameters():
                parameter.normal_(std=0.4, generator=generator)
        for query_length, key_length in ((3, 5), (5, 3)):
            with self.subTest(query_length=query_length, key_length=key_length):
                query, key, value = (
                    torch.randn(
                        2,
                        length,
                        8,
                        generator=generator,
                        dtype=torch.float64,
                        requires_grad=True,
                    )
                    for length in (query_length, key_length, key_length)
                )
                queries = (
                    torch.einsum("btd,hdf->bthf", query, attention.W_Q) + attention.b_Q
                )
                keys = torch.einsum("bsd,hdf->bshf", key, attention.W_K) + attention.b_K
                values = (
                    torch.einsum("bsd,hdf->bshf", value, attention.W_V) + attention.b_V
                )
                relative = torch.stack(
                    [
                        torch.stack(
                            [rotation_matrix(k - q, 4) for k in range(key_length)]
                        )
                        for q in range(query_length)
                    ]
                )
                scores = (
                    torch.einsum("bthd,tsdf,bshf->bhts", queries, relative, keys) / 2
                )
                mask = torch.zeros_like(scores)
                mask[..., 1] = -torch.inf
                probabilities = (scores + mask).softmax(dim=-1)
                context = probabilities @ values.transpose(1, 2)
                expected = (
                    torch.einsum("bhtf,hfd->btd", context, attention.W_O)
                    + attention.b_O
                )
                inputs = (query, key, value, attention.W_Q, attention.W_K)

                # when
                actual = attention(query, key, value, mask)
                gradients = torch.autograd.grad(actual.square().sum(), inputs)

                # then
                torch.testing.assert_close(
                    attention.last_value, values, rtol=1e-12, atol=1e-12
                )
                torch.testing.assert_close(
                    attention.last_attention_pattern,
                    probabilities,
                    rtol=1e-12,
                    atol=1e-12,
                )
                torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
                reference = torch.autograd.grad(expected.square().sum(), inputs)
                for actual_gradient, expected_gradient in zip(gradients, reference):
                    torch.testing.assert_close(
                        actual_gradient, expected_gradient, rtol=1e-12, atol=1e-12
                    )

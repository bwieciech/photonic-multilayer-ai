import unittest

import torch

from multilayerai.model.layers import Linear, MultiheadAttention


class TestTransformerProjections(unittest.TestCase):
    def test_projection_weights_use_the_requested_initialization_scale(self) -> None:
        # given
        torch.manual_seed(283)
        for settings, scale in (({}, 0.02), ({"init_range": 0.15}, 0.15)):
            with self.subTest(scale=scale):
                # when
                linear = Linear(64, 64, **settings)
                attention = MultiheadAttention(64, 4, **settings)

                # then
                for weight in (
                    linear.W,
                    attention.W_Q,
                    attention.W_K,
                    attention.W_V,
                    attention.W_O,
                ):
                    self.assertLess(abs(weight.mean().item()), 0.08 * scale)
                    self.assertAlmostEqual(
                        weight.std().item(), scale, delta=0.08 * scale
                    )

    def test_affine_attention_outputs_and_bias_gradients_match_independent_heads(
        self,
    ) -> None:
        # given
        generator = torch.Generator().manual_seed(103)
        attention = MultiheadAttention(6, 2).double()
        query, key, value = (
            torch.randn(2, length, 6, generator=generator, dtype=torch.float64)
            for length in (3, 4, 4)
        )
        with torch.no_grad():
            for parameter in attention.parameters():
                parameter.normal_(std=0.5, generator=generator)
        mask = query.new_zeros((2, 2, 3, 4))
        mask[..., 1] = -torch.inf
        queries = torch.einsum("btd,hdf->bthf", query, attention.W_Q) + attention.b_Q
        keys = torch.einsum("bsd,hdf->bshf", key, attention.W_K) + attention.b_K
        values = torch.einsum("bsd,hdf->bshf", value, attention.W_V) + attention.b_V
        scores = torch.einsum("bthf,bshf->bhts", queries, keys) / (3**0.5)
        patterns = (scores + mask).softmax(dim=-1)
        context = patterns @ values.transpose(1, 2)
        expected = torch.einsum("bhtf,hfd->btd", context, attention.W_O) + attention.b_O
        attention.capture_head_tensors = True
        biases = (attention.b_Q, attention.b_K, attention.b_V, attention.b_O)

        # when
        actual = attention(query, key, value, mask)
        gradients = torch.autograd.grad(actual.square().sum(), biases)

        # then
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(attention.last_value, values)
        torch.testing.assert_close(attention.last_attention_output, context)
        reference_gradients = torch.autograd.grad(expected.square().sum(), biases)
        for gradient, reference in zip(gradients, reference_gradients):
            torch.testing.assert_close(gradient, reference, rtol=1e-12, atol=1e-12)

    def test_parallel_output_biases_can_be_trained_independently(self) -> None:
        # given
        attention = MultiheadAttention(6, 2, n_instances=2)
        states = torch.zeros(1, 2, 3, 6)
        optimizer = torch.optim.SGD(attention.parameters(), lr=0.25)

        # when
        loss = attention(states, states, states)[:, 0].mean(dim=(0, 1)).sum()
        loss.backward()
        optimizer.step()

        # then
        expected = torch.stack((torch.full((6,), -0.25), torch.zeros(6)))
        torch.testing.assert_close(attention.b_O, expected)

    def test_overrides_select_source_values_and_patch_only_the_requested_position(
        self,
    ) -> None:
        # given
        attention = MultiheadAttention(2, 1)
        with torch.no_grad():
            attention.W_V[0].copy_(torch.eye(2))
            attention.W_O[0].copy_(torch.eye(2))
        values = torch.tensor([[[1.0, 3.0], [2.0, -4.0], [-1.0, 5.0]]])
        queries = torch.zeros(1, 2, 2)
        attention.attention_pattern_override = torch.tensor(
            [[[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]]]
        )

        # when
        result = attention(queries, values, values)
        replacement = torch.tensor([[[4.0, 7.0]]])
        attention.head_out_patch_spec = {
            "head_index": 0,
            "positions": torch.tensor([1]),
            "replacement": replacement,
        }
        patched = attention(queries, values, values)

        # then
        torch.testing.assert_close(result, values[:, [2, 0]])
        torch.testing.assert_close(
            patched, torch.cat((values[:, 2:3], replacement), dim=1)
        )

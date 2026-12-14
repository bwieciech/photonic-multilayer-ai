import unittest

import torch

from multilayerai.model.layers.mha import MultiheadAttention


class TestAttentionInterventions(unittest.TestCase):
    def test_replacements_and_patches_are_applied_before_combining_heads(self) -> None:
        # given
        for instances in (None, 3):
            with self.subTest(instances=instances):
                layer = MultiheadAttention(4, 2, n_instances=instances)
                prefix = (2,) if instances is None else (2, instances)
                inputs = torch.zeros(*prefix, 3, 4)
                layer.capture_head_tensors = True
                layer(inputs, inputs, inputs)
                layer.value_override = torch.ones_like(layer.last_value)
                layer.head_out_override = torch.zeros_like(layer.last_head_out)
                layer.head_out_patch_spec = dict(
                    head_index=1,
                    positions=torch.tensor(1),
                    replacement=torch.full((*prefix, 1, 4), 2.5),
                )
                expected = torch.zeros_like(inputs)
                expected[..., 1, :] = 2.5
                # when
                result = layer(inputs, inputs, inputs)
                # then
                torch.testing.assert_close(result, expected)
                torch.testing.assert_close(layer.last_value, layer.value_override)
                torch.testing.assert_close(
                    layer.last_attention_output,
                    torch.ones_like(layer.last_attention_output),
                )
                torch.testing.assert_close(layer.last_head_out[..., 1, :, :], expected)
                torch.testing.assert_close(
                    layer.last_head_out[..., 0, :, :], torch.zeros_like(expected)
                )

    def test_malformed_overrides_cannot_broadcast(self) -> None:
        # given
        inputs = torch.zeros(2, 3, 4)
        for field in (
            "value_override",
            "attention_pattern_override",
            "head_out_override",
        ):
            layer = MultiheadAttention(4, 2)
            setattr(layer, field, torch.zeros(1))
            # when / then
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                layer(inputs, inputs, inputs)

    def test_invalid_head_patches_are_rejected(self) -> None:
        # given
        for field, invalid, error, message in (
            ("positions", [1], TypeError, "Tensor"),
            ("positions", torch.tensor([[1]]), ValueError, "1D"),
            ("positions", torch.tensor([1.5]), TypeError, "integer dtype"),
            ("positions", torch.tensor([], dtype=torch.long), ValueError, "non-empty"),
            ("positions", torch.tensor([-1]), ValueError, "bounds"),
            ("positions", torch.tensor([3]), ValueError, "bounds"),
            ("head_index", -1, ValueError, "head_index"),
            ("head_index", 2, ValueError, "head_index"),
            ("replacement", None, TypeError, "replacement"),
            ("replacement", torch.zeros(1), ValueError, "replacement"),
        ):
            for instances in (None, 2):
                prefix = (2,) if instances is None else (2, instances)
                layer = MultiheadAttention(4, 2, n_instances=instances)
                inputs = torch.zeros(*prefix, 3, 4)
                spec = dict(
                    head_index=1,
                    positions=torch.tensor([1]),
                    replacement=torch.zeros(*prefix, 1, 4),
                )
                spec[field] = invalid
                layer.head_out_patch_spec = spec
                # when / then
                with (
                    self.subTest(field=field, invalid=invalid, instances=instances),
                    self.assertRaisesRegex(error, message),
                ):
                    layer(inputs, inputs, inputs)

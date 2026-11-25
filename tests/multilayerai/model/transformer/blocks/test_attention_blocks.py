import math
import unittest
from typing import Optional, Union

import torch
from torch.nn import functional

from multilayerai.model.transformer.blocks.attention import (
    CausalSelfAttention,
    CrossAttention,
    GlobalSelfAttention,
)


def configure_identity_projections(
    block: Union[CausalSelfAttention, CrossAttention, GlobalSelfAttention],
    width: int,
    instances: Optional[int],
) -> None:
    identity = torch.eye(width).unsqueeze(0)
    if instances is not None:
        identity = identity.unsqueeze(0).repeat(instances, 1, 1, 1)
    with torch.no_grad():
        for name in ("W_Q", "W_K", "W_V", "W_O"):
            getattr(block.mha, name).copy_(identity)


class TestAttentionBlocks(unittest.TestCase):
    def test_masked_cross_global_and_causal_attention_preserve_residual_and_normalization_order(
        self,
    ) -> None:
        # given
        inputs = torch.tensor([[[1.0, -1.0, 2.0], [3.0, 0.0, -2.0], [-1.0, 2.0, 0.0]]])
        context = torch.tensor(
            [[[2.0, 1.0, -1.0], [-1.0, 0.0, 2.0], [0.0, 2.0, 3.0], [-3.0, 0.0, -1.0]]]
        )
        for block_type in (CrossAttention, GlobalSelfAttention, CausalSelfAttention):
            for instances in (None, 2):
                states = (
                    inputs
                    if instances is None
                    else torch.stack((inputs, -inputs), dim=1)
                )
                other = (
                    context
                    if instances is None
                    else torch.stack((context, context + 0.7), dim=1)
                )
                for normalize, style, use_defaults in (
                    (True, "post", True),
                    (False, "post", False),
                    (True, "pre", False),
                ):
                    with self.subTest(
                        block=block_type.__name__,
                        instances=instances,
                        style=style,
                        normalize=normalize,
                    ):
                        if use_defaults:
                            block = block_type(3, 1, n_instances=instances)
                        else:
                            block = block_type(
                                3,
                                1,
                                n_instances=instances,
                                use_layer_norm=normalize,
                                transformer_norm_style=style,
                            )
                        configure_identity_projections(block, 3, instances)
                        scale = torch.linspace(0.5, 1.7, 3 * (instances or 1)).reshape(
                            (3,) if instances is None else (instances, 3)
                        )
                        if normalize:
                            with torch.no_grad():
                                block.layer_norm.W.copy_(scale)
                        query = (
                            functional.layer_norm(states, (3,)) * scale.unsqueeze(-2)
                            if normalize and style == "pre"
                            else states
                        )
                        keys = other if block_type is CrossAttention else query
                        padding = torch.zeros(
                            (*states.shape[:-2], 1, states.size(-2), keys.size(-2))
                        )
                        padding[..., -1] = -torch.inf
                        mask = padding.squeeze(-3)
                        if block_type is CausalSelfAttention:
                            mask = mask + torch.full((3, 3), -torch.inf).triu(1)
                        scores = (
                            (query @ keys.transpose(-1, -2)) / math.sqrt(3) + mask
                        ).softmax(-1)
                        residual = states + scores @ keys
                        expected = (
                            functional.layer_norm(residual, (3,)) * scale.unsqueeze(-2)
                            if normalize and style == "post"
                            else residual
                        )

                        # when
                        if block_type is CrossAttention:
                            output = block(states, other, padding)
                        else:
                            output = block(states, padding)

                        # then
                        self.assertEqual(output.shape, states.shape)
                        torch.testing.assert_close(output, expected)

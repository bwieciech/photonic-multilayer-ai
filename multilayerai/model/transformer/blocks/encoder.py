from typing import Optional

import torch

from multilayerai.configuration.transformer_architecture import (
    DEFAULT_FAN_P_RATIO,
    TransformerNormStyle,
)
from multilayerai.model.transformer.blocks.attention import (
    GlobalSelfAttention,
)
from multilayerai.model.transformer.blocks.feed_forward import FeedForward


class EncoderBlock(torch.nn.Module):

    def __init__(
        self,
        input_embedding_size: int,
        output_embedding_size: int,
        num_heads: int,
        ff_hidden_dim: int,
        activation: str,
        is_fanformer: bool = False,
        fan_p_ratio: float = DEFAULT_FAN_P_RATIO,
        use_layer_norm: bool = True,
        transformer_norm_style: Optional[TransformerNormStyle] = None,
        n_instances: Optional[int] = None,
        *,
        use_rotary_embeddings: bool = False,
    ) -> None:
        super().__init__()
        self.self_attention = GlobalSelfAttention(
            input_embedding_size,
            num_heads,
            n_instances,
            use_layer_norm=use_layer_norm,
            transformer_norm_style=transformer_norm_style,
            is_fanformer=is_fanformer,
            fan_p_ratio=fan_p_ratio,
            use_rotary_embeddings=use_rotary_embeddings,
        )
        self.feed_forward = FeedForward(
            input_embedding_size,
            output_embedding_size,
            ff_hidden_dim,
            activation,
            is_fanformer,
            use_layer_norm,
            transformer_norm_style,
            n_instances,
        )

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        x = self.self_attention(x, attn_mask=padding_mask)
        x = self.feed_forward(x)
        return x

from typing import Optional

import torch
from torch.nn import functional

from multilayerai.activation import get_activation_instance
from multilayerai.configuration.transformer_architecture import (
    TransformerNormStyle,
    resolve_transformer_norm_style,
)
from multilayerai.model.layers import LayerNorm, Linear


class SwiGLU(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, values = x.chunk(2, dim=-1)
        return functional.silu(gate) * values


class FeedForward(torch.nn.Module):

    def __init__(
        self,
        input_embedding_size: int,
        output_embedding_size: int,
        ff_hidden_dim: int,
        activation: str,
        is_fanformer: bool,
        use_layer_norm: bool,
        transformer_norm_style: Optional[TransformerNormStyle] = None,
        n_instances: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.transformer_norm_style = resolve_transformer_norm_style(
            transformer_norm_style, is_fanformer, use_layer_norm
        )
        self.fc_1 = Linear(
            input_embedding_size,
            2 * ff_hidden_dim if is_fanformer else ff_hidden_dim,
            n_instances,
            bias=not is_fanformer,
        )
        self.activation = (
            SwiGLU() if is_fanformer else get_activation_instance(activation)
        )
        self.fc_2 = Linear(
            ff_hidden_dim, output_embedding_size, n_instances, bias=not is_fanformer
        )
        self.layer_norm = (
            LayerNorm(output_embedding_size, n_instances)
            if use_layer_norm
            else torch.nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inputs = self.layer_norm(x) if self.transformer_norm_style == "pre" else x
        x = x + self.fc_2(self.activation(self.fc_1(inputs)))
        return self.layer_norm(x) if self.transformer_norm_style == "post" else x

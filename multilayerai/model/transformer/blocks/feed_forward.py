from typing import Literal, Optional

import torch

from multilayerai.activation import get_activation_instance
from multilayerai.model.layers import Linear, LayerNorm
from multilayerai.model.layers.fan import FourierAnalysisLayer


class FeedForward(torch.nn.Module):
    def __init__(
        self,
        input_embedding_size: int,
        output_embedding_size: int,
        ff_hidden_dim: int,
        activation: str,
        is_fan: bool,
        fan_p_ratio: Optional[float],
        use_layer_norm: bool,
        transformer_norm_style: Literal["post", "pre"] = "post",
        n_instances: Optional[int] = None,
    ):
        super().__init__()
        self.is_fan = is_fan
        self.transformer_norm_style = transformer_norm_style
        if is_fan:
            if fan_p_ratio is None:
                raise ValueError("fan_p_ratio must be specified when is_fan is 'true'")
            self.fan = FourierAnalysisLayer(
                input_embedding_size, ff_hidden_dim, n_instances, p_ratio=fan_p_ratio
            )
        else:
            self.fc_1 = Linear(input_embedding_size, ff_hidden_dim, n_instances)
            self.activation = get_activation_instance(activation)
        self.fc_2 = Linear(ff_hidden_dim, output_embedding_size, n_instances)
        self.layer_norm = (
            LayerNorm(output_embedding_size, n_instances)
            if use_layer_norm
            else torch.nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_input = x
        if self.transformer_norm_style == "pre":
            x = self.layer_norm(x)
        if self.is_fan:
            x = self.fan(x)
        else:
            x = self.fc_1(x)
            x = self.activation(x)
        x = self.fc_2(x)
        x = torch.add(x, x_input)
        if self.transformer_norm_style == "post":
            return self.layer_norm(x)
        if self.transformer_norm_style == "pre":
            return x
        raise ValueError(
            f"Unsupported transformer_norm_style: {self.transformer_norm_style}"
        )

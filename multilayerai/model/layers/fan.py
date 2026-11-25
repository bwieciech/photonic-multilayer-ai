from typing import Optional

import torch
from torch import Tensor

from multilayerai.model.layers import Linear


class FourierAnalysisLayer(torch.nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        n_instances: Optional[int] = None,
        p_ratio: float = 0.25,
    ):
        super().__init__()

        if not 0.0 < p_ratio <= 0.5:
            raise ValueError("p_ratio must be in the ]0.0, 0.5] range")

        p_out_features = int(out_features * p_ratio)
        g_out_features = out_features - 2 * p_out_features

        self.linear_p = Linear(in_features, p_out_features, n_instances)
        self.linear_g = Linear(in_features, g_out_features, n_instances)

    def forward(self, x: Tensor) -> Tensor:
        p = self.linear_p(x)
        g = torch.relu(self.linear_g(x))
        return torch.cat((torch.sin(p), torch.cos(p), g), dim=-1)

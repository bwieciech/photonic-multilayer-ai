from typing import Optional

import torch
from torch import Tensor

from multilayerai.configuration.transformer_architecture import periodic_feature_count
from multilayerai.model.layers.linear import Linear


class AttentionFourierFeatures(torch.nn.Module):
    def __init__(
        self,
        embedding_size: int,
        fan_p_ratio: float,
        n_instances: Optional[int] = None,
    ) -> None:
        super().__init__()
        periodic = periodic_feature_count(embedding_size, fan_p_ratio)
        self.phase = Linear(embedding_size, periodic, n_instances, bias=False)
        self.nonperiodic = Linear(
            embedding_size, embedding_size - 2 * periodic, n_instances
        )

    def forward(self, x: Tensor) -> Tensor:
        phase = self.phase(x)
        return torch.cat((phase.cos(), phase.sin(), self.nonperiodic(x)), dim=-1)

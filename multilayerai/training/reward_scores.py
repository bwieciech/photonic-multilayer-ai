import torch
from tensordict import tensorclass


@tensorclass
class RewardScores:
    configured_rewards: torch.Tensor
    l1_rewards: torch.Tensor
    is_finite: torch.Tensor

    def finite_configured_rewards(self) -> torch.Tensor:
        return self.configured_rewards[self.is_finite]

    def finite_l1_rewards(self) -> torch.Tensor:
        return self.l1_rewards[self.is_finite]

    def count_non_finite(self) -> int:
        return int((~self.is_finite).sum().item())

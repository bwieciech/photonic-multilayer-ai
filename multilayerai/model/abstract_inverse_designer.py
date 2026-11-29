import abc
from typing import Optional

import torch
from tensordict import tensorclass


@tensorclass
class InverseDesignerStepOutput:
    material_logits: torch.Tensor  # (batch, seq_len, num_tokens)
    thickness_mu: torch.Tensor  # (batch, seq_len, num_tokens)
    thickness_kappa: torch.Tensor  # (batch, seq_len, num_tokens)
    value: torch.Tensor  # (batch, seq_len, 1) or (batch, 1)


@tensorclass
class InverseDesignerDecodeOutput:
    materials: torch.Tensor  # (batch, num_samples, max_steps)
    thicknesses: torch.Tensor  # (batch, num_samples, max_steps)
    thicknesses_state: torch.Tensor  # (batch, num_samples, max_steps)
    log_prob_mat: torch.Tensor  # (batch, num_samples, max_steps)
    log_prob_thick: torch.Tensor  # (batch, num_samples, max_steps)
    log_prob_thick_state: torch.Tensor  # (batch, num_samples, max_steps)
    entropy: torch.Tensor  # (batch, num_samples, max_steps)
    entropy_state: torch.Tensor  # (batch, num_samples, max_steps)
    is_valid: torch.Tensor  # (batch, num_samples, max_steps) 0/1


class AbstractInverseDesigner(abc.ABC, torch.nn.Module):
    thin_film_mask: Optional[torch.Tensor]
    substrate_mask: Optional[torch.Tensor]

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("thin_film_mask", None, persistent=False)
        self.register_buffer("substrate_mask", None, persistent=False)

    @abc.abstractmethod
    def forward(
        self,
        rta_targets: torch.Tensor,  # (batch, num_wavelengths, 3), physical units
        current_materials: torch.Tensor,  # (batch, seq_len)
        current_thicknesses: torch.Tensor,  # (batch, seq_len), physical units
        action_mask: Optional[
            torch.Tensor
        ] = None,  # (batch, num_tokens) or (batch, seq_len, num_tokens)
        *,
        min_eos_step: int = 3,
    ) -> InverseDesignerStepOutput:
        """Forward pass.

        action_mask may be:
          - (batch, num_tokens) broadcast across seq_len
          - (batch, seq_len, num_tokens) for per-step masking
        """
        raise NotImplementedError

    @abc.abstractmethod
    def decode(
        self,
        rta_targets: torch.Tensor,  # (batch, num_wavelengths, 3), physical units
        greedy: bool,
        max_steps: int,
        num_samples: int = 1,
        *,
        min_eos_step: int = 3,
    ) -> InverseDesignerDecodeOutput:
        raise NotImplementedError

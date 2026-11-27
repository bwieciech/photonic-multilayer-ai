import torch
from torch import Tensor


def rotary_position_factors(projected: Tensor, sequence_length: int) -> Tensor:
    head_dim = projected.size(-1)
    dtype = torch.float64 if projected.dtype == torch.float64 else torch.float32
    pair_indices = torch.arange(head_dim // 2, device=projected.device, dtype=dtype)
    positions = torch.arange(sequence_length, device=projected.device, dtype=dtype)
    # RoFormer, Eq. (15). Compute phases before casting to the attention dtype.
    angles = torch.outer(positions, 10000.0 ** (-2 * pair_indices / head_dim))
    return torch.stack((angles.cos(), angles.sin()), dim=-1).to(projected.dtype)


def apply_rotary_position_embedding(projected: Tensor, factors: Tensor) -> Tensor:
    # Projections have layout (batch, position, [instance,] head, channel).
    values = projected.movedim(1, -2)
    cosine, sine = factors[: values.size(-2)].unbind(-1)
    paired_width = 2 * cosine.size(-1)
    even = values[..., :paired_width:2]
    odd = values[..., 1:paired_width:2]
    rotated = torch.stack(
        (even * cosine - odd * sine, even * sine + odd * cosine), dim=-1
    ).flatten(-2)
    if paired_width < values.size(-1):
        rotated = torch.cat((rotated, values[..., paired_width:]), dim=-1)
    return rotated.movedim(-2, 1)

from typing import Optional

import torch


def build_inverse_designer_action_mask(
    current_materials: torch.Tensor,
    num_tokens: int,
    padding_idx: int,
    start_of_structure_idx: int,
    end_of_structure_idx: int,
    air_material_idx: int,
    min_eos_step: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    if current_materials.ndim != 2:
        raise ValueError("current_materials must be a 2D tensor of shape (batch, seq).")
    if min_eos_step < 0:
        raise ValueError("min_eos_step must be >= 0.")

    batch_size, seq_len = current_materials.shape
    device = current_materials.device
    mask = torch.ones((batch_size, seq_len, num_tokens), device=device, dtype=dtype)
    if seq_len == 0:
        return mask

    mask[:, :, padding_idx] = 0
    mask[:, :, start_of_structure_idx] = 0

    mask[:, 0, :] = 0
    mask[:, 0, air_material_idx] = 1

    mask[:, : min(min_eos_step, seq_len), end_of_structure_idx] = 0

    step_positions = torch.arange(seq_len, device=device).unsqueeze(0)
    force_eos = (step_positions >= 2) & (current_materials == air_material_idx)
    batch_indices, step_indices = torch.where(force_eos)
    mask[batch_indices, step_indices, :] = 0
    mask[batch_indices, step_indices, end_of_structure_idx] = 1

    return mask


def build_inverse_designer_decode_step_action_mask(
    step_idx: int,
    previous_material: torch.Tensor,
    num_tokens: int,
    padding_idx: int,
    start_of_structure_idx: int,
    end_of_structure_idx: int,
    air_material_idx: int,
    min_eos_step: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    if previous_material.ndim != 1:
        raise ValueError("previous_material must be a 1D tensor of shape (batch,).")
    if step_idx < 0:
        raise ValueError("step_idx must be >= 0.")
    if min_eos_step < 0:
        raise ValueError("min_eos_step must be >= 0.")

    batch_size = int(previous_material.shape[0])
    device = previous_material.device
    mask = torch.ones((batch_size, num_tokens), device=device, dtype=dtype)

    mask[:, padding_idx] = 0
    mask[:, start_of_structure_idx] = 0

    if step_idx == 0:
        mask[:, :] = 0
        mask[:, air_material_idx] = 1
        return mask

    if step_idx < min_eos_step:
        mask[:, end_of_structure_idx] = 0

    force_eos = (step_idx >= 2) & (previous_material == air_material_idx)
    mask[force_eos] = 0
    mask[force_eos, end_of_structure_idx] = 1

    return mask

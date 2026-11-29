from typing import List, Optional, Set

import torch


def build_material_role_mask(
    indices: Optional[List[int]], num_tokens: int, excluded: Set[int], field: str
) -> torch.Tensor:
    if indices is None:
        indices = [index for index in range(num_tokens) if index not in excluded]
    if (
        not isinstance(indices, list)
        or not indices
        or any(
            type(index) is not int or not 0 <= index < num_tokens or index in excluded
            for index in indices
        )
    ):
        raise ValueError(f"{field} must contain eligible material token indices.")
    if len(set(indices)) != len(indices):
        raise ValueError(f"{field} contains duplicate material token indices.")
    mask = torch.zeros(num_tokens, dtype=torch.bool)
    mask[indices] = True
    return mask


def _build_action_mask(
    previous_material: torch.Tensor,
    positions: torch.Tensor,
    thin_film_mask: Optional[torch.Tensor],
    substrate_mask: Optional[torch.Tensor],
    num_tokens: int,
    padding_idx: int,
    start_of_structure_idx: int,
    end_of_structure_idx: int,
    air_material_idx: int,
    min_eos_step: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    if thin_film_mask is None or substrate_mask is None:
        physical_materials = torch.ones(
            num_tokens, device=previous_material.device, dtype=torch.bool
        )
        physical_materials[
            [padding_idx, start_of_structure_idx, end_of_structure_idx]
        ] = False
        if substrate_mask is None:
            substrate_mask = physical_materials
        if thin_film_mask is None:
            thin_film_mask = physical_materials.clone()
            thin_film_mask[air_material_idx] = False

    # A token's role becomes final only when the following token is chosen.
    # A substrate-only token can be offered once the next step can emit EOS.
    earliest_end = max(3, min_eos_step)
    previous_is_substrate = substrate_mask[previous_material]
    can_end = (positions >= earliest_end) & previous_is_substrate
    must_end = can_end & ~thin_film_mask[previous_material]
    next_materials = thin_film_mask | (
        (positions + 1 >= earliest_end).unsqueeze(-1) & substrate_mask
    )
    mask = ((positions > 0) & ~must_end).unsqueeze(-1) & next_materials
    mask[..., end_of_structure_idx] = can_end
    mask[..., air_material_idx] |= positions == 0
    return mask.to(dtype=dtype)


def build_inverse_designer_action_mask(
    current_materials: torch.Tensor,
    num_tokens: int,
    padding_idx: int,
    start_of_structure_idx: int,
    end_of_structure_idx: int,
    air_material_idx: int,
    min_eos_step: int,
    dtype: torch.dtype,
    thin_film_mask: Optional[torch.Tensor] = None,
    substrate_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if current_materials.ndim != 2:
        raise ValueError("current_materials must be a 2D tensor of shape (batch, seq).")
    if min_eos_step < 0:
        raise ValueError("min_eos_step must be >= 0.")

    positions = torch.arange(current_materials.size(1), device=current_materials.device)
    return _build_action_mask(
        current_materials,
        positions.unsqueeze(0),
        thin_film_mask,
        substrate_mask,
        num_tokens,
        padding_idx,
        start_of_structure_idx,
        end_of_structure_idx,
        air_material_idx,
        min_eos_step,
        dtype,
    )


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
    thin_film_mask: Optional[torch.Tensor] = None,
    substrate_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if previous_material.ndim != 1:
        raise ValueError("previous_material must be a 1D tensor of shape (batch,).")
    if step_idx < 0:
        raise ValueError("step_idx must be >= 0.")
    if min_eos_step < 0:
        raise ValueError("min_eos_step must be >= 0.")

    return _build_action_mask(
        previous_material,
        torch.tensor(step_idx, device=previous_material.device),
        thin_film_mask,
        substrate_mask,
        num_tokens,
        padding_idx,
        start_of_structure_idx,
        end_of_structure_idx,
        air_material_idx,
        min_eos_step,
        dtype,
    )

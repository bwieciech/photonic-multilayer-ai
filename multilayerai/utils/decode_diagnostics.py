from __future__ import annotations

from typing import Dict

import torch


def compute_decode_aggregate_metrics(
    materials: torch.Tensor,
    is_valid: torch.Tensor,
    padding_idx: int,
    end_of_structure_idx: int,
    air_material_idx: int,
    prefix: str = "decode_",
) -> Dict[str, float]:
    if materials.ndim != 2:
        raise ValueError("materials must be a 2D tensor of shape (batch, max_steps).")
    if is_valid.ndim != 2:
        raise ValueError("is_valid must be a 2D tensor of shape (batch, max_steps).")
    if materials.shape != is_valid.shape:
        raise ValueError("materials and is_valid must have matching shapes.")

    batch_size, max_steps = materials.shape
    if batch_size == 0 or max_steps == 0:
        return {
            f"{prefix}num_examples": float(batch_size),
            f"{prefix}invalid_rate": 0.0,
            f"{prefix}invalid_missing_air_start_rate": 0.0,
            f"{prefix}invalid_unfinished_rate": 0.0,
            f"{prefix}invalid_invalid_sequence_rate": 0.0,
            f"{prefix}length_mean": 0.0,
            f"{prefix}length_min": 0.0,
            f"{prefix}length_max": 0.0,
            f"{prefix}length_median": 0.0,
        }

    finished_mask = (materials == end_of_structure_idx).any(dim=-1)
    valid_mask = is_valid.to(dtype=torch.bool).any(dim=-1)
    missing_air_start_mask = materials[:, 0] != air_material_idx

    invalid_missing_air_start_mask = missing_air_start_mask
    invalid_unfinished_mask = (~missing_air_start_mask) & (~finished_mask)
    invalid_invalid_sequence_mask = (
        (~missing_air_start_mask) & finished_mask & (~valid_mask)
    )
    invalid_mask = (
        invalid_missing_air_start_mask
        | invalid_unfinished_mask
        | invalid_invalid_sequence_mask
    )

    lengths = (materials != padding_idx).sum(dim=-1).to(dtype=torch.float32)

    invalid_rate = float(invalid_mask.float().mean().item())

    length_min = float(lengths.min().item())
    length_max = float(lengths.max().item())
    length_mean = float(lengths.mean().item())
    length_median = float(lengths.median().item())

    return {
        f"{prefix}num_examples": float(batch_size),
        f"{prefix}invalid_rate": invalid_rate,
        f"{prefix}invalid_missing_air_start_rate": float(
            invalid_missing_air_start_mask.float().mean().item()
        ),
        f"{prefix}invalid_unfinished_rate": float(
            invalid_unfinished_mask.float().mean().item()
        ),
        f"{prefix}invalid_invalid_sequence_rate": float(
            invalid_invalid_sequence_mask.float().mean().item()
        ),
        f"{prefix}length_mean": length_mean,
        f"{prefix}length_min": length_min,
        f"{prefix}length_max": length_max,
        f"{prefix}length_median": length_median,
    }

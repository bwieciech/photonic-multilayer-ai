import math
from dataclasses import dataclass
from typing import List

import numpy as np
import torch
from numpy.typing import NDArray

from multilayerai.tmm_vectorized.differentiable_tmm import (
    differentiable_coherent_tmm_s_normal,
)


@dataclass(frozen=True)
class ThicknessPolishResult:
    l1: float
    thicknesses_um: List[float]


def simulate_stack(
    index_tensor_flat: torch.Tensor,
    interior_thicknesses: torch.Tensor,
    wavelengths: torch.Tensor,
    num_wavelengths: int,
) -> torch.Tensor:
    boundary = torch.full(
        (1,), float("inf"), dtype=torch.float64, device=interior_thicknesses.device
    )
    full_thicknesses = torch.cat((boundary, interior_thicknesses, boundary))
    thickness_rows = full_thicknesses.unsqueeze(0).expand(num_wavelengths, -1)
    spectrum = differentiable_coherent_tmm_s_normal(
        index_tensor_flat, thickness_rows, wavelengths
    )
    return torch.stack(
        (spectrum.reflectance, spectrum.transmittance, spectrum.absorptance), dim=-1
    )


def polish_thicknesses(
    index_tensor_flat: torch.Tensor,
    initial_interior_um: NDArray[float],
    target_rta: torch.Tensor,
    wavelengths: torch.Tensor,
    t_min_um: float,
    t_max_um: float,
    num_steps: int,
    learning_rate: float,
) -> ThicknessPolishResult:
    if num_steps <= 0:
        raise ValueError("num_steps must be positive.")
    if not (
        math.isfinite(t_min_um) and math.isfinite(t_max_um) and 0 <= t_min_um < t_max_um
    ):
        raise ValueError(
            "Thickness bounds must be finite, nonnegative and strictly increasing."
        )
    num_wavelengths = int(wavelengths.shape[0])
    if target_rta.shape != (num_wavelengths, 3):
        raise ValueError("target_rta must have shape (num_wavelengths, 3).")
    initial = np.clip(np.asarray(initial_interior_um, dtype=float), t_min_um, t_max_um)
    with torch.no_grad():
        spectrum = simulate_stack(
            index_tensor_flat,
            wavelengths.new_tensor(initial),
            wavelengths,
            num_wavelengths,
        )
        initial_loss = float((spectrum - target_rta).abs().mean())
    if not initial.size:
        if not math.isfinite(initial_loss):
            raise ValueError("The boundary-only structure has non-finite loss.")
        return ThicknessPolishResult(l1=initial_loss, thicknesses_um=[])

    normalized = np.clip((initial - t_min_um) / (t_max_um - t_min_um), 1e-6, 1 - 1e-6)
    logits = torch.tensor(
        np.log(normalized) - np.log1p(-normalized),
        dtype=torch.float64,
        device=wavelengths.device,
        requires_grad=True,
    )
    optimizer = torch.optim.Adam([logits], lr=learning_rate)
    best_loss = initial_loss if math.isfinite(initial_loss) else math.inf
    best_thicknesses = initial.tolist()
    for step in range(num_steps + 1):
        interior = t_min_um + torch.sigmoid(logits) * (t_max_um - t_min_um)
        simulated = simulate_stack(
            index_tensor_flat, interior, wavelengths, num_wavelengths
        )
        loss = (simulated - target_rta).abs().mean()
        loss_value = float(loss.item())
        if loss_value < best_loss:
            best_loss = loss_value
            best_thicknesses = interior.detach().cpu().tolist()
        if step < num_steps:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    if not math.isfinite(best_loss):
        raise ValueError("All simulated losses were non-finite.")
    return ThicknessPolishResult(l1=best_loss, thicknesses_um=best_thicknesses)

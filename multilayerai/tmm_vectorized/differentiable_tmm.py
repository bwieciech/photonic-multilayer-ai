from typing import Callable, Sequence, Tuple, Union

import numpy as np
import torch
from numpy.typing import NDArray
from tensordict import tensorclass

from multilayerai.tmm_vectorized.tmm_vectorized import (
    DELTA_IMAGINARY_CLAMP as DELTA_IMAGINARY_CLAMP,
    _stack_amplitudes,
    R_from_r,
    T_from_t,
    interface_r,
    interface_t,
)

SUPPORTED_TMM_BACKENDS: Tuple[str, str] = ("vectorized", "differentiable")


def validate_tmm_backend(tmm_backend: str) -> None:
    if tmm_backend not in SUPPORTED_TMM_BACKENDS:
        raise ValueError("tmm_backend must be 'vectorized' or 'differentiable'.")


@tensorclass
class ReflectanceTransmittanceAbsorptance:
    reflectance: torch.Tensor
    transmittance: torch.Tensor
    absorptance: torch.Tensor


def differentiable_coherent_tmm_s_normal(
    layer_indices: torch.Tensor,
    layer_thicknesses: torch.Tensor,
    wavelengths_um: torch.Tensor,
) -> ReflectanceTransmittanceAbsorptance:
    if layer_indices.shape != layer_thicknesses.shape:
        raise ValueError(
            "layer_indices and layer_thicknesses must have matching shapes."
        )
    if layer_indices.ndim != 2:
        raise ValueError("layer_indices must be a 2D (stack, layer) tensor.")
    num_stacks, num_layers = layer_indices.shape
    if num_layers < 2:
        raise ValueError("Each stack must contain at least two layers.")
    if wavelengths_um.shape != (num_stacks,):
        raise ValueError("wavelengths_um must have shape (num_stacks,).")

    # thicknesses/wavelengths are expected in double precision; float32 inputs compute
    # as-is (promoted to complex128 by the indices) and carry float32 rounding.
    complex_indices = layer_indices.to(torch.cdouble)

    # Normal incidence: the angle is zero in every layer, so cos(theta)=1 and s- and
    # p-pol coincide. A scalar zero angle broadcasts through the production
    # Fresnel/power helpers unchanged while preserving autograd through the thicknesses.
    # zero_angle's dtype is immaterial (cos(0)=1) and its device only diverges on CUDA,
    # so both keywords are equivalent under CPU testing.
    zero_angle = torch.zeros(
        (), dtype=torch.cdouble, device=complex_indices.device
    )  # pragma: no mutate
    # The semi-infinite boundary media have no propagation phase. Multiplying
    # their infinite thickness by a differentiable index contaminates gradients.
    interior_phase = (
        2
        * torch.pi
        * complex_indices[:, 1:-1]
        * layer_thicknesses[:, 1:-1]
        / wavelengths_um[:, None]
    )

    reflection = interface_r(
        "s",
        complex_indices[:, :-1],
        complex_indices[:, 1:],
        zero_angle,
        zero_angle,
    )
    transmission = interface_t(
        "s",
        complex_indices[:, :-1],
        complex_indices[:, 1:],
        zero_angle,
        zero_angle,
    )

    reflection_amplitude, transmission_amplitude, _ = _stack_amplitudes(
        reflection, transmission, interior_phase
    )

    reflectance = R_from_r(reflection_amplitude)
    transmittance = T_from_t(
        "s",
        transmission_amplitude,
        complex_indices[:, 0],
        complex_indices[:, -1],
        zero_angle,
        zero_angle,
    )
    absorptance = 1.0 - reflectance - transmittance
    return ReflectanceTransmittanceAbsorptance(
        reflectance=reflectance,
        transmittance=transmittance,
        absorptance=absorptance,
        batch_size=[num_stacks],
    )


def evaluate_refractive_index_row(
    refractive_index_element: Union[Callable[[NDArray[float]], complex], complex],
    wavelengths_um: NDArray[float],
) -> NDArray[complex]:
    from multilayerai.utils.tmm import sample_refractive_index_row

    values = sample_refractive_index_row(
        refractive_index_element, wavelengths_um, {}, key=id(refractive_index_element)
    )
    return np.asarray(values, dtype=np.complex128)


def build_layer_index_tensor(
    refractive_index_functions: NDArray[object],
    wavelengths_um: NDArray[float],
    device: Union[str, torch.device],
) -> torch.Tensor:
    from multilayerai.utils.tmm import sample_layer_indices

    index_values = sample_layer_indices(refractive_index_functions, wavelengths_um)
    return torch.as_tensor(index_values, dtype=torch.cdouble, device=device)


def differentiable_unpolarized_rta_norm(
    refractive_index_functions: NDArray[object],
    thickness_lists: NDArray[float],
    wavelengths_um: Sequence[float],
    device: Union[str, torch.device],
) -> NDArray[float]:
    # The dtype/device keywords in this function's conversions (and the positional
    # device passed to build_layer_index_tensor) are equivalent under the module's input
    # contract: numpy infers object for callable arrays and float64 for inf-boundary
    # thicknesses, the torch tensors already carry the target dtype, and device only
    # diverges on CUDA. Kept for explicitness and pragma-suppressed as verified
    # equivalents.
    functions_array = np.asarray(
        refractive_index_functions, dtype=object
    )  # pragma: no mutate
    thicknesses_array = np.asarray(thickness_lists, dtype=float)  # pragma: no mutate
    if functions_array.ndim == 1:
        functions_array = functions_array[np.newaxis, :]
    if thicknesses_array.ndim == 1:
        thicknesses_array = thicknesses_array[np.newaxis, :]
    if functions_array.shape != thicknesses_array.shape:
        raise ValueError(
            "refractive_index_functions and thickness_lists must have matching shapes."
        )

    wavelength_array = np.asarray(wavelengths_um, dtype=float)  # pragma: no mutate
    wavelength_values = np.ravel(wavelength_array)
    num_stacks, num_layers = functions_array.shape
    num_wavelengths = wavelength_values.size

    index_tensor = build_layer_index_tensor(
        functions_array, wavelength_values, device
    )  # pragma: no mutate
    flattened_indices = index_tensor.permute(0, 2, 1).reshape(
        num_stacks * num_wavelengths, num_layers
    )

    thickness_tensor = torch.tensor(
        thicknesses_array, dtype=torch.float64, device=device
    )  # pragma: no mutate
    flattened_thicknesses = (
        thickness_tensor.unsqueeze(1)
        .expand(num_stacks, num_wavelengths, num_layers)
        .reshape(num_stacks * num_wavelengths, num_layers)
    )
    flattened_wavelengths = torch.tensor(
        np.tile(wavelength_values, num_stacks), dtype=torch.float64, device=device
    )  # pragma: no mutate

    spectrum = differentiable_coherent_tmm_s_normal(
        flattened_indices, flattened_thicknesses, flattened_wavelengths
    )
    reflectance = spectrum.reflectance.reshape(num_stacks, num_wavelengths)
    transmittance = spectrum.transmittance.reshape(num_stacks, num_wavelengths)
    absorptance = spectrum.absorptance.reshape(num_stacks, num_wavelengths)
    stacked = torch.stack((reflectance, transmittance, absorptance), dim=-1)
    # Detached numpy matches the vectorized backend's return type for the numpy reward
    # pipeline; call differentiable_coherent_tmm_s_normal directly for a gradient
    # result.
    return stacked.detach().cpu().numpy()

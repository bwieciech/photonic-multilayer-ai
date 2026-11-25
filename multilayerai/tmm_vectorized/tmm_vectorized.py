"""
Created based on https://github.com/sbyrnes321/tmm from Steven J. Byrnes
https://arxiv.org/abs/1603.02720
"""

import sys
from typing import Collection, Dict, Optional, Union

import numpy as np
import torch

EPSILON = sys.float_info.epsilon  # typical floating-point calc error
DELTA_IMAGINARY_CLAMP = 35.0


def unpolarized_RT_vec(
    n_list, d_list, th_0, wavelengths, device: Optional[Union[str, torch.device]] = None
):
    """
    Vectorized unpolarized RT over:
      - multiple stacks  (n_list.shape=(N,L))
      - multiple angles  (th_0 could be array)
      - multiple lambda  (wavelengths could be array)
    Returns {'R': ..., 'T': ...} with shape (N, W, A).
    """
    from multilayerai.utils.tmm import sample_layer_indices

    device = torch.device("cpu" if device is None else device)
    n_list, d_list = _stack_arrays(n_list, d_list)

    th_0 = np.array(th_0, copy=False, ndmin=1)
    wavelengths = np.array(wavelengths, copy=False, ndmin=1)
    batch_size = 5_000 if device.type == "cuda" else 100
    n_rows = n_list.shape[0]
    R = np.empty((n_rows, wavelengths.size, th_0.size), dtype=float)
    T = np.empty_like(R)
    is_normal_incidence = bool(np.all(th_0 == 0))

    sample_cache = {}
    for start in range(0, n_rows, batch_size):
        end = min(start + batch_size, n_rows)

        indices = sample_layer_indices(n_list[start:end], wavelengths, sample_cache)
        s_data = _coh_tmm_sampled(
            "s", indices, d_list[start:end], th_0, wavelengths, device
        )
        if is_normal_incidence:
            R[start:end] = s_data["R"]
            T[start:end] = s_data["T"]
            continue

        p_data = _coh_tmm_sampled(
            "p", indices, d_list[start:end], th_0, wavelengths, device
        )
        R[start:end] = 0.5 * (s_data["R"] + p_data["R"])
        T[start:end] = 0.5 * (s_data["T"] + p_data["T"])

    return {"R": R, "T": T}


def coh_tmm_vec(
    pol: str,
    n_list,
    d_list,
    th_0,
    wavelengths,
    device: Optional[Union[str, torch.device]] = None,
):
    """
    Vectorized TMM over:
      - possibly multiple stacks (n_list.shape=(N,L), d_list.shape=(N,L))
      - possibly multiple angles or multiple wavelengths.
    Returns a dict with arrays of shape (N, W, A) [note: output order is (N, wavelengths, angles)].
    """
    from multilayerai.utils.tmm import sample_layer_indices

    n_list, d_list = _stack_arrays(n_list, d_list)
    th_0 = np.array(th_0, copy=False, ndmin=1)
    wavelengths = np.array(wavelengths, copy=False, ndmin=1)
    indices = sample_layer_indices(n_list, wavelengths)
    return _coh_tmm_sampled(pol, indices, d_list, th_0, wavelengths, device)


def _stack_arrays(n_list, d_list):
    n_list = np.atleast_2d(np.asarray(n_list, dtype=object))
    d_list = np.atleast_2d(np.asarray(d_list, dtype=float))
    if n_list.ndim != 2 or n_list.shape != d_list.shape or n_list.shape[1] < 2:
        raise ValueError(
            "n_list and d_list must describe matching stacks of at least two layers."
        )
    return n_list, d_list


def _coh_tmm_sampled(pol, n_list, d_list, th_0, wavelengths, device):
    N1, L, W = n_list.shape
    A = th_0.size

    # Expand dims and repeat to add the angle dimension (A)
    # n_list becomes shape (N1, L, W, A)
    n_list = np.expand_dims(n_list, axis=-1).repeat(A, axis=-1)
    # Rearrange axes so that the new shape is (N1, W, A, L) and then flatten over (N1, W, A)
    n_list = n_list.swapaxes(1, 2).swapaxes(2, 3).reshape(N1 * W * A, L)

    N_indices = np.repeat(np.arange(N1), W * A)
    d_list_flat = d_list[N_indices]  # shape: (N1 * W * A, L)
    A_indices = np.tile(np.arange(A), N1 * W)
    W_indices = np.tile(np.repeat(np.arange(W), A), N1)
    th_0_flat = th_0[A_indices]  # shape: (N1 * W * A,)
    wavelengths_flat = wavelengths[W_indices]  # shape: (N1 * W * A,)

    results = coh_tmm_flattened_stacks(
        pol,
        n_list,
        d_list_flat,
        th_0_flat,
        wavelengths_flat,
        device,
        return_intermediates=False,
    )

    # Reshape back to (N1, W, A) so that the output shape is the same as before.
    return {
        "R": results["R"].cpu().detach().numpy().reshape((N1, W, A)),
        "T": results["T"].cpu().detach().numpy().reshape((N1, W, A)),
    }


def calculate_refractive_indices(element, wls, cache):
    from multilayerai.utils.tmm import sample_refractive_index_row

    return sample_refractive_index_row(element, wls, cache, key=element)


def make_2x2_array(N, a, b, c, d, device: Optional[Union[str, torch.device]] = None):
    """
    Creates a shape-(N, 2, 2) tensor with blocks [[a, b], [c, d]].
    Similar to np.array([[a, b], [c, d]]), but batched for size N.
    """
    my_array = torch.empty((N, 2, 2), dtype=torch.cdouble, device=device)
    my_array[:, 0, 0] = a
    my_array[:, 0, 1] = b
    my_array[:, 1, 0] = c
    my_array[:, 1, 1] = d
    return my_array


def is_forward_angle(n, theta):
    """
    Decide whether wave is forward-traveling or backward-traveling,
    per https://arxiv.org/abs/1603.02720 Appendix D
    n and theta are 1D (same length).
    """
    if torch.any(n.real * n.imag < -EPSILON):
        raise ValueError(
            "For materials with gain, it's ambiguous which is incoming vs outgoing.\n"
            f"n: {n}, theta: {theta}"
        )
    ncostheta = n * torch.cos(theta)
    return torch.where(
        torch.abs(ncostheta.imag) > 100 * EPSILON,
        ncostheta.imag > 0,
        ncostheta.real > 0,
    )


def list_snell(n_list, th_0):
    """
    Returns the complex angle in each layer, from the incident angle in layer0.
    Choose the forward, decaying branch in each passive layer.
    n_list: shape (N, num_layers), each row is one stack
    th_0: scalar or shape (N,)
    returns: angles of shape (N, num_layers)
    """
    sin_in = n_list[:, 0].unsqueeze(-1) * torch.sin(th_0).unsqueeze(-1) / n_list
    angles = torch.asin(sin_in)
    # Near grazing incidence sin(th_0) can round to exactly one. In the
    # incident medium (and index-matched layers), the angle is already known.
    angles = torch.where(n_list == n_list[:, :1], th_0.reshape(-1, 1), angles)
    # The sign inside a finite layer is conventional. Use a decaying forward
    # wave in passive evanescent layers, preserving the branch for gain media.
    passive = n_list.real * n_list.imag >= -EPSILON
    flip = passive & ((n_list * torch.cos(angles)).imag < -100 * EPSILON)
    flip[:, 0] = ~is_forward_angle(n_list[:, 0], angles[:, 0])
    flip[:, -1] = ~is_forward_angle(n_list[:, -1], angles[:, -1])
    return torch.where(flip, torch.pi - angles, angles)


def interface_r(polarization, n_i, n_f, th_i, th_f):
    """
    Fresnel reflection amplitude.
    All inputs are (N,) 1D complex Tensors (same length).
    Returns shape (N,) complex.
    """
    if polarization == "s":
        num = n_i * torch.cos(th_i) - n_f * torch.cos(th_f)
        den = n_i * torch.cos(th_i) + n_f * torch.cos(th_f)
        return num / den
    elif polarization == "p":
        num = n_f * torch.cos(th_i) - n_i * torch.cos(th_f)
        den = n_f * torch.cos(th_i) + n_i * torch.cos(th_f)
        return num / den
    else:
        raise ValueError("polarization must be 's' or 'p'")


def interface_t(polarization, n_i, n_f, th_i, th_f):
    """
    Fresnel transmission amplitude.
    All inputs are (N,) 1D complex Tensors (same length).
    Returns shape (N,) complex.
    """
    if polarization == "s":
        return (
            2 * n_i * torch.cos(th_i) / (n_i * torch.cos(th_i) + n_f * torch.cos(th_f))
        )
    elif polarization == "p":
        return (
            2 * n_i * torch.cos(th_i) / (n_f * torch.cos(th_i) + n_i * torch.cos(th_f))
        )
    else:
        raise ValueError("polarization must be 's' or 'p'")


def R_from_r(r):
    """Reflected power given reflection amplitude r: |r|^2."""
    return torch.abs(r) ** 2


def _incident_flux(n_i, cosine):
    flux = (n_i * cosine).real
    return torch.where(flux == 0, EPSILON, flux)


def T_from_t(pol, t, n_i, n_f, th_i, th_f):
    """
    Transmitted power given transmission amplitude t.
    For s-pol:  T = |t|^2 * (n_f cos(th_f)) / (n_i cos(th_i))
    For p-pol:  T = |t|^2 * Re[n_f cos(th_f*)]/Re[n_i cos(th_i*)]
    """
    if pol == "s":
        return (
            (torch.abs(t) ** 2)
            * (n_f * torch.cos(th_f)).real
            / _incident_flux(n_i, torch.cos(th_i))
        )
    elif pol == "p":
        return (
            (torch.abs(t) ** 2)
            * ((n_f * torch.conj(torch.cos(th_f))).real)
            / _incident_flux(n_i, torch.cos(th_i).conj())
        )
    else:
        raise ValueError("polarization must be 's' or 'p'")


def power_entering_from_r(pol, r, n_i, th_i):
    """
    Power entering the first interface, which may differ from 1-R if the incident medium is lossy.
    """
    if pol == "s":
        top = (n_i * torch.cos(th_i) * (1 + torch.conj(r)) * (1 - r)).real
        bot = _incident_flux(n_i, torch.cos(th_i))
        return top / bot
    elif pol == "p":
        top = (n_i * torch.conj(torch.cos(th_i)) * (1 + r) * (1 - torch.conj(r))).real
        bot = _incident_flux(n_i, torch.cos(th_i).conj())
        return top / bot
    else:
        raise ValueError("polarization must be 's' or 'p'")


def _stack_amplitudes(reflection, transmission, interior_phase, return_fields=False):
    """Compose interfaces from the substrate back using decaying propagation factors.

    reflection and transmission contain the Fresnel amplitudes at each interface.
    The reflected/forward field ratio is propagated across each finite layer twice,
    and its transmitted amplitude once. This avoids exponentially growing inverse
    propagation factors in opaque stacks.
    """
    # Keep the opacity cap used by the reference TMM implementation.
    phase = torch.complex(
        interior_phase.real, interior_phase.imag.clamp(max=DELTA_IMAGINARY_CLAMP)
    )
    propagation = torch.exp(1j * phase)
    reflected = torch.zeros_like(reflection[:, 0])
    transmitted = torch.ones_like(reflected)
    field_factors = []
    for interface in range(reflection.shape[1] - 1, -1, -1):
        r = reflection[:, interface]
        denominator = 1 + r * reflected
        forward = transmission[:, interface] / denominator
        next_reflected = (r + reflected) / denominator
        if interface > 0:
            phase_factor = propagation[:, interface - 1]
            forward = forward * phase_factor
            next_reflected = next_reflected * phase_factor.square()
        if return_fields:
            field_factors.append((forward, reflected))
        transmitted = forward * transmitted
        reflected = next_reflected

    fields = None
    if return_fields:
        incident = torch.ones_like(transmitted)
        # As in tmm, the incident medium has no entry in the internal-field list.
        values = [torch.zeros_like(torch.stack((incident, incident), dim=-1))]
        for forward, reverse_ratio in reversed(field_factors):
            incident = incident * forward
            values.append(torch.stack((incident, incident * reverse_ratio), dim=-1))
        fields = torch.stack(values, dim=1)
    return reflected, transmitted, fields


def coh_tmm_flattened_stacks(
    pol: str,
    n_list: Collection[complex],
    d_list: Collection[float],
    th_0: Collection[float],
    wavelengths: Collection[float],
    device: Optional[Union[str, torch.device]] = None,
    return_intermediates: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Main coherent TMM single-stack function, rewritten in PyTorch.
    All returned arrays/tensors are in PyTorch.

    Args:
        pol: 's' or 'p'
        n_list: shape (N, num_layers), complex or real→complex
        d_list: shape (N, num_layers), real
        th_0: scalar (float) or shape (N,) [incident angle in layer0]
        wavelengths: shape (N,) [vacuum wavelength]
        device: torch device
    """
    n_list = torch.tensor(
        n_list, dtype=torch.cdouble, requires_grad=False, device=device
    )
    d_list = torch.tensor(
        d_list, dtype=torch.float64, requires_grad=False, device=device
    )
    wavelengths = torch.tensor(
        wavelengths, dtype=torch.float64, requires_grad=False, device=device
    )
    th_0 = torch.tensor(th_0, dtype=torch.cdouble, requires_grad=False, device=device)

    if torch.any(~torch.isinf(d_list[:, 0])) or torch.any(~torch.isinf(d_list[:, -1])):
        raise ValueError("d_list must start and end with inf (semi-inf media).")
    test_imag = (n_list[:, 0] * torch.sin(th_0)).imag
    if torch.any(torch.abs(test_imag) > 100 * EPSILON):
        raise ValueError("Check that n0 * sin(th0) is real!")
    forward0 = is_forward_angle(n_list[:, 0], th_0)
    if not torch.all(forward0):
        raise ValueError("Incident angle is not forward traveling?!")

    # Compute angles in each layer => (N, num_layers)
    th_list = list_snell(n_list, th_0)
    kz_list = 2 * torch.pi * n_list * torch.cos(th_list) / wavelengths[:, None]
    interior_phase = kz_list[:, 1:-1] * d_list[:, 1:-1]

    r_ij = interface_r(
        pol, n_list[:, :-1], n_list[:, 1:], th_list[:, :-1], th_list[:, 1:]
    )
    t_ij = interface_t(
        pol, n_list[:, :-1], n_list[:, 1:], th_list[:, :-1], th_list[:, 1:]
    )

    r_amp, t_amp, vw_list = _stack_amplitudes(
        r_ij, t_ij, interior_phase, return_fields=return_intermediates
    )
    R = R_from_r(r_amp)
    T = T_from_t(pol, t_amp, n_list[:, 0], n_list[:, -1], th_0, th_list[:, -1])
    if not return_intermediates:
        return {"R": R, "T": T}

    power_entering = power_entering_from_r(pol, r_amp, n_list[:, 0], th_0)

    return {
        "r": r_amp,
        "t": t_amp,
        "R": R,
        "T": T,
        "power_entering": power_entering,
        "vw_list": vw_list,
        "kz_list": kz_list,
        "th_list": th_list,
        "pol": pol,
        "n_list": n_list,
        "d_list": d_list,
        "th_0": th_0,
        "wavelengths": wavelengths,
    }

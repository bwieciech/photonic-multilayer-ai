from copy import copy
from typing import Callable, Dict, Iterable, List, Literal, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from multilayerai.tmm_vectorized.differentiable_tmm import (
    differentiable_unpolarized_rta_norm,
    validate_tmm_backend,
)
from multilayerai.tmm_vectorized.tmm_vectorized import unpolarized_RT_vec
from multilayerai.utils.padding import preprocess_differing_length_sequences_for_tmm


def _material_values(material, wavelengths, cache, key):
    if not callable(material):
        return material
    if key not in cache:
        # Dispersion functions may reuse a working array for their output.
        cache[key] = copy(material(wavelengths))
    return cache[key]


def sample_refractive_index_row(material, wavelengths, cache, key):
    """Sample one material, broadcasting a scalar response across the grid."""
    values = _material_values(material, wavelengths, cache, key)
    return np.full(wavelengths.shape, values) if np.ndim(values) == 0 else values


def sample_layer_indices(
    materials: NDArray, wavelengths_um: NDArray, cache: dict | None = None
) -> NDArray[np.complex128]:
    """Build (stack, layer, wavelength) indices; share the cache only on this grid."""
    if cache is None:
        cache = {}
    num_stacks, num_layers = materials.shape
    indices = np.empty(
        (num_stacks, num_layers, wavelengths_um.size), dtype=np.complex128
    )
    for position, material in np.ndenumerate(materials):
        # The input stacks keep each callable alive for the whole solve. Using
        # identity also supports unhashable callables. Assignment broadcasts scalars.
        indices[position] = _material_values(
            material, wavelengths_um, cache, id(material)
        )
    return indices


def extract_structures(
    materials_sequence: NDArray[int],
    thicknesses_sequence: NDArray[float],
    end_of_structure_idx: int,
    indices_to_alias: Dict[int, str],
    air_alias: str = "Air",
) -> Tuple[List[bool], List[List[str]], List[List[float]]]:
    batch_size, sequence_length = materials_sequence.shape
    is_valid_list: List[bool] = []
    aliases_sequences: List[List[str]] = []
    thicknesses_sequences: List[List[float]] = []

    for idx in range(batch_size):
        materials_row = materials_sequence[idx]
        thicknesses_row = thicknesses_sequence[idx]

        eos_indices = np.where(materials_row == end_of_structure_idx)[0]
        has_eos = len(eos_indices) > 0
        eos_pos = int(eos_indices[0]) if has_eos else sequence_length
        is_valid_list.append(has_eos)

        materials_trimmed = materials_row[:eos_pos]
        thicknesses_trimmed = thicknesses_row[:eos_pos]

        filtered_aliases: List[str] = []
        filtered_thicknesses: List[float] = []
        for token, thickness in zip(
            materials_trimmed.tolist(), thicknesses_trimmed.tolist()
        ):
            alias = indices_to_alias[token]
            filtered_aliases.append(alias)
            filtered_thicknesses.append(thickness)

        if len(filtered_aliases) == 0:
            aliases_out = [air_alias, air_alias]
            thicknesses_out = [np.inf, np.inf]
        else:
            interior_aliases = filtered_aliases[:-1]
            interior_thicknesses = filtered_thicknesses[:-1]
            substrate_alias = filtered_aliases[-1]
            aliases_out = [air_alias] + interior_aliases + [substrate_alias]
            thicknesses_out = [np.inf] + interior_thicknesses + [np.inf]

        aliases_sequences.append(aliases_out)
        thicknesses_sequences.append(thicknesses_out)

    return is_valid_list, aliases_sequences, thicknesses_sequences


def compute_rta_norm(
    n_funcs: NDArray[object],
    d_lists: NDArray[float],
    wavelengths_um: Iterable[float],
    device: str,
    tmm_backend: Literal["vectorized", "differentiable"] = "vectorized",
) -> NDArray[float]:
    validate_tmm_backend(tmm_backend)
    if tmm_backend == "differentiable":
        return differentiable_unpolarized_rta_norm(
            n_funcs,
            d_lists,
            list(wavelengths_um),
            device=device,
        )
    results = unpolarized_RT_vec(
        n_funcs,
        d_lists,
        th_0=0.0,
        wavelengths=wavelengths_um,
        device=device,
    )
    R = results["R"].squeeze(-1)
    T = results["T"].squeeze(-1)
    A = 1 - R - T
    return np.stack((R, T, A), axis=-1)


def preprocess_model_outputs_for_tmm(
    materials_sequence: NDArray[int],
    thicknesses_sequence: NDArray[float],
    start_of_structure_idx: int,
    end_of_structure_idx: int,
    padding_idx: int,
    indices_to_alias: Dict[int, str],
    refractive_indices_by_alias: Dict[str, Callable[[float], complex]],
    air_alias: str = "Air",
) -> Tuple[NDArray[object], NDArray[float]]:
    """
    Convert token + thickness sequences into alias/thickness sequences suitable for vectorized TMM.

    Expected token layout (per sample) is conceptually:
        <SOS>, m0, m1, ..., m_{K-1}, <EOS>, <PAD>...

    Important semantics:
    - `<SOS>` and `<EOS>` are *markers*, not physical layers.
    - The physical TMM stack is formed from material tokens strictly between `<SOS>` and `<EOS>`.
    - The first material token after `<SOS>` (m0, typically Air) is treated as the semi-infinite incident medium
      (thickness forced to `np.inf`).
    - The last material token immediately preceding `<EOS>` (m_{K-1}) is treated as the semi-infinite substrate
      (thickness forced to `np.inf`).
    - Any `<PAD>` tokens must appear only after `<EOS>`; `<PAD>` between `<SOS>` and `<EOS>` is invalid.

    Notes:
    - Thicknesses are used only for interior layers; boundary thicknesses are overridden to `np.inf`.
    - Inputs may be shaped `[B, L]` or `[B, S, L]`; in the latter case samples are flattened to `[B*S, L]`.
    """
    materials_array = np.asarray(materials_sequence)
    thicknesses_array = np.asarray(thicknesses_sequence)
    if materials_array.shape != thicknesses_array.shape:
        raise ValueError(
            "materials_sequence and thicknesses_sequence must have matching shapes."
        )
    if materials_array.ndim == 3:
        batch_size, num_samples, sequence_length = materials_array.shape
        materials_array = materials_array.reshape(
            batch_size * num_samples, sequence_length
        )
        thicknesses_array = thicknesses_array.reshape(
            batch_size * num_samples, sequence_length
        )
    elif materials_array.ndim != 2:
        raise ValueError(
            "materials_sequence must be a 2D or 3D array of token indices."
        )

    if materials_array.shape[1] < 3:
        raise ValueError(
            "materials_sequence is too short to contain <SOS>, layers and <EOS>."
        )

    if np.any(materials_array[:, 0] != start_of_structure_idx):
        raise ValueError("materials_sequence must start with the <SOS> token.")

    eos_mask = materials_array == end_of_structure_idx
    if not eos_mask.any(axis=1).all():
        raise ValueError("materials_sequence must contain the <EOS> token.")
    first_eos = eos_mask.argmax(axis=1)
    if np.any(first_eos < 3):
        raise ValueError(
            "materials_sequence must contain at least two material tokens between <SOS> and <EOS>."
        )

    alias_sequences: List[List[str]] = []
    thickness_sequences: List[List[float]] = []
    for row_index, eos_index in enumerate(first_eos.tolist()):
        materials_row = materials_array[row_index]
        thicknesses_row = thicknesses_array[row_index]
        materials_trimmed = materials_row[1:eos_index]
        thicknesses_trimmed = thicknesses_row[1:eos_index]

        if np.any(materials_trimmed == start_of_structure_idx):
            raise ValueError("materials_sequence contains duplicate <SOS> tokens.")
        if np.any(materials_trimmed == padding_idx):
            raise ValueError("<PAD> tokens are only allowed after the <EOS> token.")

        material_indices = materials_trimmed.astype(int).tolist()
        missing_tokens = [
            token for token in material_indices if token not in indices_to_alias
        ]
        if missing_tokens:
            raise ValueError(
                "materials_sequence contains token(s) not in indices_to_alias between <SOS> and <EOS>: "
                f"{sorted(set(missing_tokens))}"
            )

        aliases = [indices_to_alias[token] for token in material_indices]
        output_thicknesses: List[float] = []
        for idx, thickness in enumerate(thicknesses_trimmed.astype(float).tolist()):
            if idx == 0 or idx == len(material_indices) - 1:
                output_thicknesses.append(np.inf)
            else:
                output_thicknesses.append(float(thickness))

        alias_sequences.append(aliases)
        thickness_sequences.append(output_thicknesses)

    missing_aliases = sorted(
        {
            alias
            for alias_sequence in alias_sequences
            for alias in alias_sequence
            if alias not in refractive_indices_by_alias
        }
    )
    if missing_aliases:
        raise ValueError(f"Missing refractive indices for aliases: {missing_aliases}")

    return preprocess_differing_length_sequences_for_tmm(
        alias_sequences, thickness_sequences, refractive_indices_by_alias
    )


def reshape_rta_to_batch_wavelength_channel(array: NDArray[float]) -> NDArray[float]:
    if array.ndim == 3:
        if array.shape[-1] != 3:
            raise ValueError(f"Invalid RTA shape: {array.shape}")
        return array
    if array.ndim == 2:
        if array.shape[-1] == 3:
            return array.reshape(array.shape[0], 1, 3)
        if array.shape[-1] % 3 != 0:
            raise ValueError(f"Invalid RTA shape: {array.shape}")
        return array.reshape(array.shape[0], array.shape[-1] // 3, 3)
    raise ValueError(f"Invalid RTA shape: {array.shape}")


def finite_spectrum_mask(sim_rta: NDArray[float]) -> NDArray[bool]:
    simulated_array = reshape_rta_to_batch_wavelength_channel(
        np.asarray(sim_rta, dtype=float)
    )
    return np.isfinite(simulated_array).all(axis=(1, 2))


def _apply_validity_penalties(
    reward: NDArray[float],
    is_valid: Optional[NDArray[bool]],
    is_finished: Optional[NDArray[bool]],
    invalid_penalty: float,
    unfinished_penalty: float,
) -> NDArray[float]:
    if invalid_penalty != 0.0:
        if is_valid is None:
            raise ValueError(
                "is_valid must be provided when invalid_penalty is non-zero."
            )
        valid_mask = np.ravel(np.asarray(is_valid, dtype=bool))
        if valid_mask.shape != reward.shape:
            raise ValueError("is_valid must match the batch dimension of the reward.")
        reward = reward + (~valid_mask) * invalid_penalty

    if unfinished_penalty != 0.0:
        if is_finished is None:
            raise ValueError(
                "is_finished must be provided when unfinished_penalty is non-zero."
            )
        finished_mask = np.ravel(np.asarray(is_finished, dtype=bool))
        if finished_mask.shape != reward.shape:
            raise ValueError(
                "is_finished must match the batch dimension of the reward."
            )
        reward = reward + (~finished_mask) * unfinished_penalty

    return reward


def compute_reward(
    target_rta: NDArray[float],
    sim_rta: NDArray[float],
    reward_mode: str = "l1",
    l1_weight: float = 1.0,
    shape_weight: float = 0.5,
    band_weight: float = 0.5,
) -> NDArray[float]:
    if reward_mode == "shape_aware":
        return compute_shape_aware_reward(
            target_rta,
            sim_rta,
            l1_weight=l1_weight,
            shape_weight=shape_weight,
        )
    if reward_mode == "band_contrast":
        return compute_band_contrast_reward(
            target_rta,
            sim_rta,
            l1_weight=l1_weight,
            shape_weight=shape_weight,
            band_weight=band_weight,
        )
    if reward_mode == "l1":
        return compute_l1_reward(target_rta, sim_rta)
    raise ValueError(f"Unknown reward_mode: {reward_mode}")


def compute_band_contrast_reward(
    target_rta: NDArray[float],
    sim_rta: NDArray[float],
    is_valid: Optional[NDArray[bool]] = None,
    is_finished: Optional[NDArray[bool]] = None,
    invalid_penalty: float = 0.0,
    unfinished_penalty: float = 0.0,
    l1_weight: float = 1.0,
    shape_weight: float = 0.5,
    band_weight: float = 0.5,
    epsilon: float = 1e-6,
) -> NDArray[float]:
    """
    Shape-aware reward plus a target-adaptive band term that directly penalizes
    out-of-band error. For each channel, the target's own wavelengths are split into
    a HIGH band (target above its per-channel median) and a LOW band (below). The band
    term rewards matching the mean level in each band, which explicitly punishes
    out-of-band leakage that the shape-cosine term alone tolerates. Fully target-agnostic:
    the bands are derived from each target, so it generalizes across all target families.
    """
    target_array = reshape_rta_to_batch_wavelength_channel(
        np.asarray(target_rta, dtype=float)
    )
    simulated_array = reshape_rta_to_batch_wavelength_channel(
        np.asarray(sim_rta, dtype=float)
    )
    if target_array.shape != simulated_array.shape:
        raise ValueError(
            f"Target and simulated RTA shapes must match. Got {target_array.shape} and {simulated_array.shape}."
        )

    shape_reward = compute_shape_aware_reward(
        target_array,
        simulated_array,
        l1_weight=l1_weight,
        shape_weight=shape_weight,
        epsilon=epsilon,
    )

    median = np.median(target_array, axis=1, keepdims=True)
    high_mask = target_array >= median
    low_mask = ~high_mask

    def _masked_band_error(mask: NDArray[bool]) -> NDArray[float]:
        weighted = mask.astype(float)
        count = weighted.sum(axis=1)
        target_mean = (target_array * weighted).sum(axis=1) / (count + epsilon)
        sim_mean = (simulated_array * weighted).sum(axis=1) / (count + epsilon)
        return np.abs(target_mean - sim_mean)

    high_error = _masked_band_error(high_mask)
    low_error = _masked_band_error(low_mask)
    channel_variance = target_array.var(axis=1)
    weight_sum = channel_variance.sum(axis=1)
    band_error = ((high_error + low_error) * channel_variance).sum(axis=1) / (
        weight_sum + epsilon
    )

    reward = shape_reward - band_weight * band_error
    return _apply_validity_penalties(
        reward, is_valid, is_finished, invalid_penalty, unfinished_penalty
    )


def compute_shape_aware_reward(
    target_rta: NDArray[float],
    sim_rta: NDArray[float],
    is_valid: Optional[NDArray[bool]] = None,
    is_finished: Optional[NDArray[bool]] = None,
    invalid_penalty: float = 0.0,
    unfinished_penalty: float = 0.0,
    l1_weight: float = 1.0,
    shape_weight: float = 0.5,
    epsilon: float = 1e-6,
) -> NDArray[float]:
    """
    Reward = -l1_weight * mean|target - sim| + shape_weight * variance_weighted_shape_match.

    The shape term is a per-channel cosine similarity between the wavelength-deviation
    (spectrum minus its own wavelength-mean) of target and simulation, weighted by the
    target channel variance. A flat / mean-valued prediction has zero deviation and thus
    zero shape score, which removes the deceptive optimum that plain L1 rewards. A
    prediction with the correct band location but low amplitude still earns shape credit,
    matching the visual "descent" quality signal.
    """
    target_array = reshape_rta_to_batch_wavelength_channel(
        np.asarray(target_rta, dtype=float)
    )
    simulated_array = reshape_rta_to_batch_wavelength_channel(
        np.asarray(sim_rta, dtype=float)
    )
    if target_array.shape != simulated_array.shape:
        raise ValueError(
            f"Target and simulated RTA shapes must match. Got {target_array.shape} and {simulated_array.shape}."
        )

    l1_distance = np.abs(target_array - simulated_array).mean(axis=(1, 2))

    target_deviation = target_array - target_array.mean(axis=1, keepdims=True)
    sim_deviation = simulated_array - simulated_array.mean(axis=1, keepdims=True)
    dot = (target_deviation * sim_deviation).sum(axis=1)
    target_norm = np.sqrt((target_deviation**2).sum(axis=1))
    sim_norm = np.sqrt((sim_deviation**2).sum(axis=1))
    channel_cosine = dot / (target_norm * sim_norm + epsilon)

    channel_variance = target_array.var(axis=1)
    weight_sum = channel_variance.sum(axis=1)
    shape_score = (channel_cosine * channel_variance).sum(axis=1) / (
        weight_sum + epsilon
    )

    reward = -l1_weight * l1_distance + shape_weight * shape_score
    return _apply_validity_penalties(
        reward, is_valid, is_finished, invalid_penalty, unfinished_penalty
    )


def compute_l1_reward(
    target_rta: NDArray[float],
    sim_rta: NDArray[float],
    is_valid: Optional[NDArray[bool]] = None,
    is_finished: Optional[NDArray[bool]] = None,
    invalid_penalty: float = 0.0,
    unfinished_penalty: float = 0.0,
) -> NDArray[float]:
    target_array = reshape_rta_to_batch_wavelength_channel(
        np.asarray(target_rta, dtype=float)
    )
    simulated_array = reshape_rta_to_batch_wavelength_channel(
        np.asarray(sim_rta, dtype=float)
    )
    if target_array.shape != simulated_array.shape:
        raise ValueError(
            f"Target and simulated RTA shapes must match. Got {target_array.shape} and {simulated_array.shape}."
        )

    l1_distance = np.abs(target_array - simulated_array).mean(axis=(1, 2))
    reward = -l1_distance

    if invalid_penalty != 0.0:
        if is_valid is None:
            raise ValueError(
                "is_valid must be provided when invalid_penalty is non-zero."
            )
        valid_mask = np.asarray(is_valid, dtype=bool).reshape(-1)
        if valid_mask.shape != reward.shape:
            raise ValueError("is_valid must match the batch dimension of the reward.")
        reward = reward + (~valid_mask).astype(float) * float(invalid_penalty)

    if unfinished_penalty != 0.0:
        if is_finished is None:
            raise ValueError(
                "is_finished must be provided when unfinished_penalty is non-zero."
            )
        finished_mask = np.asarray(is_finished, dtype=bool).reshape(-1)
        if finished_mask.shape != reward.shape:
            raise ValueError(
                "is_finished must match the batch dimension of the reward."
            )
        reward = reward + (~finished_mask).astype(float) * float(unfinished_penalty)

    return reward

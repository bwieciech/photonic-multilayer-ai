from typing import Callable, Dict, List

import numpy as np

from multilayerai.targets.rendered_motifs.bounds import MultiCavityParameterBounds
from multilayerai.targets.rendered_motifs.common import (
    RenderedMotifStructure,
    RenderedMotifTemplate,
    add_layer_thickness_params,
    build_air_boundary_structure,
    get_layer_thicknesses_um,
    get_material_alias,
    get_param_as_int,
    require_template,
    sample_choice_index,
    sample_integer_choice,
    sample_uniform,
)
from multilayerai.targets.target_families import TargetParams


def sample_multi_cavity_params(
    rng: np.random.Generator,
    bounds: MultiCavityParameterBounds,
    refractive_indices_by_alias: Dict[str, Callable[[float], complex]],
) -> TargetParams:
    center_wavelength_um = sample_uniform(rng, bounds.center_wavelength_um)
    cavity_count = sample_integer_choice(rng, bounds.cavity_counts.choices)
    metal_material_index = sample_choice_index(rng, len(bounds.metal_materials.choices))
    spacer_material_index = sample_choice_index(
        rng, len(bounds.spacer_materials.choices)
    )
    back_material_index = sample_choice_index(rng, len(bounds.back_materials.choices))
    detuning_fraction = sample_uniform(rng, bounds.detuning_fraction)
    metal_material = bounds.metal_materials.choices[metal_material_index]
    spacer_material = bounds.spacer_materials.choices[spacer_material_index]
    back_material = bounds.back_materials.choices[back_material_index]
    if cavity_count == 1:
        relative_offsets = np.zeros(1, dtype=float)
    else:
        relative_offsets = np.linspace(
            -detuning_fraction,
            detuning_fraction,
            cavity_count,
        )

    thicknesses_um: List[float] = []
    for cavity_index, relative_offset in enumerate(relative_offsets):
        thicknesses_um.append(sample_uniform(rng, bounds.metal_thickness_um))
        detuned_center_um = center_wavelength_um * (1.0 + float(relative_offset))
        right_metal_material = (
            metal_material if cavity_index < cavity_count - 1 else back_material
        )
        cavity_thickness_um = calculate_phase_matched_mim_cavity_thickness_um(
            resonance_wavelength_um=detuned_center_um,
            refractive_index_wavelength_um=center_wavelength_um,
            spacer_refractive_index_function=refractive_indices_by_alias[
                spacer_material
            ],
            left_metal_refractive_index_function=refractive_indices_by_alias[
                metal_material
            ],
            right_metal_refractive_index_function=refractive_indices_by_alias[
                right_metal_material
            ],
        )
        # Target-only cavity spacers may exceed the decoder's 0.5-um layer cap.
        thicknesses_um.append(
            cavity_thickness_um * sample_uniform(rng, bounds.spacer_jitter)
        )
    thicknesses_um.append(sample_uniform(rng, bounds.back_thickness_um))
    return add_layer_thickness_params(
        params={
            "template_id": int(RenderedMotifTemplate.MULTI_CAVITY),
            "center": center_wavelength_um,
            "cavity_count": cavity_count,
            "metal_material_index": metal_material_index,
            "spacer_material_index": spacer_material_index,
            "back_material_index": back_material_index,
            "detuning_fraction": detuning_fraction,
        },
        thicknesses_um=thicknesses_um,
    )


def build_multi_cavity_structure(
    params: TargetParams,
    bounds: MultiCavityParameterBounds,
) -> RenderedMotifStructure:
    require_template(
        params=params,
        expected_template=RenderedMotifTemplate.MULTI_CAVITY,
    )
    cavity_count = get_param_as_int(params=params, key="cavity_count")
    if cavity_count not in bounds.cavity_counts.choices:
        raise ValueError(
            "cavity_count must be one of the configured choices. "
            f"Received {cavity_count}."
        )
    metal_material = get_material_alias(
        params=params,
        key="metal_material_index",
        material_choices=bounds.metal_materials.choices,
    )
    spacer_material = get_material_alias(
        params=params,
        key="spacer_material_index",
        material_choices=bounds.spacer_materials.choices,
    )
    back_material = get_material_alias(
        params=params,
        key="back_material_index",
        material_choices=bounds.back_materials.choices,
    )
    finite_aliases = [metal_material, spacer_material] * cavity_count + [back_material]
    thicknesses_um = get_layer_thicknesses_um(
        params=params,
        num_layers=2 * cavity_count + 1,
    )
    return build_air_boundary_structure(
        finite_aliases=finite_aliases,
        finite_thicknesses_um=thicknesses_um,
    )


def calculate_phase_matched_mim_cavity_thickness_um(
    resonance_wavelength_um: float,
    refractive_index_wavelength_um: float,
    spacer_refractive_index_function: Callable[[float], complex],
    left_metal_refractive_index_function: Callable[[float], complex],
    right_metal_refractive_index_function: Callable[[float], complex],
) -> float:
    spacer_refractive_index = _get_finite_refractive_index(
        refractive_index_function=spacer_refractive_index_function,
        wavelength_um=refractive_index_wavelength_um,
        material_role="spacer",
    )
    left_metal_refractive_index = _get_finite_refractive_index(
        refractive_index_function=left_metal_refractive_index_function,
        wavelength_um=refractive_index_wavelength_um,
        material_role="left metal",
    )
    right_metal_refractive_index = _get_finite_refractive_index(
        refractive_index_function=right_metal_refractive_index_function,
        wavelength_um=refractive_index_wavelength_um,
        material_role="right metal",
    )
    left_reflection_phase = _spacer_to_metal_reflection_phase(
        spacer_refractive_index,
        left_metal_refractive_index,
    )
    right_reflection_phase = _spacer_to_metal_reflection_phase(
        spacer_refractive_index,
        right_metal_refractive_index,
    )
    propagation_phase = 4.0 * np.pi - (left_reflection_phase + right_reflection_phase)
    return float(
        resonance_wavelength_um
        * propagation_phase
        / (4.0 * np.pi * float(np.real(spacer_refractive_index)))
    )


def _get_finite_refractive_index(
    refractive_index_function: Callable[[float], complex],
    wavelength_um: float,
    material_role: str,
) -> complex:
    refractive_index = complex(refractive_index_function(wavelength_um))
    if not np.isfinite(refractive_index.real) or not np.isfinite(refractive_index.imag):
        raise ValueError(f"MIM {material_role} must have a finite refractive index.")
    if material_role == "spacer" and refractive_index.real <= 0.0:
        raise ValueError("MIM spacer must have a positive real refractive index.")
    return refractive_index


def _spacer_to_metal_reflection_phase(
    spacer_refractive_index: complex,
    metal_refractive_index: complex,
) -> float:
    reflection_coefficient = (spacer_refractive_index - metal_refractive_index) / (
        spacer_refractive_index + metal_refractive_index
    )
    return float(np.mod(np.angle(reflection_coefficient), 2.0 * np.pi))

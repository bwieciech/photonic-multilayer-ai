from typing import Callable, Dict, List

import numpy as np

from multilayerai.targets.rendered_motifs.bounds import TammParameterBounds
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
    sample_jittered_quarter_wave_thickness_um,
    sample_uniform,
)
from multilayerai.targets.target_families import TargetParams


def sample_tamm_params(
    rng: np.random.Generator,
    bounds: TammParameterBounds,
    refractive_indices_by_alias: Dict[str, Callable[[float], complex]],
) -> TargetParams:
    center_wavelength_um = sample_uniform(rng, bounds.center_wavelength_um)
    pair_count = sample_integer_choice(rng, bounds.pair_counts.choices)
    high_material_index = sample_choice_index(
        rng, len(bounds.high_index_materials.choices)
    )
    low_material_index = sample_choice_index(
        rng, len(bounds.low_index_materials.choices)
    )
    back_material_index = sample_choice_index(rng, len(bounds.back_materials.choices))
    high_material = bounds.high_index_materials.choices[high_material_index]
    low_material = bounds.low_index_materials.choices[low_material_index]

    thicknesses_um: List[float] = []
    for _ in range(pair_count):
        thicknesses_um.append(
            _sample_tamm_layer_thickness_um(
                rng=rng,
                center_wavelength_um=center_wavelength_um,
                refractive_index_function=refractive_indices_by_alias[high_material],
                bounds=bounds,
            )
        )
        thicknesses_um.append(
            _sample_tamm_layer_thickness_um(
                rng=rng,
                center_wavelength_um=center_wavelength_um,
                refractive_index_function=refractive_indices_by_alias[low_material],
                bounds=bounds,
            )
        )
    thicknesses_um.append(
        _sample_tamm_layer_thickness_um(
            rng=rng,
            center_wavelength_um=center_wavelength_um,
            refractive_index_function=refractive_indices_by_alias[high_material],
            bounds=bounds,
        )
    )
    thicknesses_um.append(
        _require_trainer_thickness_um(
            sample_uniform(rng, bounds.back_thickness_um)
            * sample_uniform(rng, bounds.thickness_jitter)
        )
    )
    return add_layer_thickness_params(
        params={
            "template_id": int(RenderedMotifTemplate.TAMM),
            "center": center_wavelength_um,
            "pair_count": pair_count,
            "high_material_index": high_material_index,
            "low_material_index": low_material_index,
            "back_material_index": back_material_index,
        },
        thicknesses_um=thicknesses_um,
    )


def build_tamm_structure(
    params: TargetParams,
    bounds: TammParameterBounds,
) -> RenderedMotifStructure:
    require_template(params=params, expected_template=RenderedMotifTemplate.TAMM)
    pair_count = get_param_as_int(params=params, key="pair_count")
    if pair_count not in bounds.pair_counts.choices:
        raise ValueError(
            "pair_count must be one of the configured choices. "
            f"Received {pair_count}."
        )
    high_material = get_material_alias(
        params=params,
        key="high_material_index",
        material_choices=bounds.high_index_materials.choices,
    )
    low_material = get_material_alias(
        params=params,
        key="low_material_index",
        material_choices=bounds.low_index_materials.choices,
    )
    back_material = get_material_alias(
        params=params,
        key="back_material_index",
        material_choices=bounds.back_materials.choices,
    )
    finite_aliases = [high_material, low_material] * pair_count + [
        high_material,
        back_material,
    ]
    thicknesses_um = get_layer_thicknesses_um(
        params=params,
        num_layers=2 * pair_count + 2,
    )
    return build_air_boundary_structure(
        finite_aliases=finite_aliases,
        finite_thicknesses_um=thicknesses_um,
    )


def _sample_tamm_layer_thickness_um(
    rng: np.random.Generator,
    center_wavelength_um: float,
    refractive_index_function: Callable[[float], complex],
    bounds: TammParameterBounds,
) -> float:
    return _require_trainer_thickness_um(
        sample_jittered_quarter_wave_thickness_um(
            rng=rng,
            center_wavelength_um=center_wavelength_um,
            refractive_index_function=refractive_index_function,
            jitter_range=bounds.thickness_jitter,
            enforce_trainer_bounds=False,
        )
    )


def _require_trainer_thickness_um(thickness_um: float) -> float:
    if thickness_um < 0.01 or thickness_um > 0.50:
        raise ValueError(
            "Tamm finite-layer thickness must stay within [0.01, 0.5] um. "
            f"Received {thickness_um}."
        )
    return float(thickness_um)

from typing import Callable, Dict

import numpy as np

from multilayerai.targets.rendered_motifs.bounds import SalisburyParameterBounds
from multilayerai.targets.rendered_motifs.common import (
    RenderedMotifStructure,
    RenderedMotifTemplate,
    add_layer_thickness_params,
    build_air_boundary_structure,
    get_layer_thicknesses_um,
    get_material_alias,
    require_template,
    sample_choice_index,
    sample_jittered_quarter_wave_thickness_um,
    sample_uniform,
)
from multilayerai.targets.target_families import TargetParams


def sample_salisbury_params(
    rng: np.random.Generator,
    bounds: SalisburyParameterBounds,
    refractive_indices_by_alias: Dict[str, Callable[[float], complex]],
) -> TargetParams:
    center_wavelength_um = sample_uniform(rng, bounds.center_wavelength_um)
    top_material_index = sample_choice_index(rng, len(bounds.top_materials.choices))
    spacer_material_index = sample_choice_index(
        rng, len(bounds.spacer_materials.choices)
    )
    back_material_index = sample_choice_index(rng, len(bounds.back_materials.choices))
    top_material = bounds.top_materials.choices[top_material_index]
    spacer_material = bounds.spacer_materials.choices[spacer_material_index]
    if top_material == "Ag":
        top_thickness_bounds = bounds.ag_top_thickness_um
    elif top_material == "TiN":
        top_thickness_bounds = bounds.tin_top_thickness_um
    else:
        raise ValueError(f"Unsupported Salisbury top material: {top_material}.")
    top_thickness_um = sample_uniform(rng, top_thickness_bounds)
    # Target-only spacers may exceed the decoder's 0.5-um layer cap.
    spacer_thickness_um = sample_jittered_quarter_wave_thickness_um(
        rng=rng,
        center_wavelength_um=center_wavelength_um,
        refractive_index_function=refractive_indices_by_alias[spacer_material],
        jitter_range=bounds.spacer_jitter,
        enforce_trainer_bounds=False,
    )
    return add_layer_thickness_params(
        params={
            "template_id": int(RenderedMotifTemplate.SALISBURY),
            "center": center_wavelength_um,
            "top_material_index": top_material_index,
            "spacer_material_index": spacer_material_index,
            "back_material_index": back_material_index,
        },
        thicknesses_um=(
            top_thickness_um,
            spacer_thickness_um,
            sample_uniform(rng, bounds.back_thickness_um),
        ),
    )


def build_salisbury_structure(
    params: TargetParams,
    bounds: SalisburyParameterBounds,
) -> RenderedMotifStructure:
    require_template(params=params, expected_template=RenderedMotifTemplate.SALISBURY)
    top_material = get_material_alias(
        params=params,
        key="top_material_index",
        material_choices=bounds.top_materials.choices,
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
    thicknesses_um = get_layer_thicknesses_um(params=params, num_layers=3)
    return build_air_boundary_structure(
        finite_aliases=(top_material, spacer_material, back_material),
        finite_thicknesses_um=thicknesses_um,
    )

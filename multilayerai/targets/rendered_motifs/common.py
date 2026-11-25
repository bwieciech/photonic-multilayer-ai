from dataclasses import dataclass
from enum import IntEnum
from typing import Callable, List, Sequence, Tuple

import numpy as np

from multilayerai.targets.parameter_bounds import ParameterRange
from multilayerai.targets.target_families import TargetParams

MINIMUM_FINITE_THICKNESS_UM: float = 0.01
MAXIMUM_FINITE_THICKNESS_UM: float = 0.50


class RenderedMotifTemplate(IntEnum):
    SALISBURY = 0
    MULTI_CAVITY = 1
    TAMM = 2


@dataclass(frozen=True)
class RenderedMotifStructure:
    aliases: Tuple[str, ...]
    thicknesses_um: Tuple[float, ...]


def sample_choice_index(rng: np.random.Generator, num_choices: int) -> int:
    if num_choices < 1:
        raise ValueError("Cannot sample from an empty choice collection.")
    return min(int(rng.random() * num_choices), num_choices - 1)


def sample_integer_choice(rng: np.random.Generator, choices: Sequence[int]) -> int:
    return int(choices[sample_choice_index(rng=rng, num_choices=len(choices))])


def sample_uniform(rng: np.random.Generator, parameter_range: ParameterRange) -> float:
    return float(rng.uniform(parameter_range.minimum, parameter_range.maximum))


def calculate_quarter_wave_thickness_um(
    center_wavelength_um: float,
    refractive_index_function: Callable[[float], complex],
) -> float:
    refractive_index = complex(refractive_index_function(center_wavelength_um))
    real_refractive_index = float(np.real(refractive_index))
    if not np.isfinite(real_refractive_index) or real_refractive_index <= 0.0:
        raise ValueError(
            "Quarter-wave material must have a finite positive real refractive "
            f"index. Received n={real_refractive_index}."
        )
    return center_wavelength_um / (4.0 * real_refractive_index)


def sample_jittered_quarter_wave_thickness_um(
    rng: np.random.Generator,
    center_wavelength_um: float,
    refractive_index_function: Callable[[float], complex],
    jitter_range: ParameterRange,
    enforce_trainer_bounds: bool,
) -> float:
    quarter_wave_thickness_um = calculate_quarter_wave_thickness_um(
        center_wavelength_um=center_wavelength_um,
        refractive_index_function=refractive_index_function,
    )
    jitter = sample_uniform(rng=rng, parameter_range=jitter_range)
    thickness_um = quarter_wave_thickness_um * jitter
    if enforce_trainer_bounds:
        return float(
            np.clip(
                thickness_um,
                MINIMUM_FINITE_THICKNESS_UM,
                MAXIMUM_FINITE_THICKNESS_UM,
            )
        )
    return float(thickness_um)


def get_param_as_float(params: TargetParams, key: str) -> float:
    if key not in params:
        raise ValueError(f"Missing rendered motif parameter: {key}.")
    value = float(params[key])
    if not np.isfinite(value):
        raise ValueError(f"Rendered motif parameter {key} must be finite.")
    return value


def get_param_as_int(params: TargetParams, key: str) -> int:
    value = get_param_as_float(params=params, key=key)
    integer_value = int(value)
    if value != integer_value:
        raise ValueError(
            f"Rendered motif parameter {key} must be an integer. Received {value}."
        )
    return integer_value


def get_material_alias(
    params: TargetParams,
    key: str,
    material_choices: Sequence[str],
) -> str:
    material_index = get_param_as_int(params=params, key=key)
    if material_index < 0 or material_index >= len(material_choices):
        raise ValueError(
            f"Rendered motif material index {key} is out of range. "
            f"Received {material_index} for {len(material_choices)} choices."
        )
    return str(material_choices[material_index])


def get_layer_thicknesses_um(
    params: TargetParams,
    num_layers: int,
) -> List[float]:
    thicknesses_um = [
        get_param_as_float(params=params, key=f"layer_{layer_index}_um")
        for layer_index in range(num_layers)
    ]
    if any(thickness_um <= 0.0 for thickness_um in thicknesses_um):
        raise ValueError("Rendered motif finite-layer thicknesses must be positive.")
    return thicknesses_um


def build_air_boundary_structure(
    finite_aliases: Sequence[str],
    finite_thicknesses_um: Sequence[float],
) -> RenderedMotifStructure:
    if len(finite_aliases) != len(finite_thicknesses_um):
        raise ValueError(
            "Rendered motif aliases and thicknesses must have matching lengths."
        )
    return RenderedMotifStructure(
        aliases=tuple(["Air", *finite_aliases, "Air"]),
        thicknesses_um=tuple([np.inf, *finite_thicknesses_um, np.inf]),
    )


def add_layer_thickness_params(
    params: TargetParams,
    thicknesses_um: Sequence[float],
) -> TargetParams:
    output_params = dict(params)
    for layer_index, thickness_um in enumerate(thicknesses_um):
        output_params[f"layer_{layer_index}_um"] = float(thickness_um)
    return output_params


def require_template(
    params: TargetParams,
    expected_template: RenderedMotifTemplate,
) -> None:
    template_id = get_param_as_int(params=params, key="template_id")
    if template_id != int(expected_template):
        raise ValueError(
            f"Expected template_id={int(expected_template)}. "
            f"Received template_id={template_id}."
        )

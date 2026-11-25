from typing import FrozenSet, Set

import numpy as np

from multilayerai.targets.parameter_bounds import ParameterRange
from multilayerai.targets.rendered_motifs.bounds import (
    F7ParameterBounds,
    IntegerChoices,
    MaterialChoices,
    MultiCavityParameterBounds,
    MULTI_CAVITY_BACK_MATERIAL_ALIASES,
    MULTI_CAVITY_METAL_MATERIAL_ALIASES,
    MULTI_CAVITY_SPACER_MATERIAL_ALIASES,
    SalisburyParameterBounds,
    SALISBURY_BACK_MATERIAL_ALIASES,
    SALISBURY_SPACER_MATERIAL_ALIASES,
    SALISBURY_TOP_MATERIAL_ALIASES,
    TammParameterBounds,
    TAMM_BACK_MATERIAL_ALIASES,
    TAMM_HIGH_INDEX_MATERIAL_ALIASES,
    TAMM_LOW_INDEX_MATERIAL_ALIASES,
)


def validate_f7_parameter_bounds(bounds: F7ParameterBounds) -> None:
    if not isinstance(bounds, F7ParameterBounds):
        raise ValueError("F7 parameter_bounds must use F7ParameterBounds.")
    _validate_integer_choices(
        path="template_ids",
        integer_choices=bounds.template_ids,
        allowed_choices=frozenset({0, 1, 2}),
    )
    _validate_salisbury_bounds(bounds.salisbury)
    _validate_multi_cavity_bounds(bounds.multi_cavity)
    _validate_tamm_bounds(bounds.tamm)


def required_f7_material_aliases(bounds: F7ParameterBounds) -> Set[str]:
    required_aliases = {"Air"}
    enabled_template_ids = set(bounds.template_ids.choices)
    if 0 in enabled_template_ids:
        required_aliases.update(bounds.salisbury.top_materials.choices)
        required_aliases.update(bounds.salisbury.spacer_materials.choices)
        required_aliases.update(bounds.salisbury.back_materials.choices)
    if 1 in enabled_template_ids:
        required_aliases.update(bounds.multi_cavity.metal_materials.choices)
        required_aliases.update(bounds.multi_cavity.spacer_materials.choices)
        required_aliases.update(bounds.multi_cavity.back_materials.choices)
    if 2 in enabled_template_ids:
        required_aliases.update(bounds.tamm.high_index_materials.choices)
        required_aliases.update(bounds.tamm.low_index_materials.choices)
        required_aliases.update(bounds.tamm.back_materials.choices)
    return required_aliases


def _validate_salisbury_bounds(bounds: SalisburyParameterBounds) -> None:
    if not isinstance(bounds, SalisburyParameterBounds):
        raise ValueError("F7 salisbury bounds must use SalisburyParameterBounds.")
    _validate_range(
        "salisbury.center_wavelength_um", bounds.center_wavelength_um, 3.5, 13.0
    )
    _validate_material_choices(
        "salisbury.top_materials", bounds.top_materials, SALISBURY_TOP_MATERIAL_ALIASES
    )
    _validate_material_choices(
        "salisbury.spacer_materials",
        bounds.spacer_materials,
        SALISBURY_SPACER_MATERIAL_ALIASES,
    )
    _validate_material_choices(
        "salisbury.back_materials",
        bounds.back_materials,
        SALISBURY_BACK_MATERIAL_ALIASES,
    )
    _validate_range(
        "salisbury.ag_top_thickness_um", bounds.ag_top_thickness_um, 0.005, 0.020
    )
    _validate_range(
        "salisbury.tin_top_thickness_um", bounds.tin_top_thickness_um, 0.010, 0.080
    )
    _validate_range(
        "salisbury.back_thickness_um", bounds.back_thickness_um, 0.010, 0.500
    )
    _validate_jitter_range("salisbury.spacer_jitter", bounds.spacer_jitter)


def _validate_multi_cavity_bounds(bounds: MultiCavityParameterBounds) -> None:
    if not isinstance(bounds, MultiCavityParameterBounds):
        raise ValueError("F7 multi_cavity bounds must use MultiCavityParameterBounds.")
    _validate_range(
        "multi_cavity.center_wavelength_um", bounds.center_wavelength_um, 3.5, 13.0
    )
    _validate_integer_choices(
        "multi_cavity.cavity_counts", bounds.cavity_counts, frozenset({1, 2, 3})
    )
    _validate_material_choices(
        "multi_cavity.metal_materials",
        bounds.metal_materials,
        MULTI_CAVITY_METAL_MATERIAL_ALIASES,
    )
    _validate_material_choices(
        "multi_cavity.spacer_materials",
        bounds.spacer_materials,
        MULTI_CAVITY_SPACER_MATERIAL_ALIASES,
    )
    _validate_material_choices(
        "multi_cavity.back_materials",
        bounds.back_materials,
        MULTI_CAVITY_BACK_MATERIAL_ALIASES,
    )
    _validate_range(
        "multi_cavity.metal_thickness_um", bounds.metal_thickness_um, 0.010, 0.500
    )
    _validate_range(
        "multi_cavity.back_thickness_um", bounds.back_thickness_um, 0.010, 0.500
    )
    _validate_range(
        "multi_cavity.detuning_fraction", bounds.detuning_fraction, 0.0, 1.0
    )
    if (
        bounds.detuning_fraction.minimum <= 0.0
        or bounds.detuning_fraction.maximum >= 1.0
    ):
        raise ValueError("F7 multi_cavity.detuning_fraction must stay within (0, 1).")
    _validate_jitter_range("multi_cavity.spacer_jitter", bounds.spacer_jitter)


def _validate_tamm_bounds(bounds: TammParameterBounds) -> None:
    if not isinstance(bounds, TammParameterBounds):
        raise ValueError("F7 tamm bounds must use TammParameterBounds.")
    _validate_range("tamm.center_wavelength_um", bounds.center_wavelength_um, 3.5, 4.2)
    _validate_integer_choices(
        "tamm.pair_counts", bounds.pair_counts, frozenset({3, 4, 5, 6})
    )
    _validate_material_choices(
        "tamm.high_index_materials",
        bounds.high_index_materials,
        TAMM_HIGH_INDEX_MATERIAL_ALIASES,
    )
    _validate_material_choices(
        "tamm.low_index_materials",
        bounds.low_index_materials,
        TAMM_LOW_INDEX_MATERIAL_ALIASES,
    )
    _validate_material_choices(
        "tamm.back_materials", bounds.back_materials, TAMM_BACK_MATERIAL_ALIASES
    )
    _validate_range("tamm.back_thickness_um", bounds.back_thickness_um, 0.010, 0.500)
    _validate_jitter_range("tamm.thickness_jitter", bounds.thickness_jitter)
    if (
        bounds.back_thickness_um.minimum * bounds.thickness_jitter.minimum < 0.010
        or bounds.back_thickness_um.maximum * bounds.thickness_jitter.maximum > 0.500
    ):
        raise ValueError(
            "F7 Tamm jittered back thickness must stay within [0.01, 0.5] um."
        )


def _validate_integer_choices(
    path: str,
    integer_choices: IntegerChoices,
    allowed_choices: FrozenSet[int],
) -> None:
    if not isinstance(integer_choices, IntegerChoices):
        raise ValueError(f"F7 {path} must use IntegerChoices.")
    choices = integer_choices.choices
    if len(choices) == 0:
        raise ValueError(f"F7 {path} must not be empty.")
    if any(type(choice) is not int for choice in choices):
        raise ValueError(f"F7 {path} must contain integers.")
    if len(set(choices)) != len(choices):
        raise ValueError(f"F7 {path} must not contain duplicates.")
    unsupported_choices = sorted(set(choices) - allowed_choices)
    if len(unsupported_choices) > 0:
        raise ValueError(
            f"F7 {path} contains unsupported choices: {unsupported_choices}."
        )


def _validate_material_choices(
    path: str,
    material_choices: MaterialChoices,
    allowed_choices: FrozenSet[str],
) -> None:
    if not isinstance(material_choices, MaterialChoices):
        raise ValueError(f"F7 {path} must use MaterialChoices.")
    choices = material_choices.choices
    if len(choices) == 0:
        raise ValueError(f"F7 {path} must not be empty.")
    if any(not isinstance(choice, str) or choice == "" for choice in choices):
        raise ValueError(f"F7 {path} must contain non-empty material aliases.")
    if len(set(choices)) != len(choices):
        raise ValueError(f"F7 {path} must not contain duplicates.")
    unsupported_choices = sorted(set(choices) - allowed_choices)
    if len(unsupported_choices) > 0:
        raise ValueError(
            f"F7 {path} contains unsupported material aliases: {unsupported_choices}."
        )


def _validate_range(
    path: str,
    parameter_range: ParameterRange,
    minimum_allowed: float,
    maximum_allowed: float,
) -> None:
    if not isinstance(parameter_range, ParameterRange):
        raise ValueError(f"F7 {path} must use ParameterRange.")
    if not _is_finite_real_number(
        parameter_range.minimum
    ) or not _is_finite_real_number(parameter_range.maximum):
        raise ValueError(f"F7 {path} bounds must be finite real numbers.")
    minimum = float(parameter_range.minimum)
    maximum = float(parameter_range.maximum)
    if minimum > maximum:
        raise ValueError(f"F7 {path} minimum must not exceed its maximum.")
    if minimum < minimum_allowed or maximum > maximum_allowed:
        raise ValueError(
            f"F7 {path} must stay within [{minimum_allowed}, {maximum_allowed}]."
        )


def _validate_jitter_range(path: str, jitter_range: ParameterRange) -> None:
    _validate_range(path, jitter_range, 0.90, 1.10)


def _is_finite_real_number(value: object) -> bool:
    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, bool)
        and np.isfinite(float(value))
    )

from typing import Any, Dict, Set

from multilayerai.targets.parameter_bounds import ParameterRange
from multilayerai.targets.rendered_motifs.bounds import (
    F7ParameterBounds,
    IntegerChoices,
    MaterialChoices,
    MultiCavityParameterBounds,
    SalisburyParameterBounds,
    TammParameterBounds,
)


def resolve_f7_parameter_bounds(
    raw_bounds: Any,
    defaults: F7ParameterBounds,
) -> F7ParameterBounds:
    if raw_bounds is None:
        return defaults
    if not isinstance(raw_bounds, dict):
        raise ValueError("family_parameter_bounds.F7 must be a dictionary.")
    _reject_unknown_keys(
        path="family_parameter_bounds.F7",
        observed_keys=set(raw_bounds),
        expected_keys={"template_id", "salisbury", "multi_cavity", "tamm"},
    )
    return F7ParameterBounds(
        template_ids=_resolve_integer_choices(
            raw_choices=raw_bounds.get("template_id"),
            defaults=defaults.template_ids,
            path="family_parameter_bounds.F7.template_id",
        ),
        salisbury=_resolve_salisbury_bounds(
            raw_bounds=raw_bounds.get("salisbury"),
            defaults=defaults.salisbury,
        ),
        multi_cavity=_resolve_multi_cavity_bounds(
            raw_bounds=raw_bounds.get("multi_cavity"),
            defaults=defaults.multi_cavity,
        ),
        tamm=_resolve_tamm_bounds(
            raw_bounds=raw_bounds.get("tamm"),
            defaults=defaults.tamm,
        ),
    )


def serialize_f7_parameter_bounds(bounds: F7ParameterBounds) -> Dict[str, Any]:
    return {
        "template_id": {"choices": list(bounds.template_ids.choices)},
        "salisbury": {
            "center": bounds.salisbury.center_wavelength_um.to_dict(),
            "top_materials": {"choices": list(bounds.salisbury.top_materials.choices)},
            "spacer_materials": {
                "choices": list(bounds.salisbury.spacer_materials.choices)
            },
            "back_materials": {
                "choices": list(bounds.salisbury.back_materials.choices)
            },
            "ag_top_thickness_um": bounds.salisbury.ag_top_thickness_um.to_dict(),
            "tin_top_thickness_um": bounds.salisbury.tin_top_thickness_um.to_dict(),
            "back_thickness_um": bounds.salisbury.back_thickness_um.to_dict(),
            "spacer_jitter": bounds.salisbury.spacer_jitter.to_dict(),
        },
        "multi_cavity": {
            "center": bounds.multi_cavity.center_wavelength_um.to_dict(),
            "cavity_count": {
                "choices": list(bounds.multi_cavity.cavity_counts.choices)
            },
            "metal_materials": {
                "choices": list(bounds.multi_cavity.metal_materials.choices)
            },
            "spacer_materials": {
                "choices": list(bounds.multi_cavity.spacer_materials.choices)
            },
            "back_materials": {
                "choices": list(bounds.multi_cavity.back_materials.choices)
            },
            "metal_thickness_um": bounds.multi_cavity.metal_thickness_um.to_dict(),
            "back_thickness_um": bounds.multi_cavity.back_thickness_um.to_dict(),
            "detuning_fraction": bounds.multi_cavity.detuning_fraction.to_dict(),
            "spacer_jitter": bounds.multi_cavity.spacer_jitter.to_dict(),
        },
        "tamm": {
            "center": bounds.tamm.center_wavelength_um.to_dict(),
            "pair_count": {"choices": list(bounds.tamm.pair_counts.choices)},
            "high_index_materials": {
                "choices": list(bounds.tamm.high_index_materials.choices)
            },
            "low_index_materials": {
                "choices": list(bounds.tamm.low_index_materials.choices)
            },
            "back_materials": {"choices": list(bounds.tamm.back_materials.choices)},
            "back_thickness_um": bounds.tamm.back_thickness_um.to_dict(),
            "thickness_jitter": bounds.tamm.thickness_jitter.to_dict(),
        },
    }


def _resolve_salisbury_bounds(
    raw_bounds: Any,
    defaults: SalisburyParameterBounds,
) -> SalisburyParameterBounds:
    path = "family_parameter_bounds.F7.salisbury"
    normalized = _normalize_section(
        raw_bounds=raw_bounds,
        path=path,
        expected_keys={
            "center",
            "top_materials",
            "spacer_materials",
            "back_materials",
            "ag_top_thickness_um",
            "tin_top_thickness_um",
            "back_thickness_um",
            "spacer_jitter",
        },
    )
    return SalisburyParameterBounds(
        center_wavelength_um=_resolve_range(
            normalized.get("center"), defaults.center_wavelength_um, f"{path}.center"
        ),
        top_materials=_resolve_material_choices(
            normalized.get("top_materials"),
            defaults.top_materials,
            f"{path}.top_materials",
        ),
        spacer_materials=_resolve_material_choices(
            normalized.get("spacer_materials"),
            defaults.spacer_materials,
            f"{path}.spacer_materials",
        ),
        back_materials=_resolve_material_choices(
            normalized.get("back_materials"),
            defaults.back_materials,
            f"{path}.back_materials",
        ),
        ag_top_thickness_um=_resolve_range(
            normalized.get("ag_top_thickness_um"),
            defaults.ag_top_thickness_um,
            f"{path}.ag_top_thickness_um",
        ),
        tin_top_thickness_um=_resolve_range(
            normalized.get("tin_top_thickness_um"),
            defaults.tin_top_thickness_um,
            f"{path}.tin_top_thickness_um",
        ),
        back_thickness_um=_resolve_range(
            normalized.get("back_thickness_um"),
            defaults.back_thickness_um,
            f"{path}.back_thickness_um",
        ),
        spacer_jitter=_resolve_range(
            normalized.get("spacer_jitter"),
            defaults.spacer_jitter,
            f"{path}.spacer_jitter",
        ),
    )


def _resolve_multi_cavity_bounds(
    raw_bounds: Any,
    defaults: MultiCavityParameterBounds,
) -> MultiCavityParameterBounds:
    path = "family_parameter_bounds.F7.multi_cavity"
    normalized = _normalize_section(
        raw_bounds=raw_bounds,
        path=path,
        expected_keys={
            "center",
            "cavity_count",
            "metal_materials",
            "spacer_materials",
            "back_materials",
            "metal_thickness_um",
            "back_thickness_um",
            "detuning_fraction",
            "spacer_jitter",
        },
    )
    return MultiCavityParameterBounds(
        center_wavelength_um=_resolve_range(
            normalized.get("center"), defaults.center_wavelength_um, f"{path}.center"
        ),
        cavity_counts=_resolve_integer_choices(
            normalized.get("cavity_count"),
            defaults.cavity_counts,
            f"{path}.cavity_count",
        ),
        metal_materials=_resolve_material_choices(
            normalized.get("metal_materials"),
            defaults.metal_materials,
            f"{path}.metal_materials",
        ),
        spacer_materials=_resolve_material_choices(
            normalized.get("spacer_materials"),
            defaults.spacer_materials,
            f"{path}.spacer_materials",
        ),
        back_materials=_resolve_material_choices(
            normalized.get("back_materials"),
            defaults.back_materials,
            f"{path}.back_materials",
        ),
        metal_thickness_um=_resolve_range(
            normalized.get("metal_thickness_um"),
            defaults.metal_thickness_um,
            f"{path}.metal_thickness_um",
        ),
        back_thickness_um=_resolve_range(
            normalized.get("back_thickness_um"),
            defaults.back_thickness_um,
            f"{path}.back_thickness_um",
        ),
        detuning_fraction=_resolve_range(
            normalized.get("detuning_fraction"),
            defaults.detuning_fraction,
            f"{path}.detuning_fraction",
        ),
        spacer_jitter=_resolve_range(
            normalized.get("spacer_jitter"),
            defaults.spacer_jitter,
            f"{path}.spacer_jitter",
        ),
    )


def _resolve_tamm_bounds(
    raw_bounds: Any,
    defaults: TammParameterBounds,
) -> TammParameterBounds:
    path = "family_parameter_bounds.F7.tamm"
    normalized = _normalize_section(
        raw_bounds=raw_bounds,
        path=path,
        expected_keys={
            "center",
            "pair_count",
            "high_index_materials",
            "low_index_materials",
            "back_materials",
            "back_thickness_um",
            "thickness_jitter",
        },
    )
    return TammParameterBounds(
        center_wavelength_um=_resolve_range(
            normalized.get("center"), defaults.center_wavelength_um, f"{path}.center"
        ),
        pair_counts=_resolve_integer_choices(
            normalized.get("pair_count"), defaults.pair_counts, f"{path}.pair_count"
        ),
        high_index_materials=_resolve_material_choices(
            normalized.get("high_index_materials"),
            defaults.high_index_materials,
            f"{path}.high_index_materials",
        ),
        low_index_materials=_resolve_material_choices(
            normalized.get("low_index_materials"),
            defaults.low_index_materials,
            f"{path}.low_index_materials",
        ),
        back_materials=_resolve_material_choices(
            normalized.get("back_materials"),
            defaults.back_materials,
            f"{path}.back_materials",
        ),
        back_thickness_um=_resolve_range(
            normalized.get("back_thickness_um"),
            defaults.back_thickness_um,
            f"{path}.back_thickness_um",
        ),
        thickness_jitter=_resolve_range(
            normalized.get("thickness_jitter"),
            defaults.thickness_jitter,
            f"{path}.thickness_jitter",
        ),
    )


def _normalize_section(
    raw_bounds: Any,
    path: str,
    expected_keys: Set[str],
) -> Dict[str, Any]:
    if raw_bounds is None:
        return {}
    if not isinstance(raw_bounds, dict):
        raise ValueError(f"{path} must be a dictionary.")
    _reject_unknown_keys(path, set(raw_bounds), expected_keys)
    return raw_bounds


def _resolve_range(
    raw_range: Any,
    defaults: ParameterRange,
    path: str,
) -> ParameterRange:
    if raw_range is None:
        return defaults
    if not isinstance(raw_range, dict):
        raise ValueError(f"{path} must be a dictionary.")
    _reject_unknown_keys(path, set(raw_range), {"min", "max"})
    return ParameterRange(
        minimum=raw_range.get("min", defaults.minimum),
        maximum=raw_range.get("max", defaults.maximum),
    )


def _resolve_integer_choices(
    raw_choices: Any,
    defaults: IntegerChoices,
    path: str,
) -> IntegerChoices:
    if raw_choices is None:
        return defaults
    choices = _resolve_choice_values(raw_choices, defaults.choices, path)
    return IntegerChoices(choices=tuple(choices))


def _resolve_material_choices(
    raw_choices: Any,
    defaults: MaterialChoices,
    path: str,
) -> MaterialChoices:
    if raw_choices is None:
        return defaults
    choices = _resolve_choice_values(raw_choices, defaults.choices, path)
    return MaterialChoices(choices=tuple(choices))


def _resolve_choice_values(raw_choices: Any, defaults: Any, path: str) -> Any:
    if not isinstance(raw_choices, dict):
        raise ValueError(f"{path} must be a dictionary.")
    _reject_unknown_keys(path, set(raw_choices), {"choices"})
    choices = raw_choices.get("choices", defaults)
    if not isinstance(choices, (list, tuple)):
        raise ValueError(f"{path}.choices must be a list or tuple.")
    return choices


def _reject_unknown_keys(
    path: str,
    observed_keys: Set[str],
    expected_keys: Set[str],
) -> None:
    unexpected_keys = sorted(observed_keys - expected_keys)
    if len(unexpected_keys) > 0:
        raise ValueError(f"{path} has unknown parameter keys: {unexpected_keys}.")

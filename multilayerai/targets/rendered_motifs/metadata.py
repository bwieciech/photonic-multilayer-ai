from typing import Any, Dict, Tuple

import numpy as np
from numpy.typing import NDArray

from multilayerai.targets.metadata_schema import (
    F7_ALL_METADATA_COLUMNS,
    F7_COMMON_METADATA_COLUMNS,
    F7_LAYER_METADATA_COLUMNS,
    F7_MULTI_CAVITY_METADATA_COLUMNS,
    F7_SALISBURY_METADATA_COLUMNS,
    F7_TAMM_METADATA_COLUMNS,
)


def validate_f7_metadata(
    metadata: Dict[str, NDArray[Any]],
    family_mask: NDArray[np.bool_],
    generator_config: Any,
) -> None:
    if not np.any(family_mask):
        return
    enabled_template_ids, material_limits_by_template = _resolve_f7_provenance(
        generator_config
    )
    template_id = metadata["template_id"].astype(np.float32, copy=False)
    _raise_first(
        family_mask
        & (
            ~np.isfinite(template_id)
            | (template_id != np.floor(template_id))
            | ~np.isin(template_id, np.array([0.0, 1.0, 2.0], dtype=np.float32))
        ),
        "F7 template_id must be one of 0, 1, or 2.",
    )
    _raise_first(
        family_mask
        & ~np.isin(
            template_id,
            np.array(enabled_template_ids, dtype=np.float32),
        ),
        "F7 template_id must be enabled by generator provenance.",
    )

    salisbury_mask = family_mask & (template_id == 0.0)
    _validate_center_range(metadata, salisbury_mask, 3.5, 13.0, "Salisbury")
    _validate_fixed_template_metadata(
        metadata=metadata,
        template_mask=salisbury_mask,
        parameter_columns=F7_SALISBURY_METADATA_COLUMNS,
        material_choice_limits=material_limits_by_template[0],
        num_layers=3,
        template_name="Salisbury",
    )

    multi_cavity_mask = family_mask & (template_id == 1.0)
    _validate_center_range(metadata, multi_cavity_mask, 3.5, 13.0, "multi-cavity")
    _validate_counted_template_metadata(
        metadata=metadata,
        template_mask=multi_cavity_mask,
        parameter_columns=F7_MULTI_CAVITY_METADATA_COLUMNS,
        material_choice_limits=material_limits_by_template[1],
        count_column="cavity_count",
        counts_to_num_layers={1: 3, 2: 5, 3: 7},
        template_name="multi-cavity",
    )
    detuning_fraction = metadata["detuning_fraction"].astype(np.float32, copy=False)
    _raise_first(
        multi_cavity_mask & ((detuning_fraction <= 0.0) | (detuning_fraction >= 1.0)),
        "F7 multi-cavity detuning_fraction must stay within (0, 1).",
    )

    tamm_mask = family_mask & (template_id == 2.0)
    _validate_center_range(metadata, tamm_mask, 3.5, 4.2, "Tamm")
    _validate_counted_template_metadata(
        metadata=metadata,
        template_mask=tamm_mask,
        parameter_columns=F7_TAMM_METADATA_COLUMNS,
        material_choice_limits=material_limits_by_template[2],
        count_column="pair_count",
        counts_to_num_layers={3: 8, 4: 10, 5: 12, 6: 14},
        template_name="Tamm",
    )


def _validate_center_range(
    metadata: Dict[str, NDArray[Any]],
    template_mask: NDArray[np.bool_],
    minimum: float,
    maximum: float,
    template_name: str,
) -> None:
    center = metadata["center"].astype(np.float32, copy=False)
    _raise_first(
        template_mask & ((center < minimum) | (center > maximum)),
        f"F7 {template_name} center must stay within [{minimum}, {maximum}].",
    )


def _validate_counted_template_metadata(
    metadata: Dict[str, NDArray[Any]],
    template_mask: NDArray[np.bool_],
    parameter_columns: Tuple[str, ...],
    material_choice_limits: Dict[str, int],
    count_column: str,
    counts_to_num_layers: Dict[int, int],
    template_name: str,
) -> None:
    count = metadata[count_column].astype(np.float32, copy=False)
    allowed_counts = np.array(list(counts_to_num_layers), dtype=np.float32)
    _raise_first(
        template_mask
        & (
            ~np.isfinite(count)
            | (count != np.floor(count))
            | ~np.isin(count, allowed_counts)
        ),
        f"F7 {template_name} {count_column} is invalid.",
    )
    for expected_count, num_layers in counts_to_num_layers.items():
        count_mask = template_mask & (count == float(expected_count))
        _validate_fixed_template_metadata(
            metadata=metadata,
            template_mask=count_mask,
            parameter_columns=parameter_columns,
            material_choice_limits=material_choice_limits,
            num_layers=num_layers,
            template_name=template_name,
        )


def _validate_fixed_template_metadata(
    metadata: Dict[str, NDArray[Any]],
    template_mask: NDArray[np.bool_],
    parameter_columns: Tuple[str, ...],
    material_choice_limits: Dict[str, int],
    num_layers: int,
    template_name: str,
) -> None:
    if not np.any(template_mask):
        return
    required_columns = (
        F7_COMMON_METADATA_COLUMNS
        + parameter_columns
        + F7_LAYER_METADATA_COLUMNS[:num_layers]
    )
    for required_column in required_columns:
        values = metadata[required_column].astype(np.float32, copy=False)
        _raise_first(
            template_mask & ~np.isfinite(values),
            f"F7 {template_name} rows require finite {required_column}.",
        )
    for disallowed_column in set(F7_ALL_METADATA_COLUMNS) - set(required_columns):
        values = metadata[disallowed_column].astype(np.float32, copy=False)
        _raise_first(
            template_mask & ~np.isnan(values),
            f"F7 {template_name} rows require {disallowed_column}=NaN.",
        )

    for material_column in (
        column_name
        for column_name in parameter_columns
        if column_name.endswith("material_index")
    ):
        values = metadata[material_column].astype(np.float32, copy=False)
        choice_limit = material_choice_limits[material_column]
        _raise_first(
            template_mask
            & (
                (values < 0.0)
                | (values != np.floor(values))
                | (values >= float(choice_limit))
            ),
            f"F7 {template_name} {material_column} must be a non-negative integer "
            f"below {choice_limit}.",
        )
    for layer_column in F7_LAYER_METADATA_COLUMNS[:num_layers]:
        values = metadata[layer_column].astype(np.float32, copy=False)
        _raise_first(
            template_mask & (values <= 0.0),
            f"F7 {template_name} {layer_column} must be positive.",
        )


def _raise_first(mask: NDArray[np.bool_], message: str) -> None:
    if not np.any(mask):
        return
    first_failing_index = int(np.flatnonzero(mask)[0])
    raise ValueError(f"{message} First failing row index: {first_failing_index}.")


def _resolve_f7_provenance(
    generator_config: Any,
) -> Tuple[Tuple[int, ...], Dict[int, Dict[str, int]]]:
    if not isinstance(generator_config, dict):
        raise ValueError(
            "F7 rows require generator_config_json.parameter_bounds.F7 provenance."
        )
    parameter_bounds = generator_config.get("parameter_bounds")
    if not isinstance(parameter_bounds, dict):
        raise ValueError(
            "F7 rows require generator_config_json.parameter_bounds.F7 provenance."
        )
    f7_bounds = parameter_bounds.get("F7")
    if not isinstance(f7_bounds, dict):
        raise ValueError(
            "F7 rows require generator_config_json.parameter_bounds.F7 provenance."
        )

    enabled_template_values = _resolve_provenance_choices(
        f7_bounds.get("template_id"),
        "generator_config_json.parameter_bounds.F7.template_id",
    )
    if any(
        type(template_id) is not int or template_id not in (0, 1, 2)
        for template_id in enabled_template_values
    ):
        raise ValueError("F7 generator provenance has invalid template_id choices.")
    enabled_template_ids = tuple(enabled_template_values)
    template_material_paths = {
        0: (
            "salisbury",
            {
                "top_material_index": "top_materials",
                "spacer_material_index": "spacer_materials",
                "back_material_index": "back_materials",
            },
        ),
        1: (
            "multi_cavity",
            {
                "metal_material_index": "metal_materials",
                "spacer_material_index": "spacer_materials",
                "back_material_index": "back_materials",
            },
        ),
        2: (
            "tamm",
            {
                "high_material_index": "high_index_materials",
                "low_material_index": "low_index_materials",
                "back_material_index": "back_materials",
            },
        ),
    }
    material_limits_by_template: Dict[int, Dict[str, int]] = {}
    for template_id in enabled_template_ids:
        section_name, columns_to_choice_names = template_material_paths[template_id]
        section = f7_bounds.get(section_name)
        if not isinstance(section, dict):
            raise ValueError(
                "F7 rows require complete material-choice generator provenance."
            )
        material_limits_by_template[template_id] = {
            material_column: len(
                _resolve_provenance_choices(
                    section.get(choice_name),
                    "generator_config_json.parameter_bounds.F7."
                    f"{section_name}.{choice_name}",
                )
            )
            for material_column, choice_name in columns_to_choice_names.items()
        }
    for template_id in (0, 1, 2):
        material_limits_by_template.setdefault(template_id, {})
    return enabled_template_ids, material_limits_by_template


def _resolve_provenance_choices(raw_choices: Any, path: str) -> Tuple[Any, ...]:
    if not isinstance(raw_choices, dict):
        raise ValueError(f"{path}.choices must be present for F7 rows.")
    choices = raw_choices.get("choices")
    if not isinstance(choices, list) or len(choices) == 0:
        raise ValueError(f"{path}.choices must be a non-empty list for F7 rows.")
    return tuple(choices)

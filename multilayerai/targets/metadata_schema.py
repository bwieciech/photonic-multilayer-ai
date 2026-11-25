from enum import IntEnum
from typing import Any, Dict, Tuple

import numpy as np

from multilayerai.schema.hdf5_keys import NUM_LAYERS_NONE_GROUP_KEY

PAIR_ID_NONE: int = -1


class Origin(IntEnum):
    SYNTHETIC = 0
    RETENTION = 1


class Variant(IntEnum):
    SMOOTH = 0
    HARD = 1


class FamilyId(IntEnum):
    NONE = 0
    F0 = 1
    F1 = 2
    F2 = 3
    F3 = 4
    F4A = 5
    F4B = 6
    F5 = 7
    F6 = 8
    F7 = 9


F7_LAYER_METADATA_COLUMNS: Tuple[str, ...] = tuple(
    f"layer_{layer_index}_um" for layer_index in range(14)
)
F7_COMMON_METADATA_COLUMNS: Tuple[str, ...] = ("template_id", "center")
F7_SALISBURY_METADATA_COLUMNS: Tuple[str, ...] = (
    "top_material_index",
    "spacer_material_index",
    "back_material_index",
)
F7_MULTI_CAVITY_METADATA_COLUMNS: Tuple[str, ...] = (
    "cavity_count",
    "metal_material_index",
    "spacer_material_index",
    "back_material_index",
    "detuning_fraction",
)
F7_TAMM_METADATA_COLUMNS: Tuple[str, ...] = (
    "pair_count",
    "high_material_index",
    "low_material_index",
    "back_material_index",
)
F7_ALL_METADATA_COLUMNS: Tuple[str, ...] = tuple(
    dict.fromkeys(
        F7_COMMON_METADATA_COLUMNS
        + F7_SALISBURY_METADATA_COLUMNS
        + F7_MULTI_CAVITY_METADATA_COLUMNS
        + F7_TAMM_METADATA_COLUMNS
        + F7_LAYER_METADATA_COLUMNS
    )
)


REQUIRED_METADATA_DTYPES_BY_COLUMN: Dict[str, Any] = {
    "origin": np.int8,
    "family_id": np.int16,
    "variant": np.int8,
    "pair_id": np.int64,
    "retention_source_dataset_type": np.int8,
    "retention_source_index": np.int64,
}
KNOWN_METADATA_DTYPES_BY_COLUMN: Dict[str, Any] = {
    **REQUIRED_METADATA_DTYPES_BY_COLUMN,
    "w": np.float32,
    "A_35": np.float32,
    "A_58": np.float32,
    "A_814": np.float32,
    "lambda1": np.float32,
    "lambda2": np.float32,
    "A_hi": np.float32,
    "A_lo": np.float32,
    "A_base": np.float32,
    "A_notch": np.float32,
    "lambda1_a": np.float32,
    "lambda2_a": np.float32,
    "lambda1_b": np.float32,
    "lambda2_b": np.float32,
    "ge_top_um": np.float32,
    "ag_ultrathin_um": np.float32,
    "ge_mid_um": np.float32,
    "ag_back_um": np.float32,
    "band_width": np.float32,
    "A_blk": np.float32,
    "T_hi": np.float32,
    "rho": np.float32,
    "symmetric_split": np.float32,
    "submode": np.float32,
    "snap": np.float32,
    "center": np.float32,
    "sigma": np.float32,
    "amplitude": np.float32,
    "baseline": np.float32,
    **{column_name: np.float32 for column_name in F7_ALL_METADATA_COLUMNS},
}
BOXY_FAMILY_IDS: Tuple[FamilyId, ...] = (
    FamilyId.F1,
    FamilyId.F2,
    FamilyId.F3,
    FamilyId.F4A,
    FamilyId.F4B,
    FamilyId.F5,
)
FAMILY_REQUIRED_FLOAT_COLUMNS: Dict[FamilyId, Tuple[str, ...]] = {
    FamilyId.NONE: (),
    FamilyId.F0: ("ge_top_um", "ag_ultrathin_um", "ge_mid_um", "ag_back_um"),
    FamilyId.F1: ("A_35", "A_58", "A_814"),
    FamilyId.F2: ("lambda1", "lambda2", "A_hi", "A_lo"),
    FamilyId.F3: ("lambda1", "lambda2", "A_hi", "A_lo"),
    FamilyId.F4A: ("lambda1", "lambda2", "A_base", "A_notch"),
    FamilyId.F4B: ("lambda1_a", "lambda2_a", "lambda1_b", "lambda2_b", "A_hi", "A_lo"),
    FamilyId.F5: (
        "lambda1",
        "band_width",
        "A_blk",
        "T_hi",
        "rho",
        "symmetric_split",
        "submode",
        "snap",
    ),
    FamilyId.F6: ("center", "sigma", "amplitude", "baseline", "snap"),
    FamilyId.F7: F7_COMMON_METADATA_COLUMNS,
}
FAMILY_ALLOWED_FLOAT_COLUMNS: Dict[FamilyId, Tuple[str, ...]] = {
    **FAMILY_REQUIRED_FLOAT_COLUMNS,
    FamilyId.F7: F7_ALL_METADATA_COLUMNS,
}

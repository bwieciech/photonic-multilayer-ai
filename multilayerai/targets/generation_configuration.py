import glob
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Set, Tuple, Union

import numpy as np
import torch

from multilayerai.configuration.dataset_configuration import (
    validate_max_consecutive_rejected_batches,
)
from multilayerai.dataset.dataset_type import DatasetType
from multilayerai.dataset.spectrum_similarity_filter import (
    validate_min_mean_absolute_difference,
)
from multilayerai.targets.center_wavelength_holdout import (
    FAMILIES_WITHOUT_CENTER_WAVELENGTH,
    CenterWavelengthHoldout,
)
from multilayerai.targets.parameter_bounds import TargetParameterBounds

DEFAULT_MAX_CHUNK_SIZE: int = 2**14
DEFAULT_HARD_EDGE_FRACTION: float = 0.20
FAMILY_COUNT_KEYS: Tuple[str, ...] = (
    "F0",
    "F1",
    "F2",
    "F3",
    "F4a",
    "F4b",
    "F5",
    "F6",
    "F7",
    "retention",
)
_REQUIRED_F0_ALIASES: Set[str] = {"Ge", "Ag", "Si"}


class _UnsetParameterBounds:
    pass


_UNSET_PARAMETER_BOUNDS: _UnsetParameterBounds = _UnsetParameterBounds()


def _is_integer_like(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, bool
    )


def _paths_refer_to_same_file(first_path: str, second_path: str) -> bool:
    if os.path.realpath(first_path) == os.path.realpath(second_path):
        return True
    return (
        os.path.exists(first_path)
        and os.path.exists(second_path)
        and os.path.samefile(first_path, second_path)
    )


def _resolve_tmm_device(tmm_device: Any) -> str:
    if not isinstance(tmm_device, str) or len(tmm_device.strip()) == 0:
        raise ValueError("tmm_device must be a non-empty string.")
    if tmm_device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    try:
        torch.device(tmm_device)
    except (RuntimeError, TypeError) as error:
        raise ValueError(
            "tmm_device must be 'auto' or a valid torch device string. "
            f"Received tmm_device={tmm_device!r}."
        ) from error
    return tmm_device


def _resolve_raw_family_parameter_bounds(raw_config: Dict[str, Any]) -> Any:
    has_canonical_bounds = "family_parameter_bounds" in raw_config
    has_legacy_bounds = "parameter_bounds" in raw_config
    if has_canonical_bounds and has_legacy_bounds:
        raise ValueError(
            "Target dataset configuration must not provide both "
            "family_parameter_bounds and parameter_bounds."
        )
    if has_canonical_bounds:
        return raw_config["family_parameter_bounds"]
    return raw_config.get("parameter_bounds")


def _resolve_constructor_family_parameter_bounds(
    family_parameter_bounds: Union[TargetParameterBounds, _UnsetParameterBounds],
    parameter_bounds: Union[TargetParameterBounds, _UnsetParameterBounds],
) -> Any:
    if not isinstance(parameter_bounds, _UnsetParameterBounds):
        return parameter_bounds
    if not isinstance(family_parameter_bounds, _UnsetParameterBounds):
        return family_parameter_bounds
    return TargetParameterBounds()


def _normalize_family_count(
    family_name: str,
    value: Any,
    allow_none: bool,
) -> int:
    if value is None and allow_none:
        return 0
    if not _is_integer_like(value):
        raise ValueError(f"Family count for {family_name} must be an integer.")
    normalized_value = int(value)
    if normalized_value < 0:
        raise ValueError(f"Family count for {family_name} must be non-negative.")
    return normalized_value


@dataclass(frozen=True)
class SplitFamilyCounts:
    f0_rows: int
    f1_rows: int
    f2_rows: int
    f3_rows: int
    f4a_rows: int
    f4b_rows: int
    retention_rows: int
    f5_rows: int = 0
    f6_rows: int = 0
    f7_rows: int = 0

    @classmethod
    def from_dict(
        cls,
        split_name: str,
        raw_counts: Dict[str, Any],
    ) -> "SplitFamilyCounts":
        if not isinstance(raw_counts, dict):
            raise ValueError(f"family_counts.{split_name} must be a dictionary.")
        expected_keys = set(FAMILY_COUNT_KEYS)
        observed_keys = set(raw_counts)
        missing_keys = sorted(expected_keys - observed_keys)
        unexpected_keys = sorted(observed_keys - expected_keys)
        if len(missing_keys) > 0:
            raise ValueError(
                f"family_counts.{split_name} is missing keys: {missing_keys}."
            )
        if len(unexpected_keys) > 0:
            raise ValueError(
                f"family_counts.{split_name} has unexpected keys: {unexpected_keys}."
            )
        return cls(
            f0_rows=_normalize_family_count("F0", raw_counts["F0"], False),
            f1_rows=_normalize_family_count("F1", raw_counts["F1"], False),
            f2_rows=_normalize_family_count("F2", raw_counts["F2"], False),
            f3_rows=_normalize_family_count("F3", raw_counts["F3"], False),
            f4a_rows=_normalize_family_count("F4a", raw_counts["F4a"], False),
            f4b_rows=_normalize_family_count("F4b", raw_counts["F4b"], False),
            retention_rows=_normalize_family_count(
                "retention", raw_counts["retention"], True
            ),
            f5_rows=_normalize_family_count("F5", raw_counts["F5"], False),
            f6_rows=_normalize_family_count("F6", raw_counts["F6"], False),
            f7_rows=_normalize_family_count("F7", raw_counts["F7"], False),
        )

    def validate(self) -> None:
        raw_counts_by_family = {
            "F0": self.f0_rows,
            "F1": self.f1_rows,
            "F2": self.f2_rows,
            "F3": self.f3_rows,
            "F4a": self.f4a_rows,
            "F4b": self.f4b_rows,
            "F5": self.f5_rows,
            "F6": self.f6_rows,
            "F7": self.f7_rows,
            "retention": self.retention_rows,
        }
        for family_name, value in raw_counts_by_family.items():
            _normalize_family_count(family_name, value, False)

    @property
    def total_rows(self) -> int:
        return sum(self.to_dict().values())

    def to_dict(self) -> Dict[str, int]:
        return {
            "F0": int(self.f0_rows),
            "F1": int(self.f1_rows),
            "F2": int(self.f2_rows),
            "F3": int(self.f3_rows),
            "F4a": int(self.f4a_rows),
            "F4b": int(self.f4b_rows),
            "F5": int(self.f5_rows),
            "F6": int(self.f6_rows),
            "F7": int(self.f7_rows),
            "retention": int(self.retention_rows),
        }


@dataclass(frozen=True)
class TargetFamilyCounts:
    train: SplitFamilyCounts
    validation: SplitFamilyCounts
    test: SplitFamilyCounts = SplitFamilyCounts(0, 0, 0, 0, 0, 0, 0)

    def by_split(self) -> Dict[DatasetType, SplitFamilyCounts]:
        return {
            DatasetType.TRAIN: self.train,
            DatasetType.VALIDATION: self.validation,
            DatasetType.TEST: self.test,
        }

    @classmethod
    def from_dict(cls, raw_counts: Dict[str, Any]) -> "TargetFamilyCounts":
        if not isinstance(raw_counts, dict):
            raise ValueError("family_counts must be a dictionary.")
        expected_keys = {"TRAIN", "VALIDATION"}
        observed_keys = set(raw_counts)
        missing_keys = sorted(expected_keys - observed_keys)
        unexpected_keys = sorted(observed_keys - expected_keys - {"TEST"})
        if len(missing_keys) > 0:
            raise ValueError(f"family_counts is missing split keys: {missing_keys}.")
        if len(unexpected_keys) > 0:
            raise ValueError(
                f"family_counts has unexpected split keys: {unexpected_keys}."
            )
        return cls(
            train=SplitFamilyCounts.from_dict("TRAIN", raw_counts["TRAIN"]),
            validation=SplitFamilyCounts.from_dict(
                "VALIDATION", raw_counts["VALIDATION"]
            ),
            test=(
                SplitFamilyCounts.from_dict("TEST", raw_counts["TEST"])
                if "TEST" in raw_counts
                else cls.test
            ),
        )

    def validate(self) -> None:
        for counts in self.by_split().values():
            counts.validate()

    @property
    def total_retention_rows(self) -> int:
        return sum(counts.retention_rows for counts in self.by_split().values())

    @property
    def total_f0_rows(self) -> int:
        return sum(counts.f0_rows for counts in self.by_split().values())

    @property
    def total_f7_rows(self) -> int:
        return sum(counts.f7_rows for counts in self.by_split().values())

    def to_dict(self) -> Dict[str, Dict[str, int]]:
        return {
            split.name: counts.to_dict() for split, counts in self.by_split().items()
        }


def _validate_families_without_center_use_one_split(
    family_counts: TargetFamilyCounts,
) -> None:
    for family in FAMILIES_WITHOUT_CENTER_WAVELENGTH:
        populated_splits = [
            split.name
            for split, counts in family_counts.by_split().items()
            if counts.to_dict()[family.name] > 0
        ]
        if len(populated_splits) > 1:
            raise ValueError(
                f"center_wavelength_holdout cannot separate {family.name} across "
                f"splits, because {family.name} has no center wavelength. Give it "
                f"rows in one split only. Received rows in {populated_splits}."
            )


@dataclass(frozen=True)
class StandaloneDatasetMetadata:
    wavelength_um_lo: float
    wavelength_um_hi: float
    wavelength_points: int

    @classmethod
    def from_dict(cls, raw_metadata: Dict[str, Any]) -> "StandaloneDatasetMetadata":
        if not isinstance(raw_metadata, dict):
            raise ValueError("standalone_dataset_metadata must be a dictionary.")
        expected_keys = {
            "wavelength_um_lo",
            "wavelength_um_hi",
            "wavelength_points",
        }
        observed_keys = set(raw_metadata)
        missing_keys = sorted(expected_keys - observed_keys)
        unexpected_keys = sorted(observed_keys - expected_keys)
        if len(missing_keys) > 0:
            raise ValueError(
                "standalone_dataset_metadata is missing keys: " f"{missing_keys}."
            )
        if len(unexpected_keys) > 0:
            raise ValueError(
                "standalone_dataset_metadata has unexpected keys: "
                f"{unexpected_keys}."
            )
        metadata = cls(
            wavelength_um_lo=raw_metadata["wavelength_um_lo"],
            wavelength_um_hi=raw_metadata["wavelength_um_hi"],
            wavelength_points=raw_metadata["wavelength_points"],
        )
        metadata.validate()
        return metadata

    def validate(self) -> None:
        if not _is_real_number(self.wavelength_um_lo) or not np.isfinite(
            float(self.wavelength_um_lo)
        ):
            raise ValueError("wavelength_um_lo must be a finite real number.")
        if not _is_real_number(self.wavelength_um_hi) or not np.isfinite(
            float(self.wavelength_um_hi)
        ):
            raise ValueError("wavelength_um_hi must be a finite real number.")
        if float(self.wavelength_um_hi) <= float(self.wavelength_um_lo):
            raise ValueError("wavelength_um_hi must be greater than wavelength_um_lo.")
        if not _is_integer_like(self.wavelength_points):
            raise ValueError("wavelength_points must be an integer.")
        if int(self.wavelength_points) < 2:
            raise ValueError("wavelength_points must be at least 2.")


@dataclass(frozen=True, init=False)
class TargetDatasetGenerationConfig:
    refractive_indices_dir: str
    output_dataset_path: str
    family_counts: TargetFamilyCounts
    family_parameter_bounds: TargetParameterBounds = field(
        default_factory=TargetParameterBounds
    )
    input_dataset_path: Optional[str] = None
    standalone_dataset_metadata: Optional[StandaloneDatasetMetadata] = None
    max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE
    seed: int = 123
    hard_edge_fraction: float = DEFAULT_HARD_EDGE_FRACTION
    strict_thickness_max_um: Optional[float] = None
    tmm_device: str = "cpu"
    min_mean_absolute_difference: Optional[float] = None
    max_consecutive_rejected_batches: Optional[int] = None
    center_wavelength_holdout: Optional[CenterWavelengthHoldout] = None

    def __init__(
        self,
        refractive_indices_dir: str,
        output_dataset_path: str,
        family_counts: TargetFamilyCounts,
        family_parameter_bounds: Union[
            TargetParameterBounds, _UnsetParameterBounds
        ] = _UNSET_PARAMETER_BOUNDS,
        input_dataset_path: Optional[str] = None,
        standalone_dataset_metadata: Optional[StandaloneDatasetMetadata] = None,
        max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
        seed: int = 123,
        hard_edge_fraction: float = DEFAULT_HARD_EDGE_FRACTION,
        strict_thickness_max_um: Optional[float] = None,
        tmm_device: str = "cpu",
        parameter_bounds: Union[
            TargetParameterBounds, _UnsetParameterBounds
        ] = _UNSET_PARAMETER_BOUNDS,
        min_mean_absolute_difference: Optional[float] = None,
        max_consecutive_rejected_batches: Optional[int] = None,
        center_wavelength_holdout: Optional[CenterWavelengthHoldout] = None,
    ) -> None:
        resolved_family_parameter_bounds = _resolve_constructor_family_parameter_bounds(
            family_parameter_bounds=family_parameter_bounds,
            parameter_bounds=parameter_bounds,
        )
        object.__setattr__(self, "refractive_indices_dir", refractive_indices_dir)
        object.__setattr__(self, "output_dataset_path", output_dataset_path)
        object.__setattr__(self, "family_counts", family_counts)
        object.__setattr__(
            self,
            "family_parameter_bounds",
            resolved_family_parameter_bounds,
        )
        object.__setattr__(self, "input_dataset_path", input_dataset_path)
        object.__setattr__(
            self,
            "standalone_dataset_metadata",
            standalone_dataset_metadata,
        )
        object.__setattr__(self, "max_chunk_size", max_chunk_size)
        object.__setattr__(
            self, "min_mean_absolute_difference", min_mean_absolute_difference
        )
        object.__setattr__(
            self, "max_consecutive_rejected_batches", max_consecutive_rejected_batches
        )
        object.__setattr__(self, "center_wavelength_holdout", center_wavelength_holdout)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "hard_edge_fraction", hard_edge_fraction)
        object.__setattr__(
            self,
            "strict_thickness_max_um",
            strict_thickness_max_um,
        )
        object.__setattr__(self, "tmm_device", tmm_device)

    @classmethod
    def from_dict(cls, raw_config: Dict[str, Any]) -> "TargetDatasetGenerationConfig":
        if not isinstance(raw_config, dict):
            raise ValueError("Target dataset configuration must be a dictionary.")
        required_keys = {
            "refractive_indices_dir",
            "output_dataset_path",
            "family_counts",
        }
        optional_keys = {
            "input_dataset_path",
            "standalone_dataset_metadata",
            "max_chunk_size",
            "min_mean_absolute_difference",
            "max_consecutive_rejected_batches",
            "center_wavelength_holdout",
            "seed",
            "hard_edge_fraction",
            "strict_thickness_max_um",
            "tmm_device",
            "family_parameter_bounds",
            "parameter_bounds",
        }
        observed_keys = set(raw_config)
        missing_keys = sorted(required_keys - observed_keys)
        unexpected_keys = sorted(observed_keys - required_keys - optional_keys)
        if len(missing_keys) > 0:
            raise ValueError(
                f"Target dataset configuration is missing: {missing_keys}."
            )
        if len(unexpected_keys) > 0:
            raise ValueError(
                "Target dataset configuration has unexpected keys: "
                f"{unexpected_keys}."
            )
        raw_standalone_metadata = raw_config.get("standalone_dataset_metadata")
        standalone_metadata = (
            None
            if raw_standalone_metadata is None
            else StandaloneDatasetMetadata.from_dict(raw_standalone_metadata)
        )
        raw_holdout = raw_config.get("center_wavelength_holdout")
        config = cls(
            refractive_indices_dir=raw_config["refractive_indices_dir"],
            output_dataset_path=raw_config["output_dataset_path"],
            family_counts=TargetFamilyCounts.from_dict(raw_config["family_counts"]),
            family_parameter_bounds=TargetParameterBounds.from_dict(
                _resolve_raw_family_parameter_bounds(raw_config)
            ),
            input_dataset_path=raw_config.get("input_dataset_path"),
            standalone_dataset_metadata=standalone_metadata,
            max_chunk_size=raw_config.get("max_chunk_size", DEFAULT_MAX_CHUNK_SIZE),
            seed=raw_config.get("seed", 123),
            min_mean_absolute_difference=raw_config.get("min_mean_absolute_difference"),
            max_consecutive_rejected_batches=raw_config.get(
                "max_consecutive_rejected_batches"
            ),
            center_wavelength_holdout=(
                None
                if raw_holdout is None
                else CenterWavelengthHoldout.from_dict(raw_holdout)
            ),
            hard_edge_fraction=raw_config.get(
                "hard_edge_fraction", DEFAULT_HARD_EDGE_FRACTION
            ),
            strict_thickness_max_um=raw_config.get("strict_thickness_max_um"),
            tmm_device=_resolve_tmm_device(raw_config.get("tmm_device", "cpu")),
        )
        config.validate()
        return config

    @property
    def resolved_tmm_device(self) -> str:
        return _resolve_tmm_device(self.tmm_device)

    @property
    def parameter_bounds(self) -> TargetParameterBounds:
        return self.family_parameter_bounds

    def validate(self) -> None:
        self.family_counts.validate()
        if self.min_mean_absolute_difference is not None:
            validate_min_mean_absolute_difference(self.min_mean_absolute_difference)
        validate_max_consecutive_rejected_batches(self.max_consecutive_rejected_batches)
        if self.center_wavelength_holdout is not None:
            self.center_wavelength_holdout.validate()
            _validate_families_without_center_use_one_split(self.family_counts)
        if not isinstance(self.family_parameter_bounds, TargetParameterBounds):
            raise ValueError("family_parameter_bounds must use TargetParameterBounds.")
        self.family_parameter_bounds.validate()
        has_source_dataset = self.input_dataset_path is not None
        has_standalone_metadata = self.standalone_dataset_metadata is not None
        if has_source_dataset:
            if (
                not isinstance(self.input_dataset_path, str)
                or len(self.input_dataset_path.strip()) == 0
            ):
                raise ValueError(
                    "input_dataset_path must be a non-empty string when provided."
                )
        if has_source_dataset == has_standalone_metadata:
            raise ValueError(
                "Provide exactly one of input_dataset_path or "
                "standalone_dataset_metadata."
            )
        if not has_source_dataset and self.family_counts.total_retention_rows > 0:
            raise ValueError(
                "input_dataset_path is required when any retention count is positive."
            )
        if self.standalone_dataset_metadata is not None:
            self.standalone_dataset_metadata.validate()
        if (
            not isinstance(self.refractive_indices_dir, str)
            or len(self.refractive_indices_dir.strip()) == 0
        ):
            raise ValueError("refractive_indices_dir must be a non-empty string.")
        if not os.path.isdir(self.refractive_indices_dir):
            raise ValueError(
                "refractive_indices_dir must exist and contain refractiveindex.info CSVs. "
                f"Received refractive_indices_dir={self.refractive_indices_dir!r}. "
                "Run: python -m multilayerai.scripts.download_refractive_indices"
            )
        if self.family_counts.total_f0_rows > 0:
            available_aliases = self._available_refractive_index_aliases()
            missing_aliases = _REQUIRED_F0_ALIASES - available_aliases
            if len(missing_aliases) > 0:
                raise ValueError(
                    "refractive_indices_dir is missing required aliases for F0: "
                    f"{sorted(missing_aliases)}. "
                    f"Directory={self.refractive_indices_dir!r}. "
                    "Expected CSV filenames like 'Ge_*.csv', 'Ag_*.csv', "
                    "'Si_*.csv'. Run: python -m "
                    "multilayerai.scripts.download_refractive_indices"
                )
        if self.family_counts.total_f7_rows > 0:
            from multilayerai.targets.rendered_motifs.validation import (
                required_f7_material_aliases,
            )

            required_aliases = required_f7_material_aliases(
                self.family_parameter_bounds.f7
            ) - {"Air"}
            missing_aliases = (
                required_aliases - self._available_refractive_index_aliases()
            )
            if len(missing_aliases) > 0:
                raise ValueError(
                    "refractive_indices_dir is missing required aliases for F7: "
                    f"{sorted(missing_aliases)}. "
                    f"Directory={self.refractive_indices_dir!r}."
                )
        if (
            not isinstance(self.output_dataset_path, str)
            or len(self.output_dataset_path.strip()) == 0
        ):
            raise ValueError("output_dataset_path must be non-empty.")
        if has_source_dataset and _paths_refer_to_same_file(
            self.input_dataset_path, self.output_dataset_path
        ):
            raise ValueError(
                "output_dataset_path must not refer to input_dataset_path, because "
                "writing the target dataset would truncate its source. "
                f"Received output_dataset_path={self.output_dataset_path!r}."
            )
        if not _is_integer_like(self.max_chunk_size):
            raise ValueError("max_chunk_size must be an integer.")
        if self.max_chunk_size <= 0:
            raise ValueError(
                "max_chunk_size must be positive. "
                f"Received max_chunk_size={self.max_chunk_size}."
            )
        if not _is_integer_like(self.seed):
            raise ValueError("seed must be an integer.")
        if int(self.seed) < 0:
            raise ValueError(f"seed must be non-negative. Received seed={self.seed}.")
        if not _is_real_number(self.hard_edge_fraction) or not np.isfinite(
            float(self.hard_edge_fraction)
        ):
            raise ValueError("hard_edge_fraction must be a finite real number.")
        if self.hard_edge_fraction < 0.0 or self.hard_edge_fraction > 0.5:
            raise ValueError(
                "hard_edge_fraction must satisfy 0.0 <= hard_edge_fraction <= 0.5. "
                f"Received hard_edge_fraction={self.hard_edge_fraction}."
            )
        if self.strict_thickness_max_um is not None:
            if not _is_real_number(self.strict_thickness_max_um) or not np.isfinite(
                float(self.strict_thickness_max_um)
            ):
                raise ValueError(
                    "strict_thickness_max_um must be a finite real number when "
                    "provided."
                )
            if self.strict_thickness_max_um <= 0.0:
                raise ValueError(
                    "strict_thickness_max_um must be positive when provided. "
                    f"Received strict_thickness_max_um={self.strict_thickness_max_um}."
                )
        _resolve_tmm_device(self.tmm_device)

    def _available_refractive_index_aliases(self) -> Set[str]:
        return {
            os.path.basename(path).split("_", 1)[0]
            for path in glob.glob(os.path.join(self.refractive_indices_dir, "*.csv"))
        }

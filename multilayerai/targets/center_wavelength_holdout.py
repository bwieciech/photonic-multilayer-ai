import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Set, Tuple

import numpy as np

from multilayerai.dataset.dataset_type import DatasetType
from multilayerai.targets.metadata_schema import FamilyId
from multilayerai.targets.target_families import TargetParams

Window = Tuple[float, float]

REACHABILITY_PROBE_DRAWS: int = 10_000
# Decimal window edges such as 6.3 - 6.0 land just below the decimal guard they spell.
GAP_TOLERANCE_UM: float = 1e-9


def _single_band_center(params: TargetParams) -> float:
    return (float(params["lambda1"]) + float(params["lambda2"])) / 2.0


def _two_band_center(params: TargetParams) -> float:
    return (float(params["lambda1_a"]) + float(params["lambda2_b"])) / 2.0


def _transmit_band_center(params: TargetParams) -> float:
    return float(params["lambda1"]) + float(params["band_width"]) / 2.0


def _sampled_center(params: TargetParams) -> float:
    return float(params["center"])


CENTER_WAVELENGTH_UM_BY_FAMILY: Dict[FamilyId, Callable[[TargetParams], float]] = {
    FamilyId.F3: _single_band_center,
    FamilyId.F4A: _single_band_center,
    FamilyId.F4B: _two_band_center,
    FamilyId.F5: _transmit_band_center,
    FamilyId.F6: _sampled_center,
    FamilyId.F7: _sampled_center,
}
FAMILIES_WITHOUT_CENTER_WAVELENGTH: Tuple[FamilyId, ...] = tuple(
    family
    for family in FamilyId
    if family != FamilyId.NONE and family not in CENTER_WAVELENGTH_UM_BY_FAMILY
)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _parse_windows(split_name: str, raw_windows: Any) -> Tuple[Window, ...]:
    if not isinstance(raw_windows, list) or not all(
        isinstance(window, list) and len(window) == 2 for window in raw_windows
    ):
        raise ValueError(
            f"center_wavelength_holdout.windows_um.{split_name} must be a list of "
            "[start, end] pairs."
        )
    return tuple((window[0], window[1]) for window in raw_windows)


def _contains(windows: Tuple[Window, ...], center_um: float, margin_um: float) -> bool:
    return any(
        start - margin_um <= center_um < end + margin_um for start, end in windows
    )


@dataclass(frozen=True)
class CenterWavelengthHoldout:
    guard_um: float
    validation_windows_um: Tuple[Window, ...]
    test_windows_um: Tuple[Window, ...]

    @classmethod
    def from_dict(cls, raw_holdout: Any) -> "CenterWavelengthHoldout":
        if not isinstance(raw_holdout, dict) or set(raw_holdout) != {
            "guard_um",
            "windows_um",
        }:
            raise ValueError(
                "center_wavelength_holdout must be a dictionary with the keys "
                "guard_um and windows_um."
            )
        raw_windows = raw_holdout["windows_um"]
        if not isinstance(raw_windows, dict) or set(raw_windows) != {
            "VALIDATION",
            "TEST",
        }:
            raise ValueError(
                "center_wavelength_holdout.windows_um must be a dictionary with the "
                "keys VALIDATION and TEST."
            )
        return cls(
            guard_um=raw_holdout["guard_um"],
            validation_windows_um=_parse_windows(
                "VALIDATION", raw_windows["VALIDATION"]
            ),
            test_windows_um=_parse_windows("TEST", raw_windows["TEST"]),
        )

    def validate(self) -> None:
        if not _is_finite_number(self.guard_um) or self.guard_um < 0:
            raise ValueError(
                "center_wavelength_holdout.guard_um must be a non-negative finite "
                f"number. Received {self.guard_um!r}."
            )
        labelled_windows = self._labelled_windows()
        for split, (start, end) in labelled_windows:
            if (
                not _is_finite_number(start)
                or not _is_finite_number(end)
                or start >= end
            ):
                raise ValueError(
                    f"center_wavelength_holdout.windows_um.{split.name} needs finite "
                    f"windows with start < end. Received {[start, end]!r}."
                )
        labelled_windows.sort(key=lambda labelled: labelled[1])
        for (first_split, first), (second_split, second) in zip(
            labelled_windows, labelled_windows[1:]
        ):
            required_gap_um = self.guard_um if first_split != second_split else 0.0
            if second[0] - first[1] < required_gap_um - GAP_TOLERANCE_UM:
                raise ValueError(
                    "center_wavelength_holdout windows must not overlap, and windows "
                    "of different splits must be at least guard_um apart. Received "
                    f"{first_split.name} {list(first)!r} and "
                    f"{second_split.name} {list(second)!r}."
                )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "guard_um": float(self.guard_um),
            "windows_um": {
                split.name: [[float(start), float(end)] for start, end in windows]
                for split, windows in self._windows_by_split().items()
            },
        }

    def admits(self, split: DatasetType, center_um: float) -> bool:
        windows_by_split = self._windows_by_split()
        if split in windows_by_split:
            return _contains(windows_by_split[split], center_um, 0.0)
        return not _contains(
            self.validation_windows_um + self.test_windows_um,
            center_um,
            self.guard_um,
        )

    def admits_target(
        self, split: DatasetType, family: FamilyId, params: TargetParams
    ) -> bool:
        center_wavelength_um = CENTER_WAVELENGTH_UM_BY_FAMILY.get(family)
        return center_wavelength_um is None or self.admits(
            split, center_wavelength_um(params)
        )

    def reachable_splits(
        self,
        family: FamilyId,
        sample_params: Callable[[np.random.Generator], TargetParams],
        rng: np.random.Generator,
    ) -> Set[DatasetType]:
        reachable: Set[DatasetType] = set()
        for _ in range(REACHABILITY_PROBE_DRAWS):
            params = sample_params(rng)
            reachable.update(
                split
                for split in DatasetType
                if self.admits_target(split, family, params)
            )
        return reachable

    def _windows_by_split(self) -> Dict[DatasetType, Tuple[Window, ...]]:
        return {
            DatasetType.VALIDATION: self.validation_windows_um,
            DatasetType.TEST: self.test_windows_um,
        }

    def _labelled_windows(self) -> List[Tuple[DatasetType, Window]]:
        return [
            (split, window)
            for split, windows in self._windows_by_split().items()
            for window in windows
        ]

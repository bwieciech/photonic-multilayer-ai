from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Optional, Set, Tuple

import numpy as np

if TYPE_CHECKING:
    from multilayerai.targets.rendered_motifs.bounds import F7ParameterBounds


MAXIMUM_BAND_END_WAVELENGTH_UM: float = 13.8


@dataclass(frozen=True)
class ParameterRange:
    minimum: float
    maximum: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "min": float(self.minimum),
            "max": float(self.maximum),
        }


@dataclass(frozen=True)
class ParameterValue:
    value: float

    def to_dict(self) -> Dict[str, float]:
        return {"value": float(self.value)}


@dataclass(frozen=True)
class ParameterChoices:
    choices: Tuple[float, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {"choices": [float(choice) for choice in self.choices]}


DEFAULT_EDGE_WIDTH_RANGE_UM: ParameterRange = ParameterRange(0.05, 0.30)


@dataclass(frozen=True)
class F0ParameterBounds:
    ge_top_um: ParameterRange = ParameterRange(0.15, 0.80)
    ag_ultrathin_um: ParameterRange = ParameterRange(0.003, 0.030)
    ge_mid_um: ParameterRange = ParameterRange(0.20, 1.00)
    ag_back_um: ParameterRange = ParameterRange(0.015, 0.150)


@dataclass(frozen=True)
class F1ParameterBounds:
    absorptivity_35: ParameterRange = ParameterRange(0.05, 0.95)
    absorptivity_58: ParameterRange = ParameterRange(0.05, 0.95)
    absorptivity_814: ParameterRange = ParameterRange(0.05, 0.95)
    corner_snap_probability: float = 0.0


@dataclass(frozen=True)
class F2ParameterBounds:
    band_start_um: ParameterValue = ParameterValue(8.0)
    band_end_choices_um: ParameterChoices = ParameterChoices((13.0, 14.0))
    absorptivity_high: ParameterRange = ParameterRange(0.70, 0.98)
    absorptivity_low: ParameterRange = ParameterRange(0.01, 0.25)
    corner_snap_probability: float = 0.0


@dataclass(frozen=True)
class F3ParameterBounds:
    band_wavelength_um: ParameterRange = ParameterRange(3.2, 11.5)
    band_width_um: ParameterRange = ParameterRange(1.0, 5.0)
    absorptivity_high: ParameterRange = ParameterRange(0.70, 0.98)
    absorptivity_low: ParameterRange = ParameterRange(0.01, 0.25)
    corner_snap_probability: float = 0.0


@dataclass(frozen=True)
class F4aParameterBounds:
    band_wavelength_um: ParameterRange = ParameterRange(
        3.2, MAXIMUM_BAND_END_WAVELENGTH_UM
    )
    band_width_um: ParameterRange = ParameterRange(0.5, 2.0)
    absorptivity_base: ParameterRange = ParameterRange(0.60, 0.95)
    absorptivity_notch: ParameterRange = ParameterRange(0.01, 0.25)
    corner_snap_probability: float = 0.0


@dataclass(frozen=True)
class F4bParameterBounds:
    band_a_wavelength_um: ParameterRange = ParameterRange(3.2, 13.8)
    band_b_wavelength_um: ParameterRange = ParameterRange(3.2, 13.8)
    band_width_a_um: ParameterRange = ParameterRange(0.5, 2.0)
    band_width_b_um: ParameterRange = ParameterRange(0.5, 2.0)
    absorptivity_high: ParameterRange = ParameterRange(0.70, 0.98)
    absorptivity_low: ParameterRange = ParameterRange(0.01, 0.25)
    corner_snap_probability: float = 0.0


@dataclass(frozen=True)
class F5ParameterBounds:
    band_wavelength_um: ParameterRange = ParameterRange(3.2, 13.8)
    band_width_um: ParameterRange = ParameterRange(1.0, 6.0)
    absorptivity_blocked: ParameterRange = ParameterRange(0.70, 1.0)
    transmittance_high: ParameterRange = ParameterRange(0.60, 1.0)
    reflectance_share: ParameterRange = ParameterRange(0.0, 0.5)
    symmetric_split: ParameterRange = ParameterRange(0.25, 0.5)


@dataclass(frozen=True)
class F6ParameterBounds:
    center_wavelength_um: ParameterRange = ParameterRange(3.5, 13.5)
    sigma_um: ParameterRange = ParameterRange(0.10, 0.60)
    amplitude: ParameterRange = ParameterRange(0.70, 1.0)
    baseline: ParameterRange = ParameterRange(0.0, 0.10)


def _build_default_f7_parameter_bounds() -> "F7ParameterBounds":
    from multilayerai.targets.rendered_motifs.bounds import F7ParameterBounds

    return F7ParameterBounds()


@dataclass(frozen=True)
class TargetParameterBounds:
    edge_width_um: ParameterRange = DEFAULT_EDGE_WIDTH_RANGE_UM
    f0: F0ParameterBounds = F0ParameterBounds()
    f1: F1ParameterBounds = F1ParameterBounds()
    f2: F2ParameterBounds = F2ParameterBounds()
    f3: F3ParameterBounds = F3ParameterBounds()
    f4a: F4aParameterBounds = F4aParameterBounds()
    f4b: F4bParameterBounds = F4bParameterBounds()
    f5: F5ParameterBounds = F5ParameterBounds()
    f6: F6ParameterBounds = F6ParameterBounds()
    f7: "F7ParameterBounds" = field(default_factory=_build_default_f7_parameter_bounds)

    @classmethod
    def from_dict(cls, raw_bounds: Any) -> "TargetParameterBounds":
        defaults = cls()
        if raw_bounds is None:
            return defaults
        if not isinstance(raw_bounds, dict):
            raise ValueError("family_parameter_bounds must be a dictionary or null.")
        expected_keys = {
            "edge_width_um",
            "F0",
            "F1",
            "F2",
            "F3",
            "F4a",
            "F4b",
            "F5",
            "F6",
            "F7",
        }
        unexpected_keys = sorted(set(raw_bounds) - expected_keys)
        if len(unexpected_keys) > 0:
            raise ValueError(
                "family_parameter_bounds has unknown family names or shared keys: "
                f"{unexpected_keys}."
            )

        edge_width_um = _resolve_parameter_range(
            family_name=None,
            parameter_name="edge_width_um",
            raw_range=raw_bounds.get("edge_width_um"),
            default_range=defaults.edge_width_um,
        )
        from multilayerai.targets.rendered_motifs.configuration import (
            resolve_f7_parameter_bounds,
        )

        resolved_bounds = cls(
            edge_width_um=edge_width_um,
            f0=_resolve_f0_bounds(raw_bounds.get("F0"), defaults.f0),
            f1=_resolve_f1_bounds(raw_bounds.get("F1"), defaults.f1),
            f2=_resolve_f2_bounds(raw_bounds.get("F2"), defaults.f2),
            f3=_resolve_f3_bounds(raw_bounds.get("F3"), defaults.f3),
            f4a=_resolve_f4a_bounds(raw_bounds.get("F4a"), defaults.f4a),
            f4b=_resolve_f4b_bounds(raw_bounds.get("F4b"), defaults.f4b),
            f5=_resolve_f5_bounds(raw_bounds.get("F5"), defaults.f5),
            f6=_resolve_f6_bounds(raw_bounds.get("F6"), defaults.f6),
            f7=resolve_f7_parameter_bounds(raw_bounds.get("F7"), defaults.f7),
        )
        resolved_bounds.validate()
        return resolved_bounds

    def validate(self) -> None:
        from multilayerai.targets.rendered_motifs.bounds import F7ParameterBounds
        from multilayerai.targets.rendered_motifs.validation import (
            validate_f7_parameter_bounds,
        )

        family_types_and_values = (
            ("F0", F0ParameterBounds, self.f0),
            ("F1", F1ParameterBounds, self.f1),
            ("F2", F2ParameterBounds, self.f2),
            ("F3", F3ParameterBounds, self.f3),
            ("F4a", F4aParameterBounds, self.f4a),
            ("F4b", F4bParameterBounds, self.f4b),
            ("F5", F5ParameterBounds, self.f5),
            ("F6", F6ParameterBounds, self.f6),
            ("F7", F7ParameterBounds, self.f7),
        )
        for family_name, expected_type, family_bounds in family_types_and_values:
            if not isinstance(family_bounds, expected_type):
                raise ValueError(
                    f"family_parameter_bounds.{family_name} must use "
                    f"{expected_type.__name__}."
                )
        for family_name, ranges in self._ranges_by_family().items():
            for parameter_name, parameter_range in ranges.items():
                _validate_parameter_range(
                    family_name=family_name,
                    parameter_name=parameter_name,
                    parameter_range=parameter_range,
                )
        _validate_parameter_range(
            family_name=None,
            parameter_name="edge_width_um",
            parameter_range=self.edge_width_um,
        )
        _validate_parameter_value(
            family_name="F2",
            parameter_name="lambda1",
            parameter_value=self.f2.band_start_um,
        )
        _validate_parameter_choices(
            family_name="F2",
            parameter_name="lambda2",
            parameter_choices=self.f2.band_end_choices_um,
        )
        for family_name, probability in self._corner_snap_probabilities().items():
            _validate_probability(
                family_name=family_name,
                parameter_name="corner_snap_probability",
                probability=probability,
            )
        if any(
            float(choice) <= float(self.f2.band_start_um.value)
            for choice in self.f2.band_end_choices_um.choices
        ):
            raise ValueError(
                "family_parameter_bounds.F2.lambda2 choices must be greater than "
                "family_parameter_bounds.F2.lambda1.value."
            )
        _validate_single_band_feasibility(
            family_name="F3",
            wavelength_range=self.f3.band_wavelength_um,
            width_range=self.f3.band_width_um,
        )
        _validate_single_band_feasibility(
            family_name="F4a",
            wavelength_range=self.f4a.band_wavelength_um,
            width_range=self.f4a.band_width_um,
        )
        _validate_single_band_feasibility(
            family_name="F4b band A",
            wavelength_range=self.f4b.band_a_wavelength_um,
            width_range=self.f4b.band_width_a_um,
        )
        _validate_single_band_feasibility(
            family_name="F4b band B",
            wavelength_range=self.f4b.band_b_wavelength_um,
            width_range=self.f4b.band_width_b_um,
        )
        _validate_two_band_feasibility(bounds=self.f4b)
        _validate_single_band_feasibility(
            family_name="F5",
            wavelength_range=self.f5.band_wavelength_um,
            width_range=self.f5.band_width_um,
        )
        if float(self.f5.symmetric_split.maximum) > 0.5:
            raise ValueError(
                "family_parameter_bounds.F5.symmetric_split bounds must stay "
                "within [0, 0.5]."
            )
        validate_f7_parameter_bounds(self.f7)

    def to_dict(self) -> Dict[str, Dict[str, Any]]:
        from multilayerai.targets.rendered_motifs.configuration import (
            serialize_f7_parameter_bounds,
        )

        return {
            "edge_width_um": self.edge_width_um.to_dict(),
            "F0": {
                "ge_top_um": self.f0.ge_top_um.to_dict(),
                "ag_ultrathin_um": self.f0.ag_ultrathin_um.to_dict(),
                "ge_mid_um": self.f0.ge_mid_um.to_dict(),
                "ag_back_um": self.f0.ag_back_um.to_dict(),
            },
            "F1": {
                "A_35": self.f1.absorptivity_35.to_dict(),
                "A_58": self.f1.absorptivity_58.to_dict(),
                "A_814": self.f1.absorptivity_814.to_dict(),
                "corner_snap_probability": float(self.f1.corner_snap_probability),
            },
            "F2": {
                "lambda1": self.f2.band_start_um.to_dict(),
                "lambda2": self.f2.band_end_choices_um.to_dict(),
                "A_hi": self.f2.absorptivity_high.to_dict(),
                "A_lo": self.f2.absorptivity_low.to_dict(),
                "corner_snap_probability": float(self.f2.corner_snap_probability),
            },
            "F3": {
                "lambda1": self.f3.band_wavelength_um.to_dict(),
                "band_width": self.f3.band_width_um.to_dict(),
                "A_hi": self.f3.absorptivity_high.to_dict(),
                "A_lo": self.f3.absorptivity_low.to_dict(),
                "corner_snap_probability": float(self.f3.corner_snap_probability),
            },
            "F4a": {
                "lambda1": self.f4a.band_wavelength_um.to_dict(),
                "band_width": self.f4a.band_width_um.to_dict(),
                "A_base": self.f4a.absorptivity_base.to_dict(),
                "A_notch": self.f4a.absorptivity_notch.to_dict(),
                "corner_snap_probability": float(self.f4a.corner_snap_probability),
            },
            "F4b": {
                "lambda1_a": self.f4b.band_a_wavelength_um.to_dict(),
                "lambda1_b": self.f4b.band_b_wavelength_um.to_dict(),
                "band_width_a": self.f4b.band_width_a_um.to_dict(),
                "band_width_b": self.f4b.band_width_b_um.to_dict(),
                "A_hi": self.f4b.absorptivity_high.to_dict(),
                "A_lo": self.f4b.absorptivity_low.to_dict(),
                "corner_snap_probability": float(self.f4b.corner_snap_probability),
            },
            "F5": {
                "lambda1": self.f5.band_wavelength_um.to_dict(),
                "band_width": self.f5.band_width_um.to_dict(),
                "A_blk": self.f5.absorptivity_blocked.to_dict(),
                "T_hi": self.f5.transmittance_high.to_dict(),
                "rho": self.f5.reflectance_share.to_dict(),
                "symmetric_split": self.f5.symmetric_split.to_dict(),
            },
            "F6": {
                "center": self.f6.center_wavelength_um.to_dict(),
                "sigma": self.f6.sigma_um.to_dict(),
                "amplitude": self.f6.amplitude.to_dict(),
                "baseline": self.f6.baseline.to_dict(),
            },
            "F7": serialize_f7_parameter_bounds(self.f7),
        }

    def _ranges_by_family(self) -> Dict[str, Dict[str, ParameterRange]]:
        return {
            "F0": {
                "ge_top_um": self.f0.ge_top_um,
                "ag_ultrathin_um": self.f0.ag_ultrathin_um,
                "ge_mid_um": self.f0.ge_mid_um,
                "ag_back_um": self.f0.ag_back_um,
            },
            "F1": {
                "A_35": self.f1.absorptivity_35,
                "A_58": self.f1.absorptivity_58,
                "A_814": self.f1.absorptivity_814,
            },
            "F2": {
                "A_hi": self.f2.absorptivity_high,
                "A_lo": self.f2.absorptivity_low,
            },
            "F3": {
                "lambda1": self.f3.band_wavelength_um,
                "band_width": self.f3.band_width_um,
                "A_hi": self.f3.absorptivity_high,
                "A_lo": self.f3.absorptivity_low,
            },
            "F4a": {
                "lambda1": self.f4a.band_wavelength_um,
                "band_width": self.f4a.band_width_um,
                "A_base": self.f4a.absorptivity_base,
                "A_notch": self.f4a.absorptivity_notch,
            },
            "F4b": {
                "lambda1_a": self.f4b.band_a_wavelength_um,
                "lambda1_b": self.f4b.band_b_wavelength_um,
                "band_width_a": self.f4b.band_width_a_um,
                "band_width_b": self.f4b.band_width_b_um,
                "A_hi": self.f4b.absorptivity_high,
                "A_lo": self.f4b.absorptivity_low,
            },
            "F5": {
                "lambda1": self.f5.band_wavelength_um,
                "band_width": self.f5.band_width_um,
                "A_blk": self.f5.absorptivity_blocked,
                "T_hi": self.f5.transmittance_high,
                "rho": self.f5.reflectance_share,
                "symmetric_split": self.f5.symmetric_split,
            },
            "F6": {
                "center": self.f6.center_wavelength_um,
                "sigma": self.f6.sigma_um,
                "amplitude": self.f6.amplitude,
                "baseline": self.f6.baseline,
            },
        }

    def _corner_snap_probabilities(self) -> Dict[str, float]:
        return {
            "F1": self.f1.corner_snap_probability,
            "F2": self.f2.corner_snap_probability,
            "F3": self.f3.corner_snap_probability,
            "F4a": self.f4a.corner_snap_probability,
            "F4b": self.f4b.corner_snap_probability,
        }


_POSITIVE_PARAMETER_PATHS: Set[Tuple[Optional[str], str]] = {
    (None, "edge_width_um"),
    ("F0", "ge_top_um"),
    ("F0", "ag_ultrathin_um"),
    ("F0", "ge_mid_um"),
    ("F0", "ag_back_um"),
    ("F3", "lambda1"),
    ("F3", "band_width"),
    ("F4a", "lambda1"),
    ("F4a", "band_width"),
    ("F4b", "lambda1_a"),
    ("F4b", "lambda1_b"),
    ("F4b", "band_width_a"),
    ("F4b", "band_width_b"),
    ("F5", "lambda1"),
    ("F5", "band_width"),
    ("F6", "center"),
    ("F6", "sigma"),
}
_UNIT_INTERVAL_PARAMETER_PATHS: Set[Tuple[Optional[str], str]] = {
    ("F1", "A_35"),
    ("F1", "A_58"),
    ("F1", "A_814"),
    ("F2", "A_hi"),
    ("F2", "A_lo"),
    ("F3", "A_hi"),
    ("F3", "A_lo"),
    ("F4a", "A_base"),
    ("F4a", "A_notch"),
    ("F4b", "A_hi"),
    ("F4b", "A_lo"),
    ("F5", "A_blk"),
    ("F5", "T_hi"),
    ("F5", "rho"),
    ("F5", "symmetric_split"),
    ("F6", "amplitude"),
    ("F6", "baseline"),
}


def _resolve_f0_bounds(
    raw_bounds: Any, defaults: F0ParameterBounds
) -> F0ParameterBounds:
    ranges = _resolve_family_ranges(
        "F0",
        raw_bounds,
        {
            "ge_top_um": defaults.ge_top_um,
            "ag_ultrathin_um": defaults.ag_ultrathin_um,
            "ge_mid_um": defaults.ge_mid_um,
            "ag_back_um": defaults.ag_back_um,
        },
    )
    return F0ParameterBounds(
        ge_top_um=ranges["ge_top_um"],
        ag_ultrathin_um=ranges["ag_ultrathin_um"],
        ge_mid_um=ranges["ge_mid_um"],
        ag_back_um=ranges["ag_back_um"],
    )


def _resolve_f1_bounds(
    raw_bounds: Any, defaults: F1ParameterBounds
) -> F1ParameterBounds:
    ranges = _resolve_family_ranges(
        "F1",
        raw_bounds,
        {
            "A_35": defaults.absorptivity_35,
            "A_58": defaults.absorptivity_58,
            "A_814": defaults.absorptivity_814,
        },
        additional_parameter_names=("corner_snap_probability",),
    )
    raw_family_bounds = {} if raw_bounds is None else raw_bounds
    return F1ParameterBounds(
        absorptivity_35=ranges["A_35"],
        absorptivity_58=ranges["A_58"],
        absorptivity_814=ranges["A_814"],
        corner_snap_probability=_resolve_probability(
            family_name="F1",
            parameter_name="corner_snap_probability",
            raw_probability=raw_family_bounds.get("corner_snap_probability"),
            default_probability=defaults.corner_snap_probability,
        ),
    )


def _resolve_f2_bounds(
    raw_bounds: Any, defaults: F2ParameterBounds
) -> F2ParameterBounds:
    ranges = _resolve_family_ranges(
        "F2",
        raw_bounds,
        {
            "A_hi": defaults.absorptivity_high,
            "A_lo": defaults.absorptivity_low,
        },
        additional_parameter_names=(
            "lambda1",
            "lambda2",
            "corner_snap_probability",
        ),
    )
    raw_family_bounds = {} if raw_bounds is None else raw_bounds
    return F2ParameterBounds(
        band_start_um=_resolve_parameter_value(
            family_name="F2",
            parameter_name="lambda1",
            raw_value=raw_family_bounds.get("lambda1"),
            default_value=defaults.band_start_um,
        ),
        band_end_choices_um=_resolve_parameter_choices(
            family_name="F2",
            parameter_name="lambda2",
            raw_choices=raw_family_bounds.get("lambda2"),
            default_choices=defaults.band_end_choices_um,
        ),
        absorptivity_high=ranges["A_hi"],
        absorptivity_low=ranges["A_lo"],
        corner_snap_probability=_resolve_probability(
            family_name="F2",
            parameter_name="corner_snap_probability",
            raw_probability=raw_family_bounds.get("corner_snap_probability"),
            default_probability=defaults.corner_snap_probability,
        ),
    )


def _resolve_f3_bounds(
    raw_bounds: Any, defaults: F3ParameterBounds
) -> F3ParameterBounds:
    ranges = _resolve_family_ranges(
        "F3",
        raw_bounds,
        {
            "lambda1": defaults.band_wavelength_um,
            "band_width": defaults.band_width_um,
            "A_hi": defaults.absorptivity_high,
            "A_lo": defaults.absorptivity_low,
        },
        additional_parameter_names=("corner_snap_probability",),
    )
    raw_family_bounds = {} if raw_bounds is None else raw_bounds
    return F3ParameterBounds(
        band_wavelength_um=ranges["lambda1"],
        band_width_um=ranges["band_width"],
        absorptivity_high=ranges["A_hi"],
        absorptivity_low=ranges["A_lo"],
        corner_snap_probability=_resolve_probability(
            family_name="F3",
            parameter_name="corner_snap_probability",
            raw_probability=raw_family_bounds.get("corner_snap_probability"),
            default_probability=defaults.corner_snap_probability,
        ),
    )


def _resolve_f4a_bounds(
    raw_bounds: Any, defaults: F4aParameterBounds
) -> F4aParameterBounds:
    ranges = _resolve_family_ranges(
        "F4a",
        raw_bounds,
        {
            "lambda1": defaults.band_wavelength_um,
            "band_width": defaults.band_width_um,
            "A_base": defaults.absorptivity_base,
            "A_notch": defaults.absorptivity_notch,
        },
        additional_parameter_names=("corner_snap_probability",),
    )
    raw_family_bounds = {} if raw_bounds is None else raw_bounds
    return F4aParameterBounds(
        band_wavelength_um=ranges["lambda1"],
        band_width_um=ranges["band_width"],
        absorptivity_base=ranges["A_base"],
        absorptivity_notch=ranges["A_notch"],
        corner_snap_probability=_resolve_probability(
            family_name="F4a",
            parameter_name="corner_snap_probability",
            raw_probability=raw_family_bounds.get("corner_snap_probability"),
            default_probability=defaults.corner_snap_probability,
        ),
    )


def _resolve_f4b_bounds(
    raw_bounds: Any, defaults: F4bParameterBounds
) -> F4bParameterBounds:
    ranges = _resolve_family_ranges(
        "F4b",
        raw_bounds,
        {
            "lambda1_a": defaults.band_a_wavelength_um,
            "lambda1_b": defaults.band_b_wavelength_um,
            "band_width_a": defaults.band_width_a_um,
            "band_width_b": defaults.band_width_b_um,
            "A_hi": defaults.absorptivity_high,
            "A_lo": defaults.absorptivity_low,
        },
        additional_parameter_names=("corner_snap_probability",),
    )
    raw_family_bounds = {} if raw_bounds is None else raw_bounds
    return F4bParameterBounds(
        band_a_wavelength_um=ranges["lambda1_a"],
        band_b_wavelength_um=ranges["lambda1_b"],
        band_width_a_um=ranges["band_width_a"],
        band_width_b_um=ranges["band_width_b"],
        absorptivity_high=ranges["A_hi"],
        absorptivity_low=ranges["A_lo"],
        corner_snap_probability=_resolve_probability(
            family_name="F4b",
            parameter_name="corner_snap_probability",
            raw_probability=raw_family_bounds.get("corner_snap_probability"),
            default_probability=defaults.corner_snap_probability,
        ),
    )


def _resolve_f5_bounds(
    raw_bounds: Any, defaults: F5ParameterBounds
) -> F5ParameterBounds:
    ranges = _resolve_family_ranges(
        "F5",
        raw_bounds,
        {
            "lambda1": defaults.band_wavelength_um,
            "band_width": defaults.band_width_um,
            "A_blk": defaults.absorptivity_blocked,
            "T_hi": defaults.transmittance_high,
            "rho": defaults.reflectance_share,
            "symmetric_split": defaults.symmetric_split,
        },
    )
    return F5ParameterBounds(
        band_wavelength_um=ranges["lambda1"],
        band_width_um=ranges["band_width"],
        absorptivity_blocked=ranges["A_blk"],
        transmittance_high=ranges["T_hi"],
        reflectance_share=ranges["rho"],
        symmetric_split=ranges["symmetric_split"],
    )


def _resolve_f6_bounds(
    raw_bounds: Any, defaults: F6ParameterBounds
) -> F6ParameterBounds:
    ranges = _resolve_family_ranges(
        "F6",
        raw_bounds,
        {
            "center": defaults.center_wavelength_um,
            "sigma": defaults.sigma_um,
            "amplitude": defaults.amplitude,
            "baseline": defaults.baseline,
        },
    )
    return F6ParameterBounds(
        center_wavelength_um=ranges["center"],
        sigma_um=ranges["sigma"],
        amplitude=ranges["amplitude"],
        baseline=ranges["baseline"],
    )


def _resolve_family_ranges(
    family_name: str,
    raw_family_bounds: Any,
    default_ranges: Dict[str, ParameterRange],
    additional_parameter_names: Tuple[str, ...] = (),
) -> Dict[str, ParameterRange]:
    if raw_family_bounds is None:
        return default_ranges
    if not isinstance(raw_family_bounds, dict):
        raise ValueError(f"family_parameter_bounds.{family_name} must be a dictionary.")
    expected_parameter_names = set(default_ranges) | set(additional_parameter_names)
    unexpected_keys = sorted(set(raw_family_bounds) - expected_parameter_names)
    if len(unexpected_keys) > 0:
        raise ValueError(
            f"family_parameter_bounds.{family_name} has unknown parameter keys: "
            f"{unexpected_keys}."
        )
    return {
        parameter_name: _resolve_parameter_range(
            family_name=family_name,
            parameter_name=parameter_name,
            raw_range=raw_family_bounds.get(parameter_name),
            default_range=default_range,
        )
        for parameter_name, default_range in default_ranges.items()
    }


def _resolve_parameter_value(
    family_name: str,
    parameter_name: str,
    raw_value: Any,
    default_value: ParameterValue,
) -> ParameterValue:
    parameter_path = _format_parameter_path(family_name, parameter_name)
    if raw_value is None:
        return default_value
    if not isinstance(raw_value, dict):
        raise ValueError(f"{parameter_path} must be a dictionary.")
    unexpected_keys = sorted(set(raw_value) - {"value"})
    if len(unexpected_keys) > 0:
        raise ValueError(f"{parameter_path} has unknown value keys: {unexpected_keys}.")
    return ParameterValue(value=raw_value.get("value", default_value.value))


def _resolve_parameter_choices(
    family_name: str,
    parameter_name: str,
    raw_choices: Any,
    default_choices: ParameterChoices,
) -> ParameterChoices:
    parameter_path = _format_parameter_path(family_name, parameter_name)
    if raw_choices is None:
        return default_choices
    if not isinstance(raw_choices, dict):
        raise ValueError(f"{parameter_path} must be a dictionary.")
    unexpected_keys = sorted(set(raw_choices) - {"choices"})
    if len(unexpected_keys) > 0:
        raise ValueError(
            f"{parameter_path} has unknown choices keys: {unexpected_keys}."
        )
    choices = raw_choices.get("choices", default_choices.choices)
    if not isinstance(choices, (list, tuple)):
        raise ValueError(f"{parameter_path}.choices must be a list or tuple.")
    return ParameterChoices(choices=tuple(choices))


def _resolve_parameter_range(
    family_name: Optional[str],
    parameter_name: str,
    raw_range: Any,
    default_range: ParameterRange,
) -> ParameterRange:
    parameter_path = _format_parameter_path(family_name, parameter_name)
    if raw_range is None:
        return default_range
    if not isinstance(raw_range, dict):
        raise ValueError(f"{parameter_path} must be a dictionary.")
    unexpected_keys = sorted(set(raw_range) - {"min", "max"})
    if len(unexpected_keys) > 0:
        raise ValueError(f"{parameter_path} has unknown bound keys: {unexpected_keys}.")
    minimum = raw_range.get("min", default_range.minimum)
    maximum = raw_range.get("max", default_range.maximum)
    return ParameterRange(minimum=minimum, maximum=maximum)


def _resolve_probability(
    family_name: str,
    parameter_name: str,
    raw_probability: Any,
    default_probability: float,
) -> float:
    if raw_probability is None:
        return default_probability
    return raw_probability


def _validate_parameter_range(
    family_name: Optional[str],
    parameter_name: str,
    parameter_range: Any,
) -> None:
    parameter_path = _format_parameter_path(family_name, parameter_name)
    if not isinstance(parameter_range, ParameterRange):
        raise ValueError(f"{parameter_path} must use ParameterRange.")
    if not _is_finite_real_number(parameter_range.minimum):
        raise ValueError(f"{parameter_path}.min must be a finite real number.")
    if not _is_finite_real_number(parameter_range.maximum):
        raise ValueError(f"{parameter_path}.max must be a finite real number.")
    minimum = float(parameter_range.minimum)
    maximum = float(parameter_range.maximum)
    if minimum > maximum:
        raise ValueError(f"{parameter_path}.min must not exceed max.")
    parameter_key = (family_name, parameter_name)
    if parameter_key in _POSITIVE_PARAMETER_PATHS and minimum <= 0.0:
        raise ValueError(f"{parameter_path} bounds must be positive.")
    if parameter_key in _UNIT_INTERVAL_PARAMETER_PATHS and (
        minimum < 0.0 or maximum > 1.0
    ):
        raise ValueError(f"{parameter_path} bounds must stay within [0, 1].")


def _validate_probability(
    family_name: str,
    parameter_name: str,
    probability: Any,
) -> None:
    parameter_path = _format_parameter_path(family_name, parameter_name)
    if not _is_finite_real_number(probability):
        raise ValueError(f"{parameter_path} must be a finite real number.")
    if float(probability) < 0.0 or float(probability) > 1.0:
        raise ValueError(f"{parameter_path} must stay within [0, 1].")


def _validate_parameter_value(
    family_name: str,
    parameter_name: str,
    parameter_value: Any,
) -> None:
    parameter_path = _format_parameter_path(family_name, parameter_name)
    if not isinstance(parameter_value, ParameterValue):
        raise ValueError(f"{parameter_path} must use ParameterValue.")
    if not _is_finite_real_number(parameter_value.value):
        raise ValueError(f"{parameter_path}.value must be a finite real number.")
    if float(parameter_value.value) <= 0.0:
        raise ValueError(f"{parameter_path}.value must be positive.")


def _validate_parameter_choices(
    family_name: str,
    parameter_name: str,
    parameter_choices: Any,
) -> None:
    parameter_path = _format_parameter_path(family_name, parameter_name)
    if not isinstance(parameter_choices, ParameterChoices):
        raise ValueError(f"{parameter_path} must use ParameterChoices.")
    if not isinstance(parameter_choices.choices, tuple):
        raise ValueError(f"{parameter_path}.choices must be a tuple.")
    if len(parameter_choices.choices) == 0:
        raise ValueError(f"{parameter_path}.choices must not be empty.")
    for choice_index, choice in enumerate(parameter_choices.choices):
        if not _is_finite_real_number(choice):
            raise ValueError(
                f"{parameter_path}.choices[{choice_index}] must be a finite real "
                "number."
            )
        if float(choice) <= 0.0:
            raise ValueError(
                f"{parameter_path}.choices[{choice_index}] must be positive."
            )


def _validate_single_band_feasibility(
    family_name: str,
    wavelength_range: ParameterRange,
    width_range: ParameterRange,
) -> None:
    available_span_um = MAXIMUM_BAND_END_WAVELENGTH_UM - float(wavelength_range.minimum)
    if float(width_range.maximum) > available_span_um:
        raise ValueError(
            f"family_parameter_bounds.{family_name} maximum band width must not exceed "
            f"the wavelength span of {available_span_um}."
        )


def _validate_two_band_feasibility(bounds: F4bParameterBounds) -> None:
    earliest_band_a_end_um = float(bounds.band_a_wavelength_um.minimum) + float(
        bounds.band_width_a_um.minimum
    )
    latest_band_b_start_um = min(
        float(bounds.band_b_wavelength_um.maximum),
        MAXIMUM_BAND_END_WAVELENGTH_UM - float(bounds.band_width_b_um.minimum),
    )
    band_a_before_band_b = earliest_band_a_end_um <= latest_band_b_start_um
    if not band_a_before_band_b:
        raise ValueError(
            "family_parameter_bounds.F4b must allow band A before non-overlapping "
            "band B at the configured minimum widths."
        )


def _format_parameter_path(family_name: Optional[str], parameter_name: str) -> str:
    if family_name is None:
        return f"family_parameter_bounds.{parameter_name}"
    return f"family_parameter_bounds.{family_name}.{parameter_name}"


def _is_finite_real_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, bool)
        and np.isfinite(float(value))
    )

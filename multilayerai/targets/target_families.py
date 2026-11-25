import abc
from dataclasses import dataclass, field
from typing import Any, Dict, Literal, Optional, Tuple, Union

import numpy as np
from numpy.typing import NDArray

from multilayerai.targets.parameter_bounds import (
    DEFAULT_EDGE_WIDTH_RANGE_UM,
    F1ParameterBounds,
    F2ParameterBounds,
    F3ParameterBounds,
    F4aParameterBounds,
    F4bParameterBounds,
    F5ParameterBounds,
    F6ParameterBounds,
    MAXIMUM_BAND_END_WAVELENGTH_UM,
    ParameterChoices,
    ParameterRange,
    TargetParameterBounds,
)

TargetParameter = Union[float, int, str]
TargetParams = Dict[str, TargetParameter]
Variant = Literal["SMOOTH", "HARD"]

SMOOTH_VARIANT: Variant = "SMOOTH"
HARD_VARIANT: Variant = "HARD"
EDGE_WIDTH_BOUNDS_UM: Tuple[float, float] = (
    DEFAULT_EDGE_WIDTH_RANGE_UM.minimum,
    DEFAULT_EDGE_WIDTH_RANGE_UM.maximum,
)
RTA_ENERGY_TOLERANCE: float = 1e-6
F5_SUBMODE_PROBABILITY: float = 0.25
F5_CORNER_SNAP_PROBABILITY: float = 0.25
F6_CORNER_SNAP_PROBABILITY: float = 0.25


@dataclass(frozen=True)
class TargetSample:
    family_name: str
    params: TargetParams
    variant: str
    pair_id: int
    target_rta: NDArray[np.float32]
    metadata: Dict[str, Any] = field(default_factory=dict)


class TargetFamily(abc.ABC):
    supports_hard_edge_pairing: bool = True

    def __init__(
        self,
        name: str,
        edge_width_bounds_um: Tuple[float, float] = EDGE_WIDTH_BOUNDS_UM,
    ):
        self.name = name
        self.edge_width_bounds_um = edge_width_bounds_um

    def sample_edge_width_um(self, rng: np.random.Generator) -> float:
        return float(
            rng.uniform(
                self.edge_width_bounds_um[0],
                self.edge_width_bounds_um[1],
            )
        )

    @abc.abstractmethod
    def sample_params(self, rng: np.random.Generator) -> TargetParams:
        raise NotImplementedError()

    @abc.abstractmethod
    def render(
        self,
        wavelengths_um: NDArray[float],
        params: TargetParams,
        variant: str,
        w: Optional[float],
    ) -> NDArray[np.float32]:
        raise NotImplementedError()


def logistic_step(
    wavelengths_um: NDArray[float], lambda0_um: float, edge_width_um: float
) -> NDArray[float]:
    if edge_width_um <= 0.0:
        raise ValueError(
            f"edge_width_um must be positive. Received edge_width_um={edge_width_um}."
        )
    normalized = (wavelengths_um - lambda0_um) / edge_width_um
    return _stable_sigmoid(normalized)


def box(
    wavelengths_um: NDArray[float],
    lambda1_um: float,
    lambda2_um: float,
    edge_width_um: float,
) -> NDArray[float]:
    _validate_interval_bounds(lambda1_um=lambda1_um, lambda2_um=lambda2_um)
    lower_step = logistic_step(
        wavelengths_um=wavelengths_um,
        lambda0_um=lambda1_um,
        edge_width_um=edge_width_um,
    )
    upper_step = logistic_step(
        wavelengths_um=wavelengths_um,
        lambda0_um=lambda2_um,
        edge_width_um=edge_width_um,
    )
    return lower_step * (1.0 - upper_step)


def box_hard(
    wavelengths_um: NDArray[float],
    lambda1_um: float,
    lambda2_um: float,
    include_right_boundary: bool = True,
) -> NDArray[float]:
    _validate_interval_bounds(lambda1_um=lambda1_um, lambda2_um=lambda2_um)
    left_condition = wavelengths_um >= lambda1_um
    if include_right_boundary:
        right_condition = wavelengths_um <= lambda2_um
    else:
        right_condition = wavelengths_um < lambda2_um
    return np.logical_and(left_condition, right_condition).astype(float)


def build_opaque_back_target(absorptivity: NDArray[float]) -> NDArray[np.float32]:
    if absorptivity.ndim != 1:
        raise ValueError(
            f"absorptivity must be 1D. Received shape={absorptivity.shape}."
        )
    transmissivity = np.zeros_like(absorptivity)
    reflectivity = 1.0 - absorptivity
    legacy_target_rta = np.column_stack((reflectivity, transmissivity, absorptivity))
    validate_target_rta(target_rta=legacy_target_rta)
    target_rta = build_channel_target(
        reflectance=reflectivity,
        transmittance=transmissivity,
    )
    target_rta[...] = legacy_target_rta
    return target_rta


def build_channel_target(
    reflectance: NDArray[float],
    transmittance: NDArray[float],
) -> NDArray[np.float32]:
    if reflectance.ndim != 1:
        raise ValueError(f"reflectance must be 1D. Received shape={reflectance.shape}.")
    if transmittance.ndim != 1:
        raise ValueError(
            f"transmittance must be 1D. Received shape={transmittance.shape}."
        )
    if reflectance.shape != transmittance.shape:
        raise ValueError(
            "reflectance and transmittance must have matching shapes. "
            f"Received reflectance={reflectance.shape}, "
            f"transmittance={transmittance.shape}."
        )
    if not np.isrealobj(reflectance) or not np.isrealobj(transmittance):
        raise ValueError("reflectance and transmittance must be real-valued.")
    if not np.all(np.isfinite(reflectance)) or not np.all(np.isfinite(transmittance)):
        raise ValueError("reflectance and transmittance must contain finite values.")

    clipped_reflectance = np.clip(reflectance, 0.0, 1.0).astype(np.float32)
    maximum_transmittance = np.float32(1.0) - clipped_reflectance
    clipped_transmittance = np.clip(
        transmittance,
        0.0,
        maximum_transmittance,
    ).astype(np.float32)
    absorptance = np.float32(1.0) - (clipped_reflectance + clipped_transmittance)
    target_rta = np.column_stack(
        (clipped_reflectance, clipped_transmittance, absorptance)
    )
    validate_target_rta(target_rta=target_rta)
    return target_rta


def validate_target_rta(
    target_rta: NDArray[float], tolerance: float = RTA_ENERGY_TOLERANCE
) -> None:
    if target_rta.ndim != 2 or target_rta.shape[1] != 3:
        raise ValueError(
            f"target_rta must have shape [W, 3]. Received {target_rta.shape}."
        )
    if not np.all(np.isfinite(target_rta)):
        raise ValueError("target_rta contains non-finite values.")
    if np.any(target_rta < -tolerance) or np.any(target_rta > 1.0 + tolerance):
        raise ValueError("target_rta values must stay within [0, 1].")
    energy_error = np.abs(target_rta.sum(axis=1) - 1.0)
    if np.any(energy_error > tolerance):
        raise ValueError(
            "target_rta violates per-wavelength energy conservation "
            f"within tolerance={tolerance}."
        )


class F1ThreeBandAbsorptanceFamily(TargetFamily):
    def __init__(
        self,
        parameter_bounds: F1ParameterBounds = F1ParameterBounds(),
        edge_width_bounds_um: Tuple[float, float] = EDGE_WIDTH_BOUNDS_UM,
    ):
        super().__init__(name="F1", edge_width_bounds_um=edge_width_bounds_um)
        self.parameter_bounds = parameter_bounds

    def sample_params(self, rng: np.random.Generator) -> TargetParams:
        absorptivity_35 = _sample_uniform(rng, self.parameter_bounds.absorptivity_35)
        absorptivity_58 = _sample_uniform(rng, self.parameter_bounds.absorptivity_58)
        absorptivity_814 = _sample_uniform(rng, self.parameter_bounds.absorptivity_814)
        if _sample_corner_snap(rng, self.parameter_bounds.corner_snap_probability):
            absorptivity_35 = float(absorptivity_35 >= 0.5)
            absorptivity_58 = float(absorptivity_58 >= 0.5)
            absorptivity_814 = float(absorptivity_814 >= 0.5)
        return {
            "A_35": absorptivity_35,
            "A_58": absorptivity_58,
            "A_814": absorptivity_814,
        }

    def render(
        self,
        wavelengths_um: NDArray[float],
        params: TargetParams,
        variant: str,
        w: Optional[float],
    ) -> NDArray[np.float32]:
        parsed_variant = _parse_variant(variant=variant)
        absorptivity_35 = _get_param_as_float(params=params, key="A_35")
        absorptivity_58 = _get_param_as_float(params=params, key="A_58")
        absorptivity_814 = _get_param_as_float(params=params, key="A_814")

        if parsed_variant == SMOOTH_VARIANT:
            width_um = _resolve_smooth_edge_width(
                w=w, edge_width_bounds_um=self.edge_width_bounds_um
            )
            absorptivity = (
                absorptivity_35 * box(wavelengths_um, 3.0, 5.0, width_um)
                + absorptivity_58 * box(wavelengths_um, 5.0, 8.0, width_um)
                + absorptivity_814 * box(wavelengths_um, 8.0, 14.0, width_um)
            )
        else:
            absorptivity = (
                absorptivity_35 * box_hard(wavelengths_um, 3.0, 5.0, False)
                + absorptivity_58 * box_hard(wavelengths_um, 5.0, 8.0, False)
                + absorptivity_814 * box_hard(wavelengths_um, 8.0, 14.0, True)
            )
        return build_opaque_back_target(absorptivity=absorptivity)


class F2RadiativeCoolingWindowFamily(TargetFamily):
    def __init__(
        self,
        parameter_bounds: F2ParameterBounds = F2ParameterBounds(),
        edge_width_bounds_um: Tuple[float, float] = EDGE_WIDTH_BOUNDS_UM,
    ):
        super().__init__(name="F2", edge_width_bounds_um=edge_width_bounds_um)
        self.parameter_bounds = parameter_bounds

    def sample_params(self, rng: np.random.Generator) -> TargetParams:
        band_end_um = _sample_choice(rng, self.parameter_bounds.band_end_choices_um)
        absorptivity_high = _sample_uniform(
            rng, self.parameter_bounds.absorptivity_high
        )
        absorptivity_low = _sample_uniform(rng, self.parameter_bounds.absorptivity_low)
        params = {
            "lambda1": float(self.parameter_bounds.band_start_um.value),
            "lambda2": band_end_um,
            "A_hi": absorptivity_high,
            "A_lo": absorptivity_low,
        }
        if _sample_corner_snap(rng, self.parameter_bounds.corner_snap_probability):
            params["A_hi"] = 1.0
            params["A_lo"] = 0.0
        return params

    def render(
        self,
        wavelengths_um: NDArray[float],
        params: TargetParams,
        variant: str,
        w: Optional[float],
    ) -> NDArray[np.float32]:
        parsed_variant = _parse_variant(variant=variant)
        lambda1_um = _get_param_as_float(params=params, key="lambda1")
        lambda2_um = _get_param_as_float(params=params, key="lambda2")
        absorptivity_high = _get_param_as_float(params=params, key="A_hi")
        absorptivity_low = _get_param_as_float(params=params, key="A_lo")

        mask = _render_band_mask(
            wavelengths_um=wavelengths_um,
            lambda1_um=lambda1_um,
            lambda2_um=lambda2_um,
            variant=parsed_variant,
            w=w,
            edge_width_bounds_um=self.edge_width_bounds_um,
        )
        absorptivity = absorptivity_low + (absorptivity_high - absorptivity_low) * mask
        return build_opaque_back_target(absorptivity=absorptivity)


class F3RandomBandPassFamily(TargetFamily):
    def __init__(
        self,
        parameter_bounds: F3ParameterBounds = F3ParameterBounds(),
        edge_width_bounds_um: Tuple[float, float] = EDGE_WIDTH_BOUNDS_UM,
    ):
        super().__init__(name="F3", edge_width_bounds_um=edge_width_bounds_um)
        self.parameter_bounds = parameter_bounds

    def sample_params(self, rng: np.random.Generator) -> TargetParams:
        max_attempts = 256
        for _ in range(max_attempts):
            lambda1_um = _sample_uniform(rng, self.parameter_bounds.band_wavelength_um)
            band_width_um = _sample_uniform(rng, self.parameter_bounds.band_width_um)
            lambda2_um = lambda1_um + band_width_um
            if lambda2_um <= MAXIMUM_BAND_END_WAVELENGTH_UM:
                params = {
                    "lambda1": lambda1_um,
                    "lambda2": lambda2_um,
                    "A_hi": _sample_uniform(
                        rng, self.parameter_bounds.absorptivity_high
                    ),
                    "A_lo": _sample_uniform(
                        rng, self.parameter_bounds.absorptivity_low
                    ),
                }
                if _sample_corner_snap(
                    rng, self.parameter_bounds.corner_snap_probability
                ):
                    params["A_hi"] = 1.0
                    params["A_lo"] = 0.0
                return params
        raise RuntimeError("Failed to sample valid F3 parameters.")

    def render(
        self,
        wavelengths_um: NDArray[float],
        params: TargetParams,
        variant: str,
        w: Optional[float],
    ) -> NDArray[np.float32]:
        parsed_variant = _parse_variant(variant=variant)
        lambda1_um = _get_param_as_float(params=params, key="lambda1")
        lambda2_um = _get_param_as_float(params=params, key="lambda2")
        absorptivity_high = _get_param_as_float(params=params, key="A_hi")
        absorptivity_low = _get_param_as_float(params=params, key="A_lo")

        mask = _render_band_mask(
            wavelengths_um=wavelengths_um,
            lambda1_um=lambda1_um,
            lambda2_um=lambda2_um,
            variant=parsed_variant,
            w=w,
            edge_width_bounds_um=self.edge_width_bounds_um,
        )
        absorptivity = absorptivity_low + (absorptivity_high - absorptivity_low) * mask
        return build_opaque_back_target(absorptivity=absorptivity)


class F4aNotchFamily(TargetFamily):
    def __init__(
        self,
        parameter_bounds: F4aParameterBounds = F4aParameterBounds(),
        edge_width_bounds_um: Tuple[float, float] = EDGE_WIDTH_BOUNDS_UM,
    ):
        super().__init__(name="F4a", edge_width_bounds_um=edge_width_bounds_um)
        self.parameter_bounds = parameter_bounds

    def sample_params(self, rng: np.random.Generator) -> TargetParams:
        band_width_um = _sample_uniform(rng, self.parameter_bounds.band_width_um)
        lambda1_um = _sample_band_start(
            rng=rng,
            wavelength_range=self.parameter_bounds.band_wavelength_um,
            band_width_um=band_width_um,
        )
        params = {
            "lambda1": lambda1_um,
            "lambda2": lambda1_um + band_width_um,
            "A_base": _sample_uniform(rng, self.parameter_bounds.absorptivity_base),
            "A_notch": _sample_uniform(rng, self.parameter_bounds.absorptivity_notch),
        }
        if _sample_corner_snap(rng, self.parameter_bounds.corner_snap_probability):
            params["A_base"] = 1.0
            params["A_notch"] = 0.0
        return params

    def render(
        self,
        wavelengths_um: NDArray[float],
        params: TargetParams,
        variant: str,
        w: Optional[float],
    ) -> NDArray[np.float32]:
        parsed_variant = _parse_variant(variant=variant)
        lambda1_um = _get_param_as_float(params=params, key="lambda1")
        lambda2_um = _get_param_as_float(params=params, key="lambda2")
        absorptivity_base = _get_param_as_float(params=params, key="A_base")
        absorptivity_notch = _get_param_as_float(params=params, key="A_notch")

        mask = _render_band_mask(
            wavelengths_um=wavelengths_um,
            lambda1_um=lambda1_um,
            lambda2_um=lambda2_um,
            variant=parsed_variant,
            w=w,
            edge_width_bounds_um=self.edge_width_bounds_um,
        )
        absorptivity = (
            absorptivity_base - (absorptivity_base - absorptivity_notch) * mask
        )
        return build_opaque_back_target(absorptivity=absorptivity)


class F4bTwoBandFamily(TargetFamily):
    def __init__(
        self,
        parameter_bounds: F4bParameterBounds = F4bParameterBounds(),
        edge_width_bounds_um: Tuple[float, float] = EDGE_WIDTH_BOUNDS_UM,
    ):
        super().__init__(name="F4b", edge_width_bounds_um=edge_width_bounds_um)
        self.parameter_bounds = parameter_bounds

    def sample_params(self, rng: np.random.Generator) -> TargetParams:
        max_attempts = 512
        for _ in range(max_attempts):
            width_a_um = _sample_uniform(rng, self.parameter_bounds.band_width_a_um)
            width_b_um = _sample_uniform(rng, self.parameter_bounds.band_width_b_um)
            lambda1_a_um = _sample_band_start(
                rng=rng,
                wavelength_range=self.parameter_bounds.band_a_wavelength_um,
                band_width_um=width_a_um,
            )
            lambda2_a_um = lambda1_a_um + width_a_um
            lambda1_b_um = _sample_band_start(
                rng=rng,
                wavelength_range=self.parameter_bounds.band_b_wavelength_um,
                band_width_um=width_b_um,
            )
            lambda2_b_um = lambda1_b_um + width_b_um

            if lambda2_a_um <= lambda1_b_um:
                params = {
                    "lambda1_a": lambda1_a_um,
                    "lambda2_a": lambda2_a_um,
                    "lambda1_b": lambda1_b_um,
                    "lambda2_b": lambda2_b_um,
                    "A_hi": _sample_uniform(
                        rng, self.parameter_bounds.absorptivity_high
                    ),
                    "A_lo": _sample_uniform(
                        rng, self.parameter_bounds.absorptivity_low
                    ),
                }
                if _sample_corner_snap(
                    rng, self.parameter_bounds.corner_snap_probability
                ):
                    params["A_hi"] = 1.0
                    params["A_lo"] = 0.0
                return params
            if lambda2_b_um <= lambda1_a_um and self._bands_are_interchangeable():
                params = {
                    "lambda1_a": lambda1_b_um,
                    "lambda2_a": lambda2_b_um,
                    "lambda1_b": lambda1_a_um,
                    "lambda2_b": lambda2_a_um,
                    "A_hi": _sample_uniform(
                        rng, self.parameter_bounds.absorptivity_high
                    ),
                    "A_lo": _sample_uniform(
                        rng, self.parameter_bounds.absorptivity_low
                    ),
                }
                if _sample_corner_snap(
                    rng, self.parameter_bounds.corner_snap_probability
                ):
                    params["A_hi"] = 1.0
                    params["A_lo"] = 0.0
                return params
        raise RuntimeError("Failed to sample valid F4b parameters.")

    def _bands_are_interchangeable(self) -> bool:
        return (
            self.parameter_bounds.band_a_wavelength_um
            == self.parameter_bounds.band_b_wavelength_um
            and self.parameter_bounds.band_width_a_um
            == self.parameter_bounds.band_width_b_um
        )

    def render(
        self,
        wavelengths_um: NDArray[float],
        params: TargetParams,
        variant: str,
        w: Optional[float],
    ) -> NDArray[np.float32]:
        parsed_variant = _parse_variant(variant=variant)
        lambda1_a_um = _get_param_as_float(params=params, key="lambda1_a")
        lambda2_a_um = _get_param_as_float(params=params, key="lambda2_a")
        lambda1_b_um = _get_param_as_float(params=params, key="lambda1_b")
        lambda2_b_um = _get_param_as_float(params=params, key="lambda2_b")
        absorptivity_high = _get_param_as_float(params=params, key="A_hi")
        absorptivity_low = _get_param_as_float(params=params, key="A_lo")

        mask_a = _render_band_mask(
            wavelengths_um=wavelengths_um,
            lambda1_um=lambda1_a_um,
            lambda2_um=lambda2_a_um,
            variant=parsed_variant,
            w=w,
            edge_width_bounds_um=self.edge_width_bounds_um,
            include_right_boundary=False,
        )
        mask_b = _render_band_mask(
            wavelengths_um=wavelengths_um,
            lambda1_um=lambda1_b_um,
            lambda2_um=lambda2_b_um,
            variant=parsed_variant,
            w=w,
            edge_width_bounds_um=self.edge_width_bounds_um,
            include_right_boundary=True,
        )
        combined_mask = np.maximum(mask_a, mask_b)
        absorptivity = (
            absorptivity_low + (absorptivity_high - absorptivity_low) * combined_mask
        )
        return build_opaque_back_target(absorptivity=absorptivity)


class F5TransmitBandBlockFamily(TargetFamily):
    def __init__(
        self,
        parameter_bounds: F5ParameterBounds = F5ParameterBounds(),
        edge_width_bounds_um: Tuple[float, float] = EDGE_WIDTH_BOUNDS_UM,
    ):
        super().__init__(name="F5", edge_width_bounds_um=edge_width_bounds_um)
        self.parameter_bounds = parameter_bounds

    def sample_params(self, rng: np.random.Generator) -> TargetParams:
        band_width_um = _sample_uniform(rng, self.parameter_bounds.band_width_um)
        lambda1_um = _sample_band_start(
            rng=rng,
            wavelength_range=self.parameter_bounds.band_wavelength_um,
            band_width_um=band_width_um,
        )
        absorptivity_blocked = _sample_uniform(
            rng, self.parameter_bounds.absorptivity_blocked
        )
        transmittance_high = _sample_uniform(
            rng, self.parameter_bounds.transmittance_high
        )
        reflectance_share = _sample_uniform(
            rng, self.parameter_bounds.reflectance_share
        )
        symmetric_split = _sample_uniform(rng, self.parameter_bounds.symmetric_split)
        submode = rng.random() < F5_SUBMODE_PROBABILITY
        snap = rng.random() < F5_CORNER_SNAP_PROBABILITY
        if snap:
            absorptivity_blocked = 1.0
            transmittance_high = 1.0
            reflectance_share = 0.0
            if submode:
                symmetric_split = 0.5
        return {
            "lambda1": lambda1_um,
            "band_width": band_width_um,
            "A_blk": absorptivity_blocked,
            "T_hi": transmittance_high,
            "rho": reflectance_share,
            "symmetric_split": symmetric_split,
            "submode": int(submode),
            "snap": int(snap),
        }

    def render(
        self,
        wavelengths_um: NDArray[float],
        params: TargetParams,
        variant: str,
        w: Optional[float],
    ) -> NDArray[np.float32]:
        parsed_variant = _parse_variant(variant=variant)
        lambda1_um = _get_param_as_float(params=params, key="lambda1")
        band_width_um = _get_param_as_float(params=params, key="band_width")
        absorptivity_blocked = _get_param_as_float(params=params, key="A_blk")
        transmittance_high = _get_param_as_float(params=params, key="T_hi")
        reflectance_share = _get_param_as_float(params=params, key="rho")
        symmetric_split = _get_param_as_float(params=params, key="symmetric_split")
        submode = _get_param_as_flag(params=params, key="submode")
        snap = _get_param_as_flag(params=params, key="snap")
        if snap:
            absorptivity_blocked = 1.0
            transmittance_high = 1.0
            reflectance_share = 0.0
            if submode:
                symmetric_split = 0.5

        mask = _render_band_mask(
            wavelengths_um=wavelengths_um,
            lambda1_um=lambda1_um,
            lambda2_um=lambda1_um + band_width_um,
            variant=parsed_variant,
            w=w,
            edge_width_bounds_um=self.edge_width_bounds_um,
        )
        if submode:
            reflectance_out_of_band = symmetric_split
            transmittance_out_of_band = symmetric_split
        else:
            transmittance_out_of_band = transmittance_high
            reflectance_out_of_band = reflectance_share * (1.0 - transmittance_high)
        reflectance_in_band = 1.0 - absorptivity_blocked
        reflectance = (
            reflectance_out_of_band
            + (reflectance_in_band - reflectance_out_of_band) * mask
        )
        transmittance = transmittance_out_of_band * (1.0 - mask)
        return build_channel_target(
            reflectance=reflectance,
            transmittance=transmittance,
        )


class F6NarrowPeakFamily(TargetFamily):
    supports_hard_edge_pairing: bool = False

    def __init__(
        self,
        parameter_bounds: F6ParameterBounds = F6ParameterBounds(),
    ):
        super().__init__(name="F6")
        self.parameter_bounds = parameter_bounds

    def sample_params(self, rng: np.random.Generator) -> TargetParams:
        center_um = _sample_uniform(rng, self.parameter_bounds.center_wavelength_um)
        sigma_um = _sample_uniform(rng, self.parameter_bounds.sigma_um)
        amplitude = _sample_uniform(rng, self.parameter_bounds.amplitude)
        baseline = _sample_uniform(rng, self.parameter_bounds.baseline)
        snap = rng.random() < F6_CORNER_SNAP_PROBABILITY
        if snap:
            amplitude = 1.0
            baseline = 0.0
        return {
            "center": center_um,
            "sigma": sigma_um,
            "amplitude": amplitude,
            "baseline": baseline,
            "snap": int(snap),
        }

    def render(
        self,
        wavelengths_um: NDArray[float],
        params: TargetParams,
        variant: str,
        w: Optional[float],
    ) -> NDArray[np.float32]:
        if variant != SMOOTH_VARIANT:
            raise ValueError(
                f"{self.name} supports only variant={SMOOTH_VARIANT}. "
                f"Received variant={variant}."
            )
        if w is not None:
            raise ValueError(f"{self.name} does not accept w. Received w={w}.")
        center_um = _get_param_as_float(params=params, key="center")
        sigma_um = _get_param_as_float(params=params, key="sigma")
        if sigma_um <= 0.0:
            raise ValueError(f"sigma must be positive. Received sigma={sigma_um}.")
        amplitude = _get_param_as_float(params=params, key="amplitude")
        baseline = _get_param_as_float(params=params, key="baseline")
        snap = _get_param_as_flag(params=params, key="snap")
        if snap:
            amplitude = 1.0
            baseline = 0.0

        normalized_offset = (wavelengths_um - center_um) / sigma_um
        gaussian = np.exp(-0.5 * np.square(normalized_offset))
        absorptivity = baseline + amplitude * gaussian
        return build_channel_target(
            reflectance=1.0 - absorptivity,
            transmittance=np.zeros_like(absorptivity),
        )


def build_boxy_target_family_library(
    parameter_bounds: Optional[TargetParameterBounds] = None,
) -> Dict[str, TargetFamily]:
    resolved_bounds = parameter_bounds or TargetParameterBounds()
    resolved_bounds.validate()
    edge_width_bounds_um = (
        float(resolved_bounds.edge_width_um.minimum),
        float(resolved_bounds.edge_width_um.maximum),
    )
    family_instances: Dict[str, TargetFamily] = {
        "F1": F1ThreeBandAbsorptanceFamily(
            parameter_bounds=resolved_bounds.f1,
            edge_width_bounds_um=edge_width_bounds_um,
        ),
        "F2": F2RadiativeCoolingWindowFamily(
            parameter_bounds=resolved_bounds.f2,
            edge_width_bounds_um=edge_width_bounds_um,
        ),
        "F3": F3RandomBandPassFamily(
            parameter_bounds=resolved_bounds.f3,
            edge_width_bounds_um=edge_width_bounds_um,
        ),
        "F4a": F4aNotchFamily(
            parameter_bounds=resolved_bounds.f4a,
            edge_width_bounds_um=edge_width_bounds_um,
        ),
        "F4b": F4bTwoBandFamily(
            parameter_bounds=resolved_bounds.f4b,
            edge_width_bounds_um=edge_width_bounds_um,
        ),
        "F5": F5TransmitBandBlockFamily(
            parameter_bounds=resolved_bounds.f5,
            edge_width_bounds_um=edge_width_bounds_um,
        ),
    }
    return family_instances


def _validate_interval_bounds(lambda1_um: float, lambda2_um: float) -> None:
    if lambda2_um <= lambda1_um:
        raise ValueError(
            f"lambda2_um must be greater than lambda1_um. "
            f"Received lambda1_um={lambda1_um}, lambda2_um={lambda2_um}."
        )


def _parse_variant(variant: str) -> Variant:
    if variant not in (SMOOTH_VARIANT, HARD_VARIANT):
        raise ValueError(
            f"Unsupported variant={variant}. Expected one of: "
            f"{SMOOTH_VARIANT}, {HARD_VARIANT}."
        )
    return variant


def _resolve_smooth_edge_width(
    w: Optional[float], edge_width_bounds_um: Tuple[float, float]
) -> float:
    if w is None:
        raise ValueError("Smooth variant requires a positive edge width w.")
    if w <= 0.0:
        raise ValueError(f"w must be positive for smooth variant. Received w={w}.")
    lower_bound_um, upper_bound_um = edge_width_bounds_um
    if w < lower_bound_um or w > upper_bound_um:
        raise ValueError(
            f"w must satisfy {lower_bound_um} <= w <= {upper_bound_um}. Received w={w}."
        )
    return w


def _get_param_as_float(params: TargetParams, key: str) -> float:
    if key not in params:
        raise ValueError(f"Missing target family parameter: {key}.")
    return float(params[key])


def _get_param_as_flag(params: TargetParams, key: str) -> bool:
    value = _get_param_as_float(params=params, key=key)
    if value not in (0.0, 1.0):
        raise ValueError(f"Target family flag {key} must be 0 or 1. Received {value}.")
    return value == 1.0


def _render_band_mask(
    wavelengths_um: NDArray[float],
    lambda1_um: float,
    lambda2_um: float,
    variant: Variant,
    w: Optional[float],
    edge_width_bounds_um: Tuple[float, float],
    include_right_boundary: bool = True,
) -> NDArray[float]:
    if variant == SMOOTH_VARIANT:
        width_um = _resolve_smooth_edge_width(
            w=w, edge_width_bounds_um=edge_width_bounds_um
        )
        return box(
            wavelengths_um=wavelengths_um,
            lambda1_um=lambda1_um,
            lambda2_um=lambda2_um,
            edge_width_um=width_um,
        )
    return box_hard(
        wavelengths_um=wavelengths_um,
        lambda1_um=lambda1_um,
        lambda2_um=lambda2_um,
        include_right_boundary=include_right_boundary,
    )


def _stable_sigmoid(x: NDArray[float]) -> NDArray[float]:
    output = np.empty_like(x, dtype=float)
    non_negative_mask = x >= 0.0
    output[non_negative_mask] = 1.0 / (1.0 + np.exp(-x[non_negative_mask]))
    exp_x = np.exp(x[~non_negative_mask])
    output[~non_negative_mask] = exp_x / (1.0 + exp_x)
    return output


def _sample_uniform(rng: np.random.Generator, parameter_range: ParameterRange) -> float:
    return float(rng.uniform(parameter_range.minimum, parameter_range.maximum))


def _sample_corner_snap(rng: np.random.Generator, probability: float) -> bool:
    if probability == 0.0:
        return False
    return bool(rng.random() < probability)


def _sample_choice(
    rng: np.random.Generator, parameter_choices: ParameterChoices
) -> float:
    choice_index = min(
        int(rng.random() * len(parameter_choices.choices)),
        len(parameter_choices.choices) - 1,
    )
    return float(parameter_choices.choices[choice_index])


def _sample_band_start(
    rng: np.random.Generator,
    wavelength_range: ParameterRange,
    band_width_um: float,
) -> float:
    return float(
        rng.uniform(
            wavelength_range.minimum,
            min(
                wavelength_range.maximum,
                MAXIMUM_BAND_END_WAVELENGTH_UM - band_width_um,
            ),
        )
    )

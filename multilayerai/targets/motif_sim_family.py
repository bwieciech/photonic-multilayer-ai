from typing import Callable, Dict, List, Optional

import numpy as np
from numpy.typing import NDArray

from multilayerai.targets.parameter_bounds import F0ParameterBounds
from multilayerai.targets.target_families import (
    SMOOTH_VARIANT,
    TargetFamily,
    TargetParams,
    TargetSample,
    validate_target_rta,
)
from multilayerai.utils.padding import preprocess_differing_length_sequences_for_tmm
from multilayerai.utils.refractiveindex_info import RefractiveIndexInfoCsvParser
from multilayerai.utils.tmm import compute_rta_norm


class F0MotifSimulatedFamily(TargetFamily):
    supports_hard_edge_pairing: bool = False

    CANONICAL_GE_TOP_UM: float = 0.343
    CANONICAL_AG_ULTRATHIN_UM: float = 0.010
    CANONICAL_GE_MID_UM: float = 0.610
    CANONICAL_AG_BACK_UM: float = 0.040
    GE_TOP_STANDARD_DEVIATION_UM: float = 0.05
    AG_ULTRATHIN_STANDARD_DEVIATION_UM: float = 0.003
    GE_MID_STANDARD_DEVIATION_UM: float = 0.08
    AG_BACK_STANDARD_DEVIATION_UM: float = 0.010

    def __init__(
        self,
        refractive_indices_dir: str,
        device: str = "cpu",
        parameter_bounds: F0ParameterBounds = F0ParameterBounds(),
    ):
        super().__init__(name="F0")
        self.refractive_indices_dir = refractive_indices_dir
        self.device = device
        self.parameter_bounds = parameter_bounds
        self.material_aliases: List[str] = ["Air", "Ge", "Ag", "Ge", "Ag", "Si"]
        self.refractive_indices_by_alias = self._load_refractive_indices_by_alias()

    def get_canonical_params(self) -> TargetParams:
        return {
            "ge_top_um": self.CANONICAL_GE_TOP_UM,
            "ag_ultrathin_um": self.CANONICAL_AG_ULTRATHIN_UM,
            "ge_mid_um": self.CANONICAL_GE_MID_UM,
            "ag_back_um": self.CANONICAL_AG_BACK_UM,
        }

    def sample_params(self, rng: np.random.Generator) -> TargetParams:
        return {
            "ge_top_um": _sample_clipped_normal(
                rng=rng,
                mean_um=self.CANONICAL_GE_TOP_UM,
                standard_deviation_um=self.GE_TOP_STANDARD_DEVIATION_UM,
                minimum_um=self.parameter_bounds.ge_top_um.minimum,
                maximum_um=self.parameter_bounds.ge_top_um.maximum,
            ),
            "ag_ultrathin_um": _sample_clipped_normal(
                rng=rng,
                mean_um=self.CANONICAL_AG_ULTRATHIN_UM,
                standard_deviation_um=self.AG_ULTRATHIN_STANDARD_DEVIATION_UM,
                minimum_um=self.parameter_bounds.ag_ultrathin_um.minimum,
                maximum_um=self.parameter_bounds.ag_ultrathin_um.maximum,
            ),
            "ge_mid_um": _sample_clipped_normal(
                rng=rng,
                mean_um=self.CANONICAL_GE_MID_UM,
                standard_deviation_um=self.GE_MID_STANDARD_DEVIATION_UM,
                minimum_um=self.parameter_bounds.ge_mid_um.minimum,
                maximum_um=self.parameter_bounds.ge_mid_um.maximum,
            ),
            "ag_back_um": _sample_clipped_normal(
                rng=rng,
                mean_um=self.CANONICAL_AG_BACK_UM,
                standard_deviation_um=self.AG_BACK_STANDARD_DEVIATION_UM,
                minimum_um=self.parameter_bounds.ag_back_um.minimum,
                maximum_um=self.parameter_bounds.ag_back_um.maximum,
            ),
        }

    def render(
        self,
        wavelengths_um: NDArray[float],
        params: TargetParams,
        variant: str,
        w: Optional[float],
    ) -> NDArray[np.float32]:
        rendered_batch = self.render_batch(
            wavelengths_um=wavelengths_um,
            params_batch=[params],
            variant=variant,
            w=w,
        )
        return rendered_batch[0]

    def render_batch(
        self,
        wavelengths_um: NDArray[float],
        params_batch: List[TargetParams],
        variant: str,
        w: Optional[float],
    ) -> NDArray[np.float32]:
        if w is not None:
            raise ValueError(f"{self.name} does not accept w. Received w={w}.")
        if variant != SMOOTH_VARIANT:
            raise ValueError(
                f"{self.name} supports only variant={SMOOTH_VARIANT}. Received variant={variant}."
            )
        if len(params_batch) == 0:
            return np.zeros((0, len(wavelengths_um), 3), dtype=np.float32)

        thicknesses_batch = [
            self._build_structure_thicknesses_um(params=params)
            for params in params_batch
        ]
        refractive_indices, thicknesses = preprocess_differing_length_sequences_for_tmm(
            [self.material_aliases for _ in params_batch],
            thicknesses_batch,
            self.refractive_indices_by_alias,
        )
        simulated_rta = compute_rta_norm(
            n_funcs=refractive_indices,
            d_lists=thicknesses,
            wavelengths_um=wavelengths_um,
            device=self.device,
        )
        if simulated_rta.ndim != 3 or simulated_rta.shape[0] != len(params_batch):
            raise ValueError(
                "F0 simulated RTA must have shape [N, W, 3]. "
                f"Received shape={simulated_rta.shape} for N={len(params_batch)}."
            )
        target_rta_batch = simulated_rta.astype(np.float32, copy=False)
        for target_rta in target_rta_batch:
            validate_target_rta(target_rta=target_rta)
        return target_rta_batch

    def sample_target(
        self, wavelengths_um: NDArray[float], rng: np.random.Generator
    ) -> TargetSample:
        params = self.sample_params(rng=rng)
        return self._build_target_sample(
            wavelengths_um=wavelengths_um,
            params=params,
        )

    def sample_canonical_target(self, wavelengths_um: NDArray[float]) -> TargetSample:
        params = self.get_canonical_params()
        return self._build_target_sample(
            wavelengths_um=wavelengths_um,
            params=params,
        )

    def _build_target_sample(
        self, wavelengths_um: NDArray[float], params: TargetParams
    ) -> TargetSample:
        target_rta = self.render(
            wavelengths_um=wavelengths_um,
            params=params,
            variant=SMOOTH_VARIANT,
            w=None,
        )
        metadata = {
            "ge_top_um": float(params["ge_top_um"]),
            "ag_ultrathin_um": float(params["ag_ultrathin_um"]),
            "ge_mid_um": float(params["ge_mid_um"]),
            "ag_back_um": float(params["ag_back_um"]),
        }
        return TargetSample(
            family_name=self.name,
            params=params,
            variant=SMOOTH_VARIANT,
            pair_id=-1,
            target_rta=target_rta,
            metadata=metadata,
        )

    def _build_structure_thicknesses_um(self, params: TargetParams) -> List[float]:
        ge_top_um = _get_param_as_float(params=params, key="ge_top_um")
        ag_ultrathin_um = _get_param_as_float(params=params, key="ag_ultrathin_um")
        ge_mid_um = _get_param_as_float(params=params, key="ge_mid_um")
        ag_back_um = _get_param_as_float(params=params, key="ag_back_um")
        return [np.inf, ge_top_um, ag_ultrathin_um, ge_mid_um, ag_back_um, np.inf]

    def _load_refractive_indices_by_alias(
        self,
    ) -> Dict[str, Callable[[float], complex]]:
        refractive_indices_by_alias = (
            RefractiveIndexInfoCsvParser.build_refractive_index_map(
                self.refractive_indices_dir
            )
        )
        if "Air" not in refractive_indices_by_alias:
            refractive_indices_by_alias["Air"] = lambda wavelength_um: 1.00027
        missing_aliases = sorted(
            {
                alias
                for alias in set(self.material_aliases)
                if alias not in refractive_indices_by_alias
            }
        )
        if len(missing_aliases) > 0:
            raise ValueError(
                "Missing refractive index aliases required for F0: "
                f"{missing_aliases}"
            )
        return refractive_indices_by_alias


def _sample_clipped_normal(
    rng: np.random.Generator,
    mean_um: float,
    standard_deviation_um: float,
    minimum_um: float,
    maximum_um: float,
) -> float:
    sampled_value = float(rng.normal(loc=mean_um, scale=standard_deviation_um))
    return float(np.clip(sampled_value, minimum_um, maximum_um))


def _get_param_as_float(params: TargetParams, key: str) -> float:
    if key not in params:
        raise ValueError(f"Missing F0 parameter: {key}.")
    return float(params[key])

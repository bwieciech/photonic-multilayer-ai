from typing import Callable, Dict, List, Optional, Set

import numpy as np
from numpy.typing import NDArray

from multilayerai.targets.rendered_motifs.bounds import F7ParameterBounds
from multilayerai.targets.rendered_motifs.common import (
    RenderedMotifStructure,
    RenderedMotifTemplate,
    get_param_as_int,
    sample_integer_choice,
)
from multilayerai.targets.rendered_motifs.multi_cavity import (
    build_multi_cavity_structure,
    sample_multi_cavity_params,
)
from multilayerai.targets.rendered_motifs.salisbury import (
    build_salisbury_structure,
    sample_salisbury_params,
)
from multilayerai.targets.rendered_motifs.tamm import (
    build_tamm_structure,
    sample_tamm_params,
)
from multilayerai.targets.rendered_motifs.validation import (
    required_f7_material_aliases,
    validate_f7_parameter_bounds,
)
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


class F7RenderedMotifFamily(TargetFamily):
    supports_hard_edge_pairing: bool = False

    def __init__(
        self,
        refractive_indices_dir: str,
        device: str = "cpu",
        parameter_bounds: F7ParameterBounds = F7ParameterBounds(),
    ):
        super().__init__(name="F7")
        validate_f7_parameter_bounds(parameter_bounds)
        self.refractive_indices_dir = refractive_indices_dir
        self.device = device
        self.parameter_bounds = parameter_bounds
        self.refractive_indices_by_alias = self._load_refractive_indices_by_alias()

    def sample_params(self, rng: np.random.Generator) -> TargetParams:
        template_id = sample_integer_choice(
            rng=rng,
            choices=self.parameter_bounds.template_ids.choices,
        )
        if template_id == int(RenderedMotifTemplate.SALISBURY):
            return sample_salisbury_params(
                rng=rng,
                bounds=self.parameter_bounds.salisbury,
                refractive_indices_by_alias=self.refractive_indices_by_alias,
            )
        if template_id == int(RenderedMotifTemplate.MULTI_CAVITY):
            return sample_multi_cavity_params(
                rng=rng,
                bounds=self.parameter_bounds.multi_cavity,
                refractive_indices_by_alias=self.refractive_indices_by_alias,
            )
        if template_id == int(RenderedMotifTemplate.TAMM):
            return sample_tamm_params(
                rng=rng,
                bounds=self.parameter_bounds.tamm,
                refractive_indices_by_alias=self.refractive_indices_by_alias,
            )
        raise ValueError(f"Unsupported rendered motif template_id={template_id}.")

    def build_structure(self, params: TargetParams) -> RenderedMotifStructure:
        template_id = get_param_as_int(params=params, key="template_id")
        if template_id == int(RenderedMotifTemplate.SALISBURY):
            return build_salisbury_structure(
                params=params,
                bounds=self.parameter_bounds.salisbury,
            )
        if template_id == int(RenderedMotifTemplate.MULTI_CAVITY):
            return build_multi_cavity_structure(
                params=params,
                bounds=self.parameter_bounds.multi_cavity,
            )
        if template_id == int(RenderedMotifTemplate.TAMM):
            return build_tamm_structure(
                params=params,
                bounds=self.parameter_bounds.tamm,
            )
        raise ValueError(f"Unsupported rendered motif template_id={template_id}.")

    def render(
        self,
        wavelengths_um: NDArray[float],
        params: TargetParams,
        variant: str,
        w: Optional[float],
    ) -> NDArray[np.float32]:
        return self.render_batch(
            wavelengths_um=wavelengths_um,
            params_batch=[params],
            variant=variant,
            w=w,
        )[0]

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
                f"{self.name} supports only variant={SMOOTH_VARIANT}. "
                f"Received variant={variant}."
            )
        if len(params_batch) == 0:
            return np.zeros((0, len(wavelengths_um), 3), dtype=np.float32)

        structures = [self.build_structure(params=params) for params in params_batch]
        refractive_indices, thicknesses = preprocess_differing_length_sequences_for_tmm(
            alias_sequences=[structure.aliases for structure in structures],
            thickness_sequences=[structure.thicknesses_um for structure in structures],
            refractive_indices_by_alias=self.refractive_indices_by_alias,
        )
        simulated_rta = compute_rta_norm(
            n_funcs=refractive_indices,
            d_lists=thicknesses,
            wavelengths_um=wavelengths_um,
            device=self.device,
        )
        expected_shape = (len(params_batch), len(wavelengths_um), 3)
        if simulated_rta.shape != expected_shape:
            raise ValueError(
                "F7 simulated RTA must have shape [N, W, 3]. "
                f"Received shape={simulated_rta.shape}; expected {expected_shape}."
            )
        target_rta_batch = simulated_rta.astype(np.float32, copy=False)
        for target_rta in target_rta_batch:
            validate_target_rta(target_rta=target_rta)
        return target_rta_batch

    def sample_target(
        self,
        wavelengths_um: NDArray[float],
        rng: np.random.Generator,
    ) -> TargetSample:
        params = self.sample_params(rng=rng)
        target_rta = self.render(
            wavelengths_um=wavelengths_um,
            params=params,
            variant=SMOOTH_VARIANT,
            w=None,
        )
        return TargetSample(
            family_name=self.name,
            params=params,
            variant=SMOOTH_VARIANT,
            pair_id=-1,
            target_rta=target_rta,
            metadata=dict(params),
        )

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
            self._required_material_aliases() - set(refractive_indices_by_alias)
        )
        if len(missing_aliases) > 0:
            raise ValueError(
                "Missing refractive index aliases required for F7: "
                f"{missing_aliases}"
            )
        return refractive_indices_by_alias

    def _required_material_aliases(self) -> Set[str]:
        return required_f7_material_aliases(self.parameter_bounds)

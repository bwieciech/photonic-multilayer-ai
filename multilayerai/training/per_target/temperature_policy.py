import math
from typing import Any, Optional

import torch

from multilayerai.model.abstract_inverse_designer import (
    InverseDesignerDecodeOutput,
    InverseDesignerStepOutput,
)
from multilayerai.model.transformer.decode_cache import PositionDecoder
from multilayerai.model.transformer.transformer_inverse_designer import (
    TransformerInverseDesigner,
)


class TemperatureControlledTransformerInverseDesigner(TransformerInverseDesigner):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._material_temperature = 1.0
        self._last_decode_output: Optional[InverseDesignerDecodeOutput] = None

    def set_material_temperature(self, material_temperature: float) -> None:
        if not isinstance(material_temperature, (int, float)) or isinstance(
            material_temperature, bool
        ):
            raise ValueError("material_temperature must be a real number.")
        if not math.isfinite(float(material_temperature)) or material_temperature <= 0:
            raise ValueError("material_temperature must be finite and > 0.")
        self._material_temperature = float(material_temperature)

    @property
    def material_temperature(self) -> float:
        return self._material_temperature

    def forward(
        self,
        rta_targets: torch.Tensor,
        current_materials: torch.Tensor,
        current_thicknesses: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        *,
        min_eos_step: int = 3,
    ) -> InverseDesignerStepOutput:
        output = super().forward(
            rta_targets=rta_targets,
            current_materials=current_materials,
            current_thicknesses=current_thicknesses,
            action_mask=action_mask,
            min_eos_step=min_eos_step,
        )
        return self._apply_temperature(output)

    _cache_compatible_forward = forward

    def _position_predictions(
        self,
        decoder: PositionDecoder,
        materials: torch.Tensor,
        thicknesses: torch.Tensor,
        min_eos_step: int,
    ) -> InverseDesignerStepOutput:
        output = super()._position_predictions(
            decoder, materials, thicknesses, min_eos_step
        )
        return self._apply_temperature(output)

    def _apply_temperature(
        self, output: InverseDesignerStepOutput
    ) -> InverseDesignerStepOutput:
        return InverseDesignerStepOutput(
            material_logits=output.material_logits / self._material_temperature,
            thickness_mu=output.thickness_mu,
            thickness_kappa=output.thickness_kappa,
            value=output.value,
            batch_size=output.batch_size,
        )

    @torch.no_grad()
    def decode(
        self,
        rta_targets: torch.Tensor,
        greedy: bool,
        max_steps: int,
        num_samples: int = 1,
        *,
        min_eos_step: int = 3,
    ) -> InverseDesignerDecodeOutput:
        output = super().decode(
            rta_targets=rta_targets,
            greedy=greedy,
            max_steps=max_steps,
            num_samples=num_samples,
            min_eos_step=min_eos_step,
        )
        self._last_decode_output = output.detach().clone()
        return output

    def get_last_decode_output(self) -> InverseDesignerDecodeOutput:
        if self._last_decode_output is None:
            raise RuntimeError("No decoded candidates are available.")
        return self._last_decode_output.clone()

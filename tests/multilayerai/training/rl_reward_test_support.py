import copy
from typing import List, Optional, Tuple

import numpy as np
import torch
from numpy.typing import NDArray

from multilayerai.model.abstract_inverse_designer import (
    AbstractInverseDesigner,
    InverseDesignerDecodeOutput,
    InverseDesignerStepOutput,
)
from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
    AbstractInverseDesignerTrainingWrapper,
)
from multilayerai.training.wrappers.dpo_inverse_designer_training_wrapper import (
    DPOInverseDesignerTrainingWrapper,
)
from multilayerai.training.wrappers.grpo_inverse_designer_training_wrapper import (
    GRPOInverseDesignerTrainingWrapper,
)
from multilayerai.training.wrappers.ppo_inverse_designer_training_wrapper import (
    PPOInverseDesignerTrainingWrapper,
)


class FixedValidationInverseDesigner(AbstractInverseDesigner):
    def __init__(
        self,
        materials_by_example: torch.Tensor,
        thicknesses_by_example: torch.Tensor,
        valid_by_example: torch.Tensor,
    ) -> None:
        super().__init__()
        self._materials_by_example = materials_by_example.clone().detach().long()
        self._thicknesses_by_example = thicknesses_by_example.clone().detach().float()
        self._valid_by_example = valid_by_example.clone().detach().bool()
        self.material_bias = torch.nn.Parameter(torch.zeros(6, dtype=torch.float32))

    def forward(
        self,
        rta_targets: torch.Tensor,
        current_materials: torch.Tensor,
        current_thicknesses: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        *,
        min_eos_step: int = 3,
    ) -> InverseDesignerStepOutput:
        batch_size, sequence_length = current_materials.shape
        material_logits = self.material_bias.view(1, 1, -1).expand(
            batch_size, sequence_length, -1
        )
        thickness_mu = torch.full_like(material_logits, 0.5)
        thickness_kappa = torch.full_like(material_logits, 2.0)
        value = (
            self.material_bias[0].view(1, 1, 1).expand(batch_size, sequence_length, 1)
        )
        return InverseDesignerStepOutput(
            material_logits=material_logits,
            thickness_mu=thickness_mu,
            thickness_kappa=thickness_kappa,
            value=value,
        )

    def decode(
        self,
        rta_targets: torch.Tensor,
        greedy: bool,
        max_steps: int,
        num_samples: int = 1,
        *,
        min_eos_step: int = 3,
    ) -> InverseDesignerDecodeOutput:
        batch_size = int(rta_targets.shape[0])
        materials = self._materials_by_example[:batch_size].to(rta_targets.device)
        thicknesses = self._thicknesses_by_example[:batch_size].to(rta_targets.device)
        materials = materials[:, None, :max_steps].expand(
            batch_size, num_samples, max_steps
        )
        thicknesses = thicknesses[:, None, :max_steps].expand(
            batch_size, num_samples, max_steps
        )
        zeros = torch.zeros_like(thicknesses)
        is_valid = self._valid_by_example[:batch_size, None, None].to(
            rta_targets.device
        )
        is_valid = is_valid.expand(batch_size, num_samples, max_steps).to(torch.float32)
        return InverseDesignerDecodeOutput(
            materials=materials,
            thicknesses=thicknesses,
            thicknesses_state=thicknesses,
            log_prob_mat=zeros,
            log_prob_thick=zeros,
            log_prob_thick_state=zeros,
            entropy=zeros,
            entropy_state=zeros,
            is_valid=is_valid,
            batch_size=[batch_size, num_samples, max_steps],
        )


def build_rta_from_absorptivity(
    absorptivity: NDArray[np.float64],
) -> NDArray[np.float64]:
    return np.stack(
        [1.0 - absorptivity, np.zeros_like(absorptivity), absorptivity], axis=-1
    )


def build_validation_model(
    include_invalid_example: bool = False,
) -> FixedValidationInverseDesigner:
    materials = torch.tensor([[0, 1, 2, 5]], dtype=torch.long)
    thicknesses = torch.tensor([[0.0, 0.4, 0.6, 0.0]], dtype=torch.float32)
    valid = torch.tensor([True], dtype=torch.bool)
    if include_invalid_example:
        materials = torch.cat(
            [materials, torch.tensor([[0, 1, 2, 3]], dtype=torch.long)], dim=0
        )
        thicknesses = torch.cat(
            [thicknesses, torch.zeros((1, 4), dtype=torch.float32)], dim=0
        )
        valid = torch.tensor([True, False], dtype=torch.bool)
    return FixedValidationInverseDesigner(
        materials_by_example=materials,
        thicknesses_by_example=thicknesses,
        valid_by_example=valid,
    )


def build_ppo_wrapper(
    model: AbstractInverseDesigner,
    reward_mode: str,
    invalid_penalty: float = 0.0,
    unfinished_penalty: float = 0.0,
) -> PPOInverseDesignerTrainingWrapper:
    return PPOInverseDesignerTrainingWrapper(
        optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
        indices_to_alias={0: "Air", 1: "Mat1", 2: "Mat2"},
        refractive_indices_by_alias={
            "Air": lambda wavelength_um: 1.0,
            "Mat1": lambda wavelength_um: 1.5,
            "Mat2": lambda wavelength_um: 2.0,
        },
        wavelengths_um=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        t_min_um=0.1,
        t_max_um=1.1,
        padding_idx=3,
        start_of_structure_idx=4,
        end_of_structure_idx=5,
        air_material_idx=0,
        max_steps=4,
        epochs_per_iter=1,
        reward_mode=reward_mode,
        reward_l1_weight=0.4,
        reward_shape_weight=1.3,
        reward_band_weight=0.2,
        invalid_penalty=invalid_penalty,
        unfinished_penalty=unfinished_penalty,
    )


def build_grpo_wrapper(
    model: AbstractInverseDesigner,
    reward_mode: str,
    invalid_penalty: float = 0.0,
    unfinished_penalty: float = 0.0,
) -> GRPOInverseDesignerTrainingWrapper:
    return GRPOInverseDesignerTrainingWrapper(
        optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
        reference_model=copy.deepcopy(model).eval(),
        indices_to_alias={0: "Air", 1: "Mat1", 2: "Mat2"},
        refractive_indices_by_alias={
            "Air": lambda wavelength_um: 1.0,
            "Mat1": lambda wavelength_um: 1.5,
            "Mat2": lambda wavelength_um: 2.0,
        },
        wavelengths_um=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        t_min_um=0.1,
        t_max_um=1.1,
        padding_idx=3,
        start_of_structure_idx=4,
        end_of_structure_idx=5,
        air_material_idx=0,
        max_steps=4,
        group_size=2,
        beta=0.0,
        epochs_per_iter=1,
        reward_mode=reward_mode,
        reward_l1_weight=0.4,
        reward_shape_weight=1.3,
        reward_band_weight=0.2,
        invalid_penalty=invalid_penalty,
        unfinished_penalty=unfinished_penalty,
    )


def build_dpo_wrapper(
    model: AbstractInverseDesigner,
    reward_mode: str,
    invalid_penalty: float = 0.0,
    unfinished_penalty: float = 0.0,
) -> DPOInverseDesignerTrainingWrapper:
    return DPOInverseDesignerTrainingWrapper(
        optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
        reference_model=copy.deepcopy(model).eval(),
        indices_to_alias={0: "Air", 1: "Mat1", 2: "Mat2"},
        refractive_indices_by_alias={
            "Air": lambda wavelength_um: 1.0,
            "Mat1": lambda wavelength_um: 1.5,
            "Mat2": lambda wavelength_um: 2.0,
        },
        wavelengths_um=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        t_min_um=0.1,
        t_max_um=1.1,
        padding_idx=3,
        start_of_structure_idx=4,
        end_of_structure_idx=5,
        air_material_idx=0,
        max_steps=4,
        num_candidates=2,
        reward_mode=reward_mode,
        reward_l1_weight=0.4,
        reward_shape_weight=1.3,
        reward_band_weight=0.2,
        invalid_penalty=invalid_penalty,
        unfinished_penalty=unfinished_penalty,
    )


def build_validation_cases(
    model: AbstractInverseDesigner,
    reward_mode: str,
    invalid_penalty: float = 0.0,
    unfinished_penalty: float = 0.0,
) -> List[Tuple[str, AbstractInverseDesignerTrainingWrapper, str]]:
    return [
        (
            "ppo",
            build_ppo_wrapper(model, reward_mode, invalid_penalty, unfinished_penalty),
            "multilayerai.training.wrappers."
            "ppo_inverse_designer_training_wrapper.compute_rta_norm",
        ),
        (
            "grpo",
            build_grpo_wrapper(model, reward_mode, invalid_penalty, unfinished_penalty),
            "multilayerai.training.wrappers."
            "grpo_inverse_designer_training_wrapper.compute_rta_norm",
        ),
        (
            "dpo",
            build_dpo_wrapper(model, reward_mode, invalid_penalty, unfinished_penalty),
            "multilayerai.training.wrappers."
            "dpo_inverse_designer_training_wrapper.compute_rta_norm",
        ),
    ]

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

import torch
from torch.utils.data import DataLoader

from multilayerai.model.abstract_inverse_designer import (
    AbstractInverseDesigner,
    InverseDesignerDecodeOutput,
)
from multilayerai.utils.inverse_designer_action_mask import (
    build_inverse_designer_action_mask,
)


def validate_reference_material_roles(
    model: AbstractInverseDesigner, reference_model: AbstractInverseDesigner
) -> None:
    for role, policy_mask, reference_mask in (
        ("thin-film", model.thin_film_mask, reference_model.thin_film_mask),
        ("substrate", model.substrate_mask, reference_model.substrate_mask),
    ):
        if policy_mask is reference_mask:
            continue
        if (
            policy_mask is None
            or reference_mask is None
            or not torch.equal(policy_mask, reference_mask)
        ):
            raise ValueError(
                f"The policy and reference model have different {role} material constraints."
            )


@dataclass
class TrainingStepOutput:
    loss: float
    metrics: Dict[str, float]
    num_examples: int
    global_step: Optional[int] = None


@dataclass
class TrainingEpochOutput:
    epoch_index: int
    num_steps: int
    num_examples: int
    metrics: Dict[str, float]


@dataclass
class EvaluationOutput:
    split: str
    loss: Optional[float]
    validation_reward: Optional[float]
    metrics: Dict[str, float]


class AbstractInverseDesignerTrainingWrapper(abc.ABC):
    @abc.abstractmethod
    def train_step(
        self,
        model: AbstractInverseDesigner,
        batch: Optional[Any],
        global_step: int,
        epoch_index: int,
    ) -> TrainingStepOutput:
        """
        Perform a single *training iteration* for a dataset batch.

        For supervised wrappers this is typically one optimizer step; for RL wrappers (e.g. PPO) this may include
        rollout collection and multiple optimizer updates. Use `global_step` as the batch-step for checkpointing.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def train_epoch(
        self,
        model: AbstractInverseDesigner,
        dataloader: DataLoader,
        epoch_index: int,
    ) -> TrainingEpochOutput:
        raise NotImplementedError

    # RL wrappers use the configured reward plus enabled terminal fallbacks for
    # validation_reward and expose ready-candidate, unpenalized spectrum_l1_mean.
    # Supervised wrappers retain their method-specific validation semantics.
    @abc.abstractmethod
    def evaluate(
        self,
        model: AbstractInverseDesigner,
        dataloader: DataLoader,
        split: str = "validation",
    ) -> EvaluationOutput:
        raise NotImplementedError

    @abc.abstractmethod
    def state_dict(self) -> Mapping[str, Any]:
        raise NotImplementedError

    @abc.abstractmethod
    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        raise NotImplementedError

    def _decode(
        self,
        model: AbstractInverseDesigner,
        rta_targets: torch.Tensor,
        greedy: bool,
        num_samples: int,
    ) -> InverseDesignerDecodeOutput:
        return model.decode(
            rta_targets=rta_targets,
            greedy=greedy,
            max_steps=self._max_steps,
            num_samples=num_samples,
            min_eos_step=self._min_eos_step,
        )

    def _build_action_mask(
        self,
        model: AbstractInverseDesigner,
        current_materials: torch.Tensor,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        return build_inverse_designer_action_mask(
            current_materials=current_materials,
            num_tokens=self._end_of_structure_idx + 1,
            padding_idx=self._padding_idx,
            start_of_structure_idx=self._start_of_structure_idx,
            end_of_structure_idx=self._end_of_structure_idx,
            air_material_idx=self._air_material_idx,
            min_eos_step=self._min_eos_step,
            dtype=dtype,
            thin_film_mask=model.thin_film_mask,
            substrate_mask=model.substrate_mask,
        )

    def _extract_rta_targets(self, batch: Any, device: torch.device) -> torch.Tensor:
        if hasattr(batch, "target_rta"):
            return torch.as_tensor(batch.target_rta, dtype=torch.float32, device=device)
        if isinstance(batch, (tuple, list)) and len(batch) == 4:
            _materials, _thicknesses, _num_layers, rta_targets = batch
            return torch.as_tensor(rta_targets, dtype=torch.float32, device=device)
        if isinstance(batch, Mapping):
            return torch.as_tensor(
                batch["target_rta"], dtype=torch.float32, device=device
            )
        raise TypeError(
            "Unsupported batch format. Expected target_rta in tuple/list, mapping, "
            "or namedtuple-like batch."
        )

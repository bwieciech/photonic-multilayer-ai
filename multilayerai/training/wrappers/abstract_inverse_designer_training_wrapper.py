from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

import torch
from torch.utils.data import DataLoader

from multilayerai.model.abstract_inverse_designer import AbstractInverseDesigner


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

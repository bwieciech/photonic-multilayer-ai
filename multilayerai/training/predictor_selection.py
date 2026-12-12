from dataclasses import dataclass
from typing import Any, Mapping
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray
from torch import Tensor

from multilayerai.model.transformer.transformer_rta_predictor import (
    TransformerRTAPredictor,
)


@dataclass
class PredictorSelection:
    validation_losses: NDArray[np.float64]
    patience_reference_losses: NDArray[np.float64]
    epochs: NDArray[np.int64]
    weights: dict[str, Tensor]
    first_epoch: int
    checkpoint_id: str | None

    @classmethod
    def restore(
        cls,
        model: TransformerRTAPredictor,
        early_stopping: Mapping[str, Any] | None,
        selected: Mapping[str, Any] | None,
        completed_epoch: int,
    ) -> "PredictorSelection":
        shape = () if model.n_instances is None else (model.n_instances,)
        losses = np.full(shape, np.inf)
        reference = losses.copy()
        if early_stopping is not None:
            losses = np.asarray(early_stopping["best_validation_loss"], dtype=float)
            reference = np.array(
                early_stopping.get("patience_reference_loss", losses), dtype=float
            )
            if losses.shape != shape or reference.shape != shape:
                raise ValueError(
                    "Validation loss shape differs from the model instances."
                )
        if selected is None:
            result = cls(
                losses,
                reference,
                np.zeros(shape, dtype=np.int64),
                {},
                completed_epoch + 1,
                None,
            )
            # With one model, a reset patience counter proves these latest
            # weights won validation. Parallel runs reset it if any depth wins.
            if (
                early_stopping is not None
                and completed_epoch > 0
                and losses.size == 1
                and np.isfinite(losses).all()
                and early_stopping["stale_epochs"] == 0
            ):
                result.epochs.fill(completed_epoch)
                result.weights = {
                    name: value.to("cpu", copy=True)
                    for name, value in model.state_dict().items()
                }
                result.checkpoint_id = uuid4().hex
                result.first_epoch = 1
            return result
        epochs = np.asarray(selected["selected_epochs"], dtype=np.int64)
        if (
            epochs.shape != shape
            or np.any(epochs < 0)
            or np.any(epochs > completed_epoch)
        ):
            raise ValueError("Invalid selected epochs in forward predictor checkpoint.")
        weights = {
            name: tensor.cpu() for name, tensor in selected["model_state_dict"].items()
        }
        return cls(
            losses,
            reference,
            epochs,
            weights,
            selected["first_epoch"],
            selected["checkpoint_id"],
        )

    def update(
        self,
        model: TransformerRTAPredictor,
        losses: float | NDArray[np.floating],
        epoch: int,
        min_delta: float = 0.0,
    ) -> bool:
        candidate = np.asarray(losses)
        improved = np.isfinite(candidate) & (candidate < self.validation_losses)
        if not improved.any():
            return False
        # Small gains still select weights and accumulate toward a patience reset.
        reset = improved & (candidate < self.patience_reference_losses - min_delta)
        np.copyto(self.patience_reference_losses, candidate, where=reset)
        np.copyto(self.validation_losses, candidate, where=improved)
        np.copyto(self.epochs, epoch, where=improved)
        self.checkpoint_id = uuid4().hex
        state = model.state_dict()
        if not self.weights or improved.all():
            self.weights = {
                name: tensor.to("cpu", copy=True) for name, tensor in state.items()
            }
        else:
            # Each encoder block stores only the instances deep enough to use it.
            for name, parameter in model.named_parameters():
                instance_mask = improved
                if name.startswith("encoder_blocks."):
                    block_index = int(name.split(".", 2)[1])
                    active = model.instance_groups[block_index].cpu().numpy()
                    instance_mask = improved[active]
                if instance_mask.any():
                    selected_rows = np.flatnonzero(instance_mask).tolist()
                    self.weights[name][selected_rows] = parameter.detach()[
                        selected_rows
                    ].cpu()
        return bool(reset.any())

    def checkpoint(self) -> dict[str, Any]:
        return {
            "selected_epochs": self.epochs.tolist(),
            "validation_mse": self.validation_losses.tolist(),
            "model_state_dict": self.weights,
            "first_epoch": self.first_epoch,
            "checkpoint_id": self.checkpoint_id,
        }

    @property
    def complete(self) -> bool:
        return bool((self.epochs > 0).all())

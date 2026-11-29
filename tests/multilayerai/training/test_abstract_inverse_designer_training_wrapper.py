import json
import unittest
from dataclasses import asdict
from typing import Any, Mapping, Optional

import torch
from tensordict import TensorDict

from multilayerai.model.abstract_inverse_designer import (
    AbstractInverseDesigner,
    InverseDesignerDecodeOutput,
    InverseDesignerStepOutput,
)
from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
    AbstractInverseDesignerTrainingWrapper,
    EvaluationOutput,
    TrainingEpochOutput,
    TrainingStepOutput,
)


class DummyInverseDesigner(AbstractInverseDesigner):
    def forward(
        self,
        rta_targets: torch.Tensor,
        current_materials: torch.Tensor,
        current_thicknesses: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        *,
        min_eos_step: int = 3,
    ) -> InverseDesignerStepOutput:
        raise NotImplementedError

    def decode(
        self,
        rta_targets: torch.Tensor,
        greedy: bool,
        max_steps: int,
        num_samples: int = 1,
        *,
        min_eos_step: int = 3,
    ) -> InverseDesignerDecodeOutput:
        raise NotImplementedError


class FakeTrainingWrapper(AbstractInverseDesignerTrainingWrapper):
    def __init__(self):
        self.num_train_step_calls = 0

    def train_step(
        self,
        model: AbstractInverseDesigner,
        batch: Optional[TensorDict],
        global_step: int,
        epoch_index: int,
    ) -> TrainingStepOutput:
        self.num_train_step_calls += 1
        if batch is None:
            raise ValueError("batch must not be None.")
        num_examples = int(batch.batch_size[0])
        loss = float(batch["loss"].mean().item())
        metric = float(batch["metric"].mean().item())
        return TrainingStepOutput(
            loss=loss,
            metrics={"metric": metric},
            num_examples=num_examples,
            global_step=global_step,
        )

    def train_epoch(
        self, model: AbstractInverseDesigner, dataloader: Any, epoch_index: int
    ) -> TrainingEpochOutput:
        total_examples = 0
        weighted_loss_sum = 0.0
        weighted_metric_sum = 0.0
        num_steps = 0
        global_step = 0

        for batch in dataloader:
            step_output = self.train_step(
                model=model,
                batch=batch,
                global_step=global_step,
                epoch_index=epoch_index,
            )

            num_steps += 1
            total_examples += step_output.num_examples
            weighted_loss_sum += step_output.loss * step_output.num_examples
            weighted_metric_sum += (
                step_output.metrics["metric"] * step_output.num_examples
            )
            global_step += 1

        mean_loss = weighted_loss_sum / total_examples
        mean_metric = weighted_metric_sum / total_examples
        return TrainingEpochOutput(
            epoch_index=epoch_index,
            num_steps=num_steps,
            num_examples=total_examples,
            metrics={"loss": mean_loss, "metric": mean_metric},
        )

    def evaluate(
        self, model: AbstractInverseDesigner, dataloader: Any, split: str = "validation"
    ) -> EvaluationOutput:
        return EvaluationOutput(
            split=split,
            loss=None,
            validation_reward=None,
            metrics={},
        )

    def state_dict(self) -> Mapping[str, Any]:
        return {"num_train_step_calls": int(self.num_train_step_calls)}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.num_train_step_calls = int(state["num_train_step_calls"])


class NotImplementedTrainingWrapper(AbstractInverseDesignerTrainingWrapper):
    def train_step(
        self,
        model: AbstractInverseDesigner,
        batch: Optional[TensorDict],
        global_step: int,
        epoch_index: int,
    ) -> TrainingStepOutput:
        return super().train_step(
            model=model,
            batch=batch,
            global_step=global_step,
            epoch_index=epoch_index,
        )

    def train_epoch(
        self, model: AbstractInverseDesigner, dataloader: Any, epoch_index: int
    ) -> TrainingEpochOutput:
        return super().train_epoch(
            model=model,
            dataloader=dataloader,
            epoch_index=epoch_index,
        )

    def evaluate(
        self, model: AbstractInverseDesigner, dataloader: Any, split: str = "validation"
    ) -> EvaluationOutput:
        return super().evaluate(
            model=model,
            dataloader=dataloader,
            split=split,
        )

    def state_dict(self) -> Mapping[str, Any]:
        return super().state_dict()

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        return super().load_state_dict(state=state)


class TestAbstractInverseDesignerTrainingWrapperContract(unittest.TestCase):
    def test_output_dataclasses_are_json_serializable(self) -> None:
        # given
        step_output = TrainingStepOutput(
            loss=1.25, metrics={"accuracy": 0.5}, num_examples=3, global_step=10
        )
        epoch_output = TrainingEpochOutput(
            epoch_index=2, num_steps=4, num_examples=12, metrics={"loss": 0.9}
        )
        evaluation_output = EvaluationOutput(
            split="validation",
            loss=0.88,
            validation_reward=-0.12,
            metrics={"validity_rate": 1.0},
        )

        # when
        serialized = json.dumps(
            {
                "step": asdict(step_output),
                "epoch": asdict(epoch_output),
                "evaluation": asdict(evaluation_output),
            }
        )

        # then
        self.assertIsInstance(serialized, str)

    def test_abstract_base_class_cannot_be_instantiated(self) -> None:
        # given / when / then
        with self.assertRaises(TypeError):
            _ = AbstractInverseDesignerTrainingWrapper()

    def test_calling_base_methods_raises_not_implemented_error(self) -> None:
        # given
        wrapper = NotImplementedTrainingWrapper()
        model = DummyInverseDesigner()
        batch = TensorDict(
            {"loss": torch.tensor([1.0]), "metric": torch.tensor([1.0])},
            batch_size=[1],
        )

        # when / then
        with self.assertRaises(NotImplementedError):
            _ = wrapper.train_step(
                model=model,
                batch=batch,
                global_step=0,
                epoch_index=0,
            )
        with self.assertRaises(NotImplementedError):
            _ = wrapper.train_epoch(model=model, dataloader=[batch], epoch_index=0)
        with self.assertRaises(NotImplementedError):
            _ = wrapper.evaluate(model=model, dataloader=[batch], split="validation")
        with self.assertRaises(NotImplementedError):
            _ = wrapper.state_dict()
        with self.assertRaises(NotImplementedError):
            wrapper.load_state_dict(state={})

    def test_train_epoch_aggregates_metrics_weighted_by_num_examples(self) -> None:
        # given
        model = DummyInverseDesigner()
        wrapper = FakeTrainingWrapper()
        dataloader = [
            TensorDict(
                {
                    "loss": torch.tensor([1.0, 3.0]),
                    "metric": torch.tensor([10.0, 30.0]),
                },
                batch_size=[2],
            ),
            TensorDict(
                {
                    "loss": torch.tensor([2.0]),
                    "metric": torch.tensor([5.0]),
                },
                batch_size=[1],
            ),
            TensorDict(
                {
                    "loss": torch.tensor([0.0, 2.0, 4.0]),
                    "metric": torch.tensor([1.0, 1.0, 1.0]),
                },
                batch_size=[3],
            ),
        ]

        # when
        output = wrapper.train_epoch(model=model, dataloader=dataloader, epoch_index=7)

        # then
        self.assertEqual(output.epoch_index, 7)
        self.assertEqual(output.num_steps, 3)
        self.assertEqual(output.num_examples, 6)
        self.assertAlmostEqual(output.metrics["loss"], 2.0, places=7)
        self.assertAlmostEqual(output.metrics["metric"], 8.0, places=7)

    def test_state_dict_round_trip_restores_wrapper_state(self) -> None:
        # given
        wrapper = FakeTrainingWrapper()
        wrapper.num_train_step_calls = 3
        state = wrapper.state_dict()
        restored = FakeTrainingWrapper()

        # when
        restored.load_state_dict(state)

        # then
        self.assertEqual(restored.num_train_step_calls, 3)

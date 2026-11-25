import unittest

from multilayerai.scripts.train_transformer_inverse_designer import (
    aggregate_step_outputs,
    sanitize_epoch_metrics,
)
from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
    TrainingStepOutput,
)


class TestTrainTransformerInverseDesignerMetricSanitization(unittest.TestCase):
    def test_aggregate_step_outputs_omits_step_counters(self) -> None:
        # given
        step_outputs = [
            TrainingStepOutput(
                loss=2.0,
                metrics={
                    "policy_loss": 1.0,
                    "batch_step": 10.0,
                    "optimizer_step": 100.0,
                },
                num_examples=2,
                global_step=10,
            ),
            TrainingStepOutput(
                loss=4.0,
                metrics={
                    "policy_loss": 3.0,
                    "batch_step": 11.0,
                    "optimizer_step": 105.0,
                },
                num_examples=1,
                global_step=11,
            ),
        ]

        # when
        aggregated = aggregate_step_outputs(step_outputs).metrics

        # then
        self.assertAlmostEqual(aggregated["policy_loss"], 5.0 / 3.0, places=7)
        self.assertNotIn("batch_step", aggregated)
        self.assertNotIn("optimizer_step", aggregated)

    def test_sanitize_epoch_metrics_removes_step_counters(self) -> None:
        # given
        metrics = {
            "training_reward": -0.1,
            "batch_step": 123.0,
            "optimizer_step": 456.0,
        }

        # when
        sanitized = sanitize_epoch_metrics(metrics)

        # then
        self.assertIn("training_reward", sanitized)
        self.assertNotIn("batch_step", sanitized)
        self.assertNotIn("optimizer_step", sanitized)


if __name__ == "__main__":
    unittest.main()

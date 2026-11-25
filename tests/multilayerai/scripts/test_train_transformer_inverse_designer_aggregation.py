import unittest

from multilayerai.scripts.train_transformer_inverse_designer import (
    aggregate_step_outputs,
)
from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
    TrainingStepOutput,
)


class TestTrainTransformerInverseDesignerAggregation(unittest.TestCase):
    def test_aggregate_step_outputs_tracks_dpo_skips_by_step_count(self) -> None:
        # given
        step_outputs = [
            TrainingStepOutput(
                loss=0.0,
                metrics={"dpo_skipped": 1.0},
                num_examples=0,
                global_step=10,
            ),
            TrainingStepOutput(
                loss=2.0,
                metrics={"dpo_skipped": 0.0, "training_reward": 1.5},
                num_examples=1,
                global_step=11,
            ),
        ]

        # when
        epoch_output = aggregate_step_outputs(step_outputs)

        # then
        self.assertEqual(epoch_output.metrics["dpo_skipped_steps"], 1.0)
        self.assertEqual(epoch_output.metrics["dpo_skipped_frac"], 0.5)
        self.assertNotIn("dpo_skipped", epoch_output.metrics)


if __name__ == "__main__":
    unittest.main()

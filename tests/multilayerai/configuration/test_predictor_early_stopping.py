import unittest
from math import inf, nan

from multilayerai.configuration.transformer_rta_predictor_training_configuration import (
    TransformerRTAPredictorTrainingConfiguration,
)


class TestPredictorEarlyStopping(unittest.TestCase):
    def test_new_and_saved_settings_default_to_any_decrease(self) -> None:
        # given
        settings = {"dataset_path": "dataset.hdf5", "output_path": "runs"}

        # when
        fresh = TransformerRTAPredictorTrainingConfiguration(**settings)
        saved = TransformerRTAPredictorTrainingConfiguration.from_saved_dict(settings)

        # then
        self.assertEqual(fresh.early_stopping_min_delta, 0.0)
        self.assertEqual(saved.early_stopping_min_delta, 0.0)

    def test_accepts_finite_nonnegative_numbers(self) -> None:
        # given
        for delta in (0, 0.001, 1):
            with self.subTest(delta=delta):
                # when
                configuration = TransformerRTAPredictorTrainingConfiguration(
                    "dataset.hdf5", "runs", early_stopping_min_delta=delta
                )
                # then
                self.assertEqual(configuration.early_stopping_min_delta, delta)

    def test_rejects_negative_nonfinite_and_nonnumeric_thresholds(self) -> None:
        # given
        for delta in (-0.001, inf, -inf, nan, True, False, None, "0.001"):
            # when / then
            with (
                self.subTest(delta=delta),
                self.assertRaisesRegex(ValueError, "early_stopping_min_delta"),
            ):
                TransformerRTAPredictorTrainingConfiguration(
                    "dataset.hdf5", "runs", early_stopping_min_delta=delta
                )

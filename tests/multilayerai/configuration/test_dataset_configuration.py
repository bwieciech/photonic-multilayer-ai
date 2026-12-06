import unittest

from multilayerai.configuration.dataset_configuration import (
    DatasetConfiguration,
    validate_max_consecutive_rejected_batches,
)


class TestDatasetConfiguration(unittest.TestCase):
    def test_spectrum_filter_settings_default_to_five_percent_and_no_rejection_limit(
        self,
    ) -> None:
        # given
        settings = {"refractive_indices_dir": "indices", "output_dir": "output"}

        # when
        config = DatasetConfiguration.from_dict(settings)

        # then
        self.assertEqual(config.min_mean_absolute_difference, 0.05)
        self.assertIsNone(config.max_consecutive_rejected_batches)

    def test_from_dict_reads_the_rejection_limit_and_a_null_disables_it(self) -> None:
        # given
        settings = {"refractive_indices_dir": "indices", "output_dir": "output"}

        # when
        limited = DatasetConfiguration.from_dict(
            dict(settings, max_consecutive_rejected_batches=250)
        )
        unlimited = DatasetConfiguration.from_dict(
            dict(settings, max_consecutive_rejected_batches=None)
        )

        # then
        self.assertEqual(limited.max_consecutive_rejected_batches, 250)
        self.assertIsNone(unlimited.max_consecutive_rejected_batches)


class TestValidateMaxConsecutiveRejectedBatches(unittest.TestCase):
    def test_null_and_positive_integers_are_accepted(self) -> None:
        # given
        valid = (None, 1, 100, 1000)

        # when / then
        for limit in valid:
            with self.subTest(limit=limit):
                self.assertIsNone(validate_max_consecutive_rejected_batches(limit))

    def test_non_positive_and_non_integer_limits_raise_value_error(self) -> None:
        # given
        invalid = (0, -1, True, 1.5, 100.0, "100")

        # when / then
        for limit in invalid:
            with (
                self.subTest(limit=limit),
                self.assertRaises(ValueError) as error,
            ):
                validate_max_consecutive_rejected_batches(limit)
            self.assertEqual(
                str(error.exception),
                "max_consecutive_rejected_batches must be a positive integer or null.",
            )

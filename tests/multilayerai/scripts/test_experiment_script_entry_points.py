import json
import logging
import os
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from multilayerai.scripts import train_transformer_inverse_designer
from multilayerai.scripts.train_transformer_inverse_designer import (
    main as train_inverse_designer_main,
)


class TestExperimentScriptEntryPoints(unittest.TestCase):
    def test_inverse_designer_entry_point_loads_dpo_reward_configuration(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temporary_directory:
            configuration_path = os.path.join(temporary_directory, "configuration.json")
            with open(configuration_path, "w") as configuration_file:
                json.dump(
                    {
                        "dataset_path": "dataset.hdf5",
                        "refractive_indices_dir": "refractive_indices",
                        "output_path": "output",
                        "training_method": "dpo",
                        "reward_mode": "band_contrast",
                        "reward_l1_weight": 0.25,
                        "reward_shape_weight": 0.75,
                        "reward_band_weight": 1.25,
                    },
                    configuration_file,
                )
            logger = Mock()

            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "train_transformer_inverse_designer",
                        "--config-path",
                        configuration_path,
                    ],
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "create_logger",
                    return_value=logger,
                ) as create_logger_mock,
                patch.object(
                    train_transformer_inverse_designer,
                    "train_model",
                    return_value="run-directory",
                ) as train_model_mock,
            ):
                # when
                train_inverse_designer_main()

            # then
            train_model_mock.assert_called_once()
            call_arguments = train_model_mock.call_args.kwargs
            configuration = call_arguments["config"]
            self.assertEqual(call_arguments["config_path"], configuration_path)
            self.assertIs(call_arguments["logger"], logger)
            self.assertEqual(configuration.training_method, "dpo")
            self.assertEqual(configuration.reward_mode, "band_contrast")
            self.assertEqual(configuration.reward_l1_weight, 0.25)
            self.assertEqual(configuration.reward_shape_weight, 0.75)
            self.assertEqual(configuration.reward_band_weight, 1.25)
            create_logger_mock.assert_called_once_with(level=logging.INFO)

    def test_inverse_designer_entry_point_requires_configuration_path(self) -> None:
        # given
        command_arguments = ["train_transformer_inverse_designer"]

        with (
            patch.object(sys, "argv", command_arguments),
            self.assertRaises(SystemExit) as context,
        ):
            # when
            train_inverse_designer_main()

        # then
        self.assertEqual(context.exception.code, 2)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()

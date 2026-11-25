import logging
import sys
import unittest
from typing import List
from unittest.mock import Mock, call, patch

from multilayerai.scripts.finetune_on_target import main, parse_configuration


def required_arguments() -> List[str]:
    return [
        "--run-dir",
        "run",
        "--method",
        "dpo",
        "--target-index",
        "0",
        "--dataset-path",
        "dataset",
        "--output-dir",
        "output",
        "--device",
        "cpu",
    ]


class TestFineTuneOnTargetCli(unittest.TestCase):
    def test_parser_resolves_method_specific_defaults(self) -> None:
        # given
        dpo_arguments = required_arguments()
        ppo_arguments = required_arguments()
        ppo_arguments[3] = "ppo"

        # when
        dpo = parse_configuration(dpo_arguments)
        ppo = parse_configuration(ppo_arguments)

        # then
        self.assertEqual(dpo.learning_rate, 1e-5)
        self.assertEqual(ppo.learning_rate, 1e-4)
        self.assertEqual(dpo.group_size, 32)
        self.assertEqual(dpo.kl_beta, 0.05)
        self.assertEqual(dpo.max_iterations, 60)
        self.assertEqual(dpo.seed, 0)
        self.assertEqual(dpo.reward_mode, "l1")
        self.assertEqual(dpo.run_dir, "run")
        self.assertEqual(dpo.dataset_path, "dataset")
        self.assertEqual(dpo.output_dir, "output")
        self.assertEqual(dpo.device, "cpu")
        self.assertFalse(dpo.save_checkpoint)

    def test_parser_accepts_multiple_targets_and_every_custom_option(self) -> None:
        # given
        arguments = [
            "--run-dir",
            "run",
            "--method",
            "grpo",
            "--target-index",
            "2",
            "--target-index",
            "4",
            "--dataset-path",
            "dataset",
            "--output-dir",
            "output",
            "--group-size",
            "8",
            "--learning-rate",
            "0.0003",
            "--kl-beta",
            "0.07",
            "--max-iterations",
            "9",
            "--seed",
            "11",
            "--reward-mode",
            "shape_aware",
            "--device",
            "cpu",
            "--save-checkpoint",
        ]

        # when
        configuration = parse_configuration(arguments)

        # then
        self.assertEqual(configuration.target_indices, (2, 4))
        self.assertEqual(configuration.method, "grpo")
        self.assertEqual(configuration.group_size, 8)
        self.assertEqual(configuration.learning_rate, 0.0003)
        self.assertEqual(configuration.kl_beta, 0.07)
        self.assertEqual(configuration.max_iterations, 9)
        self.assertEqual(configuration.seed, 11)
        self.assertEqual(configuration.reward_mode, "shape_aware")
        self.assertTrue(configuration.save_checkpoint)

    def test_parser_forwards_explicit_device_to_the_resolver(self) -> None:
        # given
        arguments = required_arguments()
        arguments[-1] = "cuda"

        # when
        with patch(
            "multilayerai.scripts.finetune_on_target.resolve_device",
            return_value="cuda",
        ) as device_resolver:
            configuration = parse_configuration(arguments)

        # then
        device_resolver.assert_called_once_with("cuda")
        self.assertEqual(configuration.device, "cuda")

    def test_parser_rejects_missing_or_malformed_target_selection(self) -> None:
        # given
        missing = [
            value
            for index, value in enumerate(required_arguments())
            if index not in {4, 5}
        ]
        malformed = required_arguments() + ["--target-index", "row"]

        # when / then
        with self.assertRaises(SystemExit):
            parse_configuration(missing)
        with self.assertRaises(SystemExit):
            parse_configuration(malformed)

    def test_parser_rejects_non_finite_hyperparameters(self) -> None:
        # given / when / then
        for option in ("--learning-rate", "--kl-beta"):
            for value in ("nan", "inf"):
                with self.subTest(option=option, value=value):
                    with self.assertRaises(ValueError):
                        parse_configuration(required_arguments() + [option, value])

    def test_main_uses_argv_and_dispatches_every_method(self) -> None:
        # given / when / then
        for method in ("dpo", "ppo", "grpo"):
            with self.subTest(method=method):
                arguments = required_arguments()
                arguments[3] = method
                expected_path = f"output/target_0__{method}.json"
                runner = Mock(return_value=(expected_path,))
                argv = ["finetune_on_target"] + arguments
                with (
                    patch.object(sys, "argv", argv),
                    patch(
                        "multilayerai.scripts.finetune_on_target.run_per_target_fine_tuning",
                        runner,
                    ),
                ):
                    paths = main()

                self.assertEqual(paths, (expected_path,))
                configuration = runner.call_args.kwargs["configuration"]
                self.assertEqual(configuration.method, method)
                self.assertEqual(configuration.target_indices, (0,))

    def test_main_forwards_explicit_arguments_logger_and_output_paths(self) -> None:
        # given
        arguments = required_arguments()
        configuration = Mock()
        logger = Mock()
        output_paths = ("first.json", "second.json")

        # when
        with (
            patch(
                "multilayerai.scripts.finetune_on_target.parse_configuration",
                return_value=configuration,
            ) as configuration_parser,
            patch(
                "multilayerai.scripts.finetune_on_target.create_logger",
                return_value=logger,
            ) as logger_builder,
            patch(
                "multilayerai.scripts.finetune_on_target." "run_per_target_fine_tuning",
                return_value=output_paths,
            ) as runner,
        ):
            result = main(arguments)

        # then
        configuration_parser.assert_called_once_with(arguments)
        logger_builder.assert_called_once_with(level=logging.INFO, stream=sys.stdout)
        runner.assert_called_once_with(
            configuration=configuration,
            logger=logger,
        )
        self.assertEqual(
            logger.info.call_args_list,
            [
                call("Wrote %s", "first.json"),
                call("Wrote %s", "second.json"),
            ],
        )
        self.assertEqual(result, output_paths)


if __name__ == "__main__":
    unittest.main()

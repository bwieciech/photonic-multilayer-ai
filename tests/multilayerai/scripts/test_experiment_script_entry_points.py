import io
import json
import logging
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock
from unittest.mock import Mock, patch

from multilayerai.scripts import train_transformer_inverse_designer
from multilayerai.scripts.evaluate_experiment_checkpoints import (
    main as evaluate_checkpoints_main,
)
from multilayerai.scripts.monitor_training_runs import main as monitor_main
from multilayerai.scripts.subsample_target_dataset import main as subsample_main
from multilayerai.scripts.train_transformer_inverse_designer import (
    main as train_inverse_designer_main,
)
from tests.multilayerai.testutils.target_dataset_fixtures import (
    write_minimal_target_dataset,
)


def write_run_metrics(runs_root: str, name: str, rewards, with_checkpoint=True):
    run_dir = os.path.join(runs_root, name, "runid0001")
    os.makedirs(run_dir, exist_ok=True)
    entries = [
        {"epoch": epoch, "validation": {"validation_reward": reward}}
        for epoch, reward in enumerate(rewards)
    ]
    with open(os.path.join(run_dir, "metrics.json"), "w") as file:
        json.dump({"entries": entries}, file)
    if with_checkpoint:
        with open(os.path.join(run_dir, "best_checkpoint.pth"), "wb") as file:
            file.write(b"stub")
    return run_dir


class TestSubsampleMain(unittest.TestCase):
    def test_main_writes_subsampled_dataset(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            source_path = os.path.join(temp_dir, "source.hdf5")
            output_path = os.path.join(temp_dir, "subset.hdf5")
            write_minimal_target_dataset(source_path)
            argv = [
                "subsample_target_dataset.py",
                "--source",
                source_path,
                "--output",
                output_path,
                "--train-rows",
                "4",
                "--validation-rows",
                "2",
            ]

            # when
            with mock.patch("sys.argv", argv), redirect_stdout(io.StringIO()):
                subsample_main()

            # then
            self.assertTrue(os.path.isfile(output_path))


class TestMonitorMain(unittest.TestCase):
    def test_main_prints_summary_for_each_experiment(self):
        # given
        with tempfile.TemporaryDirectory() as runs_root:
            write_run_metrics(runs_root, "grpo_16m_van", [-0.5, -0.4])
            argv = ["monitor_training_runs.py", "--runs-root", runs_root]
            captured = io.StringIO()

            # when
            with mock.patch("sys.argv", argv), redirect_stdout(captured):
                monitor_main()

            # then
            self.assertIn("grpo_16m_van [runid000] epochs=2", captured.getvalue())


class TestEvaluateExperimentCheckpointsMain(unittest.TestCase):

    def test_split_controls_evaluation_budget_and_result_path(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as directory:
            runs = os.path.join(directory, "runs")
            output = os.path.join(directory, "reports")
            write_run_metrics(runs, "sft", [-0.2])
            args = [
                "evaluate",
                "--runs-root",
                runs,
                "--dataset-path",
                "data.hdf5",
                "--output-dir",
                output,
            ]
            for options, split, batches, filename in (
                ([], "VALIDATION", "64", "sft.json"),
                (
                    ["--split", "TRAIN", "--max-batches", "3"],
                    "TRAIN",
                    "3",
                    "sft.train.json",
                ),
                (
                    ["--split", "TEST", "--max-batches", "2"],
                    "TEST",
                    "2",
                    "sft.test.json",
                ),
            ):
                # when
                with (
                    self.subTest(split=split),
                    patch("sys.argv", args + options),
                    patch("subprocess.check_call") as invoke,
                    redirect_stdout(io.StringIO()),
                ):
                    evaluate_checkpoints_main()
                    command = invoke.call_args.args[0]
                    # then
                    self.assertEqual(command[command.index("--split") + 1], split)
                    self.assertEqual(
                        command[command.index("--max-batches") + 1], batches
                    )
                    self.assertEqual(
                        command[command.index("--output") + 1],
                        os.path.join(output, filename),
                    )
            for invalid in (["--split", "UNKNOWN"], ["--max-batches", "unbounded"]):
                with (
                    patch("sys.argv", args + invalid),
                    patch("sys.stderr"),
                    self.assertRaises(SystemExit),
                ):
                    evaluate_checkpoints_main()

    def test_help_describes_the_default_batch_budget_on_test(self) -> None:
        # given
        output = io.StringIO()
        # when
        with (
            patch("sys.argv", ["evaluate", "--help"]),
            redirect_stdout(output),
            self.assertRaises(SystemExit),
        ):
            evaluate_checkpoints_main()
        # then
        help_text = " ".join(output.getvalue().split())
        self.assertIn(
            "--max-batches MAX_BATCHES Defaults to all TEST batches or 64 batches for other splits.",
            help_text,
        )

    def test_main_spawns_subprocess_per_finished_experiment(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            runs_root = os.path.join(temp_dir, "runs")
            output_dir = os.path.join(temp_dir, "out")
            run_dir = write_run_metrics(runs_root, "grpo_16m_van", [-0.4])
            write_run_metrics(runs_root, "ppo_8m_van", [-0.5], with_checkpoint=False)
            os.makedirs(output_dir)
            with open(os.path.join(output_dir, "grpo_16m_van.json"), "w") as file:
                json.dump({"decode": "greedy", "run_dir": "old-run"}, file)
            argv = [
                "evaluate_experiment_checkpoints.py",
                "--runs-root",
                runs_root,
                "--dataset-path",
                "data.hdf5",
                "--output-dir",
                output_dir,
                "--decode",
                "stochastic",
                "--split",
                "TEST",
                "--skip-existing",
            ]

            # when
            with (
                mock.patch("sys.argv", argv),
                mock.patch(
                    "multilayerai.scripts.evaluate_experiment_checkpoints"
                    ".subprocess.check_call"
                ) as check_call,
                redirect_stdout(io.StringIO()),
            ):
                evaluate_checkpoints_main()

            # then: one call for the run with a checkpoint, none for the other
            self.assertEqual(check_call.call_count, 1)
            called_args = check_call.call_args[0][0]
            self.assertIn(run_dir, called_args)
            self.assertEqual(called_args[called_args.index("--split") + 1], "TEST")
            self.assertEqual(called_args[called_args.index("--max-batches") + 1], "0")
            self.assertEqual(
                called_args[called_args.index("--output") + 1],
                os.path.join(output_dir, "grpo_16m_van.test.json"),
            )
            self.assertEqual(
                called_args[called_args.index("--decode") + 1], "stochastic"
            )
            self.assertIn(
                "multilayerai.scripts.evaluate_inverse_designer_checkpoint",
                called_args,
            )

    def test_main_skips_experiments_with_existing_results_or_active_training(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            runs_root = os.path.join(temp_dir, "runs")
            output_dir = os.path.join(temp_dir, "out")
            logs_dir = os.path.join(temp_dir, "logs")
            os.makedirs(output_dir)
            os.makedirs(logs_dir)
            write_run_metrics(runs_root, "grpo_16m_van", [-0.4])
            write_run_metrics(runs_root, "ppo_8m_van", [-0.5])
            with open(os.path.join(output_dir, "grpo_16m_van.json"), "w") as file:
                file.write("{}")
            with open(os.path.join(logs_dir, "ppo_8m_van.pid"), "w") as file:
                file.write("1234")
            argv = [
                "evaluate_experiment_checkpoints.py",
                "--runs-root",
                runs_root,
                "--dataset-path",
                "data.hdf5",
                "--output-dir",
                output_dir,
                "--skip-active",
                "--skip-existing",
                "--logs-dir",
                logs_dir,
            ]

            # when
            with (
                mock.patch("sys.argv", argv),
                mock.patch("os.kill") as probe,
                mock.patch(
                    "multilayerai.scripts.evaluate_experiment_checkpoints"
                    ".subprocess.check_call"
                ) as check_call,
                redirect_stdout(io.StringIO()),
            ):
                evaluate_checkpoints_main()

            # then
            check_call.assert_not_called()
            probe.assert_called_once_with(1234, 0)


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

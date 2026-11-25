import json
import logging
import os
import tempfile
import unittest
from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

import numpy as np
import torch

from multilayerai.configuration.transformer_inverse_designer_training_configuration import (
    TransformerInverseDesignerTrainingConfiguration,
)
from multilayerai.scripts.train_transformer_inverse_designer import (
    VALIDATION_REWARD_SEMANTICS,
)
from multilayerai.training.per_target.candidates import CandidateEvaluation
from multilayerai.training.per_target.configuration import (
    PerTargetFineTuningConfiguration,
)
from multilayerai.training.per_target.policy_diagnostics import PolicyDiagnostics
from multilayerai.training.per_target.runner import (
    _build_resolved_configuration,
    _save_fine_tuned_checkpoint,
    _write_output,
    run_per_target_fine_tuning,
)
from multilayerai.training.per_target.runtime import FineTuningRuntime


def build_configuration(output_dir: str) -> PerTargetFineTuningConfiguration:
    return PerTargetFineTuningConfiguration(
        run_dir="source",
        method="dpo",
        target_indices=(0,),
        dataset_path="dataset",
        output_dir=output_dir,
        group_size=4,
        learning_rate=1e-5,
        kl_beta=0.05,
        max_iterations=5,
        seed=3,
        reward_mode="l1",
        device="cpu",
        save_checkpoint=False,
    )


def build_collapsing_runtime() -> FineTuningRuntime:
    model = Mock()
    model.get_last_decode_output.return_value = Mock()
    reference_model = Mock()
    wrapper = Mock()
    wrapper.train_step.return_value = SimpleNamespace(
        loss=float("nan"),
        metrics={"finite": 1.25, "nonfinite": float("inf")},
    )
    training_configuration = TransformerInverseDesignerTrainingConfiguration(
        dataset_path="dataset",
        refractive_indices_dir="refractive-indices",
        output_path="output",
    )
    target_dataset = MagicMock()
    target_dataset.__len__ = Mock(return_value=1)
    return FineTuningRuntime(
        model=model,
        reference_model=reference_model,
        wrapper=wrapper,
        target_dataset=target_dataset,
        training_configuration=training_configuration,
        refractive_indices_by_alias={},
        source_checkpoint_path="source/checkpoint.pth",
        target_rta=np.zeros((3, 3), dtype=np.float32),
        dataset_metadata={},
    )


class TestPerTargetFineTuningRunner(unittest.TestCase):
    def test_resolved_configuration_records_exact_runtime_semantics(self) -> None:
        # given
        configuration = build_configuration("output")
        runtime = build_collapsing_runtime()

        # when
        resolved = _build_resolved_configuration(
            configuration=configuration,
            target_name="target_0",
            runtime=runtime,
        )

        # then
        self.assertEqual(
            resolved,
            {
                **asdict(configuration),
                "target_name": "target_0",
                "source_checkpoint_path": runtime.source_checkpoint_path,
                "effective_training_configuration": asdict(
                    runtime.training_configuration
                ),
                "material_temperature_cycle": [0.7, 1.0, 1.3],
                "thickness_sampling": (
                    "The inherited bounded Beta distribution is sampled without "
                    "temperature scaling."
                ),
                "reference_material_temperature": 1.0,
                "normalization_source": "source checkpoint model_state_dict",
                "kl_beta_mapping": {
                    "dpo": "dpo_beta",
                    "grpo": "grpo_beta",
                    "ppo": (
                        "not applied; PPO retains ppo_target_kl and its clipped "
                        "old-policy surrogate"
                    ),
                },
            },
        )

    def test_runner_stops_after_three_low_diversity_iterations(self) -> None:
        # given
        runtime = build_collapsing_runtime()
        evaluation = CandidateEvaluation(
            structures=(),
            configured_rewards=(-0.51, -0.41, -0.31, -0.21),
            configured_reward_mean=-0.36,
            configured_reward_max=-0.21,
            unshaped_l1_best=0.31,
            unique_structure_fraction=0.0,
            number_of_valid_structures=2,
            sample_count=4,
        )
        diagnostics = PolicyDiagnostics(policy_entropy=0.52, reference_kl=0.13)
        logger = logging.getLogger("per-target-runner-test")
        evaluator = Mock(return_value=evaluation)
        diagnostic_calculator = Mock(return_value=diagnostics)

        with tempfile.TemporaryDirectory() as output_dir:
            configuration = build_configuration(output_dir)

            # when
            with (
                patch(
                    "multilayerai.training.per_target.runner.load_fine_tuning_runtime",
                    return_value=runtime,
                ),
                patch(
                    "multilayerai.training.per_target.runner.DataLoader",
                    return_value=[Mock()],
                ),
                patch(
                    "multilayerai.training.per_target.runner.evaluate_decoded_candidates",
                    evaluator,
                ),
                patch(
                    "multilayerai.training.per_target.runner.compute_policy_diagnostics",
                    diagnostic_calculator,
                ),
            ):
                output_paths = run_per_target_fine_tuning(configuration, logger)

            # then
            self.assertEqual(len(output_paths), 1)
            with open(output_paths[0], "r") as file:
                payload = json.load(file)
            self.assertEqual(payload["status"], "collapsed")
            self.assertEqual(payload["iterations_completed"], 3)
            final_metrics = payload["trajectory"][-1]
            self.assertEqual(final_metrics["configured_reward_mean"], -0.36)
            self.assertEqual(final_metrics["configured_reward_max"], -0.21)
            self.assertEqual(final_metrics["unshaped_l1_best"], 0.31)
            self.assertEqual(final_metrics["policy_entropy"], 0.52)
            self.assertEqual(final_metrics["reference_kl"], 0.13)
            self.assertEqual(final_metrics["unique_structure_fraction"], 0.0)
            self.assertEqual(final_metrics["number_of_valid_structures"], 2)
            self.assertEqual(final_metrics["sample_count"], 4)
            self.assertIsNone(final_metrics["loss"])
            self.assertEqual(
                final_metrics["wrapper_metrics"],
                {"finite": 1.25, "nonfinite": None},
            )
            self.assertEqual(runtime.wrapper.train_step.call_count, 3)
            self.assertEqual(
                runtime.model.set_material_temperature.call_args_list,
                [call(0.7), call(1.0), call(1.3)],
            )
            runtime.reference_model.set_material_temperature.assert_not_called()
            decode_output = runtime.model.get_last_decode_output.return_value
            for evaluator_call in evaluator.call_args_list:
                self.assertIs(evaluator_call.kwargs["decode_output"], decode_output)
            for diagnostic_call in diagnostic_calculator.call_args_list:
                self.assertIs(diagnostic_call.kwargs["decode_output"], decode_output)

    def test_runner_processes_requested_indices_in_order_and_reseeds_each(
        self,
    ) -> None:
        # given
        configuration = replace(
            build_configuration("output"),
            target_indices=(3, 0, 2),
        )
        expected_paths = tuple(
            f"output/target_{target_index}__dpo.json"
            for target_index in configuration.target_indices
        )
        single_target_runner = Mock(side_effect=expected_paths)
        seed_random_generators = Mock()

        # when
        with (
            patch(
                "multilayerai.training.per_target.runner._run_single_target",
                single_target_runner,
            ),
            patch(
                "multilayerai.training.per_target.runner.seed_random_generators",
                seed_random_generators,
            ),
        ):
            output_paths = run_per_target_fine_tuning(
                configuration,
                logging.getLogger("all-target-runner-test"),
            )

        # then
        self.assertEqual(output_paths, expected_paths)
        self.assertEqual(
            [
                item.kwargs["target_index"]
                for item in single_target_runner.call_args_list
            ],
            list(configuration.target_indices),
        )
        self.assertEqual(
            seed_random_generators.call_args_list,
            [call(configuration.seed)] * len(configuration.target_indices),
        )

    def test_runner_passes_exact_values_to_training_and_persistence_seams(
        self,
    ) -> None:
        # given
        runtime = build_collapsing_runtime()
        batch = object()
        evaluation = CandidateEvaluation(
            structures=(),
            configured_rewards=(0.1, 0.2, 0.3, 0.4),
            configured_reward_mean=0.25,
            configured_reward_max=0.4,
            unshaped_l1_best=0.2,
            unique_structure_fraction=1.0,
            number_of_valid_structures=4,
            sample_count=4,
        )
        diagnostics = PolicyDiagnostics(policy_entropy=0.75, reference_kl=0.125)
        resolved_configuration = {"resolved": True}
        with tempfile.TemporaryDirectory() as output_dir:
            configuration = replace(
                build_configuration(output_dir),
                max_iterations=1,
                save_checkpoint=True,
            )
            expected_output_path = os.path.join(
                output_dir, "target_0__dpo.json"
            )
            collapse_guard = Mock()
            collapse_guard.update.return_value = False

            # when
            with (
                patch(
                    "multilayerai.training.per_target.runner."
                    "load_fine_tuning_runtime",
                    return_value=runtime,
                ) as runtime_loader,
                patch(
                    "multilayerai.training.per_target.runner.DataLoader",
                    return_value=[batch],
                ) as data_loader,
                patch(
                    "multilayerai.training.per_target.runner.CollapseGuard",
                    return_value=collapse_guard,
                ),
                patch(
                    "multilayerai.training.per_target.runner."
                    "_build_resolved_configuration",
                    return_value=resolved_configuration,
                ) as resolved_configuration_builder,
                patch(
                    "multilayerai.training.per_target.runner."
                    "evaluate_decoded_candidates",
                    return_value=evaluation,
                ) as evaluator,
                patch(
                    "multilayerai.training.per_target.runner."
                    "compute_policy_diagnostics",
                    return_value=diagnostics,
                ) as diagnostic_calculator,
                patch(
                    "multilayerai.training.per_target.runner._write_output"
                ) as output_writer,
                patch(
                    "multilayerai.training.per_target.runner."
                    "_save_fine_tuned_checkpoint"
                ) as checkpoint_saver,
            ):
                output_paths = run_per_target_fine_tuning(
                    configuration,
                    logging.getLogger("runner-seam-test"),
                )

            # then
            self.assertEqual(output_paths, (expected_output_path,))
            runtime_loader.assert_called_once_with(
                configuration=configuration,
                target_index=0,
            )
            data_loader.assert_called_once_with(
                runtime.target_dataset,
                batch_size=1,
                shuffle=False,
                num_workers=0,
            )
            resolved_configuration_builder.assert_called_once_with(
                configuration=configuration,
                target_name="target_0",
                runtime=runtime,
            )
            runtime.wrapper.train_step.assert_called_once_with(
                model=runtime.model,
                batch=batch,
                global_step=0,
                epoch_index=0,
            )
            decode_output = runtime.model.get_last_decode_output.return_value
            evaluator.assert_called_once_with(
                decode_output=decode_output,
                target_rta=runtime.target_rta,
                target_dataset=runtime.target_dataset,
                training_configuration=runtime.training_configuration,
                refractive_indices_by_alias=runtime.refractive_indices_by_alias,
                device="cpu",
            )
            diagnostic_calculator.assert_called_once()
            diagnostic_arguments = diagnostic_calculator.call_args.kwargs
            self.assertIs(diagnostic_arguments["model"], runtime.model)
            self.assertIs(
                diagnostic_arguments["reference_model"], runtime.reference_model
            )
            self.assertIs(diagnostic_arguments["decode_output"], decode_output)
            torch.testing.assert_close(
                diagnostic_arguments["target_rta"],
                torch.as_tensor(runtime.target_rta, dtype=torch.float32),
            )
            self.assertIs(
                diagnostic_arguments["target_dataset"], runtime.target_dataset
            )
            self.assertEqual(
                diagnostic_arguments["t_min_um"],
                runtime.training_configuration.t_min_um,
            )
            self.assertEqual(
                diagnostic_arguments["t_max_um"],
                runtime.training_configuration.t_max_um,
            )
            collapse_guard.update.assert_called_once_with(1.0)
            expected_metrics = {
                "iteration": 0,
                "material_temperature": 0.7,
                "configured_reward_mean": 0.25,
                "configured_reward_max": 0.4,
                "unshaped_l1_best": 0.2,
                "policy_entropy": 0.75,
                "reference_kl": 0.125,
                "unique_structure_fraction": 1.0,
                "number_of_valid_structures": 4,
                "sample_count": 4,
                "loss": None,
                "wrapper_metrics": {"finite": 1.25, "nonfinite": None},
            }
            expected_trajectory = [expected_metrics]
            self.assertEqual(
                output_writer.call_args_list,
                [
                    call(
                        output_path=expected_output_path,
                        target_name="target_0",
                        method="dpo",
                        status="running",
                        trajectory=expected_trajectory,
                        resolved_configuration=resolved_configuration,
                    ),
                    call(
                        output_path=expected_output_path,
                        target_name="target_0",
                        method="dpo",
                        status="max_iterations",
                        trajectory=expected_trajectory,
                        resolved_configuration=resolved_configuration,
                    ),
                ],
            )
            checkpoint_saver.assert_called_once_with(
                output_dir=output_dir,
                target_name="target_0",
                method="dpo",
                runtime=runtime,
                status="max_iterations",
                iterations_completed=1,
                resolved_configuration=resolved_configuration,
            )

    def test_checkpoint_failure_leaves_latest_json_in_running_state(self) -> None:
        # given
        runtime = build_collapsing_runtime()
        evaluation = CandidateEvaluation(
            structures=(),
            configured_rewards=(0.0, 0.0, 0.0, 0.0),
            configured_reward_mean=0.0,
            configured_reward_max=0.0,
            unshaped_l1_best=None,
            unique_structure_fraction=1.0,
            number_of_valid_structures=4,
            sample_count=4,
        )
        with tempfile.TemporaryDirectory() as output_dir:
            configuration = replace(
                build_configuration(output_dir),
                max_iterations=1,
                save_checkpoint=True,
            )

            # when / then
            with (
                patch(
                    "multilayerai.training.per_target.runner.load_fine_tuning_runtime",
                    return_value=runtime,
                ),
                patch(
                    "multilayerai.training.per_target.runner.DataLoader",
                    return_value=[Mock()],
                ),
                patch(
                    "multilayerai.training.per_target.runner.evaluate_decoded_candidates",
                    return_value=evaluation,
                ),
                patch(
                    "multilayerai.training.per_target.runner.compute_policy_diagnostics",
                    return_value=PolicyDiagnostics(0.0, 0.0),
                ),
                patch(
                    "multilayerai.training.per_target.runner._save_fine_tuned_checkpoint",
                    side_effect=OSError("checkpoint failed"),
                ),
                self.assertRaisesRegex(OSError, "checkpoint failed"),
            ):
                run_per_target_fine_tuning(
                    configuration,
                    logging.getLogger("checkpoint-failure-test"),
                )
            output_path = os.path.join(output_dir, "target_0__dpo.json")
            with open(output_path, "r") as file:
                payload = json.load(file)
            self.assertEqual(payload["status"], "running")
            self.assertEqual(payload["iterations_completed"], 1)

    def test_checkpoint_uses_reloadable_schema_and_atomic_destination(self) -> None:
        # given
        runtime = build_collapsing_runtime()
        model_state = {"model": torch.tensor([1.0])}
        reference_state = {"reference": torch.tensor([2.0])}
        optimizer_state = {"state": {"step": 3}}
        wrapper_state = {"optimizer": optimizer_state, "beta": 0.05}
        runtime.model.state_dict.return_value = model_state
        runtime.reference_model.state_dict.return_value = reference_state
        runtime.wrapper.state_dict.return_value = wrapper_state
        resolved_configuration = {"group_size": 4}
        rng_state = {"torch": torch.tensor([7], dtype=torch.uint8)}
        with tempfile.TemporaryDirectory() as output_dir:
            checkpoint_directory = os.path.join(output_dir, "target_0__dpo")

            # when
            with (
                patch(
                    "multilayerai.training.per_target.runner.get_rng_state",
                    return_value=rng_state,
                ),
                patch(
                    "multilayerai.training.per_target.runner.tempfile.mkstemp",
                    wraps=tempfile.mkstemp,
                ) as make_temporary_file_mock,
            ):
                first_path = _save_fine_tuned_checkpoint(
                    output_dir=output_dir,
                    target_name="target_0",
                    method="dpo",
                    runtime=runtime,
                    status="max_iterations",
                    iterations_completed=2,
                    resolved_configuration=resolved_configuration,
                )
                second_path = _save_fine_tuned_checkpoint(
                    output_dir=output_dir,
                    target_name="target_0",
                    method="dpo",
                    runtime=runtime,
                    status="max_iterations",
                    iterations_completed=2,
                    resolved_configuration=resolved_configuration,
                )
                checkpoint = torch.load(second_path, map_location="cpu")
                runtime.wrapper.state_dict.return_value = {}
                boundary_path = _save_fine_tuned_checkpoint(
                    output_dir=output_dir,
                    target_name="target_0",
                    method="dpo",
                    runtime=runtime,
                    status="collapsed",
                    iterations_completed=0,
                    resolved_configuration=resolved_configuration,
                )
                boundary_checkpoint = torch.load(boundary_path, map_location="cpu")

            # then
            self.assertEqual(first_path, second_path)
            self.assertEqual(second_path, boundary_path)
            self.assertEqual(
                tuple(checkpoint),
                (
                    "model_state_dict",
                    "reference_model_state_dict",
                    "wrapper_state_dict",
                    "optimizer_state_dict",
                    "configuration",
                    "epoch",
                    "global_step",
                    "steps_per_epoch",
                    "shuffle_seed_version",
                    "rng_state",
                    "best_validation_reward",
                    "validation_reward_semantics",
                    "dataset_metadata",
                    "source_checkpoint_path",
                    "resolved_configuration",
                    "status",
                    "iterations_completed",
                ),
            )
            torch.testing.assert_close(
                checkpoint["model_state_dict"]["model"], model_state["model"]
            )
            torch.testing.assert_close(
                checkpoint["reference_model_state_dict"]["reference"],
                reference_state["reference"],
            )
            self.assertEqual(checkpoint["wrapper_state_dict"], wrapper_state)
            self.assertEqual(checkpoint["optimizer_state_dict"], optimizer_state)
            self.assertEqual(
                checkpoint["configuration"],
                asdict(runtime.training_configuration),
            )
            self.assertEqual(checkpoint["epoch"], 1)
            self.assertEqual(checkpoint["global_step"], 2)
            self.assertEqual(checkpoint["steps_per_epoch"], 1)
            self.assertEqual(checkpoint["shuffle_seed_version"], 1)
            torch.testing.assert_close(
                checkpoint["rng_state"]["torch"], rng_state["torch"]
            )
            self.assertIsNone(checkpoint["best_validation_reward"])
            self.assertEqual(
                checkpoint["validation_reward_semantics"],
                VALIDATION_REWARD_SEMANTICS,
            )
            self.assertEqual(checkpoint["dataset_metadata"], runtime.dataset_metadata)
            self.assertEqual(
                checkpoint["source_checkpoint_path"], runtime.source_checkpoint_path
            )
            self.assertEqual(
                checkpoint["resolved_configuration"], resolved_configuration
            )
            self.assertEqual(checkpoint["status"], "max_iterations")
            self.assertEqual(checkpoint["iterations_completed"], 2)
            self.assertEqual(boundary_checkpoint["wrapper_state_dict"], {})
            self.assertIsNone(boundary_checkpoint["optimizer_state_dict"])
            self.assertEqual(boundary_checkpoint["epoch"], 0)
            self.assertEqual(boundary_checkpoint["global_step"], 0)
            self.assertEqual(boundary_checkpoint["status"], "collapsed")
            self.assertEqual(boundary_checkpoint["iterations_completed"], 0)
            self.assertEqual(os.listdir(checkpoint_directory), ["checkpoint.pth"])
            self.assertEqual(make_temporary_file_mock.call_count, 3)
            for make_temporary_file_call in make_temporary_file_mock.call_args_list:
                self.assertEqual(
                    make_temporary_file_call.kwargs["dir"], checkpoint_directory
                )

    def test_atomic_checkpoint_removes_temporary_file_when_save_fails(self) -> None:
        # given
        runtime = build_collapsing_runtime()
        with tempfile.TemporaryDirectory() as output_dir:

            # when / then
            with (
                patch(
                    "multilayerai.training.per_target.runner.torch.save",
                    side_effect=OSError("save failed"),
                ),
                self.assertRaisesRegex(OSError, "save failed"),
            ):
                _save_fine_tuned_checkpoint(
                    output_dir=output_dir,
                    target_name="target_0",
                    method="dpo",
                    runtime=runtime,
                    status="max_iterations",
                    iterations_completed=2,
                    resolved_configuration={},
                )
            checkpoint_directory = os.path.join(output_dir, "target_0__dpo")
            self.assertEqual(os.listdir(checkpoint_directory), [])

    def test_atomic_output_removes_temporary_file_when_serialization_fails(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as output_dir:
            output_path = os.path.join(output_dir, "result.json")

            # when / then
            with (
                patch(
                    "multilayerai.training.per_target.runner.json.dump",
                    side_effect=ValueError("serialization failed"),
                ),
                self.assertRaisesRegex(ValueError, "serialization failed"),
            ):
                _write_output(
                    output_path=output_path,
                    target_name="target_0",
                    method="dpo",
                    status="running",
                    trajectory=[],
                    resolved_configuration={},
                )
            self.assertEqual(os.listdir(output_dir), [])

    def test_output_uses_exact_public_schema_and_destination_directory(self) -> None:
        # given
        trajectory = [{"iteration": 1, "loss": 0.25}]
        resolved_configuration = {"group_size": 4}
        with tempfile.TemporaryDirectory() as output_dir:
            output_path = os.path.join(output_dir, "result.json")

            # when
            with patch(
                "multilayerai.training.per_target.runner.tempfile.mkstemp",
                wraps=tempfile.mkstemp,
            ) as make_temporary_file_mock:
                _write_output(
                    output_path=output_path,
                    target_name="target_0",
                    method="dpo",
                    status="running",
                    trajectory=trajectory,
                    resolved_configuration=resolved_configuration,
                )
            with open(output_path, "r") as file:
                payload = json.load(file)

            # then
            self.assertEqual(
                tuple(payload),
                (
                    "target_name",
                    "method",
                    "status",
                    "iterations_completed",
                    "trajectory",
                    "resolved_configuration",
                ),
            )
            self.assertEqual(payload["target_name"], "target_0")
            self.assertEqual(payload["method"], "dpo")
            self.assertEqual(payload["status"], "running")
            self.assertEqual(payload["iterations_completed"], 1)
            self.assertEqual(payload["trajectory"], trajectory)
            self.assertEqual(payload["resolved_configuration"], resolved_configuration)
            self.assertEqual(
                make_temporary_file_mock.call_args.kwargs["dir"],
                os.path.abspath(output_dir),
            )

    def test_output_rejects_nonfinite_json_values(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as output_dir:
            output_path = os.path.join(output_dir, "result.json")

            # when / then
            with self.assertRaisesRegex(ValueError, "Out of range float values"):
                _write_output(
                    output_path=output_path,
                    target_name="target_0",
                    method="dpo",
                    status="running",
                    trajectory=[{"loss": float("nan")}],
                    resolved_configuration={},
                )
            self.assertEqual(os.listdir(output_dir), [])


if __name__ == "__main__":
    unittest.main()

import io
import json
import os
import tempfile
import unittest
from dataclasses import replace
from typing import Dict
from unittest.mock import patch

import numpy as np
import torch

from multilayerai.scripts.train_transformer_inverse_designer import (
    CHECKPOINT_FILENAME,
    train_model,
)
from multilayerai.training.per_target.configuration import (
    PerTargetFineTuningConfiguration,
)
from multilayerai.training.per_target.runner import run_per_target_fine_tuning
from multilayerai.training.per_target.runtime import (
    FineTuningRuntime,
    load_fine_tuning_runtime,
)
from multilayerai.utils.logging import create_logger
from tests.multilayerai.testutils.asset_paths import get_test_asset_paths
from tests.multilayerai.training.per_target.support import build_tiny_source_checkpoint


class TestFineTuneOnTargetIntegration(unittest.TestCase):
    def test_each_method_runs_two_cpu_iterations_and_emits_metrics(self) -> None:
        # given
        dataset_path, _ = get_test_asset_paths()
        logger = create_logger(level="CRITICAL", stream=io.StringIO())
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = os.path.join(temp_dir, "source")
            output_dir = os.path.join(temp_dir, "output")
            os.makedirs(run_dir)
            build_tiny_source_checkpoint(run_dir)
            dpo_configuration = None

            # when / then
            for method in ("dpo", "ppo", "grpo"):
                with self.subTest(method=method):
                    configuration = PerTargetFineTuningConfiguration(
                        run_dir=run_dir,
                        method=method,
                        target_indices=(0,),
                        dataset_path=dataset_path,
                        output_dir=output_dir,
                        group_size=4,
                        learning_rate=1e-5,
                        kl_beta=0.05,
                        max_iterations=2,
                        seed=7,
                        reward_mode="l1",
                        device="cpu",
                        save_checkpoint=method == "dpo",
                    )
                    if method == "dpo":
                        dpo_configuration = configuration
                    captured_runtime: Dict[str, FineTuningRuntime] = {}
                    initial_reference_state: Dict[str, torch.Tensor] = {}

                    def capture_runtime(
                        configuration: PerTargetFineTuningConfiguration,
                        target_index: int,
                    ) -> FineTuningRuntime:
                        runtime = load_fine_tuning_runtime(
                            configuration=configuration,
                            target_index=target_index,
                        )
                        captured_runtime["runtime"] = runtime
                        initial_reference_state.update(
                            {
                                key: value.detach().clone()
                                for key, value in runtime.reference_model.state_dict().items()
                            }
                        )
                        return runtime

                    with patch(
                        "multilayerai.training.per_target.runner."
                        "load_fine_tuning_runtime",
                        side_effect=capture_runtime,
                    ):
                        output_paths = run_per_target_fine_tuning(
                            configuration=configuration,
                            logger=logger,
                        )
                    self.assertEqual(len(output_paths), 1)
                    with open(output_paths[0], "r") as file:
                        payload = json.load(file)
                    self.assertEqual(payload["target_name"], "target_0")
                    self.assertEqual(payload["method"], method)
                    self.assertEqual(payload["status"], "max_iterations")
                    self.assertEqual(payload["iterations_completed"], 2)
                    self.assertEqual(len(payload["trajectory"]), 2)
                    self.assertEqual(
                        [
                            entry["material_temperature"]
                            for entry in payload["trajectory"]
                        ],
                        [0.7, 1.0],
                    )
                    for entry in payload["trajectory"]:
                        self.assertEqual(entry["sample_count"], 4)
                        self.assertIn("configured_reward_mean", entry)
                        self.assertIn("configured_reward_max", entry)
                        self.assertIn("unshaped_l1_best", entry)
                        self.assertIn("policy_entropy", entry)
                        self.assertIn("reference_kl", entry)
                        self.assertIn("unique_structure_fraction", entry)
                        self.assertIn("wrapper_metrics", entry)
                        self.assertGreaterEqual(
                            entry["configured_reward_max"],
                            entry["configured_reward_mean"],
                        )
                        if entry["unshaped_l1_best"] is not None:
                            self.assertGreaterEqual(entry["unshaped_l1_best"], 0.0)
                        self.assertTrue(np.isfinite(entry["policy_entropy"]))
                        self.assertGreaterEqual(entry["reference_kl"], 0.0)
                        self.assertGreaterEqual(entry["unique_structure_fraction"], 0.0)
                        self.assertLessEqual(entry["unique_structure_fraction"], 1.0)
                    wrapper_metrics = payload["trajectory"][-1]["wrapper_metrics"]
                    if method == "dpo":
                        self.assertTrue(
                            "dpo_loss" in wrapper_metrics
                            or "dpo_skipped" in wrapper_metrics
                        )
                    elif method == "ppo":
                        self.assertIn("value_loss", wrapper_metrics)
                    else:
                        self.assertIn("group_reward_std_mean", wrapper_metrics)
                    resolved = payload["resolved_configuration"]
                    self.assertEqual(resolved["group_size"], 4)
                    self.assertEqual(
                        resolved["material_temperature_cycle"], [0.7, 1.0, 1.3]
                    )
                    self.assertIn("bounded Beta", resolved["thickness_sampling"])
                    self.assertEqual(resolved["kl_beta_mapping"]["dpo"], "dpo_beta")
                    self.assertEqual(resolved["reference_material_temperature"], 1.0)
                    self.assertEqual(
                        resolved["normalization_source"],
                        "source checkpoint model_state_dict",
                    )
                    runtime = captured_runtime["runtime"]
                    current_reference_state = runtime.reference_model.state_dict()
                    for key, initial_value in initial_reference_state.items():
                        torch.testing.assert_close(
                            current_reference_state[key], initial_value
                        )
                    self.assertEqual(runtime.reference_model.material_temperature, 1.0)

            checkpoint_dir = os.path.join(output_dir, "target_0__dpo")
            checkpoint_path = os.path.join(checkpoint_dir, CHECKPOINT_FILENAME)
            self.assertTrue(os.path.isfile(checkpoint_path))
            self.assertFalse(os.path.exists(os.path.join(output_dir, "target_0__ppo")))
            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", weights_only=True
            )
            self.assertIn("configuration", checkpoint)
            self.assertIn("dataset_metadata", checkpoint)
            self.assertEqual(checkpoint["iterations_completed"], 2)
            resume_configuration = replace(
                runtime.training_configuration,
                resume_checkpoint_dir=checkpoint_dir,
            )
            with self.assertRaisesRegex(ValueError, "per-target checkpoint"):
                train_model(resume_configuration, "specialist", logger)
            self.assertIsNotNone(dpo_configuration)
            reloaded = load_fine_tuning_runtime(
                configuration=replace(
                    dpo_configuration,
                    run_dir=checkpoint_dir,
                    save_checkpoint=False,
                ),
                target_index=0,
            )
            for key, value in checkpoint["model_state_dict"].items():
                torch.testing.assert_close(reloaded.model.state_dict()[key], value)


if __name__ == "__main__":
    unittest.main()

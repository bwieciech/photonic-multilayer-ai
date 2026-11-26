import io
import json
import os
import runpy
import sys
import tempfile
import unittest
from typing import Any, Dict, Mapping, Optional, Tuple
from unittest.mock import Mock, patch, PropertyMock

import numpy as np
import torch
from torch.utils.data import DataLoader

from multilayerai.configuration.transformer_inverse_designer_training_configuration import (
    TransformerInverseDesignerTrainingConfiguration,
)
from multilayerai.dataset import DatasetType
from multilayerai.dataset.rta_dataset import RTADataset, NormalizationStats
from multilayerai.scripts import train_transformer_inverse_designer
from multilayerai.scripts.train_transformer_inverse_designer import (
    CHECKPOINT_FILENAME,
    VALIDATION_REWARD_SEMANTICS,
    _normalize_state_dict_keys,
    aggregate_step_outputs,
    append_metrics,
    assert_required_config_fields_present,
    build_wrapper,
    compute_steps_per_epoch,
    extract_checkpoint_normalization_stats_or_raise,
    get_rng_state,
    load_checkpoint,
    load_configuration,
    log_epoch_outputs,
    resolve_num_workers,
    resolve_resumed_best_validation_reward,
    save_checkpoint,
    seed_random_generators,
    set_rng_state,
    should_save_checkpoint,
    train_model,
)
from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
    EvaluationOutput,
    TrainingStepOutput,
)
from multilayerai.training.wrappers.ppo_inverse_designer_training_wrapper import (
    PPOInverseDesignerTrainingWrapper,
)
from multilayerai.training.wrappers.dpo_inverse_designer_training_wrapper import (
    DPOInverseDesignerTrainingWrapper,
)
from multilayerai.training.wrappers.grpo_inverse_designer_training_wrapper import (
    GRPOInverseDesignerTrainingWrapper,
)
from multilayerai.training.wrappers.sft_inverse_designer_training_wrapper import (
    SFTInverseDesignerTrainingWrapper,
)
from multilayerai.utils.logging import create_logger
from tests.multilayerai.testutils.asset_paths import get_test_asset_paths


class TestTrainTransformerInverseDesignerAdditionalCoverage(unittest.TestCase):
    def test_aggregate_step_outputs_handles_empty_steps(self) -> None:
        # given
        step_outputs = []

        # when
        epoch_output = aggregate_step_outputs(step_outputs)

        # then
        self.assertEqual(epoch_output.num_steps, 0)
        self.assertEqual(epoch_output.num_examples, 0)
        self.assertEqual(epoch_output.metrics, {})

    def test_aggregate_step_outputs_ignores_batch_and_optimizer_step_metrics(
        self,
    ) -> None:
        # given
        step_outputs = [
            TrainingStepOutput(
                loss=2.0,
                metrics={
                    "batch_step": 11.0,
                    "optimizer_step": 101.0,
                    "training_reward": 0.3,
                },
                num_examples=2,
                global_step=11,
            ),
            TrainingStepOutput(
                loss=1.0,
                metrics={
                    "batch_step": 12.0,
                    "optimizer_step": 102.0,
                    "training_reward": 0.9,
                },
                num_examples=1,
                global_step=12,
            ),
        ]

        # when
        epoch_output = aggregate_step_outputs(step_outputs)

        # then
        self.assertEqual(epoch_output.num_steps, 2)
        self.assertEqual(epoch_output.num_examples, 3)
        self.assertIn("loss", epoch_output.metrics)
        self.assertIn("training_reward", epoch_output.metrics)
        self.assertNotIn("batch_step", epoch_output.metrics)
        self.assertNotIn("optimizer_step", epoch_output.metrics)

    def test_append_metrics_reads_existing_file(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            metrics_path = os.path.join(temp_dir, "metrics.json")
            with open(metrics_path, "w") as file:
                file.write('{"entries":[{"epoch":0}]}')

            # when
            append_metrics(metrics_path, {"epoch": 1})

            # then
            with open(metrics_path, "r") as file:
                payload = file.read()
            self.assertIn('"epoch": 0', payload)
            self.assertIn('"epoch": 1', payload)

    def test_log_epoch_outputs_preserves_dual_validation_reward_fields(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temporary_directory:
            metrics_path = os.path.join(temporary_directory, "metrics.json")
            logger = Mock()
            evaluation_output = EvaluationOutput(
                split="validation",
                loss=0.5,
                validation_reward=0.75,
                metrics={"spectrum_l1_mean": 0.25},
            )

            # when
            log_epoch_outputs(
                metrics_path=metrics_path,
                logger=logger,
                epoch_index=2,
                global_step=7,
                train_metrics={"training_reward": 0.5},
                evaluation_output=evaluation_output,
            )

            # then
            with open(metrics_path, "r") as file:
                payload = json.load(file)
            entry = payload["entries"][0]
            self.assertEqual(entry["epoch"], 2)
            self.assertEqual(entry["global_step"], 7)
            self.assertEqual(entry["train"], {"training_reward": 0.5})
            validation = entry["validation"]
            self.assertEqual(validation["loss"], 0.5)
            self.assertEqual(validation["validation_reward"], 0.75)
            self.assertEqual(validation["metrics"]["spectrum_l1_mean"], 0.25)

    def test_log_epoch_outputs_records_missing_validation_scalars(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temporary_directory:
            metrics_path = os.path.join(temporary_directory, "metrics.json")
            logger = Mock()
            evaluation_output = EvaluationOutput(
                split="validation",
                loss=None,
                validation_reward=None,
                metrics={},
            )

            # when
            log_epoch_outputs(
                metrics_path=metrics_path,
                logger=logger,
                epoch_index=0,
                global_step=0,
                train_metrics={},
                evaluation_output=evaluation_output,
            )

            # then
            with open(metrics_path) as file:
                validation = json.load(file)["entries"][0]["validation"]
            self.assertEqual(
                validation, {"loss": None, "validation_reward": None, "metrics": {}}
            )

    def test_resolve_resumed_best_validation_reward_resets_legacy_shaped_dpo(
        self,
    ) -> None:
        # given
        base_checkpoint = {"best_validation_reward": 0.75}
        required_configuration = {
            "dataset_path": "dataset.hdf5",
            "refractive_indices_dir": "refractive_indices",
            "output_path": "outputs",
        }
        configurations = {
            "legacy_shaped_dpo": TransformerInverseDesignerTrainingConfiguration(
                **required_configuration,
                training_method="dpo",
                reward_mode="shape_aware",
            ),
            "current_shaped_dpo": TransformerInverseDesignerTrainingConfiguration(
                **required_configuration,
                training_method="dpo",
                reward_mode="shape_aware",
            ),
            "legacy_l1_dpo": TransformerInverseDesignerTrainingConfiguration(
                **required_configuration, training_method="dpo", reward_mode="l1"
            ),
            "legacy_shaped_ppo": TransformerInverseDesignerTrainingConfiguration(
                **required_configuration,
                training_method="ppo",
                reward_mode="shape_aware",
            ),
        }
        checkpoints = {
            "legacy_shaped_dpo": base_checkpoint,
            "current_shaped_dpo": base_checkpoint
            | {"validation_reward_semantics": VALIDATION_REWARD_SEMANTICS},
            "legacy_l1_dpo": base_checkpoint,
            "legacy_shaped_ppo": base_checkpoint,
        }
        expected = {
            "legacy_shaped_dpo": None,
            "current_shaped_dpo": 0.75,
            "legacy_l1_dpo": 0.75,
            "legacy_shaped_ppo": 0.75,
        }

        # when / then
        for case_name, configuration in configurations.items():
            with self.subTest(case_name=case_name):
                self.assertEqual(
                    resolve_resumed_best_validation_reward(
                        checkpoint=checkpoints[case_name],
                        configuration=configuration,
                    ),
                    expected[case_name],
                )
        self.assertIsNone(
            resolve_resumed_best_validation_reward(
                checkpoint={"best_validation_reward": None},
                configuration=configurations["current_shaped_dpo"],
            )
        )

    def test_save_checkpoint_records_no_optimizer_when_wrapper_omits_it(
        self,
    ) -> None:
        # given
        model = torch.nn.Linear(1, 1)
        wrapper = Mock()
        wrapper.state_dict.return_value = {}
        configuration = TransformerInverseDesignerTrainingConfiguration(
            dataset_path="dataset.hdf5",
            refractive_indices_dir="refractive_indices",
            output_path="outputs",
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            # when
            checkpoint_path = save_checkpoint(
                output_dir=temporary_directory,
                model=model,
                wrapper=wrapper,
                configuration=configuration,
                epoch_index=2,
                global_step=7,
                steps_per_epoch=3,
                best_validation_reward=0.75,
                filename=CHECKPOINT_FILENAME,
            )

            # then
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            self.assertIsNone(checkpoint["optimizer_state_dict"])
            self.assertEqual(
                checkpoint["validation_reward_semantics"],
                VALIDATION_REWARD_SEMANTICS,
            )

    def test_resolve_num_workers_covers_branches(self) -> None:
        # given / when / then
        self.assertEqual(resolve_num_workers(cache_data=False, configured_workers=2), 2)
        self.assertEqual(resolve_num_workers(cache_data=True, configured_workers=0), 0)
        self.assertEqual(resolve_num_workers(cache_data=False, configured_workers=0), 0)

    def test_should_save_checkpoint_rejects_non_positive_intervals(self) -> None:
        # given / when / then
        self.assertFalse(
            should_save_checkpoint(global_step=1, checkpoint_interval_steps=0)
        )
        self.assertFalse(
            should_save_checkpoint(global_step=1, checkpoint_interval_steps=-1)
        )

    def test_extract_checkpoint_normalization_stats_raises_on_invalid_model_state_dict(
        self,
    ) -> None:
        # given
        checkpoint = {"model_state_dict": []}

        # when / then
        with self.assertRaises(ValueError) as context:
            _ = extract_checkpoint_normalization_stats_or_raise(checkpoint)
        self.assertIn("model_state_dict", str(context.exception))

    def test_normalize_state_dict_keys_raises_on_mixed_prefix_collision(self) -> None:
        # given
        state_dict = {
            "x": torch.tensor(1.0, dtype=torch.float32),
            "module.x": torch.tensor(2.0, dtype=torch.float32),
        }

        # when / then
        with self.assertRaises(ValueError) as context:
            _ = _normalize_state_dict_keys(state_dict)
        self.assertEqual(
            str(context.exception),
            "Invalid checkpoint state_dict: mixed 'module.' prefix "
            "collision: found both 'module.x' and 'x'.",
        )

    def test_normalize_state_dict_keys_raises_on_mixed_prefix_collision_reversed_order(
        self,
    ) -> None:
        # given
        state_dict = {
            "module.x": torch.tensor(2.0, dtype=torch.float32),
            "x": torch.tensor(1.0, dtype=torch.float32),
        }

        # when / then
        with self.assertRaises(ValueError) as context:
            _ = _normalize_state_dict_keys(state_dict)
        self.assertIn("collision", str(context.exception))

    def test_normalize_state_dict_keys_raises_on_all_module_collision(self) -> None:
        # given
        class ModuleKey:
            def __init__(self, value: str) -> None:
                self.value = value

            def __str__(self) -> str:
                return self.value

            def __hash__(self) -> int:
                return id(self)

            def __eq__(self, other: Any) -> bool:
                return self is other

        state_dict = {
            ModuleKey("module.x"): torch.tensor(1.0, dtype=torch.float32),
            ModuleKey("module.x"): torch.tensor(2.0, dtype=torch.float32),
        }

        # when / then
        with self.assertRaises(ValueError) as context:
            _ = _normalize_state_dict_keys(state_dict)
        self.assertEqual(
            str(context.exception),
            "Invalid checkpoint state_dict: key collision while normalizing: x",
        )

    def test_load_checkpoint_raises_clear_error_when_checkpoint_file_is_missing(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as checkpoint_dir:
            device = torch.device("cpu")

            # when / then
            with self.assertRaises(ValueError) as context:
                _ = load_checkpoint(checkpoint_dir=checkpoint_dir, device=device)
            self.assertIn("Missing checkpoint.pth", str(context.exception))

    def test_extract_checkpoint_normalization_stats_raises_on_invalid_rta_mean_shape(
        self,
    ) -> None:
        # given
        checkpoint = {
            "model_state_dict": {
                "rta_mean": torch.ones((2,), dtype=torch.float32),
                "rta_std": torch.ones((3,), dtype=torch.float32),
                "thickness_mean": torch.tensor(0.0, dtype=torch.float32),
                "thickness_std": torch.tensor(1.0, dtype=torch.float32),
            }
        }

        # when / then
        with self.assertRaises(ValueError) as context:
            _ = extract_checkpoint_normalization_stats_or_raise(checkpoint)
        self.assertIn("rta_mean", str(context.exception))

    def test_extract_checkpoint_normalization_stats_raises_on_non_positive_rta_std(
        self,
    ) -> None:
        # given
        checkpoint = {
            "model_state_dict": {
                "rta_mean": torch.ones((3,), dtype=torch.float32),
                "rta_std": torch.tensor([1.0, 0.0, 1.0], dtype=torch.float32),
                "thickness_mean": torch.tensor(0.0, dtype=torch.float32),
                "thickness_std": torch.tensor(1.0, dtype=torch.float32),
            }
        }

        # when / then
        with self.assertRaises(ValueError) as context:
            _ = extract_checkpoint_normalization_stats_or_raise(checkpoint)
        self.assertIn("rta_std", str(context.exception))

    def test_extract_checkpoint_normalization_stats_raises_on_invalid_rta_std_shape(
        self,
    ) -> None:
        # given
        checkpoint = {
            "model_state_dict": {
                "rta_mean": torch.ones((3,), dtype=torch.float32),
                "rta_std": torch.ones((2,), dtype=torch.float32),
                "thickness_mean": torch.tensor(0.0, dtype=torch.float32),
                "thickness_std": torch.tensor(1.0, dtype=torch.float32),
            }
        }

        # when / then
        with self.assertRaises(ValueError) as context:
            _ = extract_checkpoint_normalization_stats_or_raise(checkpoint)
        self.assertIn("rta_std", str(context.exception))

    def test_extract_checkpoint_normalization_stats_raises_on_non_finite_rta_mean(
        self,
    ) -> None:
        # given
        checkpoint = {
            "model_state_dict": {
                "rta_mean": torch.tensor([1.0, float("nan"), 1.0], dtype=torch.float32),
                "rta_std": torch.ones((3,), dtype=torch.float32),
                "thickness_mean": torch.tensor(0.0, dtype=torch.float32),
                "thickness_std": torch.tensor(1.0, dtype=torch.float32),
            }
        }

        # when / then
        with self.assertRaises(ValueError) as context:
            _ = extract_checkpoint_normalization_stats_or_raise(checkpoint)
        self.assertIn("rta_mean", str(context.exception))

    def test_extract_checkpoint_normalization_stats_raises_on_non_finite_rta_std(
        self,
    ) -> None:
        # given
        checkpoint = {
            "model_state_dict": {
                "rta_mean": torch.ones((3,), dtype=torch.float32),
                "rta_std": torch.tensor([1.0, float("inf"), 1.0], dtype=torch.float32),
                "thickness_mean": torch.tensor(0.0, dtype=torch.float32),
                "thickness_std": torch.tensor(1.0, dtype=torch.float32),
            }
        }

        # when / then
        with self.assertRaises(ValueError) as context:
            _ = extract_checkpoint_normalization_stats_or_raise(checkpoint)
        self.assertIn("rta_std", str(context.exception))

    def test_extract_checkpoint_normalization_stats_raises_on_non_positive_thickness_std(
        self,
    ) -> None:
        # given
        checkpoint = {
            "model_state_dict": {
                "rta_mean": torch.ones((3,), dtype=torch.float32),
                "rta_std": torch.ones((3,), dtype=torch.float32),
                "thickness_mean": torch.tensor(0.0, dtype=torch.float32),
                "thickness_std": torch.tensor(0.0, dtype=torch.float32),
            }
        }

        # when / then
        with self.assertRaises(ValueError) as context:
            _ = extract_checkpoint_normalization_stats_or_raise(checkpoint)
        self.assertIn("thickness_std", str(context.exception))

    def test_extract_checkpoint_normalization_stats_raises_on_non_scalar_thickness_mean(
        self,
    ) -> None:
        # given
        checkpoint = {
            "model_state_dict": {
                "rta_mean": torch.ones((3,), dtype=torch.float32),
                "rta_std": torch.ones((3,), dtype=torch.float32),
                "thickness_mean": torch.ones((2,), dtype=torch.float32),
                "thickness_std": torch.tensor(1.0, dtype=torch.float32),
            }
        }

        # when / then
        with self.assertRaises(ValueError) as context:
            _ = extract_checkpoint_normalization_stats_or_raise(checkpoint)
        self.assertIn("thickness_mean", str(context.exception))

    def test_extract_checkpoint_normalization_stats_raises_on_non_scalar_thickness_std(
        self,
    ) -> None:
        # given
        checkpoint = {
            "model_state_dict": {
                "rta_mean": torch.ones((3,), dtype=torch.float32),
                "rta_std": torch.ones((3,), dtype=torch.float32),
                "thickness_mean": torch.tensor(0.0, dtype=torch.float32),
                "thickness_std": torch.ones((2,), dtype=torch.float32),
            }
        }

        # when / then
        with self.assertRaises(ValueError) as context:
            _ = extract_checkpoint_normalization_stats_or_raise(checkpoint)
        self.assertIn("thickness_std", str(context.exception))

    def test_extract_checkpoint_normalization_stats_raises_on_non_finite_thickness_mean(
        self,
    ) -> None:
        # given
        checkpoint = {
            "model_state_dict": {
                "rta_mean": torch.ones((3,), dtype=torch.float32),
                "rta_std": torch.ones((3,), dtype=torch.float32),
                "thickness_mean": torch.tensor(float("nan"), dtype=torch.float32),
                "thickness_std": torch.tensor(1.0, dtype=torch.float32),
            }
        }

        # when / then
        with self.assertRaises(ValueError) as context:
            _ = extract_checkpoint_normalization_stats_or_raise(checkpoint)
        self.assertIn("thickness_mean", str(context.exception))

    def test_train_model_raises_when_resume_and_load_dirs_are_both_set(self) -> None:
        # given
        class InvalidConfig:
            resume_checkpoint_dir = "resume-dir"
            load_checkpoint_dir = "load-dir"

        logger = create_logger(level="CRITICAL", stream=io.StringIO())

        # when / then
        with self.assertRaises(ValueError) as context:
            _ = train_model(
                config=InvalidConfig(),  # type: ignore[arg-type]
                config_path="in-memory",
                logger=logger,
            )
        self.assertEqual(
            str(context.exception),
            "resume_checkpoint_dir and load_checkpoint_dir are mutually exclusive.",
        )

    def test_seed_random_generators_and_rng_state_support_cuda_branch(self) -> None:
        # given
        import random
        from unittest.mock import patch

        import numpy as np

        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_cpu_state = torch.random.get_rng_state()
        cuda_state = [torch.zeros(1, dtype=torch.uint8)]

        try:
            with (
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "manual_seed_all") as manual_seed_all_mock,
                patch.object(torch.cuda, "device_count", return_value=1),
                patch.object(
                    torch.cuda,
                    "get_rng_state_all",
                    return_value=cuda_state,
                ),
                patch.object(torch.cuda, "set_rng_state_all") as set_rng_state_all_mock,
            ):
                # when
                seed_random_generators(123)
                state = get_rng_state()
                set_rng_state(state)

                # then
                manual_seed_all_mock.assert_called_once_with(123)
                self.assertIn("torch_cuda", state)
                set_rng_state_all_mock.assert_called_once()
                self.assertEqual(len(set_rng_state_all_mock.call_args.args[0]), 1)
                self.assertTrue(
                    torch.equal(
                        set_rng_state_all_mock.call_args.args[0][0], cuda_state[0]
                    )
                )
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.random.set_rng_state(torch_cpu_state)

    def test_set_rng_state_raises_when_required_keys_are_missing(self) -> None:
        # given
        import random

        import numpy as np

        invalid_state = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
        }

        # when / then
        with self.assertRaises(ValueError) as context:
            set_rng_state(invalid_state)
        self.assertIn("torch_cpu", str(context.exception))

    def test_set_rng_state_raises_when_torch_cuda_state_is_not_list_or_tuple(
        self,
    ) -> None:
        # given
        import random
        from unittest.mock import patch

        import numpy as np

        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_cpu_state = torch.random.get_rng_state()
        invalid_state = {
            "python": python_state,
            "numpy": numpy_state,
            "torch_cpu": torch_cpu_state,
            "torch_cuda": "invalid",
        }

        try:
            # when / then
            with patch.object(torch.cuda, "is_available", return_value=True):
                with self.assertRaises(ValueError) as context:
                    set_rng_state(invalid_state)
            self.assertIn("torch_cuda", str(context.exception))
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.random.set_rng_state(torch_cpu_state)

    def test_set_rng_state_raises_when_torch_cpu_state_is_not_tensor(self) -> None:
        # given
        import random

        import numpy as np

        invalid_state = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": "invalid",
        }

        # when / then
        with self.assertRaises(ValueError) as context:
            set_rng_state(invalid_state)
        self.assertIn("torch_cpu", str(context.exception))

    def test_set_rng_state_raises_when_torch_cpu_state_is_not_uint8(self) -> None:
        # given
        import random

        import numpy as np

        invalid_state = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.zeros(1, dtype=torch.float32),
        }

        # when / then
        with self.assertRaises(ValueError) as context:
            set_rng_state(invalid_state)
        self.assertIn("torch.uint8", str(context.exception))

    def test_set_rng_state_raises_when_torch_cuda_state_length_mismatches_device_count(
        self,
    ) -> None:
        # given
        import random
        from unittest.mock import patch

        import numpy as np

        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_cpu_state = torch.random.get_rng_state()
        invalid_state = {
            "python": python_state,
            "numpy": numpy_state,
            "torch_cpu": torch_cpu_state,
            "torch_cuda": [torch.zeros(1, dtype=torch.uint8)],
        }

        try:
            # when / then
            with (
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "device_count", return_value=2),
            ):
                with self.assertRaises(ValueError) as context:
                    set_rng_state(invalid_state)
            self.assertIn("length mismatch", str(context.exception))
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.random.set_rng_state(torch_cpu_state)

    def test_set_rng_state_raises_when_torch_cuda_state_contains_non_tensor(
        self,
    ) -> None:
        # given
        import random
        from unittest.mock import patch

        import numpy as np

        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_cpu_state = torch.random.get_rng_state()
        invalid_state = {
            "python": python_state,
            "numpy": numpy_state,
            "torch_cpu": torch_cpu_state,
            "torch_cuda": ["invalid"],
        }

        try:
            # when / then
            with (
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "device_count", return_value=1),
            ):
                with self.assertRaises(ValueError) as context:
                    set_rng_state(invalid_state)
            self.assertIn("contain only", str(context.exception))
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.random.set_rng_state(torch_cpu_state)

    def test_set_rng_state_raises_when_torch_cuda_state_tensor_is_not_uint8(
        self,
    ) -> None:
        # given
        import random
        from unittest.mock import patch

        import numpy as np

        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_cpu_state = torch.random.get_rng_state()
        invalid_state = {
            "python": python_state,
            "numpy": numpy_state,
            "torch_cpu": torch_cpu_state,
            "torch_cuda": [torch.zeros(1, dtype=torch.float32)],
        }

        try:
            # when / then
            with (
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "device_count", return_value=1),
            ):
                with self.assertRaises(ValueError) as context:
                    set_rng_state(invalid_state)
            self.assertIn("torch.uint8", str(context.exception))
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.random.set_rng_state(torch_cpu_state)

    def test_compute_steps_per_epoch_returns_zero_when_num_examples_is_non_positive(
        self,
    ) -> None:
        # given
        num_examples = 0
        batch_size = 10

        # when
        steps = compute_steps_per_epoch(
            num_examples=num_examples, batch_size=batch_size
        )

        # then
        self.assertEqual(steps, 0)

    def test_compute_steps_per_epoch_raises_when_batch_size_is_non_positive(
        self,
    ) -> None:
        # given
        num_examples = 10
        batch_size = 0

        # when / then
        with self.assertRaises(ValueError):
            _ = compute_steps_per_epoch(
                num_examples=num_examples, batch_size=batch_size
            )

    def test_build_wrapper_raises_for_unknown_training_method(self) -> None:
        # given
        dataset_path, _refractive_indices_dir = get_test_asset_paths()
        train_dataset = RTADataset(
            dataset_path, cache_data=False, dataset_type=DatasetType.TRAIN
        )
        model = torch.nn.Linear(1, 1)
        config = TransformerInverseDesignerTrainingConfiguration(
            dataset_path="dataset.hdf5",
            refractive_indices_dir="refractive_indices",
            output_path="output",
            training_method="unknown",  # type: ignore[arg-type]
            train_batch_size=1,
            eval_batch_size=1,
            num_epochs=1,
            num_workers=0,
            embedding_size=8,
            decoder_ff_hidden_dim=8,
            decoder_num_heads=1,
            num_decoder_blocks=1,
            max_seq_len=2,
            checkpoint_interval_epochs=1.0,
        )

        # when / then
        with self.assertRaises(NotImplementedError):
            _ = build_wrapper(
                config=config,
                model=model,  # type: ignore[arg-type]
                train_dataset=train_dataset,
                refractive_indices_by_alias={"Air": lambda wl: 1.0},
            )

    def test_train_model_raises_for_unknown_training_method(self) -> None:
        # given
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        logger = create_logger(level="CRITICAL", stream=io.StringIO())
        with tempfile.TemporaryDirectory() as temp_dir:
            config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=temp_dir,
                training_method="unknown",  # type: ignore[arg-type]
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=8,
                decoder_num_heads=1,
                num_decoder_blocks=1,
                max_seq_len=4,
                checkpoint_interval_epochs=1.0,
            )

            # when / then
            with self.assertRaises(ValueError) as error:
                _ = train_model(config=config, config_path="in-memory", logger=logger)
            self.assertEqual(str(error.exception), "Unknown training_method: unknown")

    def test_load_configuration_calls_validate(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = os.path.join(temp_dir, "config.json")
            with open(config_path, "w") as file:
                json.dump(
                    {
                        "dataset_path": "dataset.hdf5",
                        "refractive_indices_dir": "refractive_indices",
                        "output_path": "output",
                        "training_method": "unknown",
                    },
                    file,
                )

            # when / then
            with self.assertRaises(ValueError):
                _ = load_configuration(config_path)

    def test_build_wrapper_sft_uses_config_max_seq_len(self) -> None:
        # given
        dataset_path, _refractive_indices_dir = get_test_asset_paths()
        train_dataset = RTADataset(
            dataset_path, cache_data=False, dataset_type=DatasetType.TRAIN
        )
        model = torch.nn.Linear(1, 1)
        config = TransformerInverseDesignerTrainingConfiguration(
            dataset_path="dataset.hdf5",
            refractive_indices_dir="refractive_indices",
            output_path="output",
            training_method="sft",
            train_batch_size=1,
            eval_batch_size=1,
            num_epochs=1,
            num_workers=0,
            embedding_size=8,
            decoder_ff_hidden_dim=8,
            decoder_num_heads=1,
            num_decoder_blocks=1,
            max_seq_len=2,
            checkpoint_interval_epochs=1.0,
        )

        # when
        wrapper = build_wrapper(
            config=config,
            model=model,  # type: ignore[arg-type]
            train_dataset=train_dataset,
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
        )

        # then
        self.assertIsInstance(wrapper, SFTInverseDesignerTrainingWrapper)
        wrapper_state = wrapper.state_dict()
        self.assertEqual(wrapper_state["max_steps"], config.max_seq_len)

    def test_build_wrapper_ppo_uses_ppo_epochs_per_iter(self) -> None:
        # given
        dataset_path, _refractive_indices_dir = get_test_asset_paths()
        train_dataset = RTADataset(
            dataset_path, cache_data=False, dataset_type=DatasetType.TRAIN
        )
        model = torch.nn.Linear(1, 1)
        config = TransformerInverseDesignerTrainingConfiguration(
            dataset_path="dataset.hdf5",
            refractive_indices_dir="refractive_indices",
            output_path="output",
            training_method="ppo",
            train_batch_size=1,
            eval_batch_size=1,
            num_epochs=1,
            num_workers=0,
            embedding_size=8,
            decoder_ff_hidden_dim=8,
            decoder_num_heads=1,
            num_decoder_blocks=1,
            max_seq_len=2,
            checkpoint_interval_epochs=1.0,
            ppo_epochs_per_iter=3,
        )

        # when
        wrapper = build_wrapper(
            config=config,
            model=model,  # type: ignore[arg-type]
            train_dataset=train_dataset,
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
        )

        # then
        self.assertIsInstance(wrapper, PPOInverseDesignerTrainingWrapper)
        wrapper_state = wrapper.state_dict()
        self.assertEqual(wrapper_state["epochs_per_iter"], 3)
        self.assertEqual(wrapper_state["max_steps"], config.max_seq_len)

    def test_build_wrapper_grpo_uses_grpo_epochs_per_iter(self) -> None:
        # given
        dataset_path, _refractive_indices_dir = get_test_asset_paths()
        train_dataset = RTADataset(
            dataset_path, cache_data=False, dataset_type=DatasetType.TRAIN
        )
        model = torch.nn.Linear(1, 1)
        config = TransformerInverseDesignerTrainingConfiguration(
            dataset_path="dataset.hdf5",
            refractive_indices_dir="refractive_indices",
            output_path="output",
            training_method="grpo",
            train_batch_size=1,
            eval_batch_size=1,
            num_epochs=1,
            num_workers=0,
            embedding_size=8,
            decoder_ff_hidden_dim=8,
            decoder_num_heads=1,
            num_decoder_blocks=1,
            max_seq_len=2,
            checkpoint_interval_epochs=1.0,
            ppo_epochs_per_iter=1,
            grpo_epochs_per_iter=3,
        )

        # when
        wrapper = build_wrapper(
            config=config,
            model=model,  # type: ignore[arg-type]
            train_dataset=train_dataset,
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
        )

        # then
        self.assertIsInstance(wrapper, GRPOInverseDesignerTrainingWrapper)
        wrapper_state = wrapper.state_dict()
        self.assertEqual(wrapper_state["epochs_per_iter"], 3)
        self.assertEqual(wrapper_state["max_steps"], config.max_seq_len)

    def test_build_wrapper_dpo_uses_dpo_fields(self) -> None:
        # given
        dataset_path, _refractive_indices_dir = get_test_asset_paths()
        train_dataset = RTADataset(
            dataset_path, cache_data=False, dataset_type=DatasetType.TRAIN
        )
        model = torch.nn.Linear(1, 1)
        config = TransformerInverseDesignerTrainingConfiguration(
            dataset_path="dataset.hdf5",
            refractive_indices_dir="refractive_indices",
            output_path="output",
            training_method="dpo",
            train_batch_size=1,
            eval_batch_size=1,
            num_epochs=1,
            num_workers=0,
            embedding_size=8,
            decoder_ff_hidden_dim=8,
            decoder_num_heads=1,
            num_decoder_blocks=1,
            max_seq_len=2,
            checkpoint_interval_epochs=1.0,
            ppo_epochs_per_iter=2,
            grpo_group_size=7,
            dpo_num_candidates=5,
            dpo_epochs_per_iter=4,
        )

        # when
        wrapper = build_wrapper(
            config=config,
            model=model,  # type: ignore[arg-type]
            train_dataset=train_dataset,
            refractive_indices_by_alias={"Air": lambda wl: 1.0},
        )

        # then
        self.assertIsInstance(wrapper, DPOInverseDesignerTrainingWrapper)
        wrapper_state = wrapper.state_dict()
        self.assertEqual(wrapper_state["num_candidates"], 5)
        self.assertEqual(wrapper_state["epochs_per_iter"], 4)
        self.assertEqual(wrapper_state["max_steps"], config.max_seq_len)

    def test_build_wrapper_dpo_forwards_reward_configuration(self) -> None:
        # given
        dataset_path, _refractive_indices_dir = get_test_asset_paths()
        train_dataset = RTADataset(
            dataset_path, cache_data=False, dataset_type=DatasetType.TRAIN
        )
        model = torch.nn.Linear(1, 1)
        config = TransformerInverseDesignerTrainingConfiguration(
            dataset_path="dataset.hdf5",
            refractive_indices_dir="refractive_indices",
            output_path="output",
            training_method="dpo",
            train_batch_size=1,
            eval_batch_size=1,
            num_epochs=1,
            num_workers=0,
            embedding_size=8,
            decoder_ff_hidden_dim=8,
            decoder_num_heads=1,
            num_decoder_blocks=1,
            max_seq_len=2,
            checkpoint_interval_epochs=1.0,
            reward_mode="band_contrast",
            reward_l1_weight=0.25,
            reward_shape_weight=0.75,
            reward_band_weight=1.25,
        )

        with patch.object(
            train_transformer_inverse_designer,
            "DPOInverseDesignerTrainingWrapper",
            autospec=True,
        ) as wrapper_constructor:
            # when
            wrapper = build_wrapper(
                config=config,
                model=model,  # type: ignore[arg-type]
                train_dataset=train_dataset,
                refractive_indices_by_alias={"Air": lambda wl: 1.0},
            )

        # then
        self.assertIs(wrapper, wrapper_constructor.return_value)
        constructor_arguments = wrapper_constructor.call_args.kwargs
        self.assertEqual(constructor_arguments["reward_mode"], "band_contrast")
        self.assertEqual(constructor_arguments["reward_l1_weight"], 0.25)
        self.assertEqual(constructor_arguments["reward_shape_weight"], 0.75)
        self.assertEqual(constructor_arguments["reward_band_weight"], 1.25)

    def test_train_model_raises_when_max_seq_len_is_too_small(self) -> None:
        # given
        import numpy as np
        from torch.utils.data import DataLoader, Subset

        from multilayerai.dataset.rta_dataset import NormalizationStats
        from multilayerai.scripts import train_transformer_inverse_designer
        from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
            AbstractInverseDesignerTrainingWrapper,
            EvaluationOutput,
            TrainingEpochOutput,
            TrainingStepOutput,
        )

        class DummyWrapper(AbstractInverseDesignerTrainingWrapper):
            def train_step(
                self,
                model: Any,
                batch: Optional[Any],
                global_step: int,
                epoch_index: int,
            ) -> TrainingStepOutput:
                return TrainingStepOutput(
                    loss=0.0,
                    metrics={},
                    num_examples=1,
                    global_step=global_step,
                )

            def train_epoch(
                self, model: Any, dataloader: Any, epoch_index: int
            ) -> TrainingEpochOutput:
                return TrainingEpochOutput(
                    epoch_index=epoch_index,
                    num_steps=0,
                    num_examples=0,
                    metrics={},
                )

            def evaluate(
                self, model: Any, dataloader: Any, split: str = "validation"
            ) -> EvaluationOutput:
                return EvaluationOutput(
                    split=split, loss=None, validation_reward=None, metrics={}
                )

            def state_dict(self) -> Dict[str, Any]:
                return {}

            def load_state_dict(self, state: Dict[str, Any]) -> None:
                return

        class DummyModel(torch.nn.Module):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__()
                self._dummy = torch.nn.Linear(1, 1)

        def build_dataloaders_stub(
            train_dataset: RTADataset,
            validation_dataset: RTADataset,
            config: TransformerInverseDesignerTrainingConfiguration,
            epoch_index: Optional[int] = None,
        ) -> tuple[DataLoader, DataLoader]:
            train_loader = DataLoader(
                Subset(train_dataset, [0]), batch_size=1, shuffle=False
            )
            validation_loader = DataLoader(
                Subset(validation_dataset, [0]), batch_size=1, shuffle=False
            )
            return train_loader, validation_loader

        dataset_path, refractive_indices_dir = get_test_asset_paths()
        logger = create_logger(level="INFO", stream=io.StringIO())
        config = TransformerInverseDesignerTrainingConfiguration(
            dataset_path=dataset_path,
            refractive_indices_dir=refractive_indices_dir,
            output_path="output",
            cache_data=False,
            train_batch_size=1,
            eval_batch_size=1,
            num_epochs=1,
            num_workers=0,
            embedding_size=8,
            decoder_ff_hidden_dim=16,
            decoder_num_heads=2,
            num_decoder_blocks=1,
            max_seq_len=1,
            checkpoint_interval_epochs=999.0,
        )

        # when / then
        with (
            tempfile.TemporaryDirectory() as temp_dir,
            patch.object(logger, "warning") as warning_mock,
            patch.object(
                RTADataset,
                "compute_normalization_stats",
                return_value=NormalizationStats(
                    rta_mean=np.zeros(3, dtype=np.float32),
                    rta_std=np.ones(3, dtype=np.float32),
                    thickness_mean=0.0,
                    thickness_std=1.0,
                ),
            ),
            patch.object(
                train_transformer_inverse_designer,
                "build_dataloaders",
                side_effect=build_dataloaders_stub,
            ),
            patch.object(
                train_transformer_inverse_designer,
                "build_wrapper",
                return_value=DummyWrapper(),
            ),
            patch.object(
                train_transformer_inverse_designer,
                "TransformerInverseDesigner",
                DummyModel,
            ),
            patch.object(
                train_transformer_inverse_designer.RefractiveIndexInfoCsvParser,
                "build_refractive_index_map",
                return_value={},
            ),
        ):
            config.output_path = temp_dir
            with self.assertRaisesRegex(ValueError, "is too small for training"):
                _ = train_model(config=config, config_path="in-memory", logger=logger)
            self.assertEqual(warning_mock.call_count, 0)

    def test_train_model_raises_when_fresh_mode_max_seq_len_is_too_small(
        self,
    ) -> None:
        # given
        class DummyWrapper:
            def train_step(
                self,
                model: Any,
                batch: Any,
                global_step: int,
                epoch_index: int,
            ) -> TrainingStepOutput:
                return TrainingStepOutput(
                    loss=0.0, metrics={}, num_examples=1, global_step=global_step
                )

            def evaluate(
                self, model: Any, dataloader: Any, split: str = "validation"
            ) -> EvaluationOutput:
                return EvaluationOutput(
                    split=split, loss=0.0, validation_reward=0.0, metrics={}
                )

            def state_dict(self) -> Dict[str, Any]:
                return {"optimizer": {"state": {}, "param_groups": []}}

            def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
                return

        class DummyModel(torch.nn.Module):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__()
                self._param = torch.nn.Parameter(torch.zeros(1))

        def build_dataloaders_stub(
            train_dataset: RTADataset,
            validation_dataset: RTADataset,
            config: TransformerInverseDesignerTrainingConfiguration,
            epoch_index: Optional[int] = None,
        ) -> tuple[DataLoader, DataLoader]:
            return (
                DataLoader([0], batch_size=1, shuffle=False),
                DataLoader([0], batch_size=1, shuffle=False),
            )

        dataset_path, refractive_indices_dir = get_test_asset_paths()
        logger = create_logger(level="CRITICAL", stream=io.StringIO())
        config = TransformerInverseDesignerTrainingConfiguration(
            dataset_path=dataset_path,
            refractive_indices_dir=refractive_indices_dir,
            output_path="output",
            cache_data=False,
            train_batch_size=1,
            eval_batch_size=1,
            num_epochs=1,
            num_workers=0,
            embedding_size=8,
            decoder_ff_hidden_dim=16,
            decoder_num_heads=2,
            num_decoder_blocks=1,
            max_seq_len=4,
            checkpoint_interval_epochs=1.0,
        )
        dataset_max_layers = 20

        with tempfile.TemporaryDirectory() as temp_dir:
            config.output_path = temp_dir
            with (
                patch.object(
                    RTADataset,
                    "max_layers",
                    new_callable=PropertyMock,
                    return_value=dataset_max_layers,
                ),
                patch.object(
                    RTADataset,
                    "compute_normalization_stats",
                    return_value=NormalizationStats(
                        rta_mean=np.zeros(3, dtype=np.float32),
                        rta_std=np.ones(3, dtype=np.float32),
                        thickness_mean=0.0,
                        thickness_std=1.0,
                    ),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_dataloaders",
                    side_effect=build_dataloaders_stub,
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_wrapper",
                    return_value=DummyWrapper(),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "TransformerInverseDesigner",
                    DummyModel,
                ),
                patch.object(
                    train_transformer_inverse_designer.RefractiveIndexInfoCsvParser,
                    "build_refractive_index_map",
                    return_value={},
                ),
            ):
                # when
                with self.assertRaisesRegex(ValueError, "is too small for training"):
                    _ = train_model(
                        config=config, config_path="in-memory", logger=logger
                    )

    def test_train_model_allows_target_only_small_max_seq_len(self) -> None:
        # given
        class DummyWrapper:
            def train_step(
                self,
                model: Any,
                batch: Any,
                global_step: int,
                epoch_index: int,
            ) -> TrainingStepOutput:
                return TrainingStepOutput(
                    loss=0.0, metrics={}, num_examples=1, global_step=global_step
                )

            def evaluate(
                self, model: Any, dataloader: Any, split: str = "validation"
            ) -> EvaluationOutput:
                return EvaluationOutput(
                    split=split, loss=0.0, validation_reward=0.0, metrics={}
                )

            def state_dict(self) -> Dict[str, Any]:
                return {"optimizer": {"state": {}, "param_groups": []}}

            def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
                return

        class DummyModel(torch.nn.Module):
            init_kwargs: Dict[str, Any] = {}

            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__()
                DummyModel.init_kwargs = dict(kwargs)
                self._param = torch.nn.Parameter(torch.zeros(1))

        def build_dataloaders_stub(
            train_dataset: RTADataset,
            validation_dataset: RTADataset,
            config: TransformerInverseDesignerTrainingConfiguration,
            epoch_index: Optional[int] = None,
        ) -> tuple[DataLoader, DataLoader]:
            _ = train_dataset, validation_dataset, config, epoch_index
            return (
                DataLoader([0], batch_size=1, shuffle=False),
                DataLoader([0], batch_size=1, shuffle=False),
            )

        dataset_path, refractive_indices_dir = get_test_asset_paths()
        logger = create_logger(level="CRITICAL", stream=io.StringIO())
        config = TransformerInverseDesignerTrainingConfiguration(
            dataset_path=dataset_path,
            refractive_indices_dir=refractive_indices_dir,
            output_path="output",
            cache_data=False,
            train_batch_size=1,
            eval_batch_size=1,
            num_epochs=1,
            num_workers=0,
            embedding_size=8,
            decoder_ff_hidden_dim=16,
            decoder_num_heads=2,
            num_decoder_blocks=1,
            max_seq_len=4,
            checkpoint_interval_epochs=1.0,
            training_method="ppo",
        )
        dataset_max_layers = 20

        # when
        with tempfile.TemporaryDirectory() as temp_dir:
            config.output_path = temp_dir
            with (
                patch.object(
                    RTADataset,
                    "max_layers",
                    new_callable=PropertyMock,
                    return_value=dataset_max_layers,
                ),
                patch.object(
                    RTADataset,
                    "compute_normalization_stats",
                    return_value=NormalizationStats(
                        rta_mean=np.zeros(3, dtype=np.float32),
                        rta_std=np.ones(3, dtype=np.float32),
                        thickness_mean=0.0,
                        thickness_std=1.0,
                    ),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_dataloaders",
                    side_effect=build_dataloaders_stub,
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_wrapper",
                    return_value=DummyWrapper(),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "TransformerInverseDesigner",
                    DummyModel,
                ),
                patch.object(
                    train_transformer_inverse_designer.RefractiveIndexInfoCsvParser,
                    "build_refractive_index_map",
                    return_value={},
                ),
            ):
                run_dir = train_model(
                    config=config, config_path="in-memory", logger=logger
                )

            # then
            self.assertTrue(os.path.isdir(run_dir))
            self.assertEqual(int(DummyModel.init_kwargs["max_seq_len"]), 4)
            self.assertEqual(
                int(DummyModel.init_kwargs["max_seq_len"]),
                int(config.max_seq_len),
            )

    def test_train_model_records_checkpoint_semantics_and_resumes(self) -> None:
        # given
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        logger = create_logger(level="CRITICAL", stream=io.StringIO())

        with tempfile.TemporaryDirectory() as temp_dir:
            config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=temp_dir,
                cache_data=False,
                train_batch_size=1000,
                eval_batch_size=100,
                num_epochs=2,
                num_workers=0,
                embedding_size=16,
                decoder_ff_hidden_dim=32,
                decoder_num_heads=4,
                num_decoder_blocks=1,
                max_seq_len=16,
                activation="relu",
                use_layer_norm=True,
                is_fan=False,
                fan_p_ratio=None,
                t_min_um=0.01,
                t_max_um=0.5,
                training_method="sft",
                learning_rate=1e-3,
                weight_decay=0.0,
                max_grad_norm=1.0,
                invalid_penalty=-1.0,
                unfinished_penalty=-1.0,
                sft_thickness_loss_weight=1.0,
                checkpoint_interval_epochs=1.0,
            )

            run_dir = train_model(
                config=config,
                config_path="in-memory",
                logger=logger,
            )

            self.assertTrue(os.path.isdir(run_dir))
            checkpoint = load_checkpoint(run_dir, device=torch.device("cpu"))
            self.assertEqual(
                checkpoint["validation_reward_semantics"],
                VALIDATION_REWARD_SEMANTICS,
            )

            resume_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=None,
                refractive_indices_dir=None,
                output_path=None,
                resume_checkpoint_dir=run_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=8,
                decoder_num_heads=1,
                num_decoder_blocks=1,
                max_seq_len=2,
                checkpoint_interval_epochs=1.0,
            )
            resumed_run_dir = train_model(
                config=resume_config,
                config_path="in-memory",
                logger=logger,
            )

            self.assertNotEqual(resumed_run_dir, run_dir)
            self.assertTrue(os.path.isdir(resumed_run_dir))
            self.assertTrue(
                os.path.exists(os.path.join(resumed_run_dir, "resume_overrides.json"))
            )
            self.assertFalse(
                os.path.exists(os.path.join(run_dir, "resume_overrides.json"))
            )

    def test_resume_recomputes_steps_per_epoch_for_legacy_checkpoint(self) -> None:
        # given
        import numpy as np
        from torch.utils.data import DataLoader

        from multilayerai.dataset.rta_dataset import NormalizationStats
        from multilayerai.scripts import train_transformer_inverse_designer
        from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
            AbstractInverseDesignerTrainingWrapper,
            EvaluationOutput,
            TrainingEpochOutput,
            TrainingStepOutput,
        )

        class DummyWrapper(AbstractInverseDesignerTrainingWrapper):
            def __init__(self) -> None:
                self.loaded_state: Optional[Dict[str, Any]] = None

            def train_step(
                self,
                model: Any,
                batch: Optional[Any],
                global_step: int,
                epoch_index: int,
            ) -> TrainingStepOutput:
                return TrainingStepOutput(
                    loss=0.0, metrics={}, num_examples=1, global_step=global_step
                )

            def train_epoch(
                self, model: Any, dataloader: Any, epoch_index: int
            ) -> TrainingEpochOutput:
                return TrainingEpochOutput(
                    epoch_index=epoch_index, num_steps=0, num_examples=0, metrics={}
                )

            def evaluate(
                self, model: Any, dataloader: Any, split: str = "validation"
            ) -> EvaluationOutput:
                return EvaluationOutput(
                    split=split, loss=None, validation_reward=None, metrics={}
                )

            def state_dict(self) -> Dict[str, Any]:
                return {"optimizer": {}}

            def load_state_dict(self, state: Dict[str, Any]) -> None:
                self.loaded_state = dict(state)

        class DummyModel(torch.nn.Module):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__()
                self._dummy = torch.nn.Linear(1, 1)

        def build_dataloaders_stub(
            train_dataset: RTADataset,
            validation_dataset: RTADataset,
            config: TransformerInverseDesignerTrainingConfiguration,
            epoch_index: Optional[int] = None,
        ) -> tuple[DataLoader, DataLoader]:
            train_loader = DataLoader([0], batch_size=1, shuffle=False)
            validation_loader = DataLoader([0], batch_size=1, shuffle=False)
            return train_loader, validation_loader

        dataset_path, refractive_indices_dir = get_test_asset_paths()
        logger = create_logger(level="CRITICAL", stream=io.StringIO())

        with tempfile.TemporaryDirectory() as run_dir:
            checkpoint_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=run_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=5,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=16,
                decoder_num_heads=2,
                num_decoder_blocks=1,
                max_seq_len=11,
                checkpoint_interval_epochs=1.0,
            )
            dummy_model_for_checkpoint = DummyModel()
            checkpoint_payload = {
                "model_state_dict": dummy_model_for_checkpoint.state_dict(),
                "wrapper_state_dict": {"optimizer": {}},
                "optimizer_state_dict": {},
                "configuration": checkpoint_config.__dict__,
                "epoch": 0,
                "global_step": 0,
                "best_validation_reward": None,
            }
            torch.save(
                checkpoint_payload,
                os.path.join(run_dir, CHECKPOINT_FILENAME),
            )

            resume_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=None,
                refractive_indices_dir=None,
                output_path=None,
                resume_checkpoint_dir=run_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=8,
                decoder_num_heads=1,
                num_decoder_blocks=1,
                max_seq_len=2,
                checkpoint_interval_epochs=1.0,
            )

            with (
                patch.object(
                    RTADataset,
                    "compute_normalization_stats",
                    return_value=NormalizationStats(
                        rta_mean=np.zeros(3, dtype=np.float32),
                        rta_std=np.ones(3, dtype=np.float32),
                        thickness_mean=0.0,
                        thickness_std=1.0,
                    ),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_dataloaders",
                    side_effect=build_dataloaders_stub,
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_wrapper",
                    return_value=DummyWrapper(),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "compute_steps_per_epoch",
                    return_value=0,
                ) as compute_steps_per_epoch_mock,
                patch.object(
                    train_transformer_inverse_designer,
                    "TransformerInverseDesigner",
                    DummyModel,
                ),
                patch.object(
                    train_transformer_inverse_designer.RefractiveIndexInfoCsvParser,
                    "build_refractive_index_map",
                    return_value={},
                ),
            ):
                # when
                resumed_run_dir = train_model(
                    config=resume_config,
                    config_path="in-memory",
                    logger=logger,
                )

            # then
            self.assertNotEqual(resumed_run_dir, run_dir)
            self.assertTrue(os.path.isdir(resumed_run_dir))
            self.assertTrue(
                os.path.exists(os.path.join(resumed_run_dir, "resume_overrides.json"))
            )
            self.assertFalse(
                os.path.exists(os.path.join(run_dir, "resume_overrides.json"))
            )
            compute_steps_per_epoch_mock.assert_called_once()

    def test_resume_mid_epoch_skips_batches_and_resets_legacy_dpo_reward(
        self,
    ) -> None:
        # given
        import numpy as np
        from torch.utils.data import DataLoader

        from multilayerai.dataset.rta_dataset import NormalizationStats
        from multilayerai.scripts import train_transformer_inverse_designer
        from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
            AbstractInverseDesignerTrainingWrapper,
            EvaluationOutput,
            TrainingEpochOutput,
            TrainingStepOutput,
        )

        class DummyWrapper(AbstractInverseDesignerTrainingWrapper):
            def __init__(self) -> None:
                self.calls: list[tuple[int, int, int]] = []

            def train_step(
                self,
                model: Any,
                batch: Optional[Any],
                global_step: int,
                epoch_index: int,
            ) -> TrainingStepOutput:
                batch_value = int(torch.as_tensor(batch).reshape(-1)[0].item())
                self.calls.append((batch_value, int(epoch_index), int(global_step)))
                return TrainingStepOutput(
                    loss=0.0, metrics={}, num_examples=1, global_step=global_step
                )

            def train_epoch(
                self, model: Any, dataloader: Any, epoch_index: int
            ) -> TrainingEpochOutput:
                return TrainingEpochOutput(
                    epoch_index=epoch_index, num_steps=0, num_examples=0, metrics={}
                )

            def evaluate(
                self, model: Any, dataloader: Any, split: str = "validation"
            ) -> EvaluationOutput:
                return EvaluationOutput(
                    split=split, loss=None, validation_reward=None, metrics={}
                )

            def state_dict(self) -> Dict[str, Any]:
                return {"optimizer": {}}

            def load_state_dict(self, state: Dict[str, Any]) -> None:
                return

        class DummyModel(torch.nn.Module):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__()
                self._dummy = torch.nn.Linear(1, 1)

        def build_dataloaders_stub(
            train_dataset: RTADataset,
            validation_dataset: RTADataset,
            config: TransformerInverseDesignerTrainingConfiguration,
            epoch_index: Optional[int] = None,
        ) -> tuple[DataLoader, DataLoader]:
            if epoch_index is None:
                epoch_index = 0
            generator = torch.Generator()
            generator.manual_seed(int(config.seed) + int(epoch_index))
            train_loader = DataLoader(
                list(range(5)),
                batch_size=1,
                shuffle=True,
                generator=generator,
            )
            validation_loader = DataLoader([0], batch_size=1, shuffle=False)
            return train_loader, validation_loader

        dataset_path, refractive_indices_dir = get_test_asset_paths()
        logger = create_logger(level="CRITICAL", stream=io.StringIO())

        with tempfile.TemporaryDirectory() as run_dir:
            checkpoint_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=run_dir,
                seed=123,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=5,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=16,
                decoder_num_heads=2,
                num_decoder_blocks=1,
                max_seq_len=11,
                checkpoint_interval_epochs=1.0,
                training_method="dpo",
                reward_mode="shape_aware",
            )
            dummy_model_for_checkpoint = DummyModel()
            checkpoint_payload = {
                "model_state_dict": dummy_model_for_checkpoint.state_dict(),
                "wrapper_state_dict": {"optimizer": {}},
                "optimizer_state_dict": {},
                "configuration": checkpoint_config.__dict__,
                "epoch": 0,
                "global_step": 2,
                "steps_per_epoch": 5,
                "shuffle_seed_version": 1,
                "best_validation_reward": 0.75,
            }
            torch.save(
                checkpoint_payload,
                os.path.join(run_dir, CHECKPOINT_FILENAME),
            )

            resume_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=None,
                refractive_indices_dir=None,
                output_path=None,
                resume_checkpoint_dir=run_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=8,
                decoder_num_heads=1,
                num_decoder_blocks=1,
                max_seq_len=2,
                checkpoint_interval_epochs=999.0,
            )

            wrapper = DummyWrapper()
            with (
                patch.object(
                    RTADataset,
                    "compute_normalization_stats",
                    return_value=NormalizationStats(
                        rta_mean=np.zeros(3, dtype=np.float32),
                        rta_std=np.ones(3, dtype=np.float32),
                        thickness_mean=0.0,
                        thickness_std=1.0,
                    ),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_dataloaders",
                    side_effect=build_dataloaders_stub,
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_wrapper",
                    return_value=wrapper,
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "resolve_resumed_best_validation_reward",
                    wraps=resolve_resumed_best_validation_reward,
                ) as resumed_reward_resolver_mock,
                patch.object(
                    train_transformer_inverse_designer,
                    "TransformerInverseDesigner",
                    DummyModel,
                ),
                patch.object(
                    train_transformer_inverse_designer.RefractiveIndexInfoCsvParser,
                    "build_refractive_index_map",
                    return_value={},
                ),
            ):
                # when
                resumed_run_dir = train_model(
                    config=resume_config,
                    config_path="in-memory",
                    logger=logger,
                )

            # then
            self.assertNotEqual(resumed_run_dir, run_dir)
            self.assertTrue(os.path.isdir(resumed_run_dir))
            self.assertTrue(
                os.path.exists(os.path.join(resumed_run_dir, "resume_overrides.json"))
            )
            self.assertFalse(
                os.path.exists(os.path.join(run_dir, "resume_overrides.json"))
            )
            generator = torch.Generator()
            generator.manual_seed(int(checkpoint_config.seed))
            expected_order = [
                int(batch.item())
                for batch in DataLoader(
                    list(range(5)),
                    batch_size=1,
                    shuffle=True,
                    generator=generator,
                )
            ]
            expected_batches = expected_order[2:]
            expected_calls = [
                (int(batch_value), 0, 2 + index)
                for index, batch_value in enumerate(expected_batches)
            ]
            self.assertEqual(wrapper.calls, expected_calls)
            resumed_checkpoint = load_checkpoint(
                resumed_run_dir, device=torch.device("cpu")
            )
            self.assertIsNone(resumed_checkpoint["best_validation_reward"])
            self.assertEqual(
                resumed_checkpoint["validation_reward_semantics"],
                VALIDATION_REWARD_SEMANTICS,
            )
            resumed_reward_resolver_mock.assert_called_once()

    def test_resume_logs_warning_when_checkpoint_rng_state_is_invalid(self) -> None:
        # given
        import numpy as np

        from multilayerai.dataset.rta_dataset import NormalizationStats
        from multilayerai.scripts import train_transformer_inverse_designer
        from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
            AbstractInverseDesignerTrainingWrapper,
            EvaluationOutput,
            TrainingEpochOutput,
            TrainingStepOutput,
        )

        class DummyWrapper(AbstractInverseDesignerTrainingWrapper):
            def train_step(
                self,
                model: Any,
                batch: Optional[Any],
                global_step: int,
                epoch_index: int,
            ) -> TrainingStepOutput:
                return TrainingStepOutput(
                    loss=0.0, metrics={}, num_examples=1, global_step=global_step
                )

            def train_epoch(
                self, model: Any, dataloader: Any, epoch_index: int
            ) -> TrainingEpochOutput:
                return TrainingEpochOutput(
                    epoch_index=epoch_index, num_steps=0, num_examples=0, metrics={}
                )

            def evaluate(
                self, model: Any, dataloader: Any, split: str = "validation"
            ) -> EvaluationOutput:
                return EvaluationOutput(
                    split=split, loss=None, validation_reward=None, metrics={}
                )

            def state_dict(self) -> Dict[str, Any]:
                return {"optimizer": {"state": {}, "param_groups": []}}

            def load_state_dict(self, state: Dict[str, Any]) -> None:
                return

        class DummyModel(torch.nn.Module):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__()
                self._dummy = torch.nn.Linear(1, 1)

        dataset_path, refractive_indices_dir = get_test_asset_paths()
        logger = create_logger(level="CRITICAL", stream=io.StringIO())

        with (
            tempfile.TemporaryDirectory() as run_dir,
            patch.object(logger, "warning") as warning_mock,
        ):
            checkpoint_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=run_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=16,
                decoder_num_heads=2,
                num_decoder_blocks=1,
                max_seq_len=11,
                checkpoint_interval_epochs=1.0,
            )
            dummy_model_for_checkpoint = DummyModel()
            checkpoint_payload = {
                "model_state_dict": dummy_model_for_checkpoint.state_dict(),
                "wrapper_state_dict": {"optimizer": {"state": {}, "param_groups": []}},
                "optimizer_state_dict": {"state": {}, "param_groups": []},
                "configuration": checkpoint_config.__dict__,
                "epoch": 0,
                "global_step": 0,
                "steps_per_epoch": 1,
                "shuffle_seed_version": 1,
                "rng_state": "invalid",
                "best_validation_reward": None,
            }
            torch.save(
                checkpoint_payload,
                os.path.join(run_dir, CHECKPOINT_FILENAME),
            )

            resume_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=None,
                refractive_indices_dir=None,
                output_path=None,
                resume_checkpoint_dir=run_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=8,
                decoder_num_heads=1,
                num_decoder_blocks=1,
                max_seq_len=2,
                checkpoint_interval_epochs=1.0,
            )

            with (
                patch.object(
                    RTADataset,
                    "compute_normalization_stats",
                    return_value=NormalizationStats(
                        rta_mean=np.zeros(3, dtype=np.float32),
                        rta_std=np.ones(3, dtype=np.float32),
                        thickness_mean=0.0,
                        thickness_std=1.0,
                    ),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_wrapper",
                    return_value=DummyWrapper(),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "TransformerInverseDesigner",
                    DummyModel,
                ),
                patch.object(
                    train_transformer_inverse_designer.RefractiveIndexInfoCsvParser,
                    "build_refractive_index_map",
                    return_value={},
                ),
            ):
                # when
                _ = train_model(
                    config=resume_config,
                    config_path="in-memory",
                    logger=logger,
                )

            # then
            warning_messages = [
                str(call.args[0]) for call in warning_mock.call_args_list
            ]
            self.assertIn(
                "Skipping invalid rng_state value in checkpoint.",
                warning_messages,
            )

    def test_resume_logs_warning_when_deferred_checkpoint_rng_state_is_invalid(
        self,
    ) -> None:
        # given
        import random

        import numpy as np
        from torch.utils.data import DataLoader

        from multilayerai.dataset.rta_dataset import NormalizationStats
        from multilayerai.scripts import train_transformer_inverse_designer
        from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
            AbstractInverseDesignerTrainingWrapper,
            EvaluationOutput,
            TrainingEpochOutput,
            TrainingStepOutput,
        )

        class DummyWrapper(AbstractInverseDesignerTrainingWrapper):
            def train_step(
                self,
                model: Any,
                batch: Optional[Any],
                global_step: int,
                epoch_index: int,
            ) -> TrainingStepOutput:
                return TrainingStepOutput(
                    loss=0.0, metrics={}, num_examples=1, global_step=global_step
                )

            def train_epoch(
                self, model: Any, dataloader: Any, epoch_index: int
            ) -> TrainingEpochOutput:
                return TrainingEpochOutput(
                    epoch_index=epoch_index, num_steps=0, num_examples=0, metrics={}
                )

            def evaluate(
                self, model: Any, dataloader: Any, split: str = "validation"
            ) -> EvaluationOutput:
                return EvaluationOutput(
                    split=split, loss=None, validation_reward=None, metrics={}
                )

            def state_dict(self) -> Dict[str, Any]:
                return {"optimizer": {"state": {}, "param_groups": []}}

            def load_state_dict(self, state: Dict[str, Any]) -> None:
                return

        class DummyModel(torch.nn.Module):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__()
                self._dummy = torch.nn.Linear(1, 1)

        def build_dataloaders_stub(
            train_dataset: RTADataset,
            validation_dataset: RTADataset,
            config: TransformerInverseDesignerTrainingConfiguration,
            epoch_index: Optional[int] = None,
        ) -> Tuple[DataLoader, DataLoader]:
            train_loader = DataLoader([0], batch_size=1, shuffle=False)
            validation_loader = DataLoader([0], batch_size=1, shuffle=False)
            return train_loader, validation_loader

        dataset_path, refractive_indices_dir = get_test_asset_paths()
        logger = create_logger(level="CRITICAL", stream=io.StringIO())
        deferred_invalid_rng_state = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
        }

        with (
            tempfile.TemporaryDirectory() as run_dir,
            patch.object(logger, "warning") as warning_mock,
        ):
            checkpoint_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=run_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=16,
                decoder_num_heads=2,
                num_decoder_blocks=1,
                max_seq_len=11,
                checkpoint_interval_epochs=1.0,
            )
            dummy_model_for_checkpoint = DummyModel()
            checkpoint_payload = {
                "model_state_dict": dummy_model_for_checkpoint.state_dict(),
                "wrapper_state_dict": {"optimizer": {"state": {}, "param_groups": []}},
                "optimizer_state_dict": {"state": {}, "param_groups": []},
                "configuration": checkpoint_config.__dict__,
                "epoch": 0,
                "global_step": 0,
                "steps_per_epoch": 1,
                "shuffle_seed_version": 1,
                "rng_state": deferred_invalid_rng_state,
                "best_validation_reward": None,
            }
            torch.save(
                checkpoint_payload,
                os.path.join(run_dir, CHECKPOINT_FILENAME),
            )

            resume_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=None,
                refractive_indices_dir=None,
                output_path=None,
                resume_checkpoint_dir=run_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=2,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=8,
                decoder_num_heads=1,
                num_decoder_blocks=1,
                max_seq_len=2,
                checkpoint_interval_epochs=1.0,
            )

            with (
                patch.object(
                    RTADataset,
                    "compute_normalization_stats",
                    return_value=NormalizationStats(
                        rta_mean=np.zeros(3, dtype=np.float32),
                        rta_std=np.ones(3, dtype=np.float32),
                        thickness_mean=0.0,
                        thickness_std=1.0,
                    ),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_dataloaders",
                    side_effect=build_dataloaders_stub,
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_wrapper",
                    return_value=DummyWrapper(),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "TransformerInverseDesigner",
                    DummyModel,
                ),
                patch.object(
                    train_transformer_inverse_designer.RefractiveIndexInfoCsvParser,
                    "build_refractive_index_map",
                    return_value={},
                ),
            ):
                # when
                _ = train_model(
                    config=resume_config,
                    config_path="in-memory",
                    logger=logger,
                )

            # then
            warning_messages = [
                str(call.args[0]) for call in warning_mock.call_args_list
            ]
            self.assertTrue(
                any(
                    "Skipping invalid rng_state in checkpoint:" in m
                    for m in warning_messages
                )
            )

    def test_resume_logs_warning_when_deferred_rng_restore_raises_runtime_error(
        self,
    ) -> None:
        # given
        import random

        import numpy as np
        from torch.utils.data import DataLoader

        from multilayerai.dataset.rta_dataset import NormalizationStats
        from multilayerai.scripts import train_transformer_inverse_designer
        from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
            AbstractInverseDesignerTrainingWrapper,
            EvaluationOutput,
            TrainingEpochOutput,
            TrainingStepOutput,
        )

        class DummyWrapper(AbstractInverseDesignerTrainingWrapper):
            def train_step(
                self,
                model: Any,
                batch: Optional[Any],
                global_step: int,
                epoch_index: int,
            ) -> TrainingStepOutput:
                return TrainingStepOutput(
                    loss=0.0, metrics={}, num_examples=1, global_step=global_step
                )

            def train_epoch(
                self, model: Any, dataloader: Any, epoch_index: int
            ) -> TrainingEpochOutput:
                return TrainingEpochOutput(
                    epoch_index=epoch_index, num_steps=0, num_examples=0, metrics={}
                )

            def evaluate(
                self, model: Any, dataloader: Any, split: str = "validation"
            ) -> EvaluationOutput:
                return EvaluationOutput(
                    split=split, loss=None, validation_reward=None, metrics={}
                )

            def state_dict(self) -> Dict[str, Any]:
                return {"optimizer": {"state": {}, "param_groups": []}}

            def load_state_dict(self, state: Dict[str, Any]) -> None:
                return

        class DummyModel(torch.nn.Module):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__()
                self._dummy = torch.nn.Linear(1, 1)

        def build_dataloaders_stub(
            train_dataset: RTADataset,
            validation_dataset: RTADataset,
            config: TransformerInverseDesignerTrainingConfiguration,
            epoch_index: Optional[int] = None,
        ) -> Tuple[DataLoader, DataLoader]:
            train_loader = DataLoader([0], batch_size=1, shuffle=False)
            validation_loader = DataLoader([0], batch_size=1, shuffle=False)
            return train_loader, validation_loader

        dataset_path, refractive_indices_dir = get_test_asset_paths()
        logger = create_logger(level="CRITICAL", stream=io.StringIO())
        pending_rng_state = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.random.get_rng_state(),
        }

        with (
            tempfile.TemporaryDirectory() as run_dir,
            patch.object(logger, "warning") as warning_mock,
        ):
            checkpoint_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=run_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=16,
                decoder_num_heads=2,
                num_decoder_blocks=1,
                max_seq_len=11,
                checkpoint_interval_epochs=1.0,
            )
            dummy_model_for_checkpoint = DummyModel()
            checkpoint_payload = {
                "model_state_dict": dummy_model_for_checkpoint.state_dict(),
                "wrapper_state_dict": {"optimizer": {"state": {}, "param_groups": []}},
                "optimizer_state_dict": {"state": {}, "param_groups": []},
                "configuration": checkpoint_config.__dict__,
                "epoch": 0,
                "global_step": 0,
                "steps_per_epoch": 1,
                "shuffle_seed_version": 1,
                "rng_state": pending_rng_state,
                "best_validation_reward": None,
            }
            torch.save(
                checkpoint_payload,
                os.path.join(run_dir, CHECKPOINT_FILENAME),
            )

            resume_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=None,
                refractive_indices_dir=None,
                output_path=None,
                resume_checkpoint_dir=run_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=2,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=8,
                decoder_num_heads=1,
                num_decoder_blocks=1,
                max_seq_len=2,
                checkpoint_interval_epochs=1.0,
            )

            with (
                patch.object(
                    RTADataset,
                    "compute_normalization_stats",
                    return_value=NormalizationStats(
                        rta_mean=np.zeros(3, dtype=np.float32),
                        rta_std=np.ones(3, dtype=np.float32),
                        thickness_mean=0.0,
                        thickness_std=1.0,
                    ),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_dataloaders",
                    side_effect=build_dataloaders_stub,
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_wrapper",
                    return_value=DummyWrapper(),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "set_rng_state",
                    side_effect=RuntimeError("cuda rng state mismatch"),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "TransformerInverseDesigner",
                    DummyModel,
                ),
                patch.object(
                    train_transformer_inverse_designer.RefractiveIndexInfoCsvParser,
                    "build_refractive_index_map",
                    return_value={},
                ),
            ):
                # when
                _ = train_model(
                    config=resume_config,
                    config_path="in-memory",
                    logger=logger,
                )

            # then
            warning_messages = [
                call.args[0] % call.args[1:] for call in warning_mock.call_args_list
            ]
            self.assertIn(
                "Skipping invalid rng_state in checkpoint: cuda rng state mismatch",
                warning_messages,
            )

    def test_resume_injects_optimizer_state_dict_when_wrapper_state_dict_missing_optimizer(
        self,
    ) -> None:
        # given
        import numpy as np

        from multilayerai.dataset.rta_dataset import NormalizationStats
        from multilayerai.scripts import train_transformer_inverse_designer
        from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
            AbstractInverseDesignerTrainingWrapper,
            EvaluationOutput,
            TrainingEpochOutput,
            TrainingStepOutput,
        )

        class DummyWrapper(AbstractInverseDesignerTrainingWrapper):
            def __init__(self) -> None:
                self.loaded_state: Optional[Dict[str, Any]] = None

            def train_step(
                self,
                model: Any,
                batch: Optional[Any],
                global_step: int,
                epoch_index: int,
            ) -> TrainingStepOutput:
                return TrainingStepOutput(
                    loss=0.0, metrics={}, num_examples=1, global_step=global_step
                )

            def train_epoch(
                self, model: Any, dataloader: Any, epoch_index: int
            ) -> TrainingEpochOutput:
                return TrainingEpochOutput(
                    epoch_index=epoch_index, num_steps=0, num_examples=0, metrics={}
                )

            def evaluate(
                self, model: Any, dataloader: Any, split: str = "validation"
            ) -> EvaluationOutput:
                return EvaluationOutput(
                    split=split, loss=None, validation_reward=None, metrics={}
                )

            def state_dict(self) -> Dict[str, Any]:
                return {"optimizer": {"state": {}, "param_groups": []}}

            def load_state_dict(self, state: Dict[str, Any]) -> None:
                self.loaded_state = dict(state)

        class DummyModel(torch.nn.Module):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__()
                self._dummy = torch.nn.Linear(1, 1)

        dataset_path, refractive_indices_dir = get_test_asset_paths()
        logger = create_logger(level="CRITICAL", stream=io.StringIO())
        optimizer_state_dict = {"state": {}, "param_groups": []}

        with tempfile.TemporaryDirectory() as run_dir:
            checkpoint_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=run_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=16,
                decoder_num_heads=2,
                num_decoder_blocks=1,
                max_seq_len=11,
                checkpoint_interval_epochs=1.0,
            )
            dummy_model_for_checkpoint = DummyModel()
            checkpoint_payload = {
                "model_state_dict": dummy_model_for_checkpoint.state_dict(),
                "wrapper_state_dict": {},  # missing optimizer
                "optimizer_state_dict": optimizer_state_dict,
                "configuration": checkpoint_config.__dict__,
                "epoch": 0,
                "global_step": 0,
                "steps_per_epoch": 1,
                "shuffle_seed_version": 1,
                "best_validation_reward": None,
            }
            torch.save(
                checkpoint_payload,
                os.path.join(run_dir, CHECKPOINT_FILENAME),
            )

            resume_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=None,
                refractive_indices_dir=None,
                output_path=None,
                resume_checkpoint_dir=run_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=8,
                decoder_num_heads=1,
                num_decoder_blocks=1,
                max_seq_len=2,
                checkpoint_interval_epochs=1.0,
            )

            wrapper = DummyWrapper()
            with (
                patch.object(
                    RTADataset,
                    "compute_normalization_stats",
                    return_value=NormalizationStats(
                        rta_mean=np.zeros(3, dtype=np.float32),
                        rta_std=np.ones(3, dtype=np.float32),
                        thickness_mean=0.0,
                        thickness_std=1.0,
                    ),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_wrapper",
                    return_value=wrapper,
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "TransformerInverseDesigner",
                    DummyModel,
                ),
                patch.object(
                    train_transformer_inverse_designer.RefractiveIndexInfoCsvParser,
                    "build_refractive_index_map",
                    return_value={},
                ),
            ):
                # when
                _ = train_model(
                    config=resume_config,
                    config_path="in-memory",
                    logger=logger,
                )

            # then
            self.assertIsNotNone(wrapper.loaded_state)
            assert wrapper.loaded_state is not None
            self.assertIn("optimizer", wrapper.loaded_state)
            self.assertEqual(wrapper.loaded_state["optimizer"], optimizer_state_dict)

    def test_resume_mid_epoch_with_legacy_checkpoint_restarts_epoch_from_beginning(
        self,
    ) -> None:
        # given
        import numpy as np
        from torch.utils.data import DataLoader

        from multilayerai.dataset.rta_dataset import NormalizationStats
        from multilayerai.scripts import train_transformer_inverse_designer
        from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
            AbstractInverseDesignerTrainingWrapper,
            EvaluationOutput,
            TrainingEpochOutput,
            TrainingStepOutput,
        )

        class DummyWrapper(AbstractInverseDesignerTrainingWrapper):
            def __init__(self) -> None:
                self.seen_batches: list[int] = []

            def train_step(
                self,
                model: Any,
                batch: Optional[Any],
                global_step: int,
                epoch_index: int,
            ) -> TrainingStepOutput:
                self.seen_batches.append(
                    int(torch.as_tensor(batch).reshape(-1)[0].item())
                )
                return TrainingStepOutput(
                    loss=0.0, metrics={}, num_examples=1, global_step=global_step
                )

            def train_epoch(
                self, model: Any, dataloader: Any, epoch_index: int
            ) -> TrainingEpochOutput:
                return TrainingEpochOutput(
                    epoch_index=epoch_index, num_steps=0, num_examples=0, metrics={}
                )

            def evaluate(
                self, model: Any, dataloader: Any, split: str = "validation"
            ) -> EvaluationOutput:
                return EvaluationOutput(
                    split=split, loss=None, validation_reward=None, metrics={}
                )

            def state_dict(self) -> Dict[str, Any]:
                return {"optimizer": {"state": {}, "param_groups": []}}

            def load_state_dict(self, state: Dict[str, Any]) -> None:
                return

        class DummyModel(torch.nn.Module):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__()
                self._dummy = torch.nn.Linear(1, 1)

        def build_dataloaders_stub(
            train_dataset: RTADataset,
            validation_dataset: RTADataset,
            config: TransformerInverseDesignerTrainingConfiguration,
            epoch_index: Optional[int] = None,
        ) -> tuple[DataLoader, DataLoader]:
            train_loader = DataLoader(list(range(3)), batch_size=1, shuffle=False)
            validation_loader = DataLoader([0], batch_size=1, shuffle=False)
            return train_loader, validation_loader

        dataset_path, refractive_indices_dir = get_test_asset_paths()
        logger = create_logger(level="CRITICAL", stream=io.StringIO())

        with (
            tempfile.TemporaryDirectory() as run_dir,
            patch.object(logger, "warning") as warning_mock,
        ):
            checkpoint_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=run_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=5,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=16,
                decoder_num_heads=2,
                num_decoder_blocks=1,
                max_seq_len=11,
                checkpoint_interval_epochs=999.0,
            )
            dummy_model_for_checkpoint = DummyModel()
            checkpoint_payload = {
                "model_state_dict": dummy_model_for_checkpoint.state_dict(),
                "wrapper_state_dict": {"optimizer": {"state": {}, "param_groups": []}},
                "optimizer_state_dict": {"state": {}, "param_groups": []},
                "configuration": checkpoint_config.__dict__,
                "epoch": 0,
                "global_step": 2,
                "steps_per_epoch": 3,
                "shuffle_seed_version": 0,
                "best_validation_reward": None,
            }
            torch.save(
                checkpoint_payload,
                os.path.join(run_dir, CHECKPOINT_FILENAME),
            )

            resume_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=None,
                refractive_indices_dir=None,
                output_path=None,
                resume_checkpoint_dir=run_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=8,
                decoder_num_heads=1,
                num_decoder_blocks=1,
                max_seq_len=2,
                checkpoint_interval_epochs=999.0,
            )

            wrapper = DummyWrapper()
            with (
                patch.object(
                    RTADataset,
                    "compute_normalization_stats",
                    return_value=NormalizationStats(
                        rta_mean=np.zeros(3, dtype=np.float32),
                        rta_std=np.ones(3, dtype=np.float32),
                        thickness_mean=0.0,
                        thickness_std=1.0,
                    ),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_dataloaders",
                    side_effect=build_dataloaders_stub,
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_wrapper",
                    return_value=wrapper,
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "TransformerInverseDesigner",
                    DummyModel,
                ),
                patch.object(
                    train_transformer_inverse_designer.RefractiveIndexInfoCsvParser,
                    "build_refractive_index_map",
                    return_value={},
                ),
            ):
                # when
                _ = train_model(
                    config=resume_config,
                    config_path="in-memory",
                    logger=logger,
                )

            # then
            warning_messages = [
                str(call.args[0]) for call in warning_mock.call_args_list
            ]
            self.assertTrue(
                any(
                    "Legacy checkpoint without deterministic shuffle support detected. Restarting the epoch from the beginning."
                    in m
                    for m in warning_messages
                )
            )
            self.assertEqual(wrapper.seen_batches, [0, 1, 2])

    def test_resume_mid_epoch_raises_when_train_batch_size_changes(self) -> None:
        # given
        import numpy as np

        from multilayerai.dataset.rta_dataset import NormalizationStats
        from multilayerai.scripts import train_transformer_inverse_designer
        from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
            AbstractInverseDesignerTrainingWrapper,
            EvaluationOutput,
            TrainingEpochOutput,
            TrainingStepOutput,
        )

        class DummyWrapper(AbstractInverseDesignerTrainingWrapper):
            def train_step(
                self,
                model: Any,
                batch: Optional[Any],
                global_step: int,
                epoch_index: int,
            ) -> TrainingStepOutput:
                return TrainingStepOutput(
                    loss=0.0, metrics={}, num_examples=1, global_step=global_step
                )

            def train_epoch(
                self, model: Any, dataloader: Any, epoch_index: int
            ) -> TrainingEpochOutput:
                return TrainingEpochOutput(
                    epoch_index=epoch_index, num_steps=0, num_examples=0, metrics={}
                )

            def evaluate(
                self, model: Any, dataloader: Any, split: str = "validation"
            ) -> EvaluationOutput:
                return EvaluationOutput(
                    split=split, loss=None, validation_reward=None, metrics={}
                )

            def state_dict(self) -> Dict[str, Any]:
                return {"optimizer": {"state": {}, "param_groups": []}}

            def load_state_dict(self, state: Dict[str, Any]) -> None:
                return

        class DummyModel(torch.nn.Module):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__()
                self._dummy = torch.nn.Linear(1, 1)

        dataset_path, refractive_indices_dir = get_test_asset_paths()
        logger = create_logger(level="CRITICAL", stream=io.StringIO())

        with tempfile.TemporaryDirectory() as run_dir:
            checkpoint_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=run_dir,
                train_batch_size=2,
                eval_batch_size=1,
                num_epochs=5,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=16,
                decoder_num_heads=2,
                num_decoder_blocks=1,
                max_seq_len=11,
                checkpoint_interval_epochs=1.0,
            )
            dummy_model_for_checkpoint = DummyModel()
            checkpoint_payload = {
                "model_state_dict": dummy_model_for_checkpoint.state_dict(),
                "wrapper_state_dict": {"optimizer": {"state": {}, "param_groups": []}},
                "optimizer_state_dict": {"state": {}, "param_groups": []},
                "configuration": checkpoint_config.__dict__,
                "epoch": 0,
                "global_step": 1,
                "steps_per_epoch": 3,
                "shuffle_seed_version": 1,
                "best_validation_reward": None,
            }
            torch.save(
                checkpoint_payload,
                os.path.join(run_dir, CHECKPOINT_FILENAME),
            )

            resume_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=None,
                refractive_indices_dir=None,
                output_path=None,
                resume_checkpoint_dir=run_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=5,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=8,
                decoder_num_heads=1,
                num_decoder_blocks=1,
                max_seq_len=2,
                checkpoint_interval_epochs=1.0,
            )

            with (
                patch.object(
                    RTADataset,
                    "compute_normalization_stats",
                    return_value=NormalizationStats(
                        rta_mean=np.zeros(3, dtype=np.float32),
                        rta_std=np.ones(3, dtype=np.float32),
                        thickness_mean=0.0,
                        thickness_std=1.0,
                    ),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_wrapper",
                    return_value=DummyWrapper(),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "TransformerInverseDesigner",
                    DummyModel,
                ),
                patch.object(
                    train_transformer_inverse_designer.RefractiveIndexInfoCsvParser,
                    "build_refractive_index_map",
                    return_value={},
                ),
            ):
                # when / then
                with self.assertRaises(ValueError) as context:
                    _ = train_model(
                        config=resume_config,
                        config_path="in-memory",
                        logger=logger,
                    )
                self.assertEqual(
                    str(context.exception),
                    f"Cannot resume mid-epoch with different train_batch_size. checkpoint train_batch_size={checkpoint_config.train_batch_size}, resume train_batch_size={resume_config.train_batch_size}.",
                )

    def test_resume_mid_epoch_raises_when_steps_per_epoch_changes(self) -> None:
        # given
        import numpy as np
        from torch.utils.data import DataLoader

        from multilayerai.dataset.rta_dataset import NormalizationStats
        from multilayerai.scripts import train_transformer_inverse_designer
        from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
            AbstractInverseDesignerTrainingWrapper,
            EvaluationOutput,
            TrainingEpochOutput,
            TrainingStepOutput,
        )

        class DummyWrapper(AbstractInverseDesignerTrainingWrapper):
            def train_step(
                self,
                model: Any,
                batch: Optional[Any],
                global_step: int,
                epoch_index: int,
            ) -> TrainingStepOutput:
                raise AssertionError(
                    "A changed epoch length must be rejected before any optimizer step."
                )

            def train_epoch(
                self, model: Any, dataloader: Any, epoch_index: int
            ) -> TrainingEpochOutput:
                return TrainingEpochOutput(
                    epoch_index=epoch_index, num_steps=0, num_examples=0, metrics={}
                )

            def evaluate(
                self, model: Any, dataloader: Any, split: str = "validation"
            ) -> EvaluationOutput:
                return EvaluationOutput(
                    split=split, loss=None, validation_reward=None, metrics={}
                )

            def state_dict(self) -> Dict[str, Any]:
                return {"optimizer": {"state": {}, "param_groups": []}}

            def load_state_dict(self, state: Dict[str, Any]) -> None:
                return

        class DummyModel(torch.nn.Module):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__()
                self._dummy = torch.nn.Linear(1, 1)

        def build_dataloaders_stub(
            train_dataset: RTADataset,
            validation_dataset: RTADataset,
            config: TransformerInverseDesignerTrainingConfiguration,
            epoch_index: Optional[int] = None,
        ) -> Tuple[DataLoader, DataLoader]:
            train_loader = DataLoader(list(range(4)), batch_size=1, shuffle=False)
            validation_loader = DataLoader([0], batch_size=1, shuffle=False)
            return train_loader, validation_loader

        dataset_path, refractive_indices_dir = get_test_asset_paths()
        logger = create_logger(level="CRITICAL", stream=io.StringIO())

        with tempfile.TemporaryDirectory() as run_dir:
            checkpoint_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=run_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=5,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=16,
                decoder_num_heads=2,
                num_decoder_blocks=1,
                max_seq_len=11,
                checkpoint_interval_epochs=1.0,
            )
            dummy_model_for_checkpoint = DummyModel()
            checkpoint_payload = {
                "model_state_dict": dummy_model_for_checkpoint.state_dict(),
                "wrapper_state_dict": {"optimizer": {"state": {}, "param_groups": []}},
                "optimizer_state_dict": {"state": {}, "param_groups": []},
                "configuration": checkpoint_config.__dict__,
                "epoch": 0,
                "global_step": 2,
                "steps_per_epoch": 5,
                "shuffle_seed_version": 1,
                "best_validation_reward": None,
            }
            torch.save(
                checkpoint_payload,
                os.path.join(run_dir, CHECKPOINT_FILENAME),
            )

            resume_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=None,
                refractive_indices_dir=None,
                output_path=None,
                resume_checkpoint_dir=run_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=5,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=8,
                decoder_num_heads=1,
                num_decoder_blocks=1,
                max_seq_len=2,
                checkpoint_interval_epochs=1.0,
            )

            with (
                patch.object(
                    RTADataset,
                    "compute_normalization_stats",
                    return_value=NormalizationStats(
                        rta_mean=np.zeros(3, dtype=np.float32),
                        rta_std=np.ones(3, dtype=np.float32),
                        thickness_mean=0.0,
                        thickness_std=1.0,
                    ),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_dataloaders",
                    side_effect=build_dataloaders_stub,
                ) as loaders,
                patch.object(
                    train_transformer_inverse_designer,
                    "build_wrapper",
                    return_value=DummyWrapper(),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "TransformerInverseDesigner",
                    DummyModel,
                ),
                patch.object(
                    train_transformer_inverse_designer.RefractiveIndexInfoCsvParser,
                    "build_refractive_index_map",
                    return_value={},
                ),
            ):
                # when / then
                with self.assertRaises(ValueError) as context:
                    _ = train_model(
                        config=resume_config,
                        config_path="in-memory",
                        logger=logger,
                    )
                loaders.assert_called_once()
                self.assertEqual(
                    str(context.exception),
                    "Cannot resume mid-epoch: steps_per_epoch mismatch. checkpoint steps_per_epoch=5, current steps_per_epoch=4. This usually means the dataset length or batch sizing changed.",
                )

    def test_resume_raises_when_checkpoint_wrapper_state_dict_is_not_a_mapping(
        self,
    ) -> None:
        # given
        import numpy as np
        from torch.utils.data import DataLoader

        from multilayerai.dataset.rta_dataset import NormalizationStats
        from multilayerai.scripts import train_transformer_inverse_designer
        from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
            AbstractInverseDesignerTrainingWrapper,
            EvaluationOutput,
            TrainingEpochOutput,
            TrainingStepOutput,
        )

        class DummyWrapper(AbstractInverseDesignerTrainingWrapper):
            def train_step(
                self,
                model: Any,
                batch: Optional[Any],
                global_step: int,
                epoch_index: int,
            ) -> TrainingStepOutput:
                return TrainingStepOutput(
                    loss=0.0, metrics={}, num_examples=1, global_step=global_step
                )

            def train_epoch(
                self, model: Any, dataloader: Any, epoch_index: int
            ) -> TrainingEpochOutput:
                return TrainingEpochOutput(
                    epoch_index=epoch_index, num_steps=0, num_examples=0, metrics={}
                )

            def evaluate(
                self, model: Any, dataloader: Any, split: str = "validation"
            ) -> EvaluationOutput:
                return EvaluationOutput(
                    split=split, loss=None, validation_reward=None, metrics={}
                )

            def state_dict(self) -> Dict[str, Any]:
                return {"optimizer": {}}

            def load_state_dict(self, state: Dict[str, Any]) -> None:
                return

        class DummyModel(torch.nn.Module):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__()
                self._dummy = torch.nn.Linear(1, 1)

        def build_dataloaders_stub(
            train_dataset: RTADataset,
            validation_dataset: RTADataset,
            config: TransformerInverseDesignerTrainingConfiguration,
            epoch_index: Optional[int] = None,
        ) -> tuple[DataLoader, DataLoader]:
            train_loader = DataLoader([0], batch_size=1, shuffle=False)
            validation_loader = DataLoader([0], batch_size=1, shuffle=False)
            return train_loader, validation_loader

        dataset_path, refractive_indices_dir = get_test_asset_paths()
        logger = create_logger(level="CRITICAL", stream=io.StringIO())

        with tempfile.TemporaryDirectory() as run_dir:
            checkpoint_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=run_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=16,
                decoder_num_heads=2,
                num_decoder_blocks=1,
                max_seq_len=11,
                checkpoint_interval_epochs=1.0,
            )
            dummy_model_for_checkpoint = DummyModel()
            checkpoint_payload = {
                "model_state_dict": dummy_model_for_checkpoint.state_dict(),
                "wrapper_state_dict": [],  # invalid
                "optimizer_state_dict": {},
                "configuration": checkpoint_config.__dict__,
                "epoch": 0,
                "global_step": 0,
                "best_validation_reward": None,
            }
            torch.save(
                checkpoint_payload,
                os.path.join(run_dir, CHECKPOINT_FILENAME),
            )

            resume_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=None,
                refractive_indices_dir=None,
                output_path=None,
                resume_checkpoint_dir=run_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=8,
                decoder_num_heads=1,
                num_decoder_blocks=1,
                max_seq_len=2,
                checkpoint_interval_epochs=1.0,
            )

            with (
                patch.object(
                    RTADataset,
                    "compute_normalization_stats",
                    return_value=NormalizationStats(
                        rta_mean=np.zeros(3, dtype=np.float32),
                        rta_std=np.ones(3, dtype=np.float32),
                        thickness_mean=0.0,
                        thickness_std=1.0,
                    ),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_dataloaders",
                    side_effect=build_dataloaders_stub,
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_wrapper",
                    return_value=DummyWrapper(),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "TransformerInverseDesigner",
                    DummyModel,
                ),
                patch.object(
                    train_transformer_inverse_designer.RefractiveIndexInfoCsvParser,
                    "build_refractive_index_map",
                    return_value={},
                ),
            ):
                # when / then
                with self.assertRaises(ValueError) as context:
                    _ = train_model(
                        config=resume_config,
                        config_path="in-memory",
                        logger=logger,
                    )
                self.assertEqual(
                    str(context.exception),
                    "Invalid checkpoint format: wrapper_state_dict is missing or not a mapping.",
                )

    def test_resume_raises_when_checkpoint_optimizer_state_is_missing(
        self,
    ) -> None:
        # given
        import numpy as np
        from torch.utils.data import DataLoader

        from multilayerai.dataset.rta_dataset import NormalizationStats
        from multilayerai.scripts import train_transformer_inverse_designer
        from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
            AbstractInverseDesignerTrainingWrapper,
            EvaluationOutput,
            TrainingEpochOutput,
            TrainingStepOutput,
        )

        class DummyWrapper(AbstractInverseDesignerTrainingWrapper):
            def train_step(
                self,
                model: Any,
                batch: Optional[Any],
                global_step: int,
                epoch_index: int,
            ) -> TrainingStepOutput:
                return TrainingStepOutput(
                    loss=0.0, metrics={}, num_examples=1, global_step=global_step
                )

            def train_epoch(
                self, model: Any, dataloader: Any, epoch_index: int
            ) -> TrainingEpochOutput:
                return TrainingEpochOutput(
                    epoch_index=epoch_index, num_steps=0, num_examples=0, metrics={}
                )

            def evaluate(
                self, model: Any, dataloader: Any, split: str = "validation"
            ) -> EvaluationOutput:
                return EvaluationOutput(
                    split=split, loss=None, validation_reward=None, metrics={}
                )

            def state_dict(self) -> Dict[str, Any]:
                return {"optimizer": {}}

            def load_state_dict(self, state: Dict[str, Any]) -> None:
                return

        class DummyModel(torch.nn.Module):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__()
                self._dummy = torch.nn.Linear(1, 1)

        def build_dataloaders_stub(
            train_dataset: RTADataset,
            validation_dataset: RTADataset,
            config: TransformerInverseDesignerTrainingConfiguration,
        ) -> tuple[DataLoader, DataLoader]:
            train_loader = DataLoader([0], batch_size=1, shuffle=False)
            validation_loader = DataLoader([0], batch_size=1, shuffle=False)
            return train_loader, validation_loader

        dataset_path, refractive_indices_dir = get_test_asset_paths()
        logger = create_logger(level="CRITICAL", stream=io.StringIO())

        with tempfile.TemporaryDirectory() as run_dir:
            checkpoint_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=run_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=16,
                decoder_num_heads=2,
                num_decoder_blocks=1,
                max_seq_len=11,
                checkpoint_interval_epochs=1.0,
            )
            dummy_model_for_checkpoint = DummyModel()
            checkpoint_payload = {
                "model_state_dict": dummy_model_for_checkpoint.state_dict(),
                "wrapper_state_dict": {},  # missing optimizer
                "optimizer_state_dict": {},
                "configuration": checkpoint_config.__dict__,
                "epoch": 0,
                "global_step": 0,
                "best_validation_reward": None,
            }
            torch.save(
                checkpoint_payload,
                os.path.join(run_dir, CHECKPOINT_FILENAME),
            )

            resume_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=None,
                refractive_indices_dir=None,
                output_path=None,
                resume_checkpoint_dir=run_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=8,
                decoder_num_heads=1,
                num_decoder_blocks=1,
                max_seq_len=2,
                checkpoint_interval_epochs=1.0,
            )

            with (
                patch.object(
                    RTADataset,
                    "compute_normalization_stats",
                    return_value=NormalizationStats(
                        rta_mean=np.zeros(3, dtype=np.float32),
                        rta_std=np.ones(3, dtype=np.float32),
                        thickness_mean=0.0,
                        thickness_std=1.0,
                    ),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_dataloaders",
                    side_effect=build_dataloaders_stub,
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_wrapper",
                    return_value=DummyWrapper(),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "TransformerInverseDesigner",
                    DummyModel,
                ),
                patch.object(
                    train_transformer_inverse_designer.RefractiveIndexInfoCsvParser,
                    "build_refractive_index_map",
                    return_value={},
                ),
            ):
                # when / then
                with self.assertRaises(ValueError) as context:
                    _ = train_model(
                        config=resume_config,
                        config_path="in-memory",
                        logger=logger,
                    )
                self.assertEqual(
                    str(context.exception),
                    "Cannot resume training: checkpoint is missing saved optimizer state.",
                )

    def test_resume_raises_when_checkpoint_model_state_dict_is_not_a_mapping(
        self,
    ) -> None:
        # given
        class DummyModel(torch.nn.Module):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__()
                self._dummy = torch.nn.Linear(1, 1)

        dataset_path, refractive_indices_dir = get_test_asset_paths()
        logger = create_logger(level="CRITICAL", stream=io.StringIO())

        with tempfile.TemporaryDirectory() as run_dir:
            checkpoint_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=run_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=16,
                decoder_num_heads=2,
                num_decoder_blocks=1,
                max_seq_len=11,
                checkpoint_interval_epochs=1.0,
            )
            torch.save(
                {
                    "model_state_dict": [],
                    "configuration": checkpoint_config.__dict__,
                    "epoch": 0,
                    "global_step": 0,
                },
                os.path.join(run_dir, CHECKPOINT_FILENAME),
            )
            resume_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=None,
                refractive_indices_dir=None,
                output_path=None,
                resume_checkpoint_dir=run_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=8,
                decoder_num_heads=1,
                num_decoder_blocks=1,
                max_seq_len=2,
                checkpoint_interval_epochs=1.0,
            )

            with (
                patch.object(
                    RTADataset,
                    "compute_normalization_stats",
                    return_value=NormalizationStats(
                        rta_mean=np.zeros(3, dtype=np.float32),
                        rta_std=np.ones(3, dtype=np.float32),
                        thickness_mean=0.0,
                        thickness_std=1.0,
                    ),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "TransformerInverseDesigner",
                    DummyModel,
                ),
                patch.object(
                    train_transformer_inverse_designer.RefractiveIndexInfoCsvParser,
                    "build_refractive_index_map",
                    return_value={},
                ),
            ):
                # when / then
                with self.assertRaises(ValueError) as context:
                    _ = train_model(
                        config=resume_config,
                        config_path="in-memory",
                        logger=logger,
                    )
                self.assertEqual(
                    str(context.exception),
                    "Invalid checkpoint format: model_state_dict is missing or not a mapping.",
                )

    def test_load_checkpoint_dir_mode_raises_early_when_dataset_is_too_deep(
        self,
    ) -> None:
        # given
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        logger = create_logger(level="CRITICAL", stream=io.StringIO())

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_dir = os.path.join(temp_dir, "checkpoint-source")
            os.makedirs(checkpoint_dir, exist_ok=True)
            checkpoint_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=checkpoint_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=16,
                decoder_num_heads=2,
                num_decoder_blocks=1,
                max_seq_len=8,
                t_min_um=0.01,
                t_max_um=0.5,
                checkpoint_interval_epochs=1.0,
            )
            torch.save(
                {
                    "model_state_dict": {
                        "rta_mean": torch.zeros(3, dtype=torch.float32),
                        "rta_std": torch.ones(3, dtype=torch.float32),
                        "thickness_mean": torch.tensor(0.0, dtype=torch.float32),
                        "thickness_std": torch.tensor(1.0, dtype=torch.float32),
                    },
                    "configuration": checkpoint_config.__dict__,
                    "epoch": 0,
                    "global_step": 0,
                },
                os.path.join(checkpoint_dir, CHECKPOINT_FILENAME),
            )
            runtime_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=temp_dir,
                load_checkpoint_dir=checkpoint_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=4,
                decoder_ff_hidden_dim=8,
                decoder_num_heads=1,
                num_decoder_blocks=1,
                max_seq_len=8,
                t_min_um=0.01,
                t_max_um=0.5,
                checkpoint_interval_epochs=1.0,
            )

            with patch.object(
                RTADataset,
                "max_layers",
                new_callable=PropertyMock,
                return_value=20,
            ):
                # when / then
                with self.assertRaises(ValueError) as context:
                    _ = train_model(
                        config=runtime_config, config_path="in-memory", logger=logger
                    )
            self.assertIn("max_seq_len", str(context.exception))
            self.assertIn("max_layers", str(context.exception))

    def test_resume_mode_raises_early_when_dataset_is_too_deep(self) -> None:
        # given
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        logger = create_logger(level="CRITICAL", stream=io.StringIO())

        with tempfile.TemporaryDirectory() as checkpoint_dir:
            checkpoint_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=checkpoint_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=3,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=16,
                decoder_num_heads=2,
                num_decoder_blocks=1,
                max_seq_len=8,
                t_min_um=0.01,
                t_max_um=0.5,
                checkpoint_interval_epochs=1.0,
            )
            torch.save(
                {
                    "model_state_dict": {},
                    "configuration": checkpoint_config.__dict__,
                    "epoch": 0,
                    "global_step": 0,
                },
                os.path.join(checkpoint_dir, CHECKPOINT_FILENAME),
            )
            resume_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=None,
                refractive_indices_dir=None,
                output_path=None,
                resume_checkpoint_dir=checkpoint_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=4,
                decoder_ff_hidden_dim=8,
                decoder_num_heads=1,
                num_decoder_blocks=1,
                max_seq_len=8,
                t_min_um=0.01,
                t_max_um=0.5,
                checkpoint_interval_epochs=1.0,
            )

            with patch.object(
                RTADataset,
                "max_layers",
                new_callable=PropertyMock,
                return_value=20,
            ):
                # when / then
                with self.assertRaises(ValueError) as context:
                    _ = train_model(
                        config=resume_config,
                        config_path="in-memory",
                        logger=logger,
                    )
            self.assertIn("max_seq_len", str(context.exception))
            self.assertIn("max_layers", str(context.exception))

    def test_load_checkpoint_dir_mode_normalizes_dataparallel_model_state_dict(
        self,
    ) -> None:
        # given
        class DummyWrapper:
            def train_step(
                self,
                model: Any,
                batch: Any,
                global_step: int,
                epoch_index: int,
            ) -> TrainingStepOutput:
                return TrainingStepOutput(
                    loss=0.0, metrics={}, num_examples=1, global_step=global_step
                )

            def evaluate(
                self, model: Any, dataloader: Any, split: str = "validation"
            ) -> EvaluationOutput:
                return EvaluationOutput(
                    split=split, loss=0.0, validation_reward=0.0, metrics={}
                )

            def state_dict(self) -> Dict[str, Any]:
                return {"optimizer": {"state": {}, "param_groups": []}}

            def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
                return

        class DummyModel(torch.nn.Module):
            loaded_state_dict: Optional[Dict[str, Any]] = None

            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__()
                self._param = torch.nn.Parameter(torch.zeros(1))

            def load_state_dict(
                self, state_dict: Mapping[str, Any], strict: bool = True
            ) -> None:
                DummyModel.loaded_state_dict = dict(state_dict)

        def build_dataloaders_stub(
            train_dataset: RTADataset,
            validation_dataset: RTADataset,
            config: TransformerInverseDesignerTrainingConfiguration,
            epoch_index: Optional[int] = None,
        ) -> tuple[DataLoader, DataLoader]:
            return (
                DataLoader([0], batch_size=1, shuffle=False),
                DataLoader([0], batch_size=1, shuffle=False),
            )

        dataset_path, refractive_indices_dir = get_test_asset_paths()
        logger = create_logger(level="CRITICAL", stream=io.StringIO())

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_dir = os.path.join(temp_dir, "checkpoint-source")
            os.makedirs(checkpoint_dir, exist_ok=True)
            checkpoint_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=checkpoint_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=16,
                decoder_num_heads=2,
                num_decoder_blocks=1,
                max_seq_len=11,
                t_min_um=0.01,
                t_max_um=0.5,
                checkpoint_interval_epochs=1.0,
            )
            torch.save(
                {
                    "model_state_dict": {
                        "module.rta_mean": torch.zeros(3, dtype=torch.float32),
                        "module.rta_std": torch.ones(3, dtype=torch.float32),
                        "module.thickness_mean": torch.tensor(0.0, dtype=torch.float32),
                        "module.thickness_std": torch.tensor(1.0, dtype=torch.float32),
                        "module.dummy_weight": torch.tensor([3.0], dtype=torch.float32),
                    },
                    "configuration": checkpoint_config.__dict__,
                    "epoch": 0,
                    "global_step": 0,
                },
                os.path.join(checkpoint_dir, CHECKPOINT_FILENAME),
            )
            runtime_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=temp_dir,
                load_checkpoint_dir=checkpoint_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=4,
                decoder_ff_hidden_dim=8,
                decoder_num_heads=1,
                num_decoder_blocks=1,
                max_seq_len=11,
                t_min_um=0.01,
                t_max_um=0.5,
                checkpoint_interval_epochs=1.0,
            )

            with (
                patch.object(
                    RTADataset,
                    "compute_normalization_stats",
                    side_effect=AssertionError(
                        "load_checkpoint_dir mode should not recompute normalization stats"
                    ),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_dataloaders",
                    side_effect=build_dataloaders_stub,
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_wrapper",
                    return_value=DummyWrapper(),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "TransformerInverseDesigner",
                    DummyModel,
                ),
                patch.object(
                    train_transformer_inverse_designer.RefractiveIndexInfoCsvParser,
                    "build_refractive_index_map",
                    return_value={},
                ),
            ):
                # when
                run_dir = train_model(
                    config=runtime_config, config_path="in-memory", logger=logger
                )

            # then
            self.assertTrue(os.path.isdir(run_dir))
            self.assertIsNotNone(DummyModel.loaded_state_dict)
            loaded_keys = set(DummyModel.loaded_state_dict.keys())  # type: ignore[union-attr]
            self.assertIn("rta_mean", loaded_keys)
            self.assertIn("rta_std", loaded_keys)
            self.assertIn("thickness_mean", loaded_keys)
            self.assertIn("thickness_std", loaded_keys)
            self.assertIn("dummy_weight", loaded_keys)
            self.assertNotIn("module.dummy_weight", loaded_keys)
            self.assertFalse(any(key.startswith("module.") for key in loaded_keys))

    def test_load_checkpoint_dir_mode_uses_expected_config_precedence(self) -> None:
        # given
        from torch.utils.data import DataLoader

        from multilayerai.scripts import train_transformer_inverse_designer
        from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
            EvaluationOutput,
        )

        class DummyWrapper:
            def __init__(self) -> None:
                self.loaded_state_dict_calls = 0

            def train_step(
                self,
                model: Any,
                batch: Any,
                global_step: int,
                epoch_index: int,
            ) -> TrainingStepOutput:
                return TrainingStepOutput(
                    loss=0.0, metrics={}, num_examples=1, global_step=global_step
                )

            def evaluate(
                self, model: Any, dataloader: Any, split: str = "validation"
            ) -> EvaluationOutput:
                return EvaluationOutput(
                    split=split, loss=0.0, validation_reward=0.0, metrics={}
                )

            def state_dict(self) -> Dict[str, Any]:
                return {"optimizer": {"state": {}, "param_groups": []}}

            def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
                self.loaded_state_dict_calls += 1

        class DummyModel(torch.nn.Module):
            init_kwargs: Dict[str, Any] = {}
            loaded_state_dict: Optional[Dict[str, Any]] = None

            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__()
                self._param = torch.nn.Parameter(torch.zeros(1))
                DummyModel.init_kwargs = dict(kwargs)

            def load_state_dict(
                self, state_dict: Mapping[str, Any], strict: bool = True
            ) -> None:
                DummyModel.loaded_state_dict = dict(state_dict)

        def build_dataloaders_stub(
            train_dataset: RTADataset,
            validation_dataset: RTADataset,
            config: TransformerInverseDesignerTrainingConfiguration,
            epoch_index: Optional[int] = None,
        ) -> tuple[DataLoader, DataLoader]:
            return (
                DataLoader([0], batch_size=1, shuffle=False),
                DataLoader([0], batch_size=1, shuffle=False),
            )

        captured_wrapper_config: Dict[str, Any] = {}

        def build_wrapper_stub(
            config: TransformerInverseDesignerTrainingConfiguration,
            model: Any,
            train_dataset: RTADataset,
            refractive_indices_by_alias: Dict[str, Any],
        ) -> DummyWrapper:
            captured_wrapper_config["config"] = config
            return DummyWrapper()

        dataset_path, refractive_indices_dir = get_test_asset_paths()
        logger = create_logger(level="CRITICAL", stream=io.StringIO())

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_dir = os.path.join(temp_dir, "checkpoint-source")
            os.makedirs(checkpoint_dir, exist_ok=True)
            checkpoint_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=checkpoint_dir,
                train_batch_size=2,
                eval_batch_size=2,
                num_epochs=2,
                num_workers=0,
                embedding_size=64,
                decoder_ff_hidden_dim=128,
                decoder_num_heads=8,
                num_decoder_blocks=2,
                max_seq_len=64,
                activation="relu",
                use_layer_norm=True,
                transformer_norm_style="post",
                is_fan=False,
                fan_p_ratio=None,
                num_encoder_blocks=1,
                encoder_num_heads=8,
                encoder_ff_hidden_dim=256,
                training_method="sft",
                t_min_um=0.01,
                t_max_um=0.5,
                checkpoint_interval_epochs=1.0,
            )
            checkpoint_payload = {
                "model_state_dict": {
                    "rta_mean": torch.tensor([11.0, 12.0, 13.0], dtype=torch.float32),
                    "rta_std": torch.tensor([2.0, 3.0, 4.0], dtype=torch.float32),
                    "thickness_mean": torch.tensor(5.0, dtype=torch.float32),
                    "thickness_std": torch.tensor(6.0, dtype=torch.float32),
                    "dummy": torch.tensor([1.0], dtype=torch.float32),
                },
                "wrapper_state_dict": {"optimizer": {"state": {}, "param_groups": []}},
                "optimizer_state_dict": {"state": {}, "param_groups": []},
                "configuration": checkpoint_config.__dict__,
                "epoch": 9,
                "global_step": 77,
                "steps_per_epoch": 11,
                "best_validation_reward": 0.5,
            }
            torch.save(
                checkpoint_payload,
                os.path.join(checkpoint_dir, CHECKPOINT_FILENAME),
            )

            runtime_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=temp_dir,
                load_checkpoint_dir=checkpoint_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=16,
                decoder_num_heads=2,
                num_decoder_blocks=1,
                max_seq_len=64,
                activation="relu",
                use_layer_norm=False,
                transformer_norm_style="pre",
                is_fan=False,
                fan_p_ratio=None,
                num_encoder_blocks=0,
                encoder_num_heads=None,
                encoder_ff_hidden_dim=None,
                training_method="ppo",
                learning_rate=7e-4,
                weight_decay=0.2,
                max_grad_norm=0.7,
                invalid_penalty=-0.2,
                unfinished_penalty=-0.3,
                ppo_clip_eps=0.31,
                ppo_gamma=0.83,
                ppo_lambda=0.72,
                ppo_epochs_per_iter=5,
                ppo_entropy_coef=0.09,
                ppo_value_coef=0.11,
                ppo_target_kl=0.02,
                t_min_um=0.01,
                t_max_um=0.5,
                checkpoint_interval_epochs=1.0,
            )

            with (
                patch.object(
                    RTADataset,
                    "compute_normalization_stats",
                    side_effect=AssertionError(
                        "load_checkpoint_dir mode should not recompute normalization stats"
                    ),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_dataloaders",
                    side_effect=build_dataloaders_stub,
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_wrapper",
                    side_effect=build_wrapper_stub,
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "TransformerInverseDesigner",
                    DummyModel,
                ),
                patch.object(
                    train_transformer_inverse_designer.RefractiveIndexInfoCsvParser,
                    "build_refractive_index_map",
                    return_value={},
                ),
            ):
                # when
                run_dir = train_model(
                    config=runtime_config, config_path="in-memory", logger=logger
                )

            # then
            self.assertTrue(os.path.isdir(run_dir))
            self.assertEqual(
                DummyModel.init_kwargs["embedding_size"],
                checkpoint_config.embedding_size,
            )
            self.assertEqual(
                DummyModel.init_kwargs["decoder_ff_hidden_dim"],
                checkpoint_config.decoder_ff_hidden_dim,
            )
            self.assertEqual(
                DummyModel.init_kwargs["decoder_num_heads"],
                checkpoint_config.decoder_num_heads,
            )
            self.assertEqual(
                DummyModel.init_kwargs["num_decoder_blocks"],
                checkpoint_config.num_decoder_blocks,
            )
            self.assertEqual(
                DummyModel.init_kwargs["num_encoder_blocks"],
                checkpoint_config.num_encoder_blocks,
            )
            self.assertEqual(
                DummyModel.init_kwargs["encoder_num_heads"],
                checkpoint_config.encoder_num_heads,
            )
            self.assertEqual(
                DummyModel.init_kwargs["encoder_ff_hidden_dim"],
                checkpoint_config.encoder_ff_hidden_dim,
            )
            self.assertEqual(
                DummyModel.init_kwargs["max_seq_len"], checkpoint_config.max_seq_len
            )
            self.assertTrue(
                torch.allclose(
                    torch.as_tensor(DummyModel.init_kwargs["rta_mean"]),
                    torch.tensor([11.0, 12.0, 13.0], dtype=torch.float32),
                )
            )
            self.assertTrue(
                torch.allclose(
                    torch.as_tensor(DummyModel.init_kwargs["rta_std"]),
                    torch.tensor([2.0, 3.0, 4.0], dtype=torch.float32),
                )
            )
            self.assertAlmostEqual(float(DummyModel.init_kwargs["thickness_mean"]), 5.0)
            self.assertAlmostEqual(float(DummyModel.init_kwargs["thickness_std"]), 6.0)

            wrapper_config = captured_wrapper_config["config"]
            self.assertEqual(
                wrapper_config.training_method, runtime_config.training_method
            )
            self.assertAlmostEqual(
                wrapper_config.ppo_clip_eps, runtime_config.ppo_clip_eps
            )
            self.assertAlmostEqual(
                wrapper_config.learning_rate, runtime_config.learning_rate
            )
            self.assertAlmostEqual(
                wrapper_config.weight_decay, runtime_config.weight_decay
            )
            self.assertAlmostEqual(
                wrapper_config.max_grad_norm, runtime_config.max_grad_norm
            )

            with open(os.path.join(run_dir, "configuration.json"), "r") as file:
                merged_config_payload = json.load(file)
            self.assertEqual(
                merged_config_payload["embedding_size"],
                checkpoint_config.embedding_size,
            )
            self.assertEqual(
                merged_config_payload["training_method"], runtime_config.training_method
            )
            self.assertEqual(
                merged_config_payload["learning_rate"], runtime_config.learning_rate
            )
            self.assertEqual(
                merged_config_payload["max_seq_len"], checkpoint_config.max_seq_len
            )
            self.assertFalse(
                os.path.exists(os.path.join(run_dir, "resume_overrides.json"))
            )
            self.assertTrue(
                os.path.exists(os.path.join(run_dir, "load_checkpoint_overrides.json"))
            )
            self.assertTrue(
                os.path.exists(os.path.join(run_dir, "load_checkpoint_source.json"))
            )
            with open(
                os.path.join(run_dir, "load_checkpoint_overrides.json"), "r"
            ) as file:
                load_overrides_payload = json.load(file)
            self.assertNotIn("max_seq_len", load_overrides_payload)

    def test_load_checkpoint_dir_mode_raises_on_shared_parameter_mismatch(
        self,
    ) -> None:
        # given
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        logger = create_logger(level="CRITICAL", stream=io.StringIO())

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_dir = os.path.join(temp_dir, "checkpoint-source")
            os.makedirs(checkpoint_dir, exist_ok=True)
            checkpoint_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=checkpoint_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=16,
                decoder_num_heads=2,
                num_decoder_blocks=1,
                max_seq_len=8,
                t_min_um=0.01,
                t_max_um=0.5,
                checkpoint_interval_epochs=1.0,
            )
            torch.save(
                {
                    "model_state_dict": {
                        "rta_mean": torch.zeros(3, dtype=torch.float32),
                        "rta_std": torch.ones(3, dtype=torch.float32),
                        "thickness_mean": torch.tensor(0.0, dtype=torch.float32),
                        "thickness_std": torch.tensor(1.0, dtype=torch.float32),
                    },
                    "configuration": checkpoint_config.__dict__,
                    "epoch": 0,
                    "global_step": 0,
                },
                os.path.join(checkpoint_dir, CHECKPOINT_FILENAME),
            )

            runtime_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=temp_dir,
                load_checkpoint_dir=checkpoint_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=4,
                decoder_ff_hidden_dim=8,
                decoder_num_heads=1,
                num_decoder_blocks=1,
                max_seq_len=8,
                t_min_um=0.02,
                t_max_um=0.5,
                checkpoint_interval_epochs=1.0,
            )

            # when / then
            with self.assertRaises(ValueError) as context:
                _ = train_model(
                    config=runtime_config, config_path="in-memory", logger=logger
                )
            self.assertIn("t_min_um", str(context.exception))

    def test_load_checkpoint_dir_rejects_state_dict_t_min_um_mismatch(self) -> None:
        # given
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        logger = create_logger(level="CRITICAL", stream=io.StringIO())

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_dir = os.path.join(temp_dir, "checkpoint-source")
            os.makedirs(checkpoint_dir, exist_ok=True)
            checkpoint_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=checkpoint_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=16,
                decoder_num_heads=2,
                num_decoder_blocks=1,
                max_seq_len=11,
                t_min_um=0.01,
                t_max_um=0.5,
                checkpoint_interval_epochs=1.0,
            )
            torch.save(
                {
                    "model_state_dict": {
                        "t_min_um": torch.tensor(0.02, dtype=torch.float32),
                        "rta_mean": torch.zeros(3, dtype=torch.float32),
                        "rta_std": torch.ones(3, dtype=torch.float32),
                        "thickness_mean": torch.tensor(0.0, dtype=torch.float32),
                        "thickness_std": torch.tensor(1.0, dtype=torch.float32),
                    },
                    "configuration": checkpoint_config.__dict__,
                    "epoch": 0,
                    "global_step": 0,
                },
                os.path.join(checkpoint_dir, CHECKPOINT_FILENAME),
            )
            runtime_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=temp_dir,
                load_checkpoint_dir=checkpoint_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=4,
                decoder_ff_hidden_dim=8,
                decoder_num_heads=1,
                num_decoder_blocks=1,
                max_seq_len=11,
                t_min_um=0.01,
                t_max_um=0.5,
                checkpoint_interval_epochs=1.0,
            )

            # when / then
            with self.assertRaises(ValueError) as context:
                _ = train_model(
                    config=runtime_config, config_path="in-memory", logger=logger
                )
            self.assertIn("checkpoint_state_dict", str(context.exception))

    def test_load_checkpoint_dir_mode_raises_on_max_seq_len_mismatch(self) -> None:
        # given
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        logger = create_logger(level="CRITICAL", stream=io.StringIO())

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_dir = os.path.join(temp_dir, "checkpoint-source")
            os.makedirs(checkpoint_dir, exist_ok=True)
            checkpoint_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=checkpoint_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=16,
                decoder_num_heads=2,
                num_decoder_blocks=1,
                max_seq_len=8,
                t_min_um=0.01,
                t_max_um=0.5,
                checkpoint_interval_epochs=1.0,
            )
            torch.save(
                {
                    "model_state_dict": {
                        "rta_mean": torch.zeros(3, dtype=torch.float32),
                        "rta_std": torch.ones(3, dtype=torch.float32),
                        "thickness_mean": torch.tensor(0.0, dtype=torch.float32),
                        "thickness_std": torch.tensor(1.0, dtype=torch.float32),
                    },
                    "configuration": checkpoint_config.__dict__,
                    "epoch": 0,
                    "global_step": 0,
                },
                os.path.join(checkpoint_dir, CHECKPOINT_FILENAME),
            )
            runtime_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=temp_dir,
                load_checkpoint_dir=checkpoint_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=4,
                decoder_ff_hidden_dim=8,
                decoder_num_heads=1,
                num_decoder_blocks=1,
                max_seq_len=9,
                t_min_um=0.01,
                t_max_um=0.5,
                checkpoint_interval_epochs=1.0,
            )

            # when / then
            with self.assertRaises(ValueError) as context:
                _ = train_model(
                    config=runtime_config, config_path="in-memory", logger=logger
                )
            self.assertIn("max_seq_len", str(context.exception))

    def test_load_checkpoint_dir_mode_raises_when_normalization_stats_are_missing(
        self,
    ) -> None:
        # given
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        logger = create_logger(level="CRITICAL", stream=io.StringIO())

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_dir = os.path.join(temp_dir, "checkpoint-source")
            os.makedirs(checkpoint_dir, exist_ok=True)
            checkpoint_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=checkpoint_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=16,
                decoder_num_heads=2,
                num_decoder_blocks=1,
                max_seq_len=11,
                t_min_um=0.01,
                t_max_um=0.5,
                checkpoint_interval_epochs=1.0,
            )
            torch.save(
                {
                    "model_state_dict": {"dummy": torch.tensor([1.0])},
                    "configuration": checkpoint_config.__dict__,
                    "epoch": 0,
                    "global_step": 0,
                },
                os.path.join(checkpoint_dir, CHECKPOINT_FILENAME),
            )

            runtime_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=temp_dir,
                load_checkpoint_dir=checkpoint_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=4,
                decoder_ff_hidden_dim=8,
                decoder_num_heads=1,
                num_decoder_blocks=1,
                max_seq_len=11,
                t_min_um=0.01,
                t_max_um=0.5,
                checkpoint_interval_epochs=1.0,
            )

            # when / then
            with self.assertRaises(ValueError) as context:
                _ = train_model(
                    config=runtime_config, config_path="in-memory", logger=logger
                )
            self.assertIn("normalization stats", str(context.exception))

    def test_load_checkpoint_dir_mode_raises_when_configuration_is_missing(
        self,
    ) -> None:
        # given
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        logger = create_logger(level="CRITICAL", stream=io.StringIO())

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_dir = os.path.join(temp_dir, "checkpoint-source")
            os.makedirs(checkpoint_dir, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": {
                        "rta_mean": torch.zeros(3, dtype=torch.float32),
                        "rta_std": torch.ones(3, dtype=torch.float32),
                        "thickness_mean": torch.tensor(0.0, dtype=torch.float32),
                        "thickness_std": torch.tensor(1.0, dtype=torch.float32),
                    },
                    "epoch": 0,
                    "global_step": 0,
                },
                os.path.join(checkpoint_dir, CHECKPOINT_FILENAME),
            )
            runtime_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=temp_dir,
                load_checkpoint_dir=checkpoint_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=4,
                decoder_ff_hidden_dim=8,
                decoder_num_heads=1,
                num_decoder_blocks=1,
                max_seq_len=8,
                t_min_um=0.01,
                t_max_um=0.5,
                checkpoint_interval_epochs=1.0,
            )

            # when / then
            with self.assertRaises(ValueError) as context:
                _ = train_model(
                    config=runtime_config, config_path="in-memory", logger=logger
                )
            self.assertIn("configuration", str(context.exception))

    def test_load_checkpoint_dir_mode_does_not_restore_resume_state(self) -> None:
        # given
        from torch.utils.data import DataLoader

        from multilayerai.scripts import train_transformer_inverse_designer
        from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
            EvaluationOutput,
        )

        class DummyWrapper:
            def __init__(self) -> None:
                self.loaded_state_dict_calls = 0
                self.observed_global_steps: list[int] = []
                self.observed_epoch_indices: list[int] = []

            def train_step(
                self,
                model: Any,
                batch: Any,
                global_step: int,
                epoch_index: int,
            ) -> TrainingStepOutput:
                self.observed_global_steps.append(int(global_step))
                self.observed_epoch_indices.append(int(epoch_index))
                return TrainingStepOutput(
                    loss=0.0, metrics={}, num_examples=1, global_step=global_step
                )

            def evaluate(
                self, model: Any, dataloader: Any, split: str = "validation"
            ) -> EvaluationOutput:
                return EvaluationOutput(
                    split=split, loss=0.0, validation_reward=0.0, metrics={}
                )

            def state_dict(self) -> Dict[str, Any]:
                return {"optimizer": {"state": {}, "param_groups": []}}

            def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
                self.loaded_state_dict_calls += 1

        class DummyModel(torch.nn.Module):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__()
                self._param = torch.nn.Parameter(torch.zeros(1))

            def load_state_dict(
                self, state_dict: Mapping[str, Any], strict: bool = True
            ) -> None:
                return

        def build_dataloaders_stub(
            train_dataset: RTADataset,
            validation_dataset: RTADataset,
            config: TransformerInverseDesignerTrainingConfiguration,
            epoch_index: Optional[int] = None,
        ) -> tuple[DataLoader, DataLoader]:
            return (
                DataLoader([0], batch_size=1, shuffle=False),
                DataLoader([0], batch_size=1, shuffle=False),
            )

        wrapper = DummyWrapper()
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        logger = create_logger(level="CRITICAL", stream=io.StringIO())

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_dir = os.path.join(temp_dir, "checkpoint-source")
            os.makedirs(checkpoint_dir, exist_ok=True)
            checkpoint_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=checkpoint_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=5,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=16,
                decoder_num_heads=2,
                num_decoder_blocks=1,
                max_seq_len=11,
                t_min_um=0.01,
                t_max_um=0.5,
                checkpoint_interval_epochs=1.0,
            )
            checkpoint_payload = {
                "model_state_dict": {
                    "rta_mean": torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32),
                    "rta_std": torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32),
                    "thickness_mean": torch.tensor(0.4, dtype=torch.float32),
                    "thickness_std": torch.tensor(0.2, dtype=torch.float32),
                },
                "wrapper_state_dict": {"optimizer": {"state": {}, "param_groups": []}},
                "optimizer_state_dict": {"state": {}, "param_groups": []},
                "configuration": checkpoint_config.__dict__,
                "epoch": 17,
                "global_step": 123,
                "steps_per_epoch": 10,
                "rng_state": {"invalid": "state"},
                "best_validation_reward": 10.0,
            }
            torch.save(
                checkpoint_payload,
                os.path.join(checkpoint_dir, CHECKPOINT_FILENAME),
            )

            runtime_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=temp_dir,
                load_checkpoint_dir=checkpoint_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=4,
                decoder_ff_hidden_dim=8,
                decoder_num_heads=1,
                num_decoder_blocks=1,
                max_seq_len=11,
                training_method="sft",
                t_min_um=0.01,
                t_max_um=0.5,
                checkpoint_interval_epochs=1.0,
            )

            with (
                patch.object(
                    RTADataset,
                    "compute_normalization_stats",
                    side_effect=AssertionError(
                        "load_checkpoint_dir mode should not recompute normalization stats"
                    ),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_dataloaders",
                    side_effect=build_dataloaders_stub,
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_wrapper",
                    return_value=wrapper,
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "TransformerInverseDesigner",
                    DummyModel,
                ),
                patch.object(
                    train_transformer_inverse_designer.RefractiveIndexInfoCsvParser,
                    "build_refractive_index_map",
                    return_value={},
                ),
            ):
                # when
                run_dir = train_model(
                    config=runtime_config, config_path="in-memory", logger=logger
                )

            # then
            self.assertTrue(os.path.isdir(run_dir))
            self.assertNotEqual(run_dir, checkpoint_dir)
            self.assertEqual(wrapper.loaded_state_dict_calls, 0)
            self.assertGreaterEqual(len(wrapper.observed_global_steps), 1)
            self.assertGreaterEqual(len(wrapper.observed_epoch_indices), 1)
            self.assertEqual(wrapper.observed_global_steps[0], 0)
            self.assertEqual(wrapper.observed_epoch_indices[0], 0)
            self.assertFalse(
                os.path.exists(os.path.join(run_dir, "resume_overrides.json"))
            )
            self.assertTrue(
                os.path.exists(os.path.join(run_dir, "load_checkpoint_overrides.json"))
            )
            self.assertTrue(
                os.path.exists(os.path.join(run_dir, "load_checkpoint_source.json"))
            )

    def test_load_checkpoint_dir_does_not_restore_rng_state(self) -> None:
        # given
        from torch.utils.data import DataLoader

        from multilayerai.scripts import train_transformer_inverse_designer
        from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
            EvaluationOutput,
        )

        class DummyWrapper:
            def __init__(self) -> None:
                self.first_random_value: Optional[float] = None

            def train_step(
                self,
                model: Any,
                batch: Any,
                global_step: int,
                epoch_index: int,
            ) -> TrainingStepOutput:
                if self.first_random_value is None:
                    self.first_random_value = float(torch.rand(1).item())
                return TrainingStepOutput(
                    loss=0.0, metrics={}, num_examples=1, global_step=global_step
                )

            def evaluate(
                self, model: Any, dataloader: Any, split: str = "validation"
            ) -> EvaluationOutput:
                return EvaluationOutput(
                    split=split, loss=0.0, validation_reward=0.0, metrics={}
                )

            def state_dict(self) -> Dict[str, Any]:
                return {"optimizer": {"state": {}, "param_groups": []}}

            def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
                return

        class DummyModel(torch.nn.Module):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__()
                self._param = torch.nn.Parameter(torch.zeros(1))

            def load_state_dict(
                self, state_dict: Mapping[str, Any], strict: bool = True
            ) -> None:
                return

        def build_dataloaders_stub(
            train_dataset: RTADataset,
            validation_dataset: RTADataset,
            config: TransformerInverseDesignerTrainingConfiguration,
            epoch_index: Optional[int] = None,
        ) -> tuple[DataLoader, DataLoader]:
            return (
                DataLoader([0], batch_size=1, shuffle=False),
                DataLoader([0], batch_size=1, shuffle=False),
            )

        checkpoint_seed = 123
        runtime_seed = 777
        checkpoint_generator = torch.Generator()
        checkpoint_generator.manual_seed(checkpoint_seed)
        checkpoint_rng_state = checkpoint_generator.get_state()
        checkpoint_seed_first_random_value = float(
            torch.rand((1,), generator=checkpoint_generator).item()
        )

        wrapper = DummyWrapper()
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        logger = create_logger(level="CRITICAL", stream=io.StringIO())

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_dir = os.path.join(temp_dir, "checkpoint-source")
            os.makedirs(checkpoint_dir, exist_ok=True)
            checkpoint_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=checkpoint_dir,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=8,
                decoder_ff_hidden_dim=16,
                decoder_num_heads=2,
                num_decoder_blocks=1,
                max_seq_len=11,
                t_min_um=0.01,
                t_max_um=0.5,
                checkpoint_interval_epochs=1.0,
            )
            torch.save(
                {
                    "model_state_dict": {
                        "rta_mean": torch.zeros(3, dtype=torch.float32),
                        "rta_std": torch.ones(3, dtype=torch.float32),
                        "thickness_mean": torch.tensor(0.0, dtype=torch.float32),
                        "thickness_std": torch.tensor(1.0, dtype=torch.float32),
                    },
                    "configuration": checkpoint_config.__dict__,
                    "epoch": 0,
                    "global_step": 0,
                    "rng_state": {
                        "python": None,
                        "numpy": None,
                        "torch_cpu": checkpoint_rng_state,
                    },
                },
                os.path.join(checkpoint_dir, CHECKPOINT_FILENAME),
            )
            runtime_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=temp_dir,
                load_checkpoint_dir=checkpoint_dir,
                seed=runtime_seed,
                train_batch_size=1,
                eval_batch_size=1,
                num_epochs=1,
                num_workers=0,
                embedding_size=4,
                decoder_ff_hidden_dim=8,
                decoder_num_heads=1,
                num_decoder_blocks=1,
                max_seq_len=11,
                t_min_um=0.01,
                t_max_um=0.5,
                checkpoint_interval_epochs=1.0,
            )

            with (
                patch.object(
                    RTADataset,
                    "compute_normalization_stats",
                    side_effect=AssertionError(
                        "load_checkpoint_dir mode should not recompute normalization stats"
                    ),
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_dataloaders",
                    side_effect=build_dataloaders_stub,
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "build_wrapper",
                    return_value=wrapper,
                ),
                patch.object(
                    train_transformer_inverse_designer,
                    "TransformerInverseDesigner",
                    DummyModel,
                ),
                patch.object(
                    train_transformer_inverse_designer.RefractiveIndexInfoCsvParser,
                    "build_refractive_index_map",
                    return_value={},
                ),
            ):
                # when
                _ = train_model(
                    config=runtime_config, config_path="in-memory", logger=logger
                )

            # then
            self.assertIsNotNone(wrapper.first_random_value)
            self.assertNotAlmostEqual(
                float(wrapper.first_random_value),
                checkpoint_seed_first_random_value,
                places=7,
            )

    def test_main_module_raises_with_missing_required_config_fields(self) -> None:
        # given
        module_name = "multilayerai.scripts.train_transformer_inverse_designer"
        existing_module = sys.modules.pop(module_name, None)
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                config_path = os.path.join(temp_dir, "config.json")
                with open(config_path, "w") as file:
                    json.dump(
                        {
                            "dataset_path": None,
                            "refractive_indices_dir": None,
                            "output_path": None,
                        },
                        file,
                    )

                # when / then
                with (
                    patch.object(
                        sys,
                        "argv",
                        [
                            module_name,
                            "--config-path",
                            config_path,
                        ],
                    ),
                    self.assertRaises(ValueError),
                ):
                    runpy.run_module(
                        module_name,
                        run_name="__main__",
                    )
        finally:
            if existing_module is not None:
                sys.modules[module_name] = existing_module

    def test_assert_required_config_fields_present_raises(self) -> None:
        # given
        config = TransformerInverseDesignerTrainingConfiguration(
            dataset_path=None,
            refractive_indices_dir=None,
            output_path=None,
            train_batch_size=1,
            eval_batch_size=1,
            num_epochs=1,
            num_workers=0,
            embedding_size=8,
            decoder_ff_hidden_dim=8,
            decoder_num_heads=1,
            num_decoder_blocks=1,
            max_seq_len=2,
            checkpoint_interval_epochs=1.0,
        )

        # when / then
        with self.assertRaises(ValueError):
            assert_required_config_fields_present(config)


class TestLoadCheckpointRewardOverride(unittest.TestCase):
    def _make_config(
        self, reward_mode: str, reward_l1_weight: float, reward_band_weight: float
    ) -> TransformerInverseDesignerTrainingConfiguration:
        # given
        return TransformerInverseDesignerTrainingConfiguration(
            dataset_path="dataset.hdf5",
            refractive_indices_dir="refractive_indices",
            output_path="output",
            training_method="grpo",
            reward_mode=reward_mode,  # type: ignore[arg-type]
            reward_l1_weight=reward_l1_weight,
            reward_shape_weight=1.0,
            reward_band_weight=reward_band_weight,
            max_eval_batches=8,
        )

    def test_load_checkpoint_override_uses_runtime_reward_mode_not_checkpoint(
        self,
    ) -> None:
        # given
        checkpoint_config = self._make_config(
            reward_mode="l1", reward_l1_weight=1.0, reward_band_weight=0.5
        )
        runtime_config = self._make_config(
            reward_mode="band_contrast", reward_l1_weight=0.0, reward_band_weight=1.0
        )
        checkpoint = {"model_state_dict": {}}

        # when
        effective_config, overrides = (
            train_transformer_inverse_designer.apply_load_checkpoint_overrides(
                checkpoint=checkpoint,
                checkpoint_config=checkpoint_config,
                runtime_config=runtime_config,
            )
        )

        # then
        self.assertEqual(effective_config.reward_mode, "band_contrast")
        self.assertEqual(effective_config.reward_l1_weight, 0.0)
        self.assertEqual(effective_config.reward_band_weight, 1.0)
        self.assertEqual(effective_config.max_eval_batches, 8)
        self.assertEqual(overrides["reward_mode"], "band_contrast")

    def test_load_checkpoint_override_uses_runtime_tmm_backend_not_checkpoint(
        self,
    ) -> None:
        # given
        checkpoint_config = self._make_config(
            reward_mode="l1", reward_l1_weight=1.0, reward_band_weight=0.5
        )
        runtime_config = self._make_config(
            reward_mode="l1", reward_l1_weight=1.0, reward_band_weight=0.5
        )
        object.__setattr__(checkpoint_config, "tmm_backend", "vectorized")
        object.__setattr__(runtime_config, "tmm_backend", "differentiable")
        checkpoint = {"model_state_dict": {}}

        # when
        effective_config, overrides = (
            train_transformer_inverse_designer.apply_load_checkpoint_overrides(
                checkpoint=checkpoint,
                checkpoint_config=checkpoint_config,
                runtime_config=runtime_config,
            )
        )

        # then
        self.assertEqual(effective_config.tmm_backend, "differentiable")
        self.assertEqual(overrides["tmm_backend"], "differentiable")


if __name__ == "__main__":
    unittest.main()

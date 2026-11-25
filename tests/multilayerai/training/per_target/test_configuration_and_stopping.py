import unittest
from typing import Any, Dict
from unittest.mock import patch

from multilayerai.training.per_target.configuration import (
    PerTargetFineTuningConfiguration,
    resolve_device,
    resolve_learning_rate,
)
from multilayerai.training.per_target.runner import (
    MATERIAL_TEMPERATURE_CYCLE,
    material_temperature_for_iteration,
)
from multilayerai.training.per_target.stopping import CollapseGuard


def build_configuration(**overrides: Any) -> PerTargetFineTuningConfiguration:
    values: Dict[str, Any] = {
        "run_dir": "run",
        "method": "dpo",
        "target_indices": (0,),
        "dataset_path": "dataset",
        "output_dir": "output",
        "group_size": 4,
        "learning_rate": 1e-5,
        "kl_beta": 0.05,
        "max_iterations": 2,
        "seed": 0,
        "reward_mode": "l1",
        "device": "cpu",
        "save_checkpoint": False,
    }
    values.update(overrides)
    return PerTargetFineTuningConfiguration(**values)


class TestPerTargetFineTuningConfiguration(unittest.TestCase):
    def test_valid_configuration_preserves_all_values(self) -> None:
        # given / when
        configuration = build_configuration(save_checkpoint=True)

        # then
        self.assertEqual(configuration.method, "dpo")
        self.assertEqual(configuration.group_size, 4)
        self.assertTrue(configuration.save_checkpoint)

    def test_configuration_rejects_each_invalid_contract(self) -> None:
        # given
        invalid_values = (
            ("run_dir", ""),
            ("method", "sft"),
            ("target_indices", ()),
            ("target_indices", (-1,)),
            ("target_indices", ("1",)),
            ("target_split", "testing"),
            ("target_indices", (0, 0)),
            ("dataset_path", ""),
            ("output_dir", ""),
            ("group_size", 1),
            ("learning_rate", 0.0),
            ("learning_rate", float("nan")),
            ("learning_rate", float("inf")),
            ("kl_beta", 0.0),
            ("kl_beta", float("nan")),
            ("kl_beta", float("inf")),
            ("max_iterations", 0),
            ("seed", -1),
            ("reward_mode", "missing"),
            ("device", "auto"),
        )

        # when / then
        for field, value in invalid_values:
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValueError):
                    build_configuration(**{field: value})

    def test_learning_rate_resolution_uses_method_defaults_and_override(self) -> None:
        # given / when / then
        self.assertEqual(resolve_learning_rate("dpo", None), 1e-5)
        self.assertEqual(resolve_learning_rate("ppo", None), 1e-4)
        self.assertEqual(resolve_learning_rate("grpo", None), 1e-4)
        self.assertEqual(resolve_learning_rate("dpo", 3e-5), 3e-5)
        with self.assertRaises(ValueError):
            resolve_learning_rate("sft", None)
        with self.assertRaises(ValueError):
            resolve_learning_rate("dpo", 0.0)
        with self.assertRaises(ValueError):
            resolve_learning_rate("dpo", float("nan"))
        with self.assertRaises(ValueError):
            resolve_learning_rate("dpo", float("inf"))

    def test_device_resolution_handles_auto_cpu_cuda_and_errors(self) -> None:
        # given / when / then
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(resolve_device(None), "cpu")
            self.assertEqual(resolve_device("auto"), "cpu")
            self.assertEqual(resolve_device("cpu"), "cpu")
            with self.assertRaisesRegex(ValueError, "not available"):
                resolve_device("cuda")
        with patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(resolve_device("auto"), "cuda")
            self.assertEqual(resolve_device("cuda"), "cuda")
        with self.assertRaisesRegex(ValueError, "auto"):
            resolve_device("tpu")


class TestCollapseGuard(unittest.TestCase):
    def test_guard_stops_after_three_consecutive_low_diversity_iterations(self) -> None:
        # given
        guard = CollapseGuard()

        # when
        outcomes = [guard.update(value) for value in (0.24, 0.10, 0.249)]

        # then
        self.assertEqual(outcomes, [False, False, True])
        self.assertEqual(guard.low_diversity_iterations, 3)

    def test_guard_resets_at_the_exact_threshold(self) -> None:
        # given
        guard = CollapseGuard(minimum_unique_fraction=0.25, consecutive_iterations=2)

        # when
        first = guard.update(0.0)
        reset = guard.update(0.25)
        final = guard.update(0.0)

        # then
        self.assertFalse(first)
        self.assertFalse(reset)
        self.assertFalse(final)
        self.assertEqual(guard.low_diversity_iterations, 1)

    def test_guard_accepts_public_upper_and_single_iteration_boundaries(self) -> None:
        # given
        guard = CollapseGuard(
            minimum_unique_fraction=1.0,
            consecutive_iterations=1,
        )

        # when
        at_threshold = guard.update(1.0)
        below_threshold = guard.update(0.999)

        # then
        self.assertFalse(at_threshold)
        self.assertTrue(below_threshold)
        self.assertEqual(guard.low_diversity_iterations, 1)

    def test_guard_rejects_invalid_configuration_and_observation(self) -> None:
        # given / when / then
        for threshold in (0.0, 1.1):
            with self.assertRaises(ValueError):
                CollapseGuard(minimum_unique_fraction=threshold)
        with self.assertRaises(ValueError):
            CollapseGuard(consecutive_iterations=0)
        guard = CollapseGuard()
        for fraction in (-0.1, 1.1):
            with self.assertRaises(ValueError):
                guard.update(fraction)


class TestMaterialTemperatureCycle(unittest.TestCase):
    def test_temperature_cycle_repeats_every_three_iterations(self) -> None:
        # given / when
        values = tuple(material_temperature_for_iteration(index) for index in range(6))

        # then
        self.assertEqual(values, MATERIAL_TEMPERATURE_CYCLE * 2)

    def test_temperature_cycle_rejects_negative_iteration(self) -> None:
        # given / when / then
        with self.assertRaises(ValueError):
            material_temperature_for_iteration(-1)


if __name__ == "__main__":
    unittest.main()

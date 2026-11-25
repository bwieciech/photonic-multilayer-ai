import os
import tempfile
import unittest
from unittest.mock import call, patch

from multilayerai.scripts.evaluate_experiment_checkpoints import (
    experiment_is_training,
    pid_alive,
)


class TestPidAlive(unittest.TestCase):
    def test_inaccessible_process_is_alive_and_group_ids_are_not_pids(self):
        with patch("os.kill", side_effect=PermissionError) as probe:
            self.assertTrue(pid_alive(42))
            self.assertFalse(pid_alive(0))
            self.assertFalse(pid_alive(-1))
            probe.assert_called_once_with(42, 0)

    def test_pid_probe_uses_signal_zero_and_returns_false_for_missing_process(
        self,
    ) -> None:
        # given
        process_id = 41

        # when
        with patch("os.kill", side_effect=[None, ProcessLookupError()]) as probe:
            alive = pid_alive(process_id)
            missing = pid_alive(process_id)

        # then
        self.assertTrue(alive)
        self.assertFalse(missing)
        self.assertEqual(
            probe.call_args_list, [call(process_id, 0), call(process_id, 0)]
        )


class TestExperimentIsTraining(unittest.TestCase):
    def test_missing_pid_file_means_not_training(self):
        # given
        with tempfile.TemporaryDirectory() as logs_dir:
            # when / then
            self.assertFalse(experiment_is_training(logs_dir, "grpo_16m_van"))

    def test_alive_pid_file_means_training(self):
        # given
        with tempfile.TemporaryDirectory() as logs_dir:
            with open(os.path.join(logs_dir, "grpo_16m_van.pid"), "w") as file:
                file.write("  1234\n")

            # when
            with patch("os.kill") as probe:
                training = experiment_is_training(logs_dir, "grpo_16m_van")

            # then
            self.assertTrue(training)
            probe.assert_called_once_with(1234, 0)

    def test_dead_pid_or_empty_file_means_not_training(self):
        # given
        with tempfile.TemporaryDirectory() as logs_dir:
            with open(os.path.join(logs_dir, "dead_job.pid"), "w") as file:
                file.write(str(2**22 + 88888))
            with open(os.path.join(logs_dir, "empty_job.pid"), "w") as file:
                file.write("")

            # when
            with patch("os.kill", side_effect=ProcessLookupError) as probe:
                dead = experiment_is_training(logs_dir, "dead_job")
                empty = experiment_is_training(logs_dir, "empty_job")

            # then
            self.assertFalse(dead)
            self.assertFalse(empty)
            probe.assert_called_once_with(2**22 + 88888, 0)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()

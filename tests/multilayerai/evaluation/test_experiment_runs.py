import json
import os
import tempfile
import unittest
from pathlib import Path

import torch

from multilayerai.evaluation.experiment_runs import (
    best_validation_reward,
    convergence_status,
    epochs_since_best,
    extract_validation_rewards,
    load_metrics_entries,
    pick_run_id,
    should_stop,
)


def write_metrics(run_dir: str, rewards) -> None:
    os.makedirs(run_dir, exist_ok=True)
    entries = [
        {"epoch": epoch, "validation": {"validation_reward": reward}}
        for epoch, reward in enumerate(rewards)
    ]
    with open(os.path.join(run_dir, "metrics.json"), "w") as file:
        json.dump({"entries": entries}, file)


class TestMetricsLoading(unittest.TestCase):
    def test_load_metrics_entries_returns_empty_list_for_missing_file(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            # when
            entries = load_metrics_entries(temp_dir)

            # then
            self.assertEqual(entries, [])

    def test_extract_validation_rewards_skips_entries_without_reward(self):
        # given
        entries = [
            {"validation": {"validation_reward": -0.5}},
            {"validation": {"validation_reward": None}},
            {"validation": {}},
            {"validation": {"validation_reward": -0.25}},
        ]

        # when
        rewards = extract_validation_rewards(entries)

        # then
        self.assertEqual(rewards, [-0.5, -0.25])

    def test_load_metrics_entries_round_trips_written_rewards(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            write_metrics(temp_dir, [-0.9, -0.4])

            # when
            rewards = extract_validation_rewards(load_metrics_entries(temp_dir))

            # then
            self.assertEqual(rewards, [-0.9, -0.4])


class TestBestValidationRewardAndPickRunId(unittest.TestCase):
    def test_resumed_run_ranks_its_inherited_checkpoint_against_other_runs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            resumed = root / "resumed"
            competing = root / "competing"
            write_metrics(resumed, [-0.9])
            write_metrics(competing, [-0.5])
            (resumed / "resume_overrides.json").write_text("{}")
            # Ordinary runs are ranked from their logs without opening weights.
            (competing / "best_checkpoint.pth").write_bytes(b"unread")
            checkpoint = resumed / "best_checkpoint.pth"
            torch.save({"best_validation_reward": -0.1}, checkpoint)
            self.assertEqual(pick_run_id(temp_dir), "resumed")
            self.assertEqual(best_validation_reward(temp_dir), -0.1)
            for legacy in ({}, {"best_validation_reward": None}):
                with self.subTest(legacy=legacy):
                    torch.save(legacy, checkpoint)
                    self.assertEqual(pick_run_id(temp_dir), "competing")
                    self.assertEqual(best_validation_reward(temp_dir), -0.5)

    def test_best_validation_reward_takes_maximum_across_run_directories(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            write_metrics(os.path.join(temp_dir, "run_a"), [-0.9, -0.4])
            write_metrics(os.path.join(temp_dir, "run_b"), [-0.6, -0.7])

            # when
            best = best_validation_reward(temp_dir)

            # then
            self.assertEqual(best, -0.4)

    def test_best_validation_reward_returns_none_without_metrics(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            os.makedirs(os.path.join(temp_dir, "run_a"))

            # when / then
            self.assertIsNone(best_validation_reward(temp_dir))

    def test_pick_run_id_prefers_higher_reward_even_with_fewer_epochs(self):
        # given: a resumed run (many epochs, worse best) next to the original
        with tempfile.TemporaryDirectory() as temp_dir:
            original = os.path.join(temp_dir, "aaa_original")
            resumed = os.path.join(temp_dir, "bbb_resumed")
            write_metrics(original, [-0.5, -0.2])
            write_metrics(resumed, [-0.4, -0.35, -0.3, -0.31, -0.33])
            for run_dir in (original, resumed):
                with open(os.path.join(run_dir, "best_checkpoint.pth"), "wb") as file:
                    file.write(b"stub")

            # when
            picked = pick_run_id(temp_dir)

            # then
            self.assertEqual(picked, "aaa_original")

    def test_pick_run_id_requires_checkpoint_file(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            write_metrics(os.path.join(temp_dir, "run_a"), [-0.5])

            # when / then
            self.assertIsNone(pick_run_id(temp_dir))


class TestConvergenceLogic(unittest.TestCase):
    def test_epochs_since_best_counts_trailing_non_improvements(self):
        # given
        rewards = [-0.9, -0.3, -0.5, -0.6]

        # when / then
        self.assertEqual(epochs_since_best(rewards), 2)
        self.assertIsNone(epochs_since_best([]))

    def test_should_stop_requires_minimum_epochs(self):
        # given
        rewards = [-0.3, -0.5, -0.6, -0.7]

        # when / then
        self.assertIsNone(should_stop(rewards, patience=3, min_epochs=6))

    def test_should_stop_reports_best_epoch_after_patience_exceeded(self):
        # given
        rewards = [-0.9, -0.3, -0.5, -0.6, -0.7, -0.8]

        # when
        reason = should_stop(rewards, patience=3, min_epochs=6)

        # then
        self.assertEqual(reason, "converged: best epoch 1, 4 evals without improvement")

    def test_should_stop_returns_none_while_improving(self):
        # given
        rewards = [-0.9, -0.8, -0.7, -0.6, -0.5, -0.4]

        # when / then
        self.assertIsNone(should_stop(rewards, patience=3, min_epochs=6))

    def test_convergence_status_covers_all_branches(self):
        # given / when / then
        self.assertEqual(convergence_status([], patience=3), "no-eval-yet")
        self.assertEqual(
            convergence_status([-0.3, -0.4, -0.5, -0.6], patience=3),
            "CONVERGED (no improvement for 3 evals)",
        )
        self.assertEqual(
            convergence_status([-0.5, -0.8, -0.95], patience=5), "DIVERGING?"
        )
        self.assertEqual(
            convergence_status([-0.5, -0.4], patience=3),
            "improving/active (best@1, 0 since best)",
        )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()

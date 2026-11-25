import json
import os
import tempfile
import unittest

from multilayerai.scripts.monitor_training_runs import summarize_experiment


def write_metrics(run_dir: str, rewards) -> None:
    os.makedirs(run_dir, exist_ok=True)
    entries = [
        {"epoch": epoch, "validation": {"validation_reward": reward}}
        for epoch, reward in enumerate(rewards)
    ]
    with open(os.path.join(run_dir, "metrics.json"), "w") as file:
        json.dump({"entries": entries}, file)


class TestSummarizeExperiment(unittest.TestCase):
    def test_resumed_run_reports_logged_best_epoch_and_missing_latest_reward(self):
        with tempfile.TemporaryDirectory() as directory:
            run = os.path.join(directory, "resumed")
            os.makedirs(run)
            entries = [
                {"epoch": epoch, "validation": {"validation_reward": reward}}
                for epoch, reward in [(8, None), (9, -0.4), (10, -0.5), (11, None)]
            ]
            with open(os.path.join(run, "metrics.json"), "w") as file:
                json.dump({"entries": entries}, file)
            summary = summarize_experiment("sft", directory, patience=3)
            self.assertIn("epochs=12 last_reward=n/a best=-0.4000", summary)
            self.assertIn("best@9, 1 since best", summary)

    def test_summarize_reports_missing_run_directories(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            # when
            summary = summarize_experiment("grpo_16m_van", temp_dir, patience=3)

            # then
            self.assertEqual(summary, "grpo_16m_van :: no run directories yet")

    def test_summarize_formats_epochs_best_and_status(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            write_metrics(os.path.join(temp_dir, "abcdef1234567890"), [-0.5, -0.3])

            # when
            summary = summarize_experiment("grpo_16m_van", temp_dir, patience=3)

            # then
            self.assertIn("grpo_16m_van [abcdef12] epochs=2", summary)
            self.assertIn("last_reward=-0.3000", summary)
            self.assertIn("best=-0.3000", summary)
            self.assertIn("improving/active (best@1, 0 since best)", summary)

    def test_summarize_reports_runs_without_evaluations(self):
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            os.makedirs(os.path.join(temp_dir, "run0000"))

            # when
            summary = summarize_experiment("ppo_8m_fan", temp_dir, patience=3)

            # then
            self.assertIn("epochs=0", summary)
            self.assertIn("last_reward=n/a", summary)
            self.assertIn("no-eval-yet", summary)

    def test_summarize_lists_every_run_directory(self):
        # given: an original and a resumed run directory
        with tempfile.TemporaryDirectory() as temp_dir:
            write_metrics(os.path.join(temp_dir, "aaa0000000000000"), [-0.5])
            write_metrics(os.path.join(temp_dir, "bbb0000000000000"), [-0.4])

            # when
            summary = summarize_experiment("dpo_64m_fan", temp_dir, patience=3)

            # then
            self.assertEqual(len(summary.splitlines()), 2)
            self.assertIn("[aaa00000]", summary)
            self.assertIn("[bbb00000]", summary)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()

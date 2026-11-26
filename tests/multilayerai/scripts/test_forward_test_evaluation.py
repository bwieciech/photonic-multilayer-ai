import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch
from torch.utils.data import SequentialSampler

from multilayerai.configuration.dataset_configuration import DatasetConfiguration
from multilayerai.dataset import DatasetType
from multilayerai.evaluation import predictor_evaluation
from multilayerai.scripts import train_rta_predictor_model as trainer
from multilayerai.scripts.generate_static_dataset import (
    create_dataset_file_if_missing,
    write_data,
)


class TestForwardTestEvaluation(unittest.TestCase):
    def test_replacement_between_train_and_validation_cannot_select_a_checkpoint(
        self,
    ) -> None:
        # given
        replacement = self.directory / "replaced.hdf5"
        replacement.write_bytes(self.dataset.read_bytes())
        with h5py.File(replacement, "r+") as file:
            file.attrs["dataset_id"] = "replacement"
        original = trainer.RTADataset

        def open_split(path, *, cache_data, dataset_type):
            dataset = original(path, cache_data=cache_data, dataset_type=dataset_type)
            if dataset_type == DatasetType.TRAIN:
                replacement.replace(path)
            return dataset

        # when / then
        with (
            patch.object(trainer, "RTADataset", side_effect=open_split),
            self.assertRaisesRegex(ValueError, "VALIDATION dataset identity"),
        ):
            self.run_training(
                "regenerated-before-validation",
                num_epochs=1,
                evaluate_test_on_finish=False,
            )
        self.assertEqual(list(self.directory.rglob("*.pth")), [])

    def test_regeneration_between_validation_and_final_test_rejects_new_data(
        self,
    ) -> None:
        # given
        finalize = trainer.evaluate_selected_predictor

        def replace_before_test(*args, **kwargs):
            replacement = self.directory / "replacement.hdf5"
            replacement.write_bytes(self.dataset.read_bytes())
            with h5py.File(replacement, "r+") as file:
                file.attrs["dataset_id"] = "replacement"
            replacement.replace(self.dataset)
            return finalize(*args, **kwargs)

        # when / then
        with (
            patch.object(
                trainer, "evaluate_selected_predictor", side_effect=replace_before_test
            ),
            self.assertRaisesRegex(ValueError, "TEST dataset identity"),
        ):
            self.run_training("regenerated", num_epochs=1)
        self.assertEqual(list(self.directory.rglob("test_metrics.json")), [])

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.dataset = self.directory / "spectra.hdf5"
        with h5py.File(self.dataset, "w") as file, redirect_stdout(StringIO()):
            create_dataset_file_if_missing(
                file,
                [3.0, 4.0],
                DatasetConfiguration("", "", num_layers_hi=2),
                {"Air": 0, "A": 1},
            )
            for split in DatasetType:
                rows = 5 if split == DatasetType.TEST else 2
                spectra = np.full((rows, 2, 3), 1 / 3)
                if split == DatasetType.TEST:
                    spectra[-1] = [1, 0, 0]
                write_data(
                    file,
                    2,
                    0,
                    2,
                    split,
                    np.tile([0, 1, 1, 0], (rows, 1)),
                    np.full((rows, 4), 0.1),
                    spectra,
                )

    def run_training(self, name: str, **overrides) -> Path:
        output = self.directory / name
        config = dict(
            dataset_path=str(self.dataset),
            output_path=str(output),
            embedding_size=8,
            ff_hidden_dim=8,
            num_heads=1,
            num_encoder_blocks=1,
            num_epochs=3,
            batch_size=2,
            validation_batch_size=2,
            learning_rate=0.0,
        )
        config.update(overrides)
        path = self.directory / "config.json"
        path.write_text(json.dumps(config))
        evaluate = trainer.validate
        self.output = StringIO()
        self.progress = StringIO()

        def controlled_validation(
            loader, model, history, epoch, num_epochs, dataset_tag, device
        ):
            if dataset_tag == "Validation":
                with torch.no_grad():
                    for parameter in model.parameters():
                        parameter.zero_()
                    bias = model.output_head[2].b
                    if model.n_instances is None:
                        bias[::3] = epoch - 1
                    else:
                        for instance in range(model.n_instances):
                            bias[instance, ::3] = epoch - 1 - instance
            return evaluate(
                loader, model, history, epoch, num_epochs, dataset_tag, device
            )

        with (
            patch.object(sys, "argv", ["train", "--config-path", str(path)]),
            patch.object(torch.cuda, "is_available", return_value=False),
            patch.object(trainer, "validate", side_effect=controlled_validation),
            redirect_stdout(self.output),
            redirect_stderr(self.progress),
        ):
            trainer.main()
        return next(output.iterdir())

    def test_epoch_limit_and_early_stopping_evaluate_all_rows_once_at_best_epoch(
        self,
    ) -> None:
        # given
        for stopping_threshold, expected_epoch in [(5, 3), (0, 2)]:
            with self.subTest(stopping_threshold=stopping_threshold):
                # when
                with patch.object(
                    predictor_evaluation,
                    "evaluate_predictor_mse",
                    wraps=predictor_evaluation.evaluate_predictor_mse,
                ) as evaluate_test:
                    directory = self.run_training(
                        str(stopping_threshold),
                        early_stopping_epochs_threshold=stopping_threshold,
                    )
                # then
                evaluate_test.assert_called_once()
                loader, _, device, _ = evaluate_test.call_args.args
                self.assertEqual(device, "cpu")
                self.assertEqual(loader.batch_size, 2)
                self.assertIs(loader.dataset.cache_data, False)
                self.assertIsInstance(loader.sampler, SequentialSampler)
                self.assertEqual(list(loader.sampler), list(range(5)))
                self.assertIn("Evaluation - TEST Dataset:", self.progress.getvalue())
                self.assertIn(
                    "Epoch 1/3 - Evaluation - Validation Dataset:",
                    self.progress.getvalue(),
                )
                self.assertIn(
                    "Epoch 1/3 - Evaluation - Training Dataset:",
                    self.progress.getvalue(),
                )
                if stopping_threshold == 0:
                    self.assertIn(
                        "No validation loss improvement for 1 epochs.",
                        self.output.getvalue().splitlines(),
                    )
                report = json.loads((directory / "test_metrics.json").read_text())
                latest = torch.load(directory / "checkpoint.pth", weights_only=True)
                best = torch.load(directory / report["checkpoint"], weights_only=True)
                self.assertEqual(report["selected_epochs"], 1)
                self.assertEqual(report["checkpoint"], "best_checkpoint.pth")
                self.assertEqual(report["first_selection_epoch"], 1)
                self.assertEqual(report["dataset_path"], str(self.dataset))
                self.assertEqual(report["checkpoint_id"], best["checkpoint_id"])
                self.assertIsInstance(report["checkpoint_id"], str)
                self.assertEqual(report["validation_mse"], best["validation_mse"])
                self.assertEqual(report["validation_mse"], 0.0)
                self.assertEqual(best["dataset_id"], report["dataset_id"])
                self.assertEqual(best["configuration"], latest["configuration"])
                self.assertEqual(best["dataset_metadata"], latest["dataset_metadata"])
                self.assertEqual(report["dataset_id"], latest["dataset_id"])
                self.assertEqual(report["num_rows"], 5)
                self.assertEqual(report["split"], "TEST")
                self.assertAlmostEqual(report["metrics"]["mse"], (2 / 9) / 5)
                self.assertEqual(latest["epoch"], expected_epoch)
                self.assertEqual(best["selected_epochs"], 1)
                torch.testing.assert_close(
                    best["model_state_dict"]["output_head.2.b"], torch.zeros(6)
                )
                torch.testing.assert_close(
                    latest["model_state_dict"]["output_head.2.b"][::3],
                    torch.full((2,), float(expected_epoch - 1)),
                )

    def test_resume_finalizes_deferred_best_and_reuses_existing_holdout_report(
        self,
    ) -> None:
        # given
        initial = self.run_training(
            "deferred", evaluate_test_on_finish=False, num_epochs=2
        )
        self.assertFalse((initial / "test_metrics.json").exists())
        # when
        resumed = self.run_training(
            "resumed", resume_checkpoint_dir=str(initial), num_epochs=3
        )
        report = json.loads((resumed / "test_metrics.json").read_text())
        with patch.object(
            predictor_evaluation, "evaluate_predictor_mse"
        ) as evaluate_test:
            finished = self.run_training(
                "finished", resume_checkpoint_dir=str(resumed), num_epochs=3
            )
        # then
        self.assertEqual(report["selected_epochs"], 1)
        self.assertAlmostEqual(report["metrics"]["mse"], (2 / 9) / 5)
        self.assertEqual(
            json.loads((finished / "test_metrics.json").read_text()), report
        )
        self.assertTrue((finished / "checkpoint.pth").is_file())
        evaluate_test.assert_not_called()

    def test_early_stopped_resume_can_finalize_deferred_test_without_another_epoch(
        self,
    ) -> None:
        # given
        initial = self.run_training(
            "stopped", evaluate_test_on_finish=False, early_stopping_epochs_threshold=0
        )
        # when
        resumed = self.run_training(
            "finished",
            resume_checkpoint_dir=str(initial),
            early_stopping_epochs_threshold=0,
        )
        # then
        final = torch.load(resumed / "checkpoint.pth", weights_only=True)
        stopped = torch.load(initial / "checkpoint.pth", weights_only=True)
        self.assertEqual(final["epoch"], 2)
        self.assertEqual(final["early_stopping"], stopped["early_stopping"])
        self.assertEqual(final["dataset_metadata"], stopped["dataset_metadata"])
        self.assertEqual(final["dataset_id"], stopped["dataset_id"])
        self.assertEqual(
            final["configuration"],
            json.loads((resumed / "configuration.json").read_text()),
        )
        self.assertEqual(
            json.loads((resumed / "metrics.json").read_text()),
            json.loads((initial / "metrics.json").read_text()),
        )
        report = json.loads((resumed / "test_metrics.json").read_text())
        self.assertEqual(report["selected_epochs"], 1)
        self.assertAlmostEqual(report["metrics"]["mse"], (2 / 9) / 5)

    def test_empty_and_missing_test_splits_skip_final_evaluation(self) -> None:
        # given
        with h5py.File(self.dataset, "a") as file:
            del file["TEST/num_layers=2"]
            file["TEST"].attrs["num_rows"] = 0
            file.attrs["num_rows"] = 4
        # when
        empty = self.run_training("empty", num_epochs=1)
        empty_messages = self.output.getvalue().splitlines()
        with h5py.File(self.dataset, "a") as file:
            del file["TEST"]
            file.attrs["dataset_type_to_index"] = json.dumps(
                {"TRAIN": 0, "VALIDATION": 1}
            )
        legacy = self.run_training("missing", num_epochs=1)
        # then
        self.assertIn(
            "Skipping final evaluation because the TEST split is empty.", empty_messages
        )
        self.assertIn(
            "Skipping final evaluation because the dataset has no TEST split.",
            self.output.getvalue().splitlines(),
        )
        for directory in (empty, legacy):
            self.assertTrue((directory / "best_checkpoint.pth").is_file())
            self.assertFalse((directory / "test_metrics.json").exists())

    def test_resume_rejects_different_dataset_identity_before_training(self) -> None:
        # given
        original = self.run_training("original", num_epochs=1)
        with h5py.File(self.dataset, "a") as file:
            file.attrs["dataset_id"] = "another-dataset"
        # when / then
        with self.assertRaisesRegex(ValueError, "different dataset identity"):
            self.run_training("mismatched", resume_checkpoint_dir=str(original))

    def test_multi_depth_predictor_scores_each_selected_epoch_in_one_test_pass(
        self,
    ) -> None:
        # given / when
        with patch.object(
            predictor_evaluation,
            "evaluate_predictor_mse",
            wraps=predictor_evaluation.evaluate_predictor_mse,
        ) as evaluate_test:
            directory = self.run_training("parallel", num_encoder_blocks=[0, 1])
        # then
        evaluate_test.assert_called_once()
        report = json.loads((directory / "test_metrics.json").read_text())
        self.assertEqual(report["selected_epochs"], [1, 2])
        np.testing.assert_allclose(
            report["metrics"]["mse"], [(2 / 9) / 5] * 2, rtol=1e-6
        )

    def test_resume_scores_new_parallel_selection_when_one_depth_improves(self) -> None:
        # given
        first = self.run_training("first", num_epochs=1, num_encoder_blocks=[0, 1])
        initial_report = json.loads((first / "test_metrics.json").read_text())
        # when
        with (
            patch.object(
                trainer,
                "save_predictor_progress",
                wraps=trainer.save_predictor_progress,
            ) as publish,
            patch.object(
                predictor_evaluation,
                "evaluate_predictor_mse",
                wraps=predictor_evaluation.evaluate_predictor_mse,
            ) as evaluate,
        ):
            resumed = self.run_training(
                "next",
                resume_checkpoint_dir=str(first),
                num_epochs=2,
                num_encoder_blocks=[0, 1],
            )
        # then
        evaluate.assert_called_once()
        publish.assert_called_once()
        report = json.loads((resumed / "test_metrics.json").read_text())
        self.assertEqual(initial_report["selected_epochs"], [1, 1])
        self.assertEqual(report["selected_epochs"], [1, 2])
        self.assertNotEqual(initial_report["checkpoint_id"], report["checkpoint_id"])
        self.assertNotEqual(
            initial_report["metrics"]["mse"][1], report["metrics"]["mse"][1]
        )
        np.testing.assert_allclose(
            report["metrics"]["mse"], [(2 / 9) / 5] * 2, rtol=1e-6
        )

    def test_legacy_resume_with_unrecoverable_best_omits_test_report(self) -> None:
        # given
        original = self.run_training("older", num_epochs=2)
        path = original / "checkpoint.pth"
        state = torch.load(path, weights_only=True)
        del state["validation_selection"]
        torch.save(state, path)
        # when
        directory = self.run_training(
            "unavailable", resume_checkpoint_dir=str(original)
        )
        # then
        self.assertTrue((directory / "checkpoint.pth").is_file())
        self.assertFalse((directory / "test_metrics.json").exists())
        self.assertIn(
            "Skipping final TEST evaluation because validation-selected weights are unavailable.",
            self.output.getvalue().splitlines(),
        )

    def test_nonfinite_test_result_preserves_checkpoint_and_never_publishes_invalid_json(
        self,
    ) -> None:
        # given / when
        with (
            patch.object(
                predictor_evaluation, "evaluate_predictor_mse", return_value=np.nan
            ),
            self.assertRaisesRegex(ValueError, "Out of range float"),
        ):
            self.run_training("nonfinite", num_epochs=1)
        # then
        run = next((self.directory / "nonfinite").iterdir())
        self.assertTrue((run / "best_checkpoint.pth").is_file())
        self.assertFalse((run / "test_metrics.json").exists())

    def test_configuration_rejects_non_boolean_holdout_flags_before_training(
        self,
    ) -> None:
        # given / when / then
        for invalid in ("false", "true", 0, 1, None, []):
            with (
                self.subTest(invalid=invalid),
                self.assertRaisesRegex(
                    ValueError, "evaluate_test_on_finish must be a boolean"
                ),
            ):
                self.run_training("invalid", evaluate_test_on_finish=invalid)
        self.assertFalse((self.directory / "invalid").exists())

    def test_legacy_resume_recovers_latest_validation_winner_for_scalar_predictor(
        self,
    ) -> None:
        # given
        original = self.run_training("old", num_epochs=1, evaluate_test_on_finish=False)
        path = original / "checkpoint.pth"
        state = torch.load(path, weights_only=True)
        del state["validation_selection"]
        torch.save(state, path)
        # when
        directory = self.run_training(
            "final", resume_checkpoint_dir=str(original), num_epochs=1
        )
        # then
        report = json.loads((directory / "test_metrics.json").read_text())
        self.assertEqual(report["selected_epochs"], 1)
        self.assertAlmostEqual(report["metrics"]["mse"], (2 / 9) / 5)

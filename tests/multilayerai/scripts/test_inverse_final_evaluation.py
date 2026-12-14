import hashlib
import json
import logging
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import h5py
import torch
from torch.utils.data import DataLoader, Subset

from multilayerai.scripts import train_transformer_inverse_designer as trainer
from multilayerai.utils.checkpoint_loading import load_checkpoint_file
from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
    EvaluationOutput,
    TrainingStepOutput,
)
from tests.multilayerai.scripts.test_train_transformer_inverse_designer_checkpoints import (
    build_configuration,
    build_model,
)
from tests.multilayerai.scripts.test_train_transformer_inverse_designer_resume import (
    FixedRewardWrapper,
    SingleWeightModel,
    build_single_batch_dataloaders,
)
from tests.multilayerai.testutils.target_dataset_fixtures import (
    write_minimal_target_dataset,
)


class CountingEvaluation(FixedRewardWrapper):
    def __init__(self) -> None:
        super().__init__(None)
        self.events = []
        self.test_protocol = []

    def train_step(self, model, batch, global_step, epoch_index) -> TrainingStepOutput:
        with torch.no_grad():
            model.weight.fill_(epoch_index + 1)
        return super().train_step(model, batch, global_step, epoch_index)

    def evaluate(self, model, dataloader, split="validation") -> EvaluationOutput:
        if split == "test":
            self.test_protocol.append(
                (
                    model.training,
                    torch.is_grad_enabled(),
                    dataloader.batch_size,
                    dataloader.dataset.cache_data,
                    list(dataloader.sampler),
                )
            )
        rows = (
            sum(len(batch.target_rta) for batch in dataloader) if split == "test" else 1
        )
        weight = float(model.weight.item())
        self.events.append((split, weight, rows))
        return EvaluationOutput(
            split=split,
            loss=weight * 2,
            validation_reward=-weight,
            metrics={"evaluated_examples": rows},
        )


class TestInverseFinalEvaluation(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        configuration = build_configuration("sft", directory.name)
        path = self.root / "dataset.hdf5"
        shutil.copyfile(configuration.dataset_path, path)
        with h5py.File(path, "r+") as file:
            file.copy("VALIDATION", "TEST")
            file.attrs["num_rows"] += file["TEST"].attrs["num_rows"]
            for layer in file["TEST"].values():
                for chunk in layer.values():
                    chunk["dataset_type"][:] = 2
        self.config = replace(
            configuration, dataset_path=str(path), max_eval_batches=1, num_epochs=2
        )
        self.wrapper = CountingEvaluation()
        for item in (
            patch.object(
                trainer, "build_dataloaders", side_effect=build_single_batch_dataloaders
            ),
            patch.object(trainer, "build_wrapper", return_value=self.wrapper),
            patch.object(trainer, "TransformerInverseDesigner", SingleWeightModel),
            patch.object(
                trainer.RefractiveIndexInfoCsvParser,
                "build_refractive_index_map",
                return_value={},
            ),
        ):
            self.enterContext(item)

    def train(self, **overrides) -> Path:
        config = replace(self.config, **overrides)
        return Path(
            trainer.train_model(config, "in-memory", logging.getLogger(__name__))
        )

    def test_only_best_validation_epoch_runs_test_and_resume_reuses_its_result(
        self,
    ) -> None:
        # given / when
        with (
            self.assertLogs(__name__, "INFO") as log,
            patch(
                "multilayerai.evaluation.inverse_test.load_checkpoint_file",
                wraps=load_checkpoint_file,
            ) as read_best,
        ):
            run = self.train()
        continued = self.train(resume_checkpoint_dir=str(run), num_epochs=3)
        # then
        self.assertEqual(
            self.wrapper.events,
            [
                ("validation", 1.0, 1),
                ("validation", 2.0, 1),
                ("test", 1.0, 100),
                ("validation", 3.0, 1),
            ],
        )
        reports = [
            json.loads((p / "test_metrics.json").read_text()) for p in (run, continued)
        ]
        self.assertEqual(reports[0], reports[1])
        self.assertIn(
            "Final TEST result covers 100 rows using checkpoint epoch 0.",
            [record.getMessage() for record in log.records],
        )
        read_best.assert_called_once_with(
            str(run / "best_checkpoint.pth"), map_location="cpu"
        )
        with (run / "best_checkpoint.pth").open("rb") as checkpoint:
            expected_hash = hashlib.file_digest(checkpoint, "sha256").hexdigest()
        checkpoint = torch.load(run / "best_checkpoint.pth", weights_only=True)
        self.assertEqual(
            reports[0],
            {
                "split": "TEST",
                "num_rows": 100,
                "epoch": 0,
                "best_validation_reward": -1.0,
                "test_reward": -1.0,
                "loss": 2.0,
                "metrics": {"evaluated_examples": 100},
                "checkpoint_sha256": expected_hash,
                "dataset_id": checkpoint["dataset_metadata"]["dataset_id"],
                "dataset_path": str(self.root / "dataset.hdf5"),
                "checkpoint": "best_checkpoint.pth",
                "training_method": "sft",
                "reward_mode": self.config.reward_mode,
                "tmm_backend": self.config.tmm_backend,
                "upstream_overlap": [],
            },
        )
        self.assertEqual(
            self.wrapper.test_protocol,
            [(False, False, self.config.eval_batch_size, False, list(range(100)))],
        )
        self.assertEqual(
            (reports[0]["epoch"], reports[0]["num_rows"], reports[0]["test_reward"]),
            (0, 100, -1.0),
        )
        self.assertEqual(
            torch.load(run / "checkpoint.pth", weights_only=True)["model_state_dict"][
                "weight"
            ].item(),
            2.0,
        )

    def test_finalizing_without_a_validation_winner_skips_missing_metrics_and_holdout(
        self,
    ) -> None:
        # given
        run = self.train(evaluate_test_on_finish=False, kv_cache=False)
        checkpoint = torch.load(run / "checkpoint.pth", weights_only=True)
        checkpoint["best_validation_reward"] = None
        torch.save(checkpoint, run / "checkpoint.pth")
        (run / "metrics.json").unlink()

        # when
        finished = self.train(resume_checkpoint_dir=str(run))

        # then
        self.assertTrue((finished / "checkpoint.pth").is_file())
        self.assertFalse((finished / "metrics.json").exists())
        self.assertFalse((finished / "test_metrics.json").exists())
        self.assertEqual(
            json.loads((finished / "configuration.json").read_text())["kv_cache"],
            False,
        )

    def test_deferred_test_can_finalize_completed_checkpoint_without_more_training(
        self,
    ) -> None:
        # given
        run = self.train(evaluate_test_on_finish=False)
        self.assertFalse((run / "test_metrics.json").exists())
        # when
        finalized = self.train(resume_checkpoint_dir=str(run))
        cached = self.train(resume_checkpoint_dir=str(finalized))
        # then
        self.assertEqual(
            self.wrapper.events,
            [("validation", 1.0, 1), ("validation", 2.0, 1), ("test", 1.0, 100)],
        )
        for filename in (
            "best_checkpoint.pth",
            "checkpoint.pth",
            "metrics.json",
            "test_metrics.json",
        ):
            self.assertTrue((cached / filename).is_file())

    def test_resume_rejects_a_best_snapshot_ahead_of_the_committed_validation_selection(
        self,
    ) -> None:
        # given
        source = self.train(num_epochs=1, evaluate_test_on_finish=False)
        best_file = source / "best_checkpoint.pth"
        best = torch.load(best_file, weights_only=True)
        for epoch, reward in ((1, -1.0), (0, 0.75)):
            with self.subTest(epoch=epoch, reward=reward):
                torch.save(
                    dict(best, epoch=epoch, best_validation_reward=reward), best_file
                )
                # when
                finalized = self.train(resume_checkpoint_dir=str(source), num_epochs=1)
                continued = self.train(resume_checkpoint_dir=str(source), num_epochs=2)
                # then
                for run in (finalized, continued):
                    self.assertFalse((run / "best_checkpoint.pth").exists())
                    self.assertFalse((run / "test_metrics.json").exists())
                    self.assertTrue((run / "checkpoint.pth").exists())

    def test_changed_validation_winner_requires_new_holdout_inference(self) -> None:
        # given
        original = self.train(num_epochs=1)
        previous_hash = json.loads((original / "test_metrics.json").read_text())[
            "checkpoint_sha256"
        ]
        evaluate = self.wrapper.evaluate

        def reward_later_epoch(model, dataloader, split):
            output = evaluate(model, dataloader, split)
            if split == "validation":
                output.validation_reward = 0.75
            return output

        # when
        with patch.object(self.wrapper, "evaluate", side_effect=reward_later_epoch):
            resumed = self.train(resume_checkpoint_dir=str(original))

        # then
        report = json.loads((resumed / "test_metrics.json").read_text())
        self.assertEqual(
            self.wrapper.events,
            [
                ("validation", 1.0, 1),
                ("test", 1.0, 100),
                ("validation", 2.0, 1),
                ("test", 2.0, 100),
            ],
        )
        self.assertNotEqual(report["checkpoint_sha256"], previous_hash)
        self.assertEqual(
            (report["epoch"], report["best_validation_reward"], report["test_reward"]),
            (1, 0.75, -2.0),
        )

    def test_cpu_resume_can_finalize_a_deferred_gpu_checkpoint(self) -> None:
        # given
        source = self.train(num_epochs=1, evaluate_test_on_finish=False)
        best_path = source / "best_checkpoint.pth"
        selected = torch.load(best_path, weights_only=True)
        with patch.object(
            torch.serialization,
            "_package_registry",
            list(torch.serialization._package_registry),
        ):
            torch.serialization.register_package(
                0, lambda storage: "cuda:0", lambda storage, location: None
            )
            torch.save(selected, best_path)
        # when
        with patch.object(torch.cuda, "is_available", return_value=False):
            run = self.train(resume_checkpoint_dir=str(source), num_epochs=1)
        # then
        result = json.loads((run / "test_metrics.json").read_text())
        self.assertEqual(
            (result["test_reward"], result["epoch"], result["num_rows"]), (-1.0, 0, 100)
        )
        self.assertEqual(
            (run / "best_checkpoint.pth").read_bytes(), best_path.read_bytes()
        )

    def test_resume_checks_dataset_identity_before_using_validation_selection(
        self,
    ) -> None:
        # given
        run = self.train(evaluate_test_on_finish=False)
        with h5py.File(self.config.dataset_path, "r+") as file:
            file.attrs["dataset_id"] = "different"
        # when / then
        with self.assertRaisesRegex(ValueError, "resume dataset identity"):
            self.train(resume_checkpoint_dir=str(run), num_epochs=3)

    def test_replacement_dataset_cannot_supply_test_after_training(self) -> None:
        # given
        dataset_path = Path(self.config.dataset_path)
        replacement = self.root / "regenerated.hdf5"
        shutil.copyfile(dataset_path, replacement)
        with h5py.File(replacement, "r+") as file:
            file.attrs["dataset_id"] = "replacement"
        evaluate = self.wrapper.evaluate

        def replace_after_validation(model, dataloader, split):
            result = evaluate(model, dataloader, split)
            replacement.replace(dataset_path)
            return result

        # when / then
        with (
            patch.object(
                self.wrapper, "evaluate", side_effect=replace_after_validation
            ),
            self.assertRaisesRegex(ValueError, "TEST dataset identity"),
        ):
            self.train(num_epochs=1)
        self.assertEqual(self.wrapper.events, [("validation", 1.0, 1)])

    def test_replacement_between_train_and_validation_cannot_select_a_checkpoint(
        self,
    ) -> None:
        # given
        path = Path(self.config.dataset_path)
        replacement = self.root / "new-generation.hdf5"
        shutil.copyfile(path, replacement)
        with h5py.File(replacement, "r+") as writer:
            writer.attrs["dataset_id"] = "new-generation"
        original = trainer.RTADataset

        def open_split(path, *, cache_data, dataset_type, mode):
            dataset = original(
                path, cache_data=cache_data, dataset_type=dataset_type, mode=mode
            )
            if dataset_type == trainer.DatasetType.TRAIN:
                replacement.replace(path)
            return dataset

        # when / then
        with (
            patch.object(trainer, "RTADataset", side_effect=open_split),
            self.assertRaisesRegex(ValueError, "VALIDATION dataset identity"),
        ):
            self.train(num_epochs=1, evaluate_test_on_finish=False)
        self.assertEqual(self.wrapper.events, [])
        self.assertEqual(list(self.root.rglob("*.pth")), [])

    def test_replacement_during_test_cannot_attach_scores_to_another_overlap_audit(
        self,
    ) -> None:
        # given
        path = Path(self.config.dataset_path)
        replacement = self.root / "replacement.hdf5"
        shutil.copyfile(path, replacement)
        with h5py.File(replacement, "r+") as writer:
            writer.attrs["dataset_id"] = "new-generation"
        evaluate = self.wrapper.evaluate

        def replace_after_test(model, dataloader, split):
            result = evaluate(model, dataloader, split)
            if split == "test":
                replacement.replace(path)
            return result

        # when / then
        with (
            patch.object(self.wrapper, "evaluate", side_effect=replace_after_test),
            self.assertRaisesRegex(ValueError, "TEST dataset changed"),
        ):
            self.train(num_epochs=1)
        self.assertEqual(
            self.wrapper.events, [("validation", 1.0, 1), ("test", 1.0, 100)]
        )
        self.assertEqual(list(self.root.rglob("test_metrics.json")), [])

    def test_empty_holdout_skips_final_evaluation(self) -> None:
        # given
        with h5py.File(self.config.dataset_path, "r+") as file:
            file.attrs["num_rows"] -= file["TEST"].attrs["num_rows"]
            del file["TEST"]
            file.create_group("TEST").attrs["num_rows"] = 0
        # when
        with self.assertLogs(__name__, "INFO") as log:
            run = self.train(num_epochs=1)
        # then
        self.assertEqual(self.wrapper.events, [("validation", 1.0, 1)])
        self.assertFalse((run / "test_metrics.json").exists())
        self.assertIn(
            "Skipping final evaluation because TEST is empty.",
            [record.getMessage() for record in log.records],
        )

    def test_nonfinite_held_out_metrics_never_publish_invalid_json(self) -> None:
        # given
        evaluate = self.wrapper.evaluate

        def nonfinite_test_metric(model, dataloader, split):
            result = evaluate(model, dataloader, split)
            if split == "test":
                result.metrics["unavailable"] = float("nan")
            return result

        # when / then
        with (
            patch.object(self.wrapper, "evaluate", side_effect=nonfinite_test_metric),
            self.assertRaisesRegex(ValueError, "Out of range float"),
        ):
            self.train(num_epochs=1)
        self.assertEqual(len(list(self.root.rglob("best_checkpoint.pth"))), 1)
        self.assertEqual(list(self.root.rglob("test_metrics.json")), [])

    def test_legacy_holdout_reports_the_missing_split(self) -> None:
        # given
        with h5py.File(self.config.dataset_path, "r+") as file:
            file.attrs["num_rows"] -= file["TEST"].attrs["num_rows"]
            del file["TEST"]
        # when
        with self.assertLogs(__name__, "INFO") as log:
            run = self.train(num_epochs=1)
        # then
        self.assertFalse((run / "test_metrics.json").exists())
        self.assertIn(
            "Skipping final evaluation because the dataset has no TEST split.",
            [r.getMessage() for r in log.records],
        )

    def test_policy_final_evaluation_reads_target_only_rows_without_structure_labels(
        self,
    ) -> None:
        # given
        target_path = self.root / "targets.hdf5"
        write_minimal_target_dataset(str(target_path))
        with h5py.File(target_path, "r+") as file:
            file.copy("VALIDATION", "TEST")
            file.attrs["num_rows"] += file["TEST"].attrs["num_rows"]
            file["TEST/num_layers=None/chunk_idx=0/dataset_type"][:] = 2
        # when
        for deferred in (False, True):
            with self.subTest(deferred=deferred):
                run = self.train(
                    dataset_path=str(target_path),
                    training_method="ppo",
                    num_epochs=1,
                    evaluate_test_on_finish=not deferred,
                )
                if deferred:
                    run = self.train(resume_checkpoint_dir=str(run), num_epochs=1)
                # then
                report = json.loads((run / "test_metrics.json").read_text())
                self.assertEqual(report["training_method"], "ppo")
                self.assertEqual(report["num_rows"], 8)
                self.assertEqual(self.wrapper.events[-1], ("test", 1.0, 8))

    def test_nonfinite_validation_or_missing_best_weights_skip_test(self) -> None:
        # given
        with (
            patch.object(
                self.wrapper,
                "evaluate",
                return_value=EvaluationOutput("validation", 0.0, float("nan"), {}),
            ),
            self.assertLogs(__name__, "WARNING") as log,
        ):
            # when
            unselected = self.train(num_epochs=1)
        # then
        self.assertIn(
            "Skipping TEST because no finite validation reward selected a checkpoint.",
            [record.getMessage() for record in log.records],
        )
        self.assertFalse((unselected / "test_metrics.json").exists())
        deferred = self.train(evaluate_test_on_finish=False)
        (deferred / "best_checkpoint.pth").unlink()
        with self.assertLogs(__name__, "WARNING") as log:
            resumed = self.train(resume_checkpoint_dir=str(deferred))
        self.assertIn(
            "Final TEST evaluation requires the missing best_checkpoint.pth.",
            [record.getMessage() for record in log.records],
        )
        self.assertFalse((resumed / "test_metrics.json").exists())

    def test_report_from_a_different_dataset_cannot_skip_test_inference(self) -> None:
        # given
        run = self.train(num_epochs=1)
        path = run / "test_metrics.json"
        previous = json.loads(path.read_text())
        previous["dataset_id"] = "unrelated"
        path.write_text(json.dumps(previous))
        # when
        completed = self.train(resume_checkpoint_dir=str(run), num_epochs=1)
        # then
        self.assertEqual(
            self.wrapper.events,
            [("validation", 1.0, 1), ("test", 1.0, 100), ("test", 1.0, 100)],
        )
        self.assertNotEqual(
            json.loads((completed / "test_metrics.json").read_text())["dataset_id"],
            "unrelated",
        )

    def test_resume_refreshes_missing_upstream_audit_without_repeating_model_inference(
        self,
    ) -> None:
        # given
        upstream = self.root / "upstream.hdf5"
        clear = self.root / "clear.hdf5"
        shutil.copyfile(self.config.dataset_path, clear)
        with h5py.File(clear, "r+") as file:
            file.attrs["dataset_id"] = "clear-parent"
            file.attrs["generator_config_json"] = json.dumps(
                {"min_mean_absolute_difference": 0.0}
            )
        expected_clear = {
            "dataset_path": str(clear),
            "dataset_id": "clear-parent",
            "status": "clear",
            "min_mean_absolute_difference": 0.0,
            "matching_test_rows": 0,
            "audited_test_rows": 100,
            "reference_rows": 1100,
        }
        run = self.train(num_epochs=1, evaluate_test_on_finish=False)
        checkpoint_path = run / "checkpoint.pth"
        state = torch.load(checkpoint_path, weights_only=True)
        state["dataset_metadata"]["upstream_datasets"] = {
            str(upstream): "parent",
            str(clear): "clear-parent",
        }
        torch.save(state, checkpoint_path)
        pending = self.train(resume_checkpoint_dir=str(run), num_epochs=1)
        pending_report = json.loads((pending / "test_metrics.json").read_text())
        shutil.copyfile(self.config.dataset_path, upstream)
        with h5py.File(upstream, "r+") as file:
            file.attrs["dataset_id"] = "parent"
            file.attrs["generator_config_json"] = json.dumps(
                {"min_mean_absolute_difference": 0.05}
            )

        # when
        audited = self.train(resume_checkpoint_dir=str(pending), num_epochs=1)
        report = json.loads((audited / "test_metrics.json").read_text())

        # then
        self.assertEqual(
            pending_report["upstream_overlap"],
            [
                {
                    "dataset_path": str(upstream),
                    "dataset_id": "parent",
                    "status": "source_unavailable",
                },
                expected_clear,
            ],
        )
        self.assertEqual(
            self.wrapper.events, [("validation", 1.0, 1), ("test", 1.0, 100)]
        )
        self.assertEqual(
            report["checkpoint_sha256"], pending_report["checkpoint_sha256"]
        )
        self.assertEqual(
            report["upstream_overlap"],
            [
                {
                    "dataset_path": str(upstream),
                    "dataset_id": "parent",
                    "status": "overlap_found",
                    "min_mean_absolute_difference": 0.05,
                    "matching_test_rows": 100,
                    "audited_test_rows": 100,
                    "reference_rows": 1100,
                },
                expected_clear,
            ],
        )
        with patch(
            "multilayerai.evaluation.inverse_test.audit_upstream_overlap"
        ) as audit:
            cached = self.train(resume_checkpoint_dir=str(audited), num_epochs=1)
        audit.assert_not_called()
        self.assertEqual(json.loads((cached / "test_metrics.json").read_text()), report)


class TestAllInverseEvaluationMethods(unittest.TestCase):
    def test_all_methods_cap_validation_and_evaluate_every_test_example(self) -> None:
        # given
        config = replace(build_configuration("sft", "."), max_eval_batches=1)
        with trainer.RTADataset(
            config.dataset_path,
            cache_data=False,
            dataset_type=trainer.DatasetType.VALIDATION,
        ) as dataset:
            model = build_model(config, dataset)
            loader = DataLoader(Subset(dataset, [0, 1, 2]), batch_size=2, shuffle=False)
            refractive_indices = {
                alias: lambda wavelength: 1.5 for alias in dataset.materials_to_indices
            }
            for method in ("sft", "ppo", "grpo", "dpo"):
                with self.subTest(method=method):
                    wrapper = trainer.build_wrapper(
                        replace(config, training_method=method),
                        model,
                        dataset,
                        refractive_indices,
                    )
                    # when
                    with patch.object(model, "decode", wraps=model.decode) as decode:
                        validation = wrapper.evaluate(model, loader, split="validation")
                        test = wrapper.evaluate(model, loader, split="TEST")
                    # then
                    self.assertEqual(validation.metrics["decode_num_examples"], 2)
                    self.assertEqual(test.metrics["decode_num_examples"], 3)
                    self.assertEqual(decode.call_count, 3)
                    for call in decode.call_args_list:
                        self.assertIs(call.kwargs["greedy"], True)
                        self.assertEqual(call.kwargs["num_samples"], 1)
                    if method == "sft":
                        uncapped_wrapper = trainer.build_wrapper(
                            replace(config, max_eval_batches=None),
                            model,
                            dataset,
                            refractive_indices,
                        )
                        full = uncapped_wrapper.evaluate(model, loader)
                        self.assertEqual(test.loss, full.loss)
                        self.assertEqual(test.metrics, full.metrics)

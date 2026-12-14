import filecmp
import io
import json
import os
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from multilayerai.configuration.transformer_inverse_designer_training_configuration import (
    TransformerInverseDesignerTrainingConfiguration,
)
from multilayerai.dataset.rta_dataset import NormalizationStats, RTADataset
from multilayerai.scripts import train_transformer_inverse_designer
from multilayerai.scripts.train_transformer_inverse_designer import (
    BEST_CHECKPOINT_FILENAME,
    CHECKPOINT_FILENAME,
    VALIDATION_REWARD_SEMANTICS,
    train_model,
)
from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
    AbstractInverseDesignerTrainingWrapper,
    EvaluationOutput,
    TrainingEpochOutput,
    TrainingStepOutput,
)
from multilayerai.utils.checkpoint_loading import load_checkpoint_file
from multilayerai.utils.logging import create_logger
from tests.multilayerai.testutils.asset_paths import get_test_asset_paths


class FixedRewardWrapper(AbstractInverseDesignerTrainingWrapper):
    def __init__(self, validation_reward: Optional[float]) -> None:
        self.validation_reward = validation_reward

    def train_step(
        self, model: Any, batch: Any, global_step: int, epoch_index: int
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
            split=split,
            loss=None,
            validation_reward=self.validation_reward,
            metrics={},
        )

    def state_dict(self) -> Dict[str, Any]:
        return {"optimizer": {}}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        return


class SingleWeightModel(torch.nn.Module):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))


def build_single_batch_dataloaders(
    train_dataset: RTADataset,
    validation_dataset: RTADataset,
    config: TransformerInverseDesignerTrainingConfiguration,
    epoch_index: int = 0,
) -> Tuple[DataLoader, DataLoader]:
    return DataLoader([0], batch_size=1), DataLoader([0], batch_size=1)


def write_source_run(
    run_dir: str,
    best_validation_reward: Optional[float],
    write_best_checkpoint: bool,
) -> None:
    dataset_path, refractive_indices_dir = get_test_asset_paths()
    configuration = TransformerInverseDesignerTrainingConfiguration(
        dataset_path=dataset_path,
        refractive_indices_dir=refractive_indices_dir,
        output_path=run_dir,
        train_batch_size=1,
        eval_batch_size=1,
        num_epochs=2,
        num_workers=0,
        max_seq_len=16,
        checkpoint_interval_epochs=999.0,
        training_method="sft",
    )
    payload = {
        "model_state_dict": {"weight": torch.tensor([3.0])},
        "wrapper_state_dict": {"optimizer": {}},
        "optimizer_state_dict": {},
        "configuration": asdict(configuration),
        "epoch": 0,
        "global_step": 1,
        "steps_per_epoch": 1,
        "shuffle_seed_version": 1,
        "best_validation_reward": best_validation_reward,
        "validation_reward_semantics": VALIDATION_REWARD_SEMANTICS,
    }
    torch.save(payload, os.path.join(run_dir, CHECKPOINT_FILENAME))
    if write_best_checkpoint:
        best_payload = dict(payload)
        best_payload["model_state_dict"] = {"weight": torch.tensor([7.0])}
        torch.save(best_payload, os.path.join(run_dir, BEST_CHECKPOINT_FILENAME))


def resume_source_run(
    source_dir: str,
    resumed_validation_reward: Optional[float],
    num_epochs: int = 2,
    log_level: str = "CRITICAL",
) -> str:
    resume_configuration = TransformerInverseDesignerTrainingConfiguration(
        dataset_path=None,
        refractive_indices_dir=None,
        output_path=None,
        resume_checkpoint_dir=source_dir,
        train_batch_size=1,
        eval_batch_size=1,
        num_epochs=num_epochs,
        num_workers=0,
        max_seq_len=16,
        checkpoint_interval_epochs=999.0,
    )
    with (
        patch.object(
            RTADataset,
            "compute_normalization_stats",
            return_value=NormalizationStats(
                rta_mean=np.zeros(3, dtype=np.float32),
                rta_std=np.ones(3, dtype=np.float32),
            ),
        ),
        patch.object(
            train_transformer_inverse_designer,
            "build_dataloaders",
            side_effect=build_single_batch_dataloaders,
        ),
        patch.object(
            train_transformer_inverse_designer,
            "build_wrapper",
            return_value=FixedRewardWrapper(resumed_validation_reward),
        ),
        patch.object(
            train_transformer_inverse_designer,
            "TransformerInverseDesigner",
            SingleWeightModel,
        ),
        patch.object(
            train_transformer_inverse_designer.RefractiveIndexInfoCsvParser,
            "build_refractive_index_map",
            return_value={},
        ),
    ):
        return train_model(
            config=resume_configuration,
            config_path="in-memory",
            logger=create_logger(level=log_level, stream=io.StringIO()),
        )


class TestEpochProgress(unittest.TestCase):

    def test_zero_cursor_restarts_its_epoch_even_when_step_count_needs_reconstruction(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as source:
            write_source_run(source, None, False)
            path = Path(source) / CHECKPOINT_FILENAME
            checkpoint = torch.load(path, weights_only=True)

            # when / then
            for steps in (0, 1):
                with self.subTest(steps=steps):
                    torch.save(
                        dict(
                            checkpoint,
                            batches_completed_in_epoch=0,
                            steps_per_epoch=steps,
                        ),
                        path,
                    )
                    run = Path(resume_source_run(source, 0.25, num_epochs=1))
                    completed = torch.load(run / CHECKPOINT_FILENAME, weights_only=True)
                    self.assertEqual(
                        (completed["epoch"], completed["global_step"]), (0, 2)
                    )

    def test_completed_final_epoch_reports_the_cursor_and_writes_no_training_checkpoint(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as source:
            write_source_run(source, None, False)
            # when
            with self.assertLogs(level="WARNING") as records:
                run = Path(
                    resume_source_run(source, None, num_epochs=1, log_level="WARNING")
                )
            # then
            self.assertIn(
                "No epochs to run: starting_epoch=1 is >= num_epochs=1.",
                [record.getMessage() for record in records.records],
            )
            self.assertFalse((run / CHECKPOINT_FILENAME).exists())

    def test_optimizer_fallback_requires_both_state_and_parameter_groups(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as source:
            write_source_run(source, None, False)
            path = Path(source) / CHECKPOINT_FILENAME
            checkpoint = torch.load(path, weights_only=True)
            checkpoint["wrapper_state_dict"] = {}
            # when / then
            for incomplete in ({"param_groups": []}, {"state": {}}):
                with self.subTest(optimizer=incomplete):
                    torch.save(dict(checkpoint, optimizer_state_dict=incomplete), path)
                    with self.assertRaises(ValueError) as error:
                        resume_source_run(source, None)
                    self.assertEqual(
                        str(error.exception),
                        "Cannot resume training: checkpoint is missing saved optimizer state.",
                    )

    def test_resume_rejects_a_batch_cursor_outside_the_checkpoint_epoch(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as source:
            write_source_run(source, None, False)
            path = Path(source) / CHECKPOINT_FILENAME
            checkpoint = torch.load(path, weights_only=True)

            # when / then
            for cursor in (-1, 2, True, 0.5):
                with self.subTest(cursor=cursor):
                    torch.save(
                        dict(checkpoint, batches_completed_in_epoch=cursor), path
                    )
                    with self.assertRaises(ValueError) as error:
                        resume_source_run(source, None)
                    self.assertEqual(
                        str(error.exception),
                        "Invalid batches_completed_in_epoch in checkpoint.",
                    )

    def test_changed_batch_size_and_interrupted_validation_resume_exactly(self):
        dataset_path, indices = get_test_asset_paths()
        base_loaders = train_transformer_inverse_designer.build_dataloaders

        def short_loaders(train_dataset, validation_dataset, config, epoch_index):
            return base_loaders(
                Subset(train_dataset, range(6)),
                Subset(validation_dataset, range(2)),
                config,
                epoch_index,
            )

        logger = create_logger(level="CRITICAL", stream=io.StringIO())
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(
                train_transformer_inverse_designer, "build_dataloaders", short_loaders
            ),
        ):
            config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=indices,
                output_path=root,
                max_seq_len=16,
                embedding_size=8,
                decoder_ff_hidden_dim=16,
                decoder_num_heads=2,
                num_decoder_blocks=1,
                num_epochs=1,
                train_batch_size=2,
                eval_batch_size=2,
                checkpoint_interval_epochs=0.5,
            )
            first = train_model(config, "initial", logger)
            second_config = replace(
                config,
                resume_checkpoint_dir=first,
                output_path=str(Path(root) / "baseline"),
                train_batch_size=3,
                num_epochs=3,
            )
            baseline = train_model(second_config, "uninterrupted", logger)
            interrupted_dir = Path(root) / "interrupted"
            with (
                patch.object(
                    train_transformer_inverse_designer.SFTInverseDesignerTrainingWrapper,
                    "evaluate",
                    side_effect=InterruptedError,
                ),
                self.assertRaises(InterruptedError),
            ):
                train_model(
                    replace(second_config, output_path=str(interrupted_dir)),
                    "interrupted-during-validation",
                    logger,
                )

            partial = next(interrupted_dir.iterdir())
            progress = load_checkpoint_file(str(partial / CHECKPOINT_FILENAME), "cpu")
            self.assertEqual(progress["global_step"], 4)
            self.assertEqual(progress["batches_completed_in_epoch"], 1)
            restarted = train_model(
                replace(
                    second_config, resume_checkpoint_dir=str(partial), num_epochs=2
                ),
                "resume-mid-epoch",
                logger,
            )
            final = train_model(
                replace(second_config, resume_checkpoint_dir=restarted),
                "resume-complete-epoch",
                logger,
            )

            def entries(path):
                return json.loads((Path(path) / "metrics.json").read_text())["entries"]

            self.assertEqual(entries(baseline), entries(restarted) + entries(final))
            expected = load_checkpoint_file(
                str(Path(baseline) / CHECKPOINT_FILENAME), "cpu"
            )
            actual = load_checkpoint_file(str(Path(final) / CHECKPOINT_FILENAME), "cpu")
            self.assertEqual(actual["global_step"], 7)
            torch.testing.assert_close(
                actual["model_state_dict"], expected["model_state_dict"], rtol=0, atol=0
            )
            torch.testing.assert_close(
                actual["optimizer_state_dict"],
                expected["optimizer_state_dict"],
                rtol=0,
                atol=0,
            )


class TestCheckpointMaterialRoles(unittest.TestCase):
    def test_resume_preserves_cache_policy_and_weights_only_takes_runtime_mode(
        self,
    ) -> None:
        # given
        saved = TransformerInverseDesignerTrainingConfiguration(
            "source", "indices", "runs", kv_cache=True
        )
        runtime = replace(saved, kv_cache=False)
        # when
        resumed, _ = train_transformer_inverse_designer.apply_resume_overrides(
            saved, runtime
        )
        loaded, overrides = (
            train_transformer_inverse_designer.apply_load_checkpoint_overrides(
                {}, saved, runtime
            )
        )
        # then
        self.assertEqual(resumed.kv_cache, True)
        self.assertEqual(loaded.kv_cache, False)
        self.assertEqual(overrides["kv_cache"], False)

    def test_resume_restores_both_roles_and_weight_loading_can_replace_either(
        self,
    ) -> None:
        # given
        saved = TransformerInverseDesignerTrainingConfiguration(
            "source.hdf5",
            "indices",
            "runs",
            thin_film_materials=["Ag"],
            substrate_materials=["Si"],
        )
        for films, substrates in ((["Au"], None), (None, ["Ge"])):
            with self.subTest(films=films, substrates=substrates):
                runtime = replace(
                    saved, thin_film_materials=films, substrate_materials=substrates
                )
                # when
                resumed, _ = train_transformer_inverse_designer.apply_resume_overrides(
                    saved, runtime
                )
                initialized, _ = (
                    train_transformer_inverse_designer.apply_load_checkpoint_overrides(
                        {}, saved, runtime
                    )
                )
                # then
                self.assertEqual(
                    (resumed.thin_film_materials, resumed.substrate_materials),
                    (["Ag"], ["Si"]),
                )
                self.assertEqual(initialized.thin_film_materials, films or ["Ag"])
                self.assertEqual(initialized.substrate_materials, substrates or ["Si"])


class TestResumedBestCheckpoint(unittest.TestCase):
    def test_legacy_reward_migration_only_resets_incompatible_scores(self):
        config = TransformerInverseDesignerTrainingConfiguration(
            dataset_path=None, refractive_indices_dir=None, output_path=None
        )
        old = {
            "validation_reward_semantics": "configured_reward_with_fallbacks_v1",
            "best_validation_reward": -0.25,
        }
        resolve = (
            train_transformer_inverse_designer.resolve_resumed_best_validation_reward
        )
        self.assertIsNone(resolve(old, replace(config, invalid_penalty=-1.0)))
        self.assertEqual(
            resolve(old, replace(config, invalid_penalty=0.0, unfinished_penalty=0.0)),
            -0.25,
        )
        self.assertEqual(
            resolve(
                old, replace(config, training_method="dpo", reward_mode="band_contrast")
            ),
            -0.25,
        )
        current = dict(old, validation_reward_semantics=VALIDATION_REWARD_SEMANTICS)
        self.assertEqual(resolve(current, replace(config, invalid_penalty=-1.0)), -0.25)

    def test_resume_keeps_source_best_checkpoint_when_resumed_epoch_is_worse(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as source_dir:
            write_source_run(
                source_dir, best_validation_reward=-0.3, write_best_checkpoint=True
            )

            # when
            resumed_dir = resume_source_run(source_dir, resumed_validation_reward=-0.5)

            # then
            resumed_best_path = os.path.join(resumed_dir, BEST_CHECKPOINT_FILENAME)
            self.assertTrue(
                filecmp.cmp(
                    os.path.join(source_dir, BEST_CHECKPOINT_FILENAME),
                    resumed_best_path,
                    shallow=False,
                )
            )
            resumed_best = load_checkpoint_file(resumed_best_path, map_location="cpu")
            self.assertEqual(resumed_best["best_validation_reward"], -0.3)
            self.assertEqual(resumed_best["epoch"], 0)
            torch.testing.assert_close(
                resumed_best["model_state_dict"]["weight"], torch.tensor([7.0])
            )

    def test_resume_replaces_copied_best_checkpoint_when_resumed_epoch_improves(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as source_dir:
            write_source_run(
                source_dir, best_validation_reward=-0.3, write_best_checkpoint=True
            )

            # when
            resumed_dir = resume_source_run(source_dir, resumed_validation_reward=-0.1)

            # then
            resumed_best = load_checkpoint_file(
                os.path.join(resumed_dir, BEST_CHECKPOINT_FILENAME),
                map_location="cpu",
            )
            self.assertAlmostEqual(resumed_best["best_validation_reward"], -0.1)
            self.assertEqual(resumed_best["epoch"], 1)
            torch.testing.assert_close(
                resumed_best["model_state_dict"]["weight"], torch.tensor([3.0])
            )

    def test_resume_without_source_best_reward_saves_resumed_epoch_as_best(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as source_dir:
            write_source_run(
                source_dir, best_validation_reward=None, write_best_checkpoint=True
            )

            # when
            resumed_dir = resume_source_run(source_dir, resumed_validation_reward=-0.5)

            # then
            resumed_best = load_checkpoint_file(
                os.path.join(resumed_dir, BEST_CHECKPOINT_FILENAME),
                map_location="cpu",
            )
            self.assertAlmostEqual(resumed_best["best_validation_reward"], -0.5)
            self.assertEqual(resumed_best["epoch"], 1)
            torch.testing.assert_close(
                resumed_best["model_state_dict"]["weight"], torch.tensor([3.0])
            )

    def test_resume_without_any_reward_still_writes_a_best_checkpoint(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as source_dir:
            write_source_run(
                source_dir, best_validation_reward=None, write_best_checkpoint=False
            )

            # when
            resumed_dir = resume_source_run(source_dir, resumed_validation_reward=None)

            # then
            resumed_best = load_checkpoint_file(
                os.path.join(resumed_dir, BEST_CHECKPOINT_FILENAME),
                map_location="cpu",
            )
            self.assertIsNone(resumed_best["best_validation_reward"])
            self.assertEqual(resumed_best["epoch"], 1)

    def test_resume_without_source_best_reward_ignores_the_source_best_file(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as source_dir:
            write_source_run(
                source_dir, best_validation_reward=None, write_best_checkpoint=True
            )

            # when
            resumed_dir = resume_source_run(source_dir, resumed_validation_reward=None)

            # then
            resumed_best = load_checkpoint_file(
                os.path.join(resumed_dir, BEST_CHECKPOINT_FILENAME),
                map_location="cpu",
            )
            self.assertIsNone(resumed_best["best_validation_reward"])
            self.assertEqual(resumed_best["epoch"], 1)
            torch.testing.assert_close(
                resumed_best["model_state_dict"]["weight"], torch.tensor([3.0])
            )

    def test_resume_with_no_epochs_left_copies_no_best_checkpoint(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as source_dir:
            write_source_run(
                source_dir, best_validation_reward=-0.3, write_best_checkpoint=True
            )

            # when
            resumed_dir = resume_source_run(
                source_dir, resumed_validation_reward=-0.5, num_epochs=1
            )

            # then
            self.assertEqual(
                sorted(os.listdir(resumed_dir)),
                ["configuration.json", "resume_overrides.json"],
            )

    def test_resume_warns_when_the_source_best_checkpoint_is_missing(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as source_dir:
            write_source_run(
                source_dir, best_validation_reward=-0.3, write_best_checkpoint=False
            )

            # when
            with self.assertLogs(level="WARNING") as captured_logs:
                resume_source_run(
                    source_dir, resumed_validation_reward=-0.5, log_level="WARNING"
                )

            # then
            warnings = [
                record.getMessage()
                for record in captured_logs.records
                if record.levelname == "WARNING"
            ]
            self.assertIn(
                f"{source_dir} has no {BEST_CHECKPOINT_FILENAME}; this run writes one "
                "only after beating the restored best validation reward -0.3.",
                warnings,
            )

    def test_resume_without_source_best_file_saves_best_only_on_improvement(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as source_dir:
            write_source_run(
                source_dir, best_validation_reward=-0.3, write_best_checkpoint=False
            )

            # when
            resumed_dir = resume_source_run(source_dir, resumed_validation_reward=-0.5)

            # then
            self.assertFalse(
                os.path.exists(os.path.join(resumed_dir, BEST_CHECKPOINT_FILENAME))
            )
            resumed_checkpoint = load_checkpoint_file(
                os.path.join(resumed_dir, CHECKPOINT_FILENAME), map_location="cpu"
            )
            self.assertEqual(resumed_checkpoint["best_validation_reward"], -0.3)


if __name__ == "__main__":
    unittest.main()

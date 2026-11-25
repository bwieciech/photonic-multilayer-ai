import json
import logging
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest.mock import Mock, patch

import torch

from multilayerai.configuration.transformer_inverse_designer_training_configuration import (
    TransformerInverseDesignerTrainingConfiguration,
)
from multilayerai.dataset import (
    DatasetType,
    RTADataset,
    RTADatasetMode,
    RTATargetSample,
)
from multilayerai.scripts import train_transformer_inverse_designer as trainer
from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
    TrainingStepOutput,
)
from tests.multilayerai.scripts.test_train_transformer_inverse_designer_resume import (
    FixedRewardWrapper,
)
from tests.multilayerai.testutils.refractive_index_fixtures import (
    make_minimal_refractive_index_dir,
)
from tests.multilayerai.testutils.target_dataset_fixtures import (
    write_minimal_target_dataset,
)


class CountingWrapper(FixedRewardWrapper):
    def train_step(
        self,
        model: torch.nn.Module,
        batch: RTATargetSample,
        global_step: int,
        epoch_index: int,
    ) -> TrainingStepOutput:
        return TrainingStepOutput(
            loss=global_step + 0.25,
            metrics={"epoch": float(epoch_index)},
            num_examples=len(batch.target_rta),
            global_step=global_step,
        )


class TestInverseTrainingArtifacts(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        data = self.root / "targets.hdf5"
        write_minimal_target_dataset(
            str(data), train_chunk_rows=[3], validation_chunk_rows=[2]
        )
        materials = make_minimal_refractive_index_dir(
            {"Ge": (4, 0.1), "Si": (3.4, 0.0)}
        )
        self.addCleanup(materials.cleanup)
        self.config = TransformerInverseDesignerTrainingConfiguration(
            dataset_path=str(data),
            refractive_indices_dir=materials.name,
            output_path=str(self.root / "runs"),
            training_method="grpo",
            train_batch_size=1,
            eval_batch_size=2,
            num_workers=0,
            cache_data=True,
            embedding_size=8,
            decoder_num_heads=2,
            decoder_ff_hidden_dim=16,
            num_decoder_blocks=1,
            num_encoder_blocks=1,
            encoder_num_heads=2,
            encoder_ff_hidden_dim=16,
            is_fan=True,
            fan_p_ratio=0.125,
            activation="tanh",
            use_layer_norm=False,
            transformer_norm_style="pre",
            seed=17,
            max_seq_len=8,
            num_epochs=1,
            checkpoint_interval_epochs=0.5,
        )
        self.logger = logging.getLogger(__name__)

    def run_and_check_artifacts(
        self,
        config: TransformerInverseDesignerTrainingConfiguration,
        name: str,
        reward: float,
        first_step: int,
        epoch: int,
    ) -> Path:
        destination = Path(config.output_path) / name
        destination.mkdir(parents=True)
        source = f"{name}.json"
        wrapper = Mock(wraps=CountingWrapper(reward))
        saved = []
        write = trainer.save_checkpoint
        move = torch.nn.Module.to

        def capture(**kwargs):
            result = write(**kwargs)
            saved.append((Path(result).name, torch.load(result, weights_only=True)))
            return result

        with (
            patch.object(trainer.uuid, "uuid4") as identifier,
            patch.object(trainer, "RTADataset", wraps=RTADataset) as dataset_factory,
            patch.object(
                trainer,
                "TransformerInverseDesigner",
                wraps=trainer.TransformerInverseDesigner,
            ) as model_factory,
            patch.object(
                trainer, "build_wrapper", return_value=wrapper
            ) as wrapper_factory,
            patch.object(
                torch.nn.Module, "to", autospec=True, side_effect=move
            ) as move_model,
            patch.object(
                trainer, "set_rng_state", wraps=trainer.set_rng_state
            ) as restore,
            patch.object(trainer, "save_checkpoint", side_effect=capture),
            self.assertLogs(self.logger, "INFO") as records,
        ):
            identifier.return_value.hex = name
            result = Path(trainer.train_model(config, source, self.logger))

        self.assertEqual(result, destination)
        self.assertEqual(move_model.call_args.args[1], torch.device("cpu"))
        messages = [record.getMessage() for record in records.records]
        self.check_run_settings(config, result, source, epoch, reward, messages)
        self.check_model_inputs(config, dataset_factory, model_factory, wrapper_factory)
        self.check_intermediate_checkpoint(config, saved, restore, first_step)
        self.check_epoch_outputs(config, result, first_step, epoch, reward)
        self.assertEqual(
            [call.kwargs["global_step"] for call in wrapper.train_step.call_args_list],
            list(range(first_step, first_step + 3)),
        )
        self.assertEqual(
            [call.kwargs["epoch_index"] for call in wrapper.train_step.call_args_list],
            [epoch] * 3,
        )
        self.assertEqual(wrapper.evaluate.call_args.kwargs["split"], "validation")
        self.assertEqual(
            len(wrapper.evaluate.call_args.kwargs["dataloader"].dataset), 2
        )
        return result

    def check_run_settings(
        self,
        config: TransformerInverseDesignerTrainingConfiguration,
        result: Path,
        source: str,
        epoch: int,
        reward: float,
        messages: List[str],
    ) -> None:
        self.assertEqual(
            json.loads((result / "configuration.json").read_text()), asdict(config)
        )
        for message in (
            f"Using configuration from {source}",
            f"Run directory: {result}",
            f"Epoch {epoch+1}/{config.num_epochs}",
            f"Training finished. Best validation_reward: {reward}",
        ):
            self.assertIn(message, messages)
        for prefix, label, active in (
            ("resume", "Resume", bool(config.resume_checkpoint_dir)),
            ("load_checkpoint", "Load-checkpoint", bool(config.load_checkpoint_dir)),
        ):
            path = result / f"{prefix}_overrides.json"
            self.assertEqual(path.is_file(), active)
            if active:
                overrides = json.loads(path.read_text())
                self.assertEqual(overrides["num_epochs"], config.num_epochs)
                self.assertIn(f"{label} overrides: {overrides}", messages)
            else:
                self.assertFalse(
                    any(line.startswith(f"{label} overrides:") for line in messages)
                )

    def check_model_inputs(
        self,
        config: TransformerInverseDesignerTrainingConfiguration,
        dataset_factory: Mock,
        model_factory: Mock,
        wrapper_factory: Mock,
    ) -> None:
        self.assertEqual(
            [call.args for call in dataset_factory.call_args_list],
            [
                (config.dataset_path, True, DatasetType.TRAIN),
                (config.dataset_path, True, DatasetType.VALIDATION),
            ],
        )
        self.assertEqual(
            [call.kwargs for call in dataset_factory.call_args_list],
            [{"mode": RTADatasetMode.TARGETS}] * 2,
        )
        for key in (
            "activation",
            "is_fan",
            "fan_p_ratio",
            "use_layer_norm",
            "transformer_norm_style",
            "num_encoder_blocks",
            "encoder_num_heads",
            "encoder_ff_hidden_dim",
        ):
            self.assertEqual(model_factory.call_args.kwargs[key], getattr(config, key))
        self.assertEqual(
            wrapper_factory.call_args.kwargs["refractive_indices_by_alias"]["Air"](5.0),
            1.00027,
        )

    def check_intermediate_checkpoint(
        self,
        config: TransformerInverseDesignerTrainingConfiguration,
        saved: List[Tuple[str, Dict[str, Any]]],
        restore: Mock,
        first_step: int,
    ) -> None:
        self.assertEqual(restore.call_count, int(bool(config.resume_checkpoint_dir)))
        checkpoints = [
            state
            for filename, state in saved
            if filename == trainer.CHECKPOINT_FILENAME
        ]
        intermediate = [
            state for state in checkpoints if state["batches_completed_in_epoch"] < 3
        ]
        self.assertEqual(len(intermediate), 1)
        self.assertEqual(
            intermediate[0]["dataset_metadata"]["materials_to_indices"],
            {"Ge": 0, "Si": 1, "Air": 2},
        )
        prior_best = None
        if config.resume_checkpoint_dir:
            before = torch.load(
                Path(config.resume_checkpoint_dir) / trainer.CHECKPOINT_FILENAME,
                weights_only=True,
            )
            prior_best = before["best_validation_reward"]
            torch.testing.assert_close(
                restore.call_args.args[0]["torch_cpu"], before["rng_state"]["torch_cpu"]
            )
        self.assertEqual(intermediate[0]["best_validation_reward"], prior_best)
        step = intermediate[0]["global_step"]
        self.assertEqual(step, first_step + (2 if first_step % 2 == 0 else 1))
        self.assertEqual(
            intermediate[0]["epoch_totals"]["num_steps"], step - first_step
        )
        self.assertEqual(
            intermediate[0]["epoch_totals"]["num_examples"], step - first_step
        )

    def check_epoch_outputs(
        self,
        config: TransformerInverseDesignerTrainingConfiguration,
        result: Path,
        first_step: int,
        epoch: int,
        reward: float,
    ) -> None:
        for filename in (trainer.CHECKPOINT_FILENAME, trainer.BEST_CHECKPOINT_FILENAME):
            state = torch.load(result / filename, weights_only=True)
            self.assertEqual(
                (
                    state["epoch"],
                    state["global_step"],
                    state["steps_per_epoch"],
                    state["batches_completed_in_epoch"],
                ),
                (epoch, first_step + 3, 3, 3),
            )
            self.assertEqual(state["best_validation_reward"], reward)
            self.assertEqual(state["configuration"], asdict(config))
            self.assertEqual(
                state["dataset_metadata"]["materials_to_indices"],
                {"Ge": 0, "Si": 1, "Air": 2},
            )
        metrics = json.loads((result / "metrics.json").read_text())["entries"][-1]
        self.assertEqual(metrics["global_step"], first_step + 3)
        self.assertEqual(metrics["train"]["loss"], first_step + 1.25)
        self.assertEqual(metrics["validation"]["validation_reward"], reward)

    def test_fresh_warm_and_resumed_runs_publish_their_effective_settings_and_progress(
        self,
    ) -> None:
        # given / when
        fresh = self.run_and_check_artifacts(self.config, "fresh", 0.25, 0, 0)
        warm_config = replace(self.config, load_checkpoint_dir=str(fresh))
        warm = self.run_and_check_artifacts(warm_config, "warm", 0.5, 0, 0)
        source = torch.load(fresh / trainer.CHECKPOINT_FILENAME, weights_only=True)
        del source["global_step"]
        torch.save(source, fresh / trainer.CHECKPOINT_FILENAME)
        resumed = replace(self.config, resume_checkpoint_dir=str(fresh), num_epochs=2)
        self.run_and_check_artifacts(resumed, "resumed", 0.75, 0, 1)

        # then
        self.assertEqual(
            json.loads((warm / "load_checkpoint_source.json").read_text()),
            {"load_checkpoint_dir": str(fresh)},
        )

    def test_cuda_checkpoint_loading_and_specialist_resume_diagnostic(self) -> None:
        # given
        specialist = {"resolved_configuration": {"target_name": "notch"}}
        for field in ("resume_checkpoint_dir", "load_checkpoint_dir"):
            options = replace(self.config, **{field: "saved"})
            with (
                self.subTest(mode=field),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(
                    trainer, "load_checkpoint", return_value=specialist
                ) as load,
            ):
                # when
                with self.assertRaises(ValueError) as error:
                    trainer.train_model(options, "config.json", self.logger)
                # then
                load.assert_called_once_with("saved", device=torch.device("cuda"))
                if field == "resume_checkpoint_dir":
                    self.assertEqual(
                        str(error.exception),
                        "A per-target checkpoint cannot resume full-dataset training. "
                        "Use load_checkpoint_dir to initialize a new training run from its weights.",
                    )
                else:
                    self.assertIn("configuration is missing", str(error.exception))

    def test_equal_and_unavailable_rewards_keep_the_earliest_best_checkpoint(
        self,
    ) -> None:
        # given
        config = replace(self.config, num_epochs=2, checkpoint_interval_epochs=0.1)
        for reward in (None, 0.0):
            wrapper = Mock(wraps=CountingWrapper(reward))

            # when
            with (
                self.subTest(reward=reward),
                patch.object(trainer, "build_wrapper", return_value=wrapper),
                patch.object(
                    trainer, "save_checkpoint", wraps=trainer.save_checkpoint
                ) as save,
            ):
                run = Path(trainer.train_model(config, "repeat.json", self.logger))

            # then
            best = torch.load(run / trainer.BEST_CHECKPOINT_FILENAME, weights_only=True)
            latest = torch.load(run / trainer.CHECKPOINT_FILENAME, weights_only=True)
            self.assertEqual(
                (
                    best["epoch"],
                    best["batches_completed_in_epoch"],
                    best["best_validation_reward"],
                ),
                (0, 3, reward),
            )
            self.assertEqual((latest["epoch"], latest["global_step"]), (1, 6))
            self.assertEqual(best["dataset_metadata"], latest["dataset_metadata"])
            self.assertEqual(
                [
                    call.kwargs["global_step"]
                    for call in save.call_args_list
                    if call.kwargs["filename"] == trainer.CHECKPOINT_FILENAME
                ],
                list(range(1, 7)),
            )
            self.assertEqual(
                [
                    call.kwargs["epoch_index"]
                    for call in wrapper.train_step.call_args_list
                ],
                [0, 0, 0, 1, 1, 1],
            )

    def test_embedded_dataset_identity_is_required_even_if_the_original_file_is_gone(
        self,
    ) -> None:
        # given
        fresh = self.run_and_check_artifacts(self.config, "before-move", 0.25, 0, 0)
        path = fresh / trainer.CHECKPOINT_FILENAME
        state = torch.load(path, weights_only=True)
        state["configuration"]["dataset_path"] = str(self.root / "missing.hdf5")
        state["dataset_metadata"]["wavelengths_um"][0] += 1
        torch.save(state, path)

        # when / then
        with self.assertRaisesRegex(ValueError, "wavelengths_um"):
            trainer.train_model(
                replace(self.config, load_checkpoint_dir=str(fresh)),
                "moved.json",
                self.logger,
            )

        # Older checkpoints can recover their identity from the original dataset.
        del state["dataset_metadata"]
        alternate = self.root / "different-grid.hdf5"
        write_minimal_target_dataset(str(alternate), num_wavelengths=7)
        state["configuration"]["dataset_path"] = str(alternate)
        torch.save(state, path)
        with self.assertRaisesRegex(ValueError, "wavelengths_um"):
            trainer.train_model(
                replace(self.config, load_checkpoint_dir=str(fresh)),
                "legacy.json",
                self.logger,
            )

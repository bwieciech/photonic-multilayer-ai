import json
import sys
import tempfile
import unittest
from collections import defaultdict
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, replace
from io import StringIO
from pathlib import Path
from unittest.mock import call, patch

import h5py
import numpy as np
import torch

from multilayerai.configuration.dataset_configuration import DatasetConfiguration
from multilayerai.configuration.transformer_rta_predictor_training_configuration import (
    TransformerRTAPredictorTrainingConfiguration,
)
from multilayerai.dataset import DatasetType, RTADataset
from multilayerai.training.per_target.metadata import build_dataset_metadata
from multilayerai.scripts.generate_static_dataset import (
    create_dataset_file_if_missing,
    write_data,
)
from multilayerai.scripts import train_rta_predictor_model
from multilayerai.scripts.train_rta_predictor_model import main


class TestForwardTrainingResume(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.dataset = self.directory / "static.hdf5"
        # 29 physical layers, two boundary media, and two delimiters = 33 tokens.
        n_layers = 29
        materials = np.tile([0, 1], 16)[: n_layers + 2][None, :]
        thicknesses = np.full(materials.shape, 0.12)
        rta = np.full((1, 2, 3), 1 / 3)
        with h5py.File(self.dataset, "w") as f, redirect_stdout(StringIO()):
            create_dataset_file_if_missing(
                f,
                [3.0, 4.0],
                DatasetConfiguration("", "", num_layers_hi=n_layers),
                {"Air": 0, "A": 1},
            )
            for split in DatasetType:
                write_data(f, n_layers, 0, 2, split, materials, thicknesses, rta)

    def run_training(
        self, name, *, trust_legacy=False, cuda_available=False, **changes
    ):
        output = self.directory / name
        settings = {
            "dataset_path": str(self.dataset),
            "output_path": str(output),
            "embedding_size": 8,
            "ff_hidden_dim": 8,
            "num_heads": 2,
            "num_encoder_blocks": 1,
            "batch_size": 1,
            "validation_batch_size": 1,
            "num_epochs": 1,
            **changes,
        }
        config_path = self.directory / "test.json"
        config_path.write_text(json.dumps(settings))
        arguments = ["train", "--config-path", str(config_path)]
        if trust_legacy:
            arguments.append("--trust-legacy-checkpoint")
        with (
            patch.object(sys, "argv", arguments),
            patch("torch.cuda.is_available", return_value=cuda_available),
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()),
        ):
            main()
        return next(output.iterdir())

    def test_cli_describes_the_required_config_and_trusted_checkpoint_switch(
        self,
    ) -> None:
        # given / when
        output = StringIO()
        with (
            patch.object(sys, "argv", ["train", "--help"]),
            redirect_stdout(output),
            self.assertRaises(SystemExit) as help_exit,
        ):
            main()
        errors = StringIO()
        with (
            patch.object(sys, "argv", ["train"]),
            redirect_stderr(errors),
            self.assertRaises(SystemExit) as missing,
        ):
            main()

        # then
        help_text = " ".join(output.getvalue().split())
        self.assertEqual(help_exit.exception.code, 0)
        paragraphs = [
            " ".join(section.split()) for section in output.getvalue().split("\n\n")
        ]
        self.assertIn(
            "Train a forward model to predict R/T/A spectra from multilayer structures.",
            paragraphs,
        )
        for description in (
            "--config-path CONFIG_PATH Path to a predictor training configuration JSON file.",
            "--trust-legacy-checkpoint Allow loading a trusted older predictor checkpoint containing pickled Python objects.",
        ):
            self.assertIn(description, help_text)
        self.assertEqual(missing.exception.code, 2)
        self.assertIn("required: --config-path", errors.getvalue())

    def test_resume_accepts_equivalent_depth_sequences_and_rejects_an_explicit_activation_change_by_default(
        self,
    ) -> None:
        # given
        config = TransformerRTAPredictorTrainingConfiguration(
            str(self.dataset), "runs", num_encoder_blocks=(0, 2), activation="tanh"
        )
        with RTADataset(
            str(self.dataset), cache_data=False, dataset_type=DatasetType.TRAIN
        ) as dataset:
            saved = {
                "configuration": dict(asdict(config), num_encoder_blocks=[0, 2]),
                "dataset_metadata": build_dataset_metadata(dataset),
            }

            # when / then
            self.assertEqual(
                train_rta_predictor_model.validate_resume_configuration(
                    saved, "", config, dataset
                ),
                config,
            )
            with self.assertRaises(ValueError) as error:
                train_rta_predictor_model.validate_resume_configuration(
                    saved, "", replace(config, activation="relu"), dataset
                )
            self.assertEqual(
                str(error.exception),
                "Checkpoint architecture mismatch for activation: 'tanh' != 'relu'.",
            )

    def test_programmatic_resume_rejects_a_changed_position_type_by_default(
        self,
    ) -> None:
        # given
        run = self.run_training("sinusoidal", position_embedding_type="sinusoidal")
        checkpoint = torch.load(run / "checkpoint.pth", weights_only=True)
        config = TransformerRTAPredictorTrainingConfiguration(
            **{
                **checkpoint["configuration"],
                "position_embedding_type": "learned_absolute",
                "resume_checkpoint_dir": str(run),
            }
        )
        with (
            RTADataset(
                str(self.dataset), cache_data=False, dataset_type=DatasetType.TRAIN
            ) as train,
            RTADataset(
                str(self.dataset), cache_data=False, dataset_type=DatasetType.VALIDATION
            ) as validation,
        ):
            # when / then
            with self.assertRaisesRegex(
                ValueError, "architecture mismatch for position_embedding_type"
            ):
                train_rta_predictor_model.validate_resume_configuration(
                    checkpoint, str(run), config, train
                )
            with self.assertRaisesRegex(
                ValueError, "architecture mismatch for position_embedding_type"
            ):
                train_rta_predictor_model.train_configured_predictor(
                    config,
                    train,
                    validation,
                    trust_legacy_checkpoint=False,
                    inherit_activation=False,
                )

    def test_resume_rejects_a_changed_fourier_architecture_or_ratio(self) -> None:
        # given
        config = TransformerRTAPredictorTrainingConfiguration(
            str(self.dataset), "runs", is_fanformer=True, fan_p_ratio=0.25
        )
        with RTADataset(
            str(self.dataset), cache_data=False, dataset_type=DatasetType.TRAIN
        ) as dataset:
            checkpoint = {
                "configuration": asdict(config),
                "dataset_metadata": build_dataset_metadata(dataset),
            }
            for field, value in (("is_fanformer", False), ("fan_p_ratio", 0.375)):
                requested = replace(config, **{field: value})

                # when / then
                with (
                    self.subTest(field=field),
                    self.assertRaisesRegex(
                        ValueError, f"architecture mismatch for {field}"
                    ),
                ):
                    train_rta_predictor_model.validate_resume_configuration(
                        checkpoint, "", requested, dataset
                    )

    def test_gpu_resume_restores_rng_splits_history_and_optimizer_overrides(
        self,
    ) -> None:
        # given
        architecture = dict(
            activation="tanh",
            is_fanformer=True,
            fan_p_ratio=0.125,
            use_layer_norm=True,
            transformer_norm_style="pre",
        )
        original = self.run_training("configured", **architecture)
        (original / "configuration.json").unlink()
        prior = torch.load(original / "checkpoint.pth", weights_only=True)
        (original / "metrics.json").write_text(
            json.dumps(
                {
                    "training_losses": {"1": 0.25, "2": 99.0},
                    "validation_losses": {"1": 0.5, "2": 88.0},
                }
            )
        )
        destination = self.directory / "continue" / "existing"
        destination.mkdir(parents=True)
        filename = original / "checkpoint.pth"
        load_cpu = torch.load

        def read_on_cpu(path, *, map_location, weights_only):
            return load_cpu(path, map_location="cpu", weights_only=weights_only)

        # when
        with (
            patch.object(
                train_rta_predictor_model, "RTADataset", wraps=RTADataset
            ) as data,
            patch.object(
                train_rta_predictor_model,
                "TransformerRTAPredictor",
                wraps=train_rta_predictor_model.TransformerRTAPredictor,
            ) as model,
            patch.object(
                torch.nn.Module,
                "to",
                autospec=True,
                side_effect=lambda instance, device: instance,
            ) as move,
            patch.object(torch, "load", side_effect=read_on_cpu) as load,
            patch.object(torch, "set_rng_state", wraps=torch.set_rng_state) as restore,
            patch.object(train_rta_predictor_model.uuid, "uuid4") as run_id,
            patch.object(train_rta_predictor_model, "train_model") as train,
        ):
            run_id.return_value.hex = destination.name
            result = self.run_training(
                "continue",
                cuda_available=True,
                resume_checkpoint_dir=str(original),
                cache_data=True,
                num_epochs=2,
                learning_rate=0.023,
                weight_decay=0.067,
                **architecture,
            )

        # then
        self.assertEqual(result, destination)
        load.assert_called_once_with(
            str(filename), map_location="cuda", weights_only=True
        )
        self.assertEqual(
            data.call_args_list,
            [
                call(
                    str(self.dataset), cache_data=True, dataset_type=DatasetType.TRAIN
                ),
                call(
                    str(self.dataset),
                    cache_data=True,
                    dataset_type=DatasetType.VALIDATION,
                ),
            ],
        )
        for key, value in architecture.items():
            self.assertEqual(model.call_args.kwargs[key], value)
        self.assertEqual(move.call_args.args[1], "cuda")
        torch.testing.assert_close(restore.call_args.args[0], prior["torch_rng_state"])
        arguments = train.call_args.kwargs
        self.assertEqual(arguments["device"], "cuda")
        self.assertEqual(arguments["training_losses"], {1: 0.25})
        self.assertEqual(arguments["validation_losses"], {1: 0.5})
        self.assertEqual(arguments["optimizer"].param_groups[0]["lr"], 0.023)
        self.assertEqual(arguments["optimizer"].param_groups[0]["weight_decay"], 0.067)

    def test_legacy_model_and_optimizer_resume_from_saved_run_configuration(
        self,
    ) -> None:
        # given
        with patch.object(
            train_rta_predictor_model,
            "train_model",
            wraps=train_rta_predictor_model.train_model,
        ) as training:
            original = self.run_training(
                "legacy-objects",
                activation="tanh",
                position_embedding_type="learned_absolute",
            )
        torch.save(
            {
                "model": training.call_args.args[0],
                "optimizer": training.call_args.kwargs["optimizer"],
                "epoch": 1,
            },
            original / "checkpoint.pth",
        )

        # when
        resumed = self.run_training(
            "continued-objects",
            trust_legacy=True,
            resume_checkpoint_dir=str(original),
            num_epochs=2,
        )

        # then
        saved = torch.load(resumed / "checkpoint.pth", weights_only=True)
        self.assertEqual(saved["configuration"]["activation"], "tanh")
        self.assertEqual(
            saved["configuration"]["position_embedding_type"], "learned_absolute"
        )
        self.assertEqual(saved["epoch"], 2)
        for state in saved["optimizer_state_dict"]["state"].values():
            self.assertEqual(state["step"].item(), 2)

    def test_resume_rejects_positional_capacity_one_short_of_the_dataset(self) -> None:
        # given
        for mode, key in (
            ("learned_absolute", "positional_embedder.W"),
            ("sinusoidal", "positional_embedder._encoding"),
        ):
            with self.subTest(mode=mode):
                original = self.run_training(
                    f"short-{mode}", position_embedding_type=mode
                )
                path = original / "checkpoint.pth"
                saved = torch.load(path, weights_only=True)
                positions = saved["model_state_dict"][key]
                saved["model_state_dict"][key] = positions[..., :-1, :]
                torch.save(saved, path)

                # when / then
                with self.assertRaises(ValueError) as error:
                    self.run_training("rejected", resume_checkpoint_dir=str(original))
                self.assertEqual(
                    str(error.exception),
                    "Checkpoint positional capacity 32 cannot accommodate dataset sequences of length 33.",
                )

    def test_long_stack_and_equal_shape_incompatible_resumes(self):
        run = self.run_training("initial", position_embedding_type="learned_absolute")
        checkpoint = torch.load(run / "checkpoint.pth", weights_only=True)
        self.assertEqual(
            checkpoint["model_state_dict"]["positional_embedder.W"].shape[-2], 33
        )
        resume = {"resume_checkpoint_dir": str(run), "num_epochs": 2}
        with self.assertRaisesRegex(ValueError, "num_heads"):
            self.run_training("heads", num_heads=4, **resume)
        with h5py.File(self.dataset, "a") as f:
            f.attrs.modify("wavelengths_um", [3.0, 5.0])
        with self.assertRaisesRegex(ValueError, "wavelengths_um"):
            self.run_training("grid", **resume)
        with h5py.File(self.dataset, "a") as f:
            f.attrs.modify("wavelengths_um", [3.0, 4.0])
            f.attrs.modify("materials_to_indices", json.dumps({"Air": 1, "A": 0}))
            f.attrs.modify("indices_to_materials", json.dumps({1: "Air", 0: "A"}))
        with self.assertRaisesRegex(ValueError, "materials_to_indices"):
            self.run_training("materials", **resume)

    def test_resumed_predictors_match_uninterrupted_training_for_all_position_types(
        self,
    ) -> None:
        # given
        for mode in ("rope", "learned_absolute", "sinusoidal"):
            with self.subTest(mode=mode):
                options = {} if mode == "rope" else {"position_embedding_type": mode}
                torch.manual_seed(29)
                full = self.run_training(f"full-{mode}", num_epochs=2, **options)
                torch.manual_seed(29)
                initial = self.run_training(f"first-{mode}", **options)

                # when
                resumed = self.run_training(
                    f"continued-{mode}",
                    resume_checkpoint_dir=str(initial),
                    num_epochs=2,
                )

                # then
                expected = torch.load(full / "checkpoint.pth", weights_only=True)
                actual = torch.load(resumed / "checkpoint.pth", weights_only=True)
                settings = json.loads((resumed / "configuration.json").read_text())
                self.assertEqual(settings["position_embedding_type"], mode)
                self.assertEqual(
                    actual["configuration"]["position_embedding_type"], mode
                )
                self.assertEqual(
                    "positional_embedder.W" in actual["model_state_dict"],
                    mode == "learned_absolute",
                )
                torch.testing.assert_close(
                    actual["model_state_dict"],
                    expected["model_state_dict"],
                    rtol=0,
                    atol=0,
                )
                with self.assertRaisesRegex(
                    ValueError, "architecture mismatch for position_embedding_type"
                ):
                    self.run_training(
                        "changed",
                        resume_checkpoint_dir=str(initial),
                        position_embedding_type=(
                            "learned_absolute" if mode == "rope" else "rope"
                        ),
                    )

    def test_fresh_run_defaults_to_gelu_and_resume_inherits_an_explicit_activation(
        self,
    ) -> None:
        # given
        fresh = self.run_training("fresh", weight_decay=0.073)
        original = self.run_training("original", activation="tanh")

        # when
        resumed = self.run_training(
            "resumed", resume_checkpoint_dir=str(original), num_epochs=2
        )

        # then
        for run, expected in ((fresh, "gelu"), (resumed, "tanh")):
            with self.subTest(expected=expected):
                self.assertEqual(
                    json.loads((run / "configuration.json").read_text())["activation"],
                    expected,
                )
                checkpoint = torch.load(run / "checkpoint.pth", weights_only=True)
                self.assertEqual(checkpoint["configuration"]["activation"], expected)
                self.assertEqual(
                    checkpoint["optimizer_state_dict"]["param_groups"][0][
                        "weight_decay"
                    ],
                    checkpoint["configuration"]["weight_decay"],
                )

    def test_resuming_an_implicit_relu_checkpoint_preserves_relu_and_rejects_an_explicit_change(
        self,
    ) -> None:
        # given
        original = self.run_training("legacy", activation="relu")
        path = original / "checkpoint.pth"
        checkpoint = torch.load(path, weights_only=True)
        del checkpoint["configuration"]["activation"]
        torch.save(checkpoint, path)
        resume = dict(resume_checkpoint_dir=str(original), num_epochs=2)

        # when
        resumed = self.run_training("resumed", **resume)

        # then
        self.assertEqual(
            json.loads((resumed / "configuration.json").read_text())["activation"],
            "relu",
        )
        with self.assertRaisesRegex(ValueError, "architecture mismatch for activation"):
            self.run_training("changed", activation="gelu", **resume)

    def test_resume_counts_cumulative_progress_and_selects_subthreshold_best(
        self,
    ) -> None:
        # given
        settings = dict(
            early_stopping_epochs_threshold=1, early_stopping_min_delta=0.001
        )
        validation = [0.0100, 0.0094, 0.0088, 0.0086, 0.0084, 0.0082]
        scores = [value for score in validation for value in (score, 0.1)]

        # when
        with patch.object(train_rta_predictor_model, "validate", side_effect=scores):
            first = self.run_training("initial", num_epochs=2, **settings)
            resumed = self.run_training(
                "resumed", resume_checkpoint_dir=str(first), num_epochs=6, **settings
            )

        # then
        initial = torch.load(first / "checkpoint.pth", weights_only=True)
        self.assertEqual(initial["early_stopping"]["stale_epochs"], 1)
        self.assertEqual(initial["early_stopping"]["patience_reference_loss"], 0.0100)
        final = torch.load(resumed / "checkpoint.pth", weights_only=True)
        self.assertEqual(final["epoch"], 5)
        self.assertEqual(final["configuration"]["early_stopping_min_delta"], 0.001)
        self.assertEqual(final["early_stopping"]["stale_epochs"], 2)
        self.assertEqual(final["early_stopping"]["patience_reference_loss"], 0.0088)
        self.assertEqual(final["early_stopping"]["best_validation_loss"], 0.0084)
        best = torch.load(resumed / "best_checkpoint.pth", weights_only=True)
        self.assertEqual(best["selected_epochs"], 5)
        self.assertEqual(best["validation_mse"], 0.0084)
        report = json.loads((resumed / "test_metrics.json").read_text())
        self.assertEqual(report["selected_epochs"], 5)
        self.assertEqual(report["validation_mse"], 0.0084)

    def test_training_without_configuration_resets_patience_on_any_decrease(
        self,
    ) -> None:
        # given
        with (
            RTADataset(
                str(self.dataset), cache_data=False, dataset_type=DatasetType.TRAIN
            ) as training,
            RTADataset(
                str(self.dataset), cache_data=False, dataset_type=DatasetType.VALIDATION
            ) as validation,
        ):
            model = train_rta_predictor_model.TransformerRTAPredictor(
                training.num_tokens, 8, training.padding_idx, 2, 8, 1, 2, max_seq_len=33
            )
            # when
            with (
                patch.object(
                    train_rta_predictor_model,
                    "validate",
                    side_effect=[0.1, 0.2, 0.09999, 0.2],
                ),
                redirect_stdout(StringIO()),
                redirect_stderr(StringIO()),
            ):
                train_rta_predictor_model.train_model(
                    model,
                    training,
                    validation,
                    str(self.directory),
                    num_epochs=2,
                    batch_size=1,
                    validation_batch_size=1,
                    optimizer=torch.optim.Adam(model.parameters()),
                    completed_epoch=0,
                    early_stopping_epochs_threshold=0,
                    training_losses=defaultdict(list),
                    validation_losses=defaultdict(list),
                    device="cpu",
                )

        # then
        final = torch.load(self.directory / "checkpoint.pth", weights_only=True)
        best = torch.load(self.directory / "best_checkpoint.pth", weights_only=True)
        self.assertNotIn("configuration", final)
        self.assertNotIn("configuration", best)
        self.assertEqual(final["early_stopping"]["stale_epochs"], 0)
        self.assertEqual(final["early_stopping"]["patience_reference_loss"], 0.09999)
        self.assertEqual(best["selected_epochs"], 2)

    def test_excessive_training_loss_saves_diagnostics_before_validation(self) -> None:
        # given
        loss = torch.tensor(101.0)

        # when
        with (
            patch.object(train_rta_predictor_model, "mse_loss", return_value=loss),
            self.assertRaisesRegex(RuntimeError, "Encountered loss > 100"),
        ):
            self.run_training("excessive", early_stopping_min_delta=0.001)

        # then
        directory = next(self.directory.glob("excessive/*/debug/*"))
        metadata = json.loads((directory / "metadata.json").read_text())
        self.assertEqual(
            metadata,
            {
                "epoch": 1,
                "batch_index": 0,
                "loss_max": 101.0,
                "loss_mean": 101.0,
                "device": "cpu",
            },
        )
        batch = torch.load(directory / "batch.pt", weights_only=True)
        torch.testing.assert_close(batch["loss"], loss)
        self.assertEqual(batch["num_layers"].item(), 29)
        self.assertTrue((directory / "model_state_dict.pt").is_file())
        self.assertTrue((directory / "optimizer_state_dict.pt").is_file())
        self.assertFalse(list(self.directory.rglob("*.pth")))

    def test_early_stopping_survives_resume_for_single_and_multi_depth_models(self):
        for index, depth in enumerate((1, [0, 1])):
            with self.subTest(depth=depth):
                # A frozen optimizer produces exactly one improvement followed by ties.
                settings = dict(
                    num_encoder_blocks=depth,
                    learning_rate=0.0,
                    early_stopping_epochs_threshold=1,
                )
                first = self.run_training(f"first-{index}", num_epochs=2, **settings)
                continued = self.run_training(
                    f"continued-{index}",
                    resume_checkpoint_dir=str(first),
                    num_epochs=6,
                    **settings,
                )
                checkpoint = torch.load(continued / "checkpoint.pth", weights_only=True)
                self.assertEqual(checkpoint["epoch"], 3)
                self.assertEqual(checkpoint["early_stopping"]["stale_epochs"], 2)
                history = json.loads((continued / "metrics.json").read_text())
                self.assertEqual(set(history["validation_losses"]), {"1", "2", "3"})

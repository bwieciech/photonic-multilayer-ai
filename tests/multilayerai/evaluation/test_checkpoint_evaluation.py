import json
import os
import pickle
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import torch

from multilayerai.dataset import DatasetType, RTADataset, RTADatasetMode
from multilayerai.evaluation.checkpoint_evaluation import (
    build_evaluation_wrapper,
    build_model_from_checkpoint,
    load_run_configuration,
)
from multilayerai.model.transformer.transformer_inverse_designer import (
    TransformerInverseDesigner,
)
from multilayerai.training.wrappers.ppo_inverse_designer_training_wrapper import (
    PPOInverseDesignerTrainingWrapper,
)
from tests.multilayerai.testutils.refractive_index_fixtures import (
    make_minimal_refractive_index_dir,
)
from tests.multilayerai.testutils.target_dataset_fixtures import (
    write_minimal_target_dataset,
)
from tests.multilayerai.testutils.unsafe_checkpoint_payload import (
    UnsafeCheckpointPayload,
)


def build_configuration_payload(refractive_indices_dir: str) -> dict:
    return {
        "dataset_path": "unused.hdf5",
        "refractive_indices_dir": refractive_indices_dir,
        "output_path": "unused",
        "seed": 0,
        "train_batch_size": 4,
        "eval_batch_size": 4,
        "num_epochs": 1,
        "embedding_size": 16,
        "num_thickness_frequencies": 3,
        "position_embedding_type": "sinusoidal",
        "decoder_ff_hidden_dim": 32,
        "decoder_num_heads": 2,
        "num_decoder_blocks": 1,
        "num_encoder_blocks": 1,
        "encoder_num_heads": 2,
        "encoder_ff_hidden_dim": 32,
        "max_seq_len": 8,
        "is_fanformer": False,
        "t_min_um": 0.01,
        "t_max_um": 0.5,
        "training_method": "ppo",
        "invalid_penalty": -1.0,
        "unfinished_penalty": -1.0,
        "max_eval_batches": 2,
    }


class TestCheckpointEvaluation(unittest.TestCase):
    def setUp(self) -> None:
        self._temp_dir = tempfile.TemporaryDirectory()
        self._refractive_indices_tmp = make_minimal_refractive_index_dir(
            aliases_to_nk={"Ge": (4.0, 0.1), "Si": (3.4, 0.0)}
        )
        dataset_path = os.path.join(self._temp_dir.name, "targets.hdf5")
        write_minimal_target_dataset(dataset_path)
        self._dataset = RTADataset(
            dataset_path,
            cache_data=False,
            dataset_type=DatasetType.VALIDATION,
            mode=RTADatasetMode.TARGETS,
        )
        self._run_dir = os.path.join(self._temp_dir.name, "run")
        os.makedirs(self._run_dir)
        with open(os.path.join(self._run_dir, "configuration.json"), "w") as file:
            json.dump(
                build_configuration_payload(self._refractive_indices_tmp.name), file
            )

    def tearDown(self) -> None:
        self._temp_dir.cleanup()
        self._refractive_indices_tmp.cleanup()

    def _build_reference_model(self) -> TransformerInverseDesigner:
        config = load_run_configuration(self._run_dir)
        torch.manual_seed(7)
        return TransformerInverseDesigner(
            num_tokens=self._dataset.num_tokens,
            embedding_size=config.embedding_size,
            padding_token_idx=self._dataset.padding_idx,
            start_of_structure_token_idx=self._dataset.start_of_structure_idx,
            end_of_structure_idx=self._dataset.end_of_structure_idx,
            air_material_idx=self._dataset.materials_to_indices["Air"],
            decoder_num_heads=config.decoder_num_heads,
            decoder_ff_hidden_dim=config.decoder_ff_hidden_dim,
            num_decoder_blocks=config.num_decoder_blocks,
            num_wavelengths=self._dataset.num_wavelengths,
            is_fanformer=config.is_fanformer,
            position_embedding_type=config.position_embedding_type,
            fan_p_ratio=config.fan_p_ratio,
            rta_mean=torch.tensor([0.4, 0.2, 0.4]),
            rta_std=torch.tensor([0.3, 0.3, 0.3]),
            num_thickness_frequencies=config.num_thickness_frequencies,
            t_min_um=config.t_min_um,
            t_max_um=config.t_max_um,
            max_seq_len=config.max_seq_len,
            activation=config.activation,
            use_layer_norm=config.use_layer_norm,
            transformer_norm_style=config.transformer_norm_style,
            num_encoder_blocks=config.num_encoder_blocks,
            encoder_num_heads=config.encoder_num_heads,
            encoder_ff_hidden_dim=config.encoder_ff_hidden_dim,
        )

    def test_load_run_configuration_parses_and_validates_fields(self):
        # given / when
        config = load_run_configuration(self._run_dir)

        # then
        self.assertEqual(config.training_method, "ppo")
        self.assertEqual(config.embedding_size, 16)
        self.assertEqual(config.max_eval_batches, 2)
        self.assertEqual(config.activation, "gelu")
        self.assertEqual(config.position_embedding_type, "sinusoidal")

    def test_selected_checkpoint_controls_material_roles_on_a_wider_vocabulary(
        self,
    ) -> None:
        # given
        config = replace(
            load_run_configuration(self._run_dir),
            thin_film_materials=["Si"],
            substrate_materials=["Ge"],
        )
        saved = dict(
            build_configuration_payload(self._refractive_indices_tmp.name),
            thin_film_materials=["Ge"],
            substrate_materials=["Si"],
        )
        checkpoint = {
            "configuration": saved,
            "model_state_dict": self._build_reference_model().state_dict(),
        }
        air = self._dataset.materials_to_indices["Air"]
        ge = self._dataset.materials_to_indices["Ge"]
        si = self._dataset.materials_to_indices["Si"]
        end = self._dataset.end_of_structure_idx
        tokens = torch.tensor([[self._dataset.start_of_structure_idx, air, ge, si]])

        # when
        model = build_model_from_checkpoint(
            config, self._dataset, "unused", torch.device("cpu"), checkpoint=checkpoint
        )
        with torch.no_grad():
            scores = model(
                torch.as_tensor(self._dataset[0].target_rta).unsqueeze(0),
                tokens,
                torch.zeros_like(tokens, dtype=torch.float32),
            ).material_logits

        # then
        expected = torch.zeros_like(scores, dtype=torch.bool)
        expected[0, 0, air] = True
        expected[0, 1, ge] = True
        expected[0, 2, [ge, si]] = True
        expected[0, 3, end] = True
        torch.testing.assert_close(torch.isfinite(scores), expected)

    def test_build_model_rejects_a_changed_material_vocabulary(self):
        from multilayerai.training.per_target.metadata import build_dataset_metadata

        metadata = build_dataset_metadata(self._dataset)
        (
            metadata["materials_to_indices"]["Ge"],
            metadata["materials_to_indices"]["Si"],
        ) = (
            metadata["materials_to_indices"]["Si"],
            metadata["materials_to_indices"]["Ge"],
        )
        checkpoint_path = os.path.join(self._run_dir, "best_checkpoint.pth")
        torch.save({"dataset_metadata": metadata}, checkpoint_path)
        with self.assertRaisesRegex(ValueError, "materials_to_indices"):
            build_model_from_checkpoint(
                load_run_configuration(self._run_dir),
                self._dataset,
                checkpoint_path,
                torch.device("cpu"),
            )

    def test_loads_the_configuration_from_a_standalone_checkpoint(self):
        os.unlink(os.path.join(self._run_dir, "configuration.json"))
        configuration = build_configuration_payload(self._refractive_indices_tmp.name)
        torch.save(
            {"configuration": configuration},
            os.path.join(self._run_dir, "checkpoint.pth"),
        )
        loaded = load_run_configuration(self._run_dir)
        self.assertEqual(loaded.embedding_size, 16)
        self.assertEqual(loaded.activation, "gelu")
        self.assertEqual(loaded.position_embedding_type, "sinusoidal")

    def test_best_checkpoint_precedes_latest_and_reads_its_configuration_on_cpu(
        self,
    ) -> None:
        # given
        from unittest.mock import patch
        from multilayerai.evaluation import checkpoint_evaluation

        os.unlink(os.path.join(self._run_dir, "configuration.json"))
        payload = build_configuration_payload("indices")
        best = os.path.join(self._run_dir, "best_checkpoint.pth")
        latest = os.path.join(self._run_dir, "checkpoint.pth")
        torch.save({"configuration": dict(payload, activation="tanh")}, best)
        torch.save({"configuration": dict(payload, activation="relu")}, latest)

        # when
        with patch.object(
            checkpoint_evaluation,
            "load_checkpoint_file",
            wraps=checkpoint_evaluation.load_checkpoint_file,
        ) as read:
            preferred = load_run_configuration(self._run_dir)
            chosen = load_run_configuration(self._run_dir, "checkpoint.pth")

        # then
        self.assertEqual([preferred.activation, chosen.activation], ["tanh", "relu"])
        self.assertEqual(
            [call.args for call in read.call_args_list], [(best,), (latest,)]
        )
        self.assertEqual(
            [call.kwargs for call in read.call_args_list], [{"map_location": "cpu"}] * 2
        )

    def test_explicit_checkpoint_reports_missing_configuration_and_missing_file(
        self,
    ) -> None:
        # given
        filename = "requested.pth"
        os.unlink(os.path.join(self._run_dir, "configuration.json"))
        torch.save(
            {"configuration": build_configuration_payload("indices")},
            os.path.join(self._run_dir, "best_checkpoint.pth"),
        )
        requested = os.path.join(self._run_dir, filename)
        torch.save({}, requested)

        # when / then
        with self.assertRaises(ValueError) as missing_config:
            load_run_configuration(self._run_dir, filename)
        self.assertEqual(
            str(missing_config.exception), f"Missing configuration in {requested}."
        )
        os.unlink(requested)
        with self.assertRaises(FileNotFoundError) as missing_file:
            load_run_configuration(self._run_dir, filename)
        self.assertEqual(
            str(missing_file.exception),
            f"Could not find a configuration or checkpoint in {self._run_dir}.",
        )

    def test_build_model_from_checkpoint_restores_fanformer_weights_and_predictions(
        self,
    ) -> None:
        # given
        settings = dict(
            build_configuration_payload(self._refractive_indices_tmp.name),
            is_fanformer=True,
            fan_p_ratio=0.375,
            activation="tanh",
            position_embedding_type="rope",
        )
        with open(os.path.join(self._run_dir, "configuration.json"), "w") as file:
            json.dump(settings, file)
        reference_model = self._build_reference_model()
        checkpoint_path = os.path.join(self._run_dir, "best_checkpoint.pth")
        # A checkpoint saved on a different host may name a CUDA device absent here.
        with patch("torch.serialization.location_tag", return_value="cuda:713"):
            torch.save(
                {"model_state_dict": reference_model.state_dict()}, checkpoint_path
            )
        config = load_run_configuration(self._run_dir)
        target = torch.as_tensor(self._dataset[0].target_rta).unsqueeze(0)
        prefix = torch.tensor(
            [
                [
                    self._dataset.start_of_structure_idx,
                    self._dataset.materials_to_indices["Air"],
                    self._dataset.materials_to_indices["Si"],
                ]
            ]
        )
        thickness = torch.tensor([[0.0, 0.0, 0.23]])

        # when
        rebuilt = build_model_from_checkpoint(
            config, self._dataset, checkpoint_path, torch.device("cpu")
        )
        on_requested_device = build_model_from_checkpoint(
            config, self._dataset, checkpoint_path, torch.device("meta")
        )

        # then
        self.assertEqual(
            next(on_requested_device.parameters()).device, torch.device("meta")
        )
        self.assertFalse(rebuilt.training)
        rebuilt_state = rebuilt.state_dict()
        for key, value in reference_model.state_dict().items():
            torch.testing.assert_close(rebuilt_state[key], value)
        with torch.no_grad():
            expected = reference_model(target, prefix, thickness)
            actual = rebuilt(target, prefix, thickness)
        torch.testing.assert_close(actual.material_logits, expected.material_logits)
        torch.testing.assert_close(actual.thickness_mu, expected.thickness_mu)
        torch.testing.assert_close(actual.thickness_kappa, expected.thickness_kappa)
        torch.testing.assert_close(actual.value, expected.value)

    def test_standard_checkpoint_preserves_predictions_for_pre_norm_and_disabled_norm(
        self,
    ) -> None:
        # given
        target = torch.as_tensor(self._dataset[0].target_rta).unsqueeze(0)
        prefix = torch.tensor(
            [
                [
                    self._dataset.start_of_structure_idx,
                    self._dataset.materials_to_indices["Air"],
                ]
            ]
        )
        thickness = torch.zeros_like(prefix, dtype=torch.float32)
        for style, use_layer_norm in (("pre", True), ("post", False)):
            with self.subTest(style=style, use_layer_norm=use_layer_norm):
                settings = dict(
                    build_configuration_payload(self._refractive_indices_tmp.name),
                    transformer_norm_style=style,
                    use_layer_norm=use_layer_norm,
                )
                with open(
                    os.path.join(self._run_dir, "configuration.json"), "w"
                ) as file:
                    json.dump(settings, file)
                reference = self._build_reference_model()
                checkpoint_path = os.path.join(self._run_dir, "best_checkpoint.pth")
                torch.save(
                    {"model_state_dict": reference.state_dict()}, checkpoint_path
                )

                # when
                restored = build_model_from_checkpoint(
                    load_run_configuration(self._run_dir),
                    self._dataset,
                    checkpoint_path,
                    torch.device("cpu"),
                )

                # then
                with torch.no_grad():
                    expected = reference(target, prefix, thickness)
                    actual = restored(target, prefix, thickness)
                torch.testing.assert_close(
                    actual.material_logits, expected.material_logits, rtol=0, atol=0
                )
                torch.testing.assert_close(actual.value, expected.value, rtol=0, atol=0)

    def test_build_model_from_checkpoint_restores_normalization_buffers(self):
        # given
        reference_model = self._build_reference_model()
        checkpoint_path = os.path.join(self._run_dir, "best_checkpoint.pth")
        torch.save({"model_state_dict": reference_model.state_dict()}, checkpoint_path)
        config = load_run_configuration(self._run_dir)

        # when
        rebuilt = build_model_from_checkpoint(
            config, self._dataset, checkpoint_path, torch.device("cpu")
        )

        # then: buffers come from the checkpoint, not the zeros/ones placeholders
        torch.testing.assert_close(rebuilt.rta_mean, torch.tensor([0.4, 0.2, 0.4]))
        torch.testing.assert_close(rebuilt.rta_std, torch.tensor([0.3, 0.3, 0.3]))

    def test_build_model_from_checkpoint_rejects_arbitrary_pickled_objects(self):
        # given
        reference_model = self._build_reference_model()
        checkpoint_path = os.path.join(self._run_dir, "best_checkpoint.pth")
        torch.save(
            {
                "model_state_dict": reference_model.state_dict(),
                "payload": UnsafeCheckpointPayload(3),
            },
            checkpoint_path,
        )
        config = load_run_configuration(self._run_dir)

        # when / then
        with self.assertRaises(pickle.UnpicklingError):
            build_model_from_checkpoint(
                config, self._dataset, checkpoint_path, torch.device("cpu")
            )

    def test_build_model_from_checkpoint_loads_legacy_numpy_rng_state(self):
        # given
        reference_model = self._build_reference_model()
        checkpoint_path = os.path.join(self._run_dir, "best_checkpoint.pth")
        torch.save(
            {
                "model_state_dict": reference_model.state_dict(),
                "rng_state": {"numpy": np.random.get_state()},
            },
            checkpoint_path,
        )
        config = load_run_configuration(self._run_dir)

        # when
        rebuilt = build_model_from_checkpoint(
            config, self._dataset, checkpoint_path, torch.device("cpu")
        )

        # then
        rebuilt_state = rebuilt.state_dict()
        for key, value in reference_model.state_dict().items():
            torch.testing.assert_close(rebuilt_state[key], value)

    def test_build_evaluation_wrapper_uses_config_penalties_and_batch_limit(self):
        # given
        reference_model = self._build_reference_model()
        config = load_run_configuration(self._run_dir)

        # when
        wrapper = build_evaluation_wrapper(
            config, reference_model, self._dataset, max_eval_batches=3
        )
        unlimited = build_evaluation_wrapper(
            config, reference_model, self._dataset, max_eval_batches=0
        )

        # then
        self.assertIsInstance(wrapper, PPOInverseDesignerTrainingWrapper)
        self.assertEqual(wrapper._max_eval_batches, 3)
        self.assertIsNone(unlimited._max_eval_batches)
        self.assertEqual(wrapper._invalid_penalty, -1.0)
        self.assertEqual(wrapper._unfinished_penalty, -1.0)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()

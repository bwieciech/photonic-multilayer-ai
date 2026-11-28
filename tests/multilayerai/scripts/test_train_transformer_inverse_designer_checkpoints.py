import os
import logging
import pickle
import random
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from multilayerai.configuration.transformer_inverse_designer_training_configuration import (
    TransformerInverseDesignerTrainingConfiguration,
)
from multilayerai.dataset import DatasetType, RTADataset
from multilayerai.model.transformer.transformer_inverse_designer import (
    TransformerInverseDesigner,
)
from multilayerai.scripts.train_transformer_inverse_designer import (
    CHECKPOINT_FILENAME,
    build_wrapper,
    get_rng_state,
    load_checkpoint,
    save_checkpoint,
    seed_random_generators,
    set_rng_state,
    train_model,
)
from multilayerai.utils.refractiveindex_info import RefractiveIndexInfoCsvParser
from tests.multilayerai.testutils.asset_paths import get_test_asset_paths
from tests.multilayerai.testutils.unsafe_checkpoint_payload import (
    UnsafeCheckpointPayload,
)


def build_configuration(
    training_method: str, output_path: str
) -> TransformerInverseDesignerTrainingConfiguration:
    dataset_path, refractive_indices_dir = get_test_asset_paths()
    return TransformerInverseDesignerTrainingConfiguration(
        dataset_path=dataset_path,
        refractive_indices_dir=refractive_indices_dir,
        output_path=output_path,
        cache_data=False,
        train_batch_size=2,
        eval_batch_size=2,
        num_epochs=1,
        num_workers=0,
        embedding_size=16,
        decoder_ff_hidden_dim=32,
        decoder_num_heads=2,
        num_decoder_blocks=1,
        max_seq_len=16,
        activation="relu",
        use_layer_norm=True,
        is_fanformer=False,
        t_min_um=0.01,
        t_max_um=0.5,
        training_method=training_method,
        learning_rate=1e-3,
        weight_decay=0.0,
        max_grad_norm=1.0,
        invalid_penalty=-1.0,
        unfinished_penalty=-1.0,
    )


def build_model(
    configuration: TransformerInverseDesignerTrainingConfiguration,
    dataset: RTADataset,
) -> TransformerInverseDesigner:
    return TransformerInverseDesigner(
        num_tokens=dataset.num_tokens,
        embedding_size=configuration.embedding_size,
        padding_token_idx=dataset.padding_idx,
        start_of_structure_token_idx=dataset.start_of_structure_idx,
        end_of_structure_idx=dataset.end_of_structure_idx,
        air_material_idx=dataset.materials_to_indices["Air"],
        decoder_num_heads=configuration.decoder_num_heads,
        decoder_ff_hidden_dim=configuration.decoder_ff_hidden_dim,
        num_decoder_blocks=configuration.num_decoder_blocks,
        num_wavelengths=dataset.num_wavelengths,
        is_fanformer=configuration.is_fanformer,
        position_embedding_type=configuration.position_embedding_type,
        fan_p_ratio=configuration.fan_p_ratio,
        rta_mean=torch.zeros(3),
        rta_std=torch.ones(3),
        num_thickness_frequencies=configuration.num_thickness_frequencies,
        t_min_um=configuration.t_min_um,
        t_max_um=configuration.t_max_um,
        max_seq_len=configuration.max_seq_len,
        activation=configuration.activation,
        use_layer_norm=configuration.use_layer_norm,
        transformer_norm_style=configuration.transformer_norm_style,
        num_encoder_blocks=configuration.num_encoder_blocks,
        encoder_num_heads=configuration.encoder_num_heads,
        encoder_ff_hidden_dim=configuration.encoder_ff_hidden_dim,
    )


class TestTrainerRandomState(unittest.TestCase):
    def test_get_rng_state_stores_numpy_state_as_plain_python_values(self) -> None:
        # given
        np.random.seed(11)
        expected_keys = np.random.get_state()[1].tolist()

        # when
        state = get_rng_state()

        # then
        bit_generator, keys, position, has_gauss, cached_gaussian = state["numpy"]
        self.assertEqual(bit_generator, "MT19937")
        self.assertIsInstance(keys, list)
        self.assertEqual(keys, expected_keys)
        self.assertTrue(all(type(key) is int for key in keys))
        self.assertIs(type(position), int)
        self.assertIs(type(has_gauss), int)
        self.assertIs(type(cached_gaussian), float)

    def test_set_rng_state_restores_python_numpy_and_torch_sequences(self) -> None:
        # given
        seed_random_generators(5)
        state = get_rng_state()
        expected_draws = (random.random(), np.random.rand(2), torch.rand(2))
        seed_random_generators(99)

        # when
        set_rng_state(state)

        # then
        self.assertEqual(random.random(), expected_draws[0])
        np.testing.assert_array_equal(np.random.rand(2), expected_draws[1])
        torch.testing.assert_close(torch.rand(2), expected_draws[2])

    def test_set_rng_state_accepts_legacy_numpy_array_state(self) -> None:
        # given
        seed_random_generators(5)
        state = get_rng_state()
        state["numpy"] = np.random.get_state()
        expected_draws = np.random.rand(3)
        np.random.seed(1)

        # when
        set_rng_state(state)

        # then
        np.testing.assert_array_equal(np.random.rand(3), expected_draws)


class TestTrainerCheckpointLoading(unittest.TestCase):

    def test_sft_requires_room_for_all_layers_and_three_additional_steps(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as directory:
            config = build_configuration("sft", directory)
            with RTADataset(
                config.dataset_path, cache_data=False, dataset_type=DatasetType.TRAIN
            ) as dataset:
                layers = int(dataset.max_layers)
            # when / then
            with self.assertRaises(ValueError) as error:
                train_model(
                    replace(config, max_seq_len=layers + 2),
                    "size.json",
                    logging.getLogger(__name__),
                )
            self.assertEqual(
                str(error.exception),
                f"config.max_seq_len={layers + 2} is too small for training: "
                f"dataset max_layers={layers} requires at least {layers + 3} (max_layers + 3) steps.",
            )

    def test_warm_start_from_missing_source_warns_and_records_the_current_dataset(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as directory:
            config = build_configuration("sft", directory)
            source_config = replace(
                config,
                dataset_path=os.path.join(directory, "removed.hdf5"),
                position_embedding_type="sinusoidal",
            )
            with RTADataset(
                config.dataset_path, cache_data=False, dataset_type=DatasetType.TRAIN
            ) as dataset:
                model = build_model(source_config, dataset)
            torch.save(
                {
                    "configuration": asdict(source_config),
                    "model_state_dict": model.state_dict(),
                },
                Path(directory) / CHECKPOINT_FILENAME,
            )
            logger = logging.getLogger(__name__)

            def loaders(train_dataset, validation_dataset, config, epoch_index):
                return tuple(
                    DataLoader(Subset(split, [0, 1]), batch_size=2)
                    for split in (train_dataset, validation_dataset)
                )

            # when
            with (
                self.assertLogs(logger, "WARNING") as recorded,
                patch(
                    "multilayerai.scripts.train_transformer_inverse_designer.build_dataloaders",
                    loaders,
                ),
            ):
                result = train_model(
                    replace(config, load_checkpoint_dir=directory), "test.json", logger
                )

            # then
            self.assertEqual(
                [record.getMessage() for record in recorded.records],
                [
                    "The source dataset is unavailable for this legacy checkpoint. "
                    "Verify the material indices and wavelength grid before comparing runs."
                ],
            )
            saved = torch.load(Path(result) / CHECKPOINT_FILENAME, weights_only=True)
            self.assertEqual(
                saved["configuration"]["dataset_path"], config.dataset_path
            )
            self.assertIn("dataset_metadata", saved)
            self.assertEqual(
                saved["configuration"]["position_embedding_type"], "sinusoidal"
            )
            self.assertIn("positional_encoder._encoding", saved["model_state_dict"])

    def test_saved_checkpoints_load_with_weights_only_for_every_training_method(
        self,
    ) -> None:
        # given
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        dataset = RTADataset(
            dataset_path, cache_data=False, dataset_type=DatasetType.TRAIN
        )
        refractive_indices_by_alias = (
            RefractiveIndexInfoCsvParser.build_refractive_index_map(
                refractive_indices_dir
            )
        )
        refractive_indices_by_alias["Air"] = lambda wavelength_um: 1.00027

        for training_method in ("sft", "ppo", "grpo", "dpo"):
            with (
                self.subTest(training_method=training_method),
                tempfile.TemporaryDirectory() as temp_dir,
            ):
                configuration = build_configuration(training_method, temp_dir)
                model = build_model(configuration, dataset)
                wrapper = build_wrapper(
                    config=configuration,
                    model=model,
                    train_dataset=dataset,
                    refractive_indices_by_alias=refractive_indices_by_alias,
                )

                # when
                checkpoint_path = save_checkpoint(
                    output_dir=temp_dir,
                    model=model,
                    wrapper=wrapper,
                    configuration=configuration,
                    epoch_index=0,
                    global_step=1,
                    steps_per_epoch=1,
                    best_validation_reward=-0.5,
                    filename=CHECKPOINT_FILENAME,
                )
                plain_checkpoint = torch.load(
                    checkpoint_path, map_location="cpu", weights_only=True
                )
                trainer_checkpoint = load_checkpoint(temp_dir, torch.device("cpu"))

                # then
                self.assertEqual(
                    plain_checkpoint["configuration"]["training_method"],
                    training_method,
                )
                self.assertEqual(set(trainer_checkpoint), set(plain_checkpoint))
                self.assertEqual(trainer_checkpoint["best_validation_reward"], -0.5)
                for key, value in model.state_dict().items():
                    torch.testing.assert_close(
                        trainer_checkpoint["model_state_dict"][key], value
                    )

    def test_load_checkpoint_rejects_arbitrary_pickled_objects(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            torch.save(
                {"configuration": UnsafeCheckpointPayload(1)},
                os.path.join(temp_dir, CHECKPOINT_FILENAME),
            )

            # when & then
            with self.assertRaises(pickle.UnpicklingError):
                load_checkpoint(temp_dir, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()

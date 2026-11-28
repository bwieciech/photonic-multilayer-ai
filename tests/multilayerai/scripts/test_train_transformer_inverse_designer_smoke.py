import io
import json
import os
import tempfile
import unittest

import torch

from multilayerai.configuration.transformer_inverse_designer_training_configuration import (
    TransformerInverseDesignerTrainingConfiguration,
)
from multilayerai.scripts.train_transformer_inverse_designer import (
    BEST_CHECKPOINT_FILENAME,
    CHECKPOINT_FILENAME,
    METRICS_FILENAME,
    train_model,
)
from multilayerai.utils.logging import create_logger
from tests.multilayerai.testutils.asset_paths import get_test_asset_paths


class TestTrainTransformerInverseDesignerSmoke(unittest.TestCase):
    def test_training_script_produces_artifacts_for_sft_and_ppo(self) -> None:
        # given
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        logger = create_logger(level="CRITICAL", stream=io.StringIO())

        # when / then
        with tempfile.TemporaryDirectory() as temp_dir:
            sft_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=temp_dir,
                cache_data=False,
                train_batch_size=1000,
                eval_batch_size=100,
                num_epochs=1,
                num_workers=0,
                embedding_size=32,
                decoder_ff_hidden_dim=64,
                decoder_num_heads=4,
                num_decoder_blocks=1,
                num_thickness_frequencies=3,
                max_seq_len=16,
                activation="relu",
                use_layer_norm=True,
                is_fanformer=True,
                t_min_um=0.01,
                t_max_um=0.5,
                training_method="sft",
                learning_rate=1e-3,
                weight_decay=0.0,
                max_grad_norm=1.0,
                sft_thickness_loss_weight=1.0,
                checkpoint_interval_epochs=0.5,
            )
            sft_run_dir = train_model(
                config=sft_config,
                config_path="in-memory",
                logger=logger,
            )

            self.assertTrue(os.path.isdir(sft_run_dir))
            self.assertTrue(
                os.path.isfile(os.path.join(sft_run_dir, CHECKPOINT_FILENAME))
            )
            self.assertTrue(
                os.path.isfile(os.path.join(sft_run_dir, BEST_CHECKPOINT_FILENAME))
            )
            self.assertTrue(os.path.isfile(os.path.join(sft_run_dir, METRICS_FILENAME)))
            with open(os.path.join(sft_run_dir, METRICS_FILENAME), "r") as file:
                payload = json.load(file)
            self.assertIn("entries", payload)
            self.assertGreaterEqual(len(payload["entries"]), 1)
            sft_checkpoint = torch.load(
                os.path.join(sft_run_dir, CHECKPOINT_FILENAME),
                map_location="cpu",
                weights_only=True,
            )
            self.assertEqual(sft_checkpoint["configuration"]["training_method"], "sft")
            self.assertEqual(
                sft_checkpoint["configuration"]["num_thickness_frequencies"], 3
            )
            self.assertEqual(
                sft_checkpoint["model_state_dict"][
                    "layer_embedding.token_projection.0.W"
                ].shape,
                (2 * sft_config.embedding_size + 7, sft_config.embedding_size),
            )
            self.assertIs(sft_checkpoint["configuration"]["is_fanformer"], True)
            self.assertEqual(
                sft_checkpoint["configuration"]["transformer_norm_style"], "pre"
            )

            ppo_config = TransformerInverseDesignerTrainingConfiguration(
                dataset_path=dataset_path,
                refractive_indices_dir=refractive_indices_dir,
                output_path=temp_dir,
                cache_data=False,
                train_batch_size=10,
                eval_batch_size=10,
                num_epochs=1,
                num_workers=0,
                embedding_size=32,
                decoder_ff_hidden_dim=64,
                decoder_num_heads=4,
                num_decoder_blocks=1,
                max_seq_len=16,
                activation="relu",
                use_layer_norm=True,
                is_fanformer=False,
                t_min_um=0.01,
                t_max_um=0.5,
                training_method="ppo",
                learning_rate=1e-3,
                weight_decay=0.0,
                max_grad_norm=1.0,
                checkpoint_interval_epochs=1.0,
            )
            ppo_run_dir = train_model(
                config=ppo_config,
                config_path="in-memory",
                logger=logger,
            )

            self.assertTrue(os.path.isdir(ppo_run_dir))
            self.assertTrue(
                os.path.isfile(os.path.join(ppo_run_dir, CHECKPOINT_FILENAME))
            )
            self.assertTrue(
                os.path.isfile(os.path.join(ppo_run_dir, BEST_CHECKPOINT_FILENAME))
            )
            self.assertTrue(os.path.isfile(os.path.join(ppo_run_dir, METRICS_FILENAME)))
            ppo_checkpoint = torch.load(
                os.path.join(ppo_run_dir, BEST_CHECKPOINT_FILENAME),
                map_location="cpu",
                weights_only=True,
            )
            self.assertEqual(ppo_checkpoint["configuration"]["training_method"], "ppo")


if __name__ == "__main__":
    unittest.main()

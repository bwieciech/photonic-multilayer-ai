import json
import os
import tempfile
import unittest

import torch

from multilayerai.dataset import DatasetType, RTADataset, RTADatasetMode
from multilayerai.model.transformer.transformer_inverse_designer import (
    TransformerInverseDesigner,
)
from multilayerai.scripts.evaluate_inverse_designer_checkpoint import (
    evaluate_checkpoint,
)
from tests.multilayerai.testutils.refractive_index_fixtures import (
    make_minimal_refractive_index_dir,
)
from tests.multilayerai.testutils.target_dataset_fixtures import (
    write_minimal_target_dataset,
)


class TestEvaluationIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self._temp_dir = tempfile.TemporaryDirectory()
        self._refractive_indices_tmp = make_minimal_refractive_index_dir(
            aliases_to_nk={"Ge": (4.0, 0.1), "Si": (3.4, 0.0)}
        )
        self._dataset_path = os.path.join(self._temp_dir.name, "targets.hdf5")
        write_minimal_target_dataset(self._dataset_path)
        self._run_dir = os.path.join(self._temp_dir.name, "run")
        os.makedirs(self._run_dir)
        configuration = {
            "dataset_path": self._dataset_path,
            "refractive_indices_dir": self._refractive_indices_tmp.name,
            "output_path": "unused",
            "seed": 0,
            "train_batch_size": 4,
            "eval_batch_size": 4,
            "num_epochs": 1,
            "embedding_size": 16,
            "decoder_ff_hidden_dim": 32,
            "decoder_num_heads": 2,
            "num_decoder_blocks": 1,
            "num_encoder_blocks": 0,
            "encoder_num_heads": None,
            "encoder_ff_hidden_dim": None,
            "max_seq_len": 8,
            "is_fan": False,
            "fan_p_ratio": None,
            "t_min_um": 0.01,
            "t_max_um": 0.5,
            "training_method": "ppo",
            "reward_mode": "shape_aware",
            "invalid_penalty": -1.0,
            "unfinished_penalty": -1.0,
        }
        with open(os.path.join(self._run_dir, "configuration.json"), "w") as file:
            json.dump(configuration, file)
        dataset = RTADataset(
            self._dataset_path,
            False,
            DatasetType.VALIDATION,
            mode=RTADatasetMode.TARGETS,
        )
        torch.manual_seed(3)
        model = TransformerInverseDesigner(
            num_tokens=dataset.num_tokens,
            embedding_size=16,
            padding_token_idx=dataset.padding_idx,
            start_of_structure_token_idx=dataset.start_of_structure_idx,
            end_of_structure_idx=dataset.end_of_structure_idx,
            air_material_idx=dataset.materials_to_indices["Air"],
            decoder_num_heads=2,
            decoder_ff_hidden_dim=32,
            num_decoder_blocks=1,
            num_wavelengths=dataset.num_wavelengths,
            is_fan=False,
            fan_p_ratio=None,
            rta_mean=torch.tensor([0.4, 0.2, 0.4]),
            rta_std=torch.tensor([0.3, 0.3, 0.3]),
            thickness_mean=0.25,
            thickness_std=0.14,
            t_min_um=0.01,
            t_max_um=0.5,
            max_seq_len=8,
        )
        torch.save(
            {"model_state_dict": model.state_dict()},
            os.path.join(self._run_dir, "best_checkpoint.pth"),
        )

    def tearDown(self) -> None:
        self._temp_dir.cleanup()
        self._refractive_indices_tmp.cleanup()

    def test_evaluate_checkpoint_reports_reward_and_decode_metrics(self):
        # given / when
        payload = evaluate_checkpoint(
            run_dir=self._run_dir,
            dataset_path=self._dataset_path,
            split="VALIDATION",
            checkpoint_filename="best_checkpoint.pth",
            batch_size=4,
            max_batches=1,
            decode="greedy",
            seed=0,
        )

        # then
        self.assertEqual(payload["training_method"], "ppo")
        self.assertEqual(payload["decode"], "greedy")
        self.assertEqual(payload["reward_mode_trained_with"], "shape_aware")
        self.assertEqual(payload["evaluation_reward_mode"], "l1")
        self.assertEqual(payload["evaluation_tmm_backend"], "vectorized")
        self.assertEqual(payload["metrics"]["num_examples"], 4.0)
        self.assertLessEqual(payload["validation_reward"], 0.0)
        self.assertGreaterEqual(payload["validation_reward"], -1.0)
        self.assertIn("validity_rate", payload["metrics"])
        self.assertIn("decode_length_mean", payload["metrics"])

    def test_evaluate_checkpoint_stochastic_decode_is_seed_deterministic(self):
        # given / when
        first = evaluate_checkpoint(
            run_dir=self._run_dir,
            dataset_path=self._dataset_path,
            split="VALIDATION",
            checkpoint_filename="best_checkpoint.pth",
            batch_size=4,
            max_batches=1,
            decode="stochastic",
            seed=11,
        )
        second = evaluate_checkpoint(
            run_dir=self._run_dir,
            dataset_path=self._dataset_path,
            split="VALIDATION",
            checkpoint_filename="best_checkpoint.pth",
            batch_size=4,
            max_batches=1,
            decode="stochastic",
            seed=11,
        )

        # then
        self.assertEqual(first["validation_reward"], second["validation_reward"])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()

import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

import h5py
import torch

from multilayerai.dataset import DatasetType, RTADataset, RTADatasetMode
from multilayerai.scripts import evaluate_inverse_designer_checkpoint as evaluator
from multilayerai.training.per_target.metadata import build_dataset_metadata
from multilayerai.model.transformer.transformer_inverse_designer import (
    TransformerInverseDesigner,
)
from multilayerai.scripts.evaluate_inverse_designer_checkpoint import (
    evaluate_checkpoint,
    main as evaluate_checkpoint_main,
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
            "is_fanformer": True,
            "position_embedding_type": "rope",
            "kv_cache": False,
            "activation": "gelu",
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
            cache_data=False,
            dataset_type=DatasetType.VALIDATION,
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
            is_fanformer=True,
            rta_mean=torch.tensor([0.4, 0.2, 0.4]),
            rta_std=torch.tensor([0.3, 0.3, 0.3]),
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

    def test_requested_test_split_must_exist_and_have_rows(self) -> None:
        # given
        def evaluate_test():
            return evaluate_checkpoint(
                self._run_dir,
                self._dataset_path,
                "TEST",
                "best_checkpoint.pth",
                batch_size=3,
                max_batches=0,
                decode="greedy",
                seed=0,
            )

        # when / then
        with self.assertRaisesRegex(ValueError, "Missing split TEST"):
            evaluate_test()
        with h5py.File(self._dataset_path, "r+") as file:
            test = file.create_group("TEST")
            test.attrs["num_rows"] = 0
            test.create_group("num_layers=None")
        with self.assertRaisesRegex(ValueError, "empty TEST"):
            evaluate_test()
        with self.assertRaisesRegex(
            ValueError, r"^max_batches must be non-negative\.$"
        ):
            evaluate_checkpoint(
                self._run_dir,
                self._dataset_path,
                "TEST",
                "best_checkpoint.pth",
                batch_size=3,
                max_batches=-1,
                decode="greedy",
                seed=0,
            )

    def test_standalone_test_evaluation_labels_reward_and_reports_entire_holdout(
        self,
    ) -> None:
        # given
        with h5py.File(self._dataset_path, "r+") as file:
            file.copy("VALIDATION", "TEST")
            file.attrs["dataset_id"] = "held-out"
            file.attrs["num_rows"] += file["TEST"].attrs["num_rows"]
            file["TEST/num_layers=None/chunk_idx=0/dataset_type"][:] = 2
        parent_path = os.path.join(self._temp_dir.name, "upstream.hdf5")
        write_minimal_target_dataset(parent_path)
        with h5py.File(parent_path, "r+") as file:
            file.attrs["dataset_id"] = "training-data"
            file.attrs["generator_config_json"] = json.dumps(
                {"min_mean_absolute_difference": 0.05}
            )
        checkpoint_path = os.path.join(self._run_dir, "best_checkpoint.pth")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        checkpoint.update(epoch=7, configuration={"dataset_path": parent_path})
        torch.save(checkpoint, checkpoint_path)
        # when
        output_path = os.path.join(self._temp_dir.name, "report.json")
        arguments = [
            "multilayer-evaluate",
            "--run-dir",
            self._run_dir,
            "--dataset-path",
            self._dataset_path,
            "--split",
            "TEST",
            "--batch-size",
            "3",
            "--output",
            output_path,
        ]
        with (
            patch("sys.argv", arguments),
            patch("builtins.print"),
            patch.object(
                RTADataset,
                "_prepopulate_cache",
                side_effect=AssertionError("TEST must stream from disk"),
            ),
            patch.object(
                evaluator, "load_checkpoint_file", wraps=evaluator.load_checkpoint_file
            ) as load,
            patch.object(
                evaluator,
                "build_model_from_state",
                wraps=evaluator.build_model_from_state,
            ) as build,
        ):
            evaluate_checkpoint_main()
        with open(output_path) as reader:
            payload = json.load(reader)
        # then
        self.assertEqual(payload["split"], "TEST")
        self.assertEqual(payload["reward"], payload["test_reward"])
        self.assertEqual(payload["num_rows"], 8)
        self.assertEqual(payload["dataset_id"], "held-out")
        self.assertEqual(payload["epoch"], 7)
        self.assertNotIn("validation_reward", payload)
        load.assert_called_once_with(checkpoint_path, map_location="cpu")
        self.assertEqual(
            build.call_args.args[2],
            torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        )
        (audit,) = payload["upstream_overlap"]
        self.assertEqual(audit["dataset_id"], "training-data")
        self.assertEqual(audit["dataset_path"], parent_path)
        self.assertEqual(audit["matching_test_rows"], 8)

    def test_default_cli_split_evaluates_validation_and_rejects_unknown_splits(
        self,
    ) -> None:
        # given
        output = os.path.join(self._temp_dir.name, "validation.json")
        args = [
            "multilayer-evaluate",
            "--run-dir",
            self._run_dir,
            "--dataset-path",
            self._dataset_path,
            "--output",
            output,
        ]
        # when
        with patch("sys.argv", args), patch("builtins.print"):
            evaluate_checkpoint_main()
        # then
        with open(output) as file:
            report = json.load(file)
        self.assertEqual(report["split"], "VALIDATION")
        self.assertEqual(report["reward"], report["validation_reward"])
        self.assertNotIn("test_reward", report)
        with (
            patch("sys.argv", args + ["--split", "UNKNOWN"]),
            patch("sys.stderr"),
            self.assertRaises(SystemExit),
        ):
            evaluate_checkpoint_main()

    def test_relocated_copy_of_training_file_is_recognized_by_its_dataset_id(
        self,
    ) -> None:
        # given
        held_out = self._dataset_path + ".moved"
        with h5py.File(self._dataset_path, "r+") as file:
            file.copy("VALIDATION", "TEST")
            file.attrs["num_rows"] += file["TEST"].attrs["num_rows"]
            file["TEST/num_layers=None/chunk_idx=0/dataset_type"][:] = 2
            file.attrs["dataset_id"] = "same-generation"
        shutil.copyfile(self._dataset_path, held_out)
        with RTADataset(
            self._dataset_path,
            cache_data=False,
            dataset_type=DatasetType.TRAIN,
            mode=RTADatasetMode.TARGETS,
        ) as dataset:
            metadata = build_dataset_metadata(dataset)
            metadata.update(
                dataset_id=dataset.dataset_id, dataset_path=self._dataset_path
            )
        path = os.path.join(self._run_dir, "best_checkpoint.pth")
        checkpoint = torch.load(path, weights_only=True)
        torch.save({**checkpoint, "dataset_metadata": metadata}, path)
        # when
        report = evaluate_checkpoint(
            self._run_dir, held_out, "TEST", "best_checkpoint.pth", 3, 0, "greedy", 0
        )
        # then
        self.assertEqual(report["dataset_id"], "same-generation")
        self.assertEqual(report["upstream_overlap"], [])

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
        self.assertIs(payload["is_fanformer"], True)
        self.assertEqual(payload["position_embedding_type"], "rope")
        self.assertEqual(payload["kv_cache"], False)
        self.assertEqual(payload["decode"], "greedy")
        self.assertEqual(payload["reward_mode_trained_with"], "shape_aware")
        self.assertEqual(payload["evaluation_reward_mode"], "l1")
        self.assertEqual(payload["evaluation_tmm_backend"], "vectorized")
        self.assertEqual(payload["metrics"]["num_examples"], 4.0)
        self.assertLessEqual(payload["validation_reward"], 0.0)
        self.assertGreaterEqual(payload["validation_reward"], -1.0)
        self.assertIn("validity_rate", payload["metrics"])
        self.assertIn("decode_length_mean", payload["metrics"])

    def test_atomic_replacement_after_scoring_cannot_supply_the_overlap_audit(
        self,
    ) -> None:
        # given
        with h5py.File(self._dataset_path, "r+") as file:
            file.copy("VALIDATION", "TEST")
            file.attrs["num_rows"] += file["TEST"].attrs["num_rows"]
            file["TEST/num_layers=None/chunk_idx=0/dataset_type"][:] = 2
            file.attrs["dataset_id"] = "scored"
        replacement = self._dataset_path + ".new"
        shutil.copyfile(self._dataset_path, replacement)
        with h5py.File(replacement, "r+") as file:
            file.attrs["dataset_id"] = "replacement"
        inherit = evaluator.inherited_datasets

        def replace_after_scoring(*args):
            references = inherit(*args)
            os.replace(replacement, self._dataset_path)
            return references

        # when / then
        with (
            patch.object(
                evaluator, "inherited_datasets", side_effect=replace_after_scoring
            ),
            self.assertRaisesRegex(ValueError, "TEST dataset changed"),
        ):
            evaluate_checkpoint(
                self._run_dir,
                self._dataset_path,
                "TEST",
                "best_checkpoint.pth",
                3,
                0,
                "greedy",
                0,
            )

    def test_legacy_checkpoint_evaluated_on_another_file_audits_the_run_dataset(
        self,
    ) -> None:
        # given
        held_out = self._dataset_path + ".heldout"
        shutil.copyfile(self._dataset_path, held_out)
        with h5py.File(held_out, "r+") as file:
            file.copy("VALIDATION", "TEST")
            file.attrs["num_rows"] += file["TEST"].attrs["num_rows"]
            file["TEST/num_layers=None/chunk_idx=0/dataset_type"][:] = 2
            file.attrs["dataset_id"] = "heldout"
        with h5py.File(self._dataset_path, "r+") as file:
            file.attrs["dataset_id"] = "legacy-source"
            file.attrs["generator_config_json"] = json.dumps(
                {"min_mean_absolute_difference": 0.05}
            )

        # when
        report = evaluate_checkpoint(
            self._run_dir, held_out, "TEST", "best_checkpoint.pth", 3, 0, "greedy", 0
        )

        # then
        (source,) = report["upstream_overlap"]
        self.assertEqual(
            (
                source["dataset_id"],
                source["dataset_path"],
                source["matching_test_rows"],
            ),
            ("legacy-source", self._dataset_path, 8),
        )
        self.assertEqual(report["dataset_id"], "heldout")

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

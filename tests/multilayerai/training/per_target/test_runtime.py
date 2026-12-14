import copy
import os
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import MagicMock, call, patch

import numpy as np
import torch

from multilayerai.configuration.transformer_inverse_designer_training_configuration import (
    TransformerInverseDesignerTrainingConfiguration,
)
from multilayerai.dataset import DatasetType, RTADataset, RTADatasetMode
from multilayerai.training.per_target.configuration import (
    PerTargetFineTuningConfiguration,
)
from multilayerai.training.per_target.dataset import SingleTargetDataset
from multilayerai.training.per_target.metadata import build_dataset_metadata
from multilayerai.training.per_target.runtime import (
    build_fine_tuning_training_configuration,
    build_temperature_controlled_model,
    load_fine_tuning_runtime,
    resolve_refractive_indices_dir,
    resolve_source_checkpoint_path,
)
from multilayerai.training.wrappers.dpo_inverse_designer_training_wrapper import (
    DPOInverseDesignerTrainingWrapper,
)
from multilayerai.training.wrappers.grpo_inverse_designer_training_wrapper import (
    GRPOInverseDesignerTrainingWrapper,
)
from multilayerai.training.wrappers.ppo_inverse_designer_training_wrapper import (
    PPOInverseDesignerTrainingWrapper,
)
from multilayerai.utils.checkpoint_loading import load_checkpoint_file
from tests.multilayerai.testutils.asset_paths import (
    get_test_asset_paths,
)
from tests.multilayerai.training.per_target.support import build_tiny_source_checkpoint


def build_per_target_configuration(
    run_dir: str, method: str = "dpo"
) -> PerTargetFineTuningConfiguration:
    dataset_path, _ = get_test_asset_paths()
    return PerTargetFineTuningConfiguration(
        run_dir=run_dir,
        method=method,
        target_indices=(0,),
        dataset_path=dataset_path,
        output_dir=run_dir,
        group_size=4,
        learning_rate=1e-4 if method != "dpo" else 1e-5,
        kl_beta=0.05,
        max_iterations=2,
        seed=3,
        reward_mode="band_contrast",
        device="cpu",
        save_checkpoint=False,
    )


class TestFineTuningRuntime(unittest.TestCase):
    def test_checkpoint_resolution_prefers_best_then_falls_back_and_rejects_missing(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = os.path.join(temp_dir, "checkpoint.pth")
            best_path = os.path.join(temp_dir, "best_checkpoint.pth")
            with open(checkpoint_path, "a"):
                pass

            # when / then
            self.assertEqual(resolve_source_checkpoint_path(temp_dir), checkpoint_path)
            with open(best_path, "a"):
                pass
            self.assertEqual(resolve_source_checkpoint_path(temp_dir), best_path)

        with tempfile.TemporaryDirectory() as empty_dir:
            with self.assertRaisesRegex(ValueError, "No best_checkpoint"):
                resolve_source_checkpoint_path(empty_dir)

    def test_refractive_index_resolution_uses_config_or_run_dir(
        self,
    ) -> None:
        # given
        with (
            tempfile.TemporaryDirectory() as configured_dir,
            tempfile.TemporaryDirectory() as run_dir,
        ):
            run_assets = os.path.join(run_dir, "refractive_indices")
            os.mkdir(run_assets)

            # when / then
            self.assertEqual(
                resolve_refractive_indices_dir(configured_dir, run_dir),
                configured_dir,
            )
            self.assertEqual(
                resolve_refractive_indices_dir("missing", run_dir), run_assets
            )
            os.rmdir(run_assets)
            with patch("os.path.isdir", return_value=False):
                with self.assertRaisesRegex(ValueError, "Unable to resolve"):
                    resolve_refractive_indices_dir("missing", run_dir)

    def test_training_configuration_maps_group_beta_reward_and_paths(self) -> None:
        # given
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        source = TransformerInverseDesignerTrainingConfiguration(
            dataset_path="old",
            refractive_indices_dir="old",
            output_path="old",
        )

        # when / then
        for method in ("dpo", "ppo", "grpo"):
            command = replace(
                build_per_target_configuration("output", method=method),
                learning_rate=3e-4,
                kl_beta=0.07,
            )
            effective = build_fine_tuning_training_configuration(
                source_configuration=source,
                configuration=replace(
                    command,
                    dataset_path=dataset_path,
                    output_dir="output",
                ),
                refractive_indices_dir=refractive_indices_dir,
            )
            self.assertEqual(effective.training_method, method)
            self.assertEqual(effective.grpo_group_size, 4)
            self.assertEqual(effective.dpo_num_candidates, 4)
            self.assertEqual(effective.learning_rate, 3e-4)
            self.assertEqual(effective.grpo_beta, 0.07)
            self.assertEqual(effective.dpo_beta, 0.07)
            self.assertEqual(effective.reward_mode, "band_contrast")
            self.assertEqual(effective.dataset_path, dataset_path)
            self.assertEqual(effective.refractive_indices_dir, refractive_indices_dir)
            self.assertIsNone(effective.load_checkpoint_dir)
            self.assertIsNone(effective.resume_checkpoint_dir)

    def test_model_builder_loads_normalization_and_rejects_missing_model_state(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = build_tiny_source_checkpoint(temp_dir)
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            source = TransformerInverseDesignerTrainingConfiguration(
                **checkpoint["configuration"]
            )
            dataset_path, _ = get_test_asset_paths()
            with RTADataset(
                dataset_path,
                cache_data=False,
                dataset_type=DatasetType.TRAIN,
                mode=RTADatasetMode.TARGETS,
            ) as metadata_dataset:
                target = np.zeros((metadata_dataset.num_wavelengths, 3))
                target[:, 0] = 1.0
                dataset = SingleTargetDataset(metadata_dataset, target, 1)

            # when
            model = build_temperature_controlled_model(
                configuration=source,
                target_dataset=dataset,
                checkpoint=checkpoint,
            )

            # then
            torch.testing.assert_close(model.rta_mean, torch.zeros(3))
            torch.testing.assert_close(model.rta_std, torch.ones(3))
            with self.assertRaisesRegex(ValueError, "model_state_dict"):
                build_temperature_controlled_model(
                    configuration=source,
                    target_dataset=dataset,
                    checkpoint={
                        **checkpoint,
                        "model_state_dict": None,
                    },
                )

    @patch(
        "multilayerai.training.per_target.runtime."
        "TemperatureControlledTransformerInverseDesigner"
    )
    def test_model_builder_preserves_nondefault_checkpoint_architecture(
        self,
        model_class_mock: MagicMock,
    ) -> None:
        # given
        dataset_path, _ = get_test_asset_paths()
        with RTADataset(
            dataset_path,
            cache_data=False,
            dataset_type=DatasetType.TRAIN,
            mode=RTADatasetMode.TARGETS,
        ) as metadata_dataset:
            target = np.zeros((metadata_dataset.num_wavelengths, 3))
            target[:, 0] = 1.0
            dataset = SingleTargetDataset(metadata_dataset, target, 1)
        configuration = TransformerInverseDesignerTrainingConfiguration(
            dataset_path=dataset_path,
            refractive_indices_dir="assets",
            output_path="output",
            embedding_size=12,
            decoder_num_heads=3,
            decoder_ff_hidden_dim=36,
            num_decoder_blocks=2,
            activation="gelu",
            use_layer_norm=True,
            transformer_norm_style="pre",
            is_fanformer=True,
            fan_p_ratio=0.37,
            num_thickness_frequencies=5,
            position_embedding_type="sinusoidal",
            kv_cache=False,
            num_encoder_blocks=2,
            encoder_num_heads=2,
            encoder_ff_hidden_dim=48,
            thin_film_materials=["Ge"],
            substrate_materials=["Si"],
        )
        model_state_dict = {
            "rta_mean": torch.zeros(3),
            "rta_std": torch.ones(3),
        }
        checkpoint = {"model_state_dict": model_state_dict}

        # when
        result = build_temperature_controlled_model(
            configuration=configuration,
            target_dataset=dataset,
            checkpoint=checkpoint,
        )

        # then
        expected_constructor_fields = {
            "num_tokens": dataset.num_tokens,
            "embedding_size": 12,
            "decoder_num_heads": 3,
            "decoder_ff_hidden_dim": 36,
            "num_decoder_blocks": 2,
            "t_min_um": configuration.t_min_um,
            "t_max_um": configuration.t_max_um,
            "num_wavelengths": dataset.num_wavelengths,
            "max_seq_len": configuration.max_seq_len,
            "thin_film_indices": [dataset.materials_to_indices["Ge"]],
            "substrate_indices": [dataset.materials_to_indices["Si"]],
            "padding_token_idx": dataset.padding_idx,
            "start_of_structure_token_idx": dataset.start_of_structure_idx,
            "end_of_structure_idx": dataset.end_of_structure_idx,
            "air_material_idx": dataset.materials_to_indices["Air"],
            "activation": "gelu",
            "use_layer_norm": True,
            "transformer_norm_style": "pre",
            "is_fanformer": True,
            "fan_p_ratio": 0.37,
            "num_thickness_frequencies": 5,
            "position_embedding_type": "sinusoidal",
            "kv_cache": False,
            "num_encoder_blocks": 2,
            "encoder_num_heads": 2,
            "encoder_ff_hidden_dim": 48,
        }
        model_class_mock.assert_called_once()
        constructor_fields = model_class_mock.call_args.kwargs
        torch.testing.assert_close(constructor_fields["rta_mean"], torch.zeros(3))
        torch.testing.assert_close(constructor_fields["rta_std"], torch.ones(3))
        self.assertEqual(
            {name: constructor_fields[name] for name in expected_constructor_fields},
            expected_constructor_fields,
        )
        model_class_mock.return_value.load_state_dict.assert_called_once_with(
            model_state_dict
        )
        self.assertIs(result, model_class_mock.return_value)

    def test_runtime_uses_one_target_row_for_group_methods_and_batch_for_ppo(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = build_tiny_source_checkpoint(temp_dir)
            wrapper_types = {
                "dpo": DPOInverseDesignerTrainingWrapper,
                "ppo": PPOInverseDesignerTrainingWrapper,
                "grpo": GRPOInverseDesignerTrainingWrapper,
            }

            # when / then
            for method, expected_rows in (("dpo", 1), ("grpo", 1), ("ppo", 4)):
                configuration = replace(
                    build_per_target_configuration(temp_dir, method=method),
                    learning_rate=3e-4,
                    kl_beta=0.07,
                    target_split="validation",
                )
                with patch(
                    "multilayerai.training.per_target.runtime.load_checkpoint_file",
                    wraps=load_checkpoint_file,
                ) as checkpoint_loader:
                    runtime = load_fine_tuning_runtime(
                        configuration=configuration,
                        target_index=1,
                    )
                checkpoint_loader.assert_called_once_with(
                    checkpoint_path, map_location="cpu"
                )
                self.assertEqual(len(runtime.target_dataset), expected_rows)
                with RTADataset(
                    configuration.dataset_path,
                    cache_data=False,
                    dataset_type=DatasetType.VALIDATION,
                    mode=RTADatasetMode.TARGETS,
                ) as source:
                    expected_target = source[1].target_rta
                np.testing.assert_array_equal(runtime.target_rta, expected_target)
                for row_index in range(expected_rows):
                    np.testing.assert_array_equal(
                        runtime.target_dataset[row_index].target_rta,
                        expected_target,
                    )
                self.assertEqual(runtime.training_configuration.training_method, method)
                self.assertEqual(runtime.training_configuration.learning_rate, 3e-4)
                self.assertEqual(runtime.training_configuration.grpo_beta, 0.07)
                self.assertEqual(runtime.training_configuration.dpo_beta, 0.07)
                self.assertIsInstance(runtime.wrapper, wrapper_types[method])
                optimizer_state = runtime.wrapper.state_dict()["optimizer"]
                self.assertEqual(optimizer_state["param_groups"][0]["lr"], 3e-4)
                self.assertTrue(
                    all(
                        not parameter.requires_grad
                        for parameter in runtime.reference_model.parameters()
                    )
                )
                model_state = runtime.model.state_dict()
                reference_state = runtime.reference_model.state_dict()
                self.assertEqual(model_state.keys(), reference_state.keys())
                for key in model_state:
                    torch.testing.assert_close(model_state[key], reference_state[key])
                for model_parameter, reference_parameter in zip(
                    runtime.model.parameters(), runtime.reference_model.parameters()
                ):
                    self.assertNotEqual(
                        model_parameter.data_ptr(), reference_parameter.data_ptr()
                    )
                self.assertEqual(runtime.reference_model.material_temperature, 1.0)
                if method in {"dpo", "grpo"}:
                    self.assertIs(
                        runtime.wrapper._reference_model, runtime.reference_model
                    )
                    self.assertEqual(runtime.wrapper.state_dict()["beta"], 0.07)

    def test_runtime_rejects_index_at_end_of_requested_split(self) -> None:
        with tempfile.TemporaryDirectory() as run_dir:
            build_tiny_source_checkpoint(run_dir)
            configuration = build_per_target_configuration(run_dir)
            with RTADataset(
                configuration.dataset_path,
                cache_data=False,
                dataset_type=DatasetType.TRAIN,
                mode=RTADatasetMode.TARGETS,
            ) as source:
                end_index = len(source)
            with self.assertRaisesRegex(ValueError, "outside the train split"):
                load_fine_tuning_runtime(configuration, end_index)

    def test_runtime_uses_exact_device_dataset_and_asset_handoffs(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = build_tiny_source_checkpoint(temp_dir)
            configuration = build_per_target_configuration(temp_dir)
            _, refractive_indices_dir = get_test_asset_paths()
            checkpoint = load_checkpoint_file(checkpoint_path, map_location="cpu")
            checkpoint["configuration"]["refractive_indices_dir"] = None
            torch.save(checkpoint, checkpoint_path)
            local_indices = os.path.join(temp_dir, "refractive_indices")
            os.symlink(refractive_indices_dir, local_indices)
            source_model = MagicMock()
            moved_model = MagicMock()
            reference_model = MagicMock()
            wrapper = MagicMock()
            source_model.to.return_value = moved_model
            reference_model.eval.return_value = reference_model
            reference_model.parameters.return_value = []
            real_deepcopy = copy.deepcopy

            # when
            with (
                patch(
                    "multilayerai.training.per_target.runtime."
                    "build_temperature_controlled_model",
                    return_value=source_model,
                ),
                patch(
                    "multilayerai.training.per_target.runtime.copy.deepcopy",
                    side_effect=lambda value: (
                        reference_model
                        if value is moved_model
                        else real_deepcopy(value)
                    ),
                ) as deepcopy_mock,
                patch(
                    "multilayerai.training.per_target.runtime.build_wrapper",
                    return_value=wrapper,
                ),
                patch(
                    "multilayerai.training.per_target.runtime.RTADataset",
                    wraps=RTADataset,
                ) as dataset_class_mock,
                patch(
                    "multilayerai.training.per_target.runtime."
                    "resolve_refractive_indices_dir",
                    wraps=resolve_refractive_indices_dir,
                ) as resolve_refractive_indices_dir_mock,
            ):
                runtime = load_fine_tuning_runtime(
                    configuration=configuration,
                    target_index=0,
                )

            # then
            source_model.to.assert_called_once_with(torch.device("cpu"))
            self.assertIn(call(moved_model), deepcopy_mock.call_args_list)
            dataset_class_mock.assert_called_once_with(
                configuration.dataset_path,
                cache_data=False,
                dataset_type=DatasetType.TRAIN,
                mode=RTADatasetMode.TARGETS,
            )
            resolve_refractive_indices_dir_mock.assert_called_once_with(
                configured_path="",
                run_dir=temp_dir,
            )
            self.assertIs(runtime.model, moved_model)
            self.assertIs(runtime.reference_model, reference_model)
            self.assertIs(runtime.wrapper, wrapper)
            self.assertEqual(runtime.source_checkpoint_path, checkpoint_path)
            self.assertEqual(
                runtime.training_configuration.refractive_indices_dir,
                local_indices,
            )
            self.assertFalse(runtime.training_configuration.cache_data)
            self.assertIsInstance(runtime.dataset_metadata, dict)
            self.assertGreater(len(runtime.dataset_metadata), 0)
            self.assertIsInstance(runtime.refractive_indices_by_alias, dict)
            self.assertAlmostEqual(
                runtime.refractive_indices_by_alias["Air"](7.0),
                1.00027,
                places=7,
            )

    def test_runtime_rejects_checkpoint_dataset_and_material_asset_mismatches(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = build_tiny_source_checkpoint(temp_dir)
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            dataset_path, _ = get_test_asset_paths()
            with RTADataset(
                dataset_path,
                cache_data=False,
                dataset_type=DatasetType.TRAIN,
                mode=RTADatasetMode.TARGETS,
            ) as dataset:
                dataset_metadata = build_dataset_metadata(dataset)
            refractive_indices_except_ag = {
                alias: (lambda wavelength_um: 1.5)
                for alias in dataset_metadata["materials_to_indices"]
                if alias not in {"Air", "Ag"}
            }
            dataset_metadata["materials_to_indices"] = {
                **dataset_metadata["materials_to_indices"],
                "Air": 1,
            }
            checkpoint["dataset_metadata"] = dataset_metadata
            torch.save(checkpoint, checkpoint_path)
            configuration = build_per_target_configuration(temp_dir)

            # when / then
            with self.assertRaisesRegex(ValueError, "materials_to_indices"):
                load_fine_tuning_runtime(configuration, 0)

            checkpoint.pop("dataset_metadata")
            checkpoint["configuration"] = {
                **checkpoint["configuration"],
                "dataset_path": os.path.join(temp_dir, "missing.hdf5"),
            }
            torch.save(checkpoint, checkpoint_path)
            with self.assertRaisesRegex(ValueError, "identity is unavailable"):
                load_fine_tuning_runtime(configuration, 0)

            checkpoint["configuration"] = {
                **checkpoint["configuration"],
                "dataset_path": dataset_path,
            }
            torch.save(checkpoint, checkpoint_path)
            with (
                patch(
                    "multilayerai.training.per_target.runtime."
                    "RefractiveIndexInfoCsvParser.build_refractive_index_map",
                    return_value=refractive_indices_except_ag,
                ),
                self.assertRaises(ValueError) as missing_material,
            ):
                load_fine_tuning_runtime(configuration, 0)
            self.assertEqual(
                str(missing_material.exception),
                "Missing refractive-index functions for material aliases: ['Ag'].",
            )


if __name__ == "__main__":
    unittest.main()

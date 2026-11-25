import unittest

import numpy as np
import torch

from multilayerai.dataset import DatasetType, RTADataset, RTADatasetMode
from multilayerai.training.per_target.dataset import SingleTargetDataset
from multilayerai.training.per_target.temperature_policy import (
    TemperatureControlledTransformerInverseDesigner,
)
from tests.multilayerai.testutils.asset_paths import get_test_asset_paths


def build_temperature_model(
    dataset: RTADataset,
) -> TemperatureControlledTransformerInverseDesigner:
    return TemperatureControlledTransformerInverseDesigner(
        num_tokens=dataset.num_tokens,
        embedding_size=8,
        padding_token_idx=dataset.padding_idx,
        start_of_structure_token_idx=dataset.start_of_structure_idx,
        end_of_structure_idx=dataset.end_of_structure_idx,
        air_material_idx=dataset.materials_to_indices["Air"],
        decoder_num_heads=2,
        decoder_ff_hidden_dim=16,
        num_decoder_blocks=1,
        num_wavelengths=dataset.num_wavelengths,
        is_fan=False,
        fan_p_ratio=None,
        rta_mean=np.zeros(3, dtype=np.float32),
        rta_std=np.ones(3, dtype=np.float32),
        thickness_mean=0.2,
        thickness_std=0.1,
        t_min_um=0.01,
        t_max_um=0.5,
        max_seq_len=7,
        activation="relu",
        use_layer_norm=True,
        transformer_norm_style="post",
        num_encoder_blocks=0,
        encoder_num_heads=None,
        encoder_ff_hidden_dim=None,
    )


class TestSingleTargetDataset(unittest.TestCase):
    def setUp(self) -> None:
        dataset_path, _ = get_test_asset_paths()
        self.metadata_dataset = RTADataset(
            dataset_path,
            cache_data=False,
            dataset_type=DatasetType.TRAIN,
            mode=RTADatasetMode.TARGETS,
        )
        self.addCleanup(self.metadata_dataset.close)
        self.target_rta = np.zeros(
            (self.metadata_dataset.num_wavelengths, 3), dtype=np.float32
        )
        self.target_rta[:, 0] = 1.0

    def test_adapter_replicates_independent_rows_and_copies_metadata(self) -> None:
        # given
        dataset = SingleTargetDataset(
            metadata_dataset=self.metadata_dataset,
            target_rta=self.target_rta,
            number_of_rows=4,
        )

        # when
        first = dataset[0]
        second = dataset[1]
        first.target_rta[0, 0] = 0.0
        wavelengths = dataset.wavelengths_um
        wavelengths[0] = -1.0
        materials = dataset.materials_to_indices
        materials["Air"] = -1
        indices = dataset.indices_to_materials
        indices[0] = "changed"

        # then
        self.assertEqual(len(dataset), 4)
        self.assertEqual(float(second.target_rta[0, 0]), 1.0)
        self.assertEqual(float(dataset.wavelengths_um[0]), 3.0)
        self.assertNotEqual(dataset.materials_to_indices["Air"], -1)
        self.assertNotEqual(dataset.indices_to_materials[0], "changed")
        self.assertEqual(dataset.num_wavelengths, 111)
        self.assertEqual(dataset.num_tokens, self.metadata_dataset.num_tokens)
        self.assertEqual(dataset.padding_idx, self.metadata_dataset.padding_idx)
        self.assertEqual(
            dataset.start_of_structure_idx,
            self.metadata_dataset.start_of_structure_idx,
        )
        self.assertEqual(
            dataset.end_of_structure_idx,
            self.metadata_dataset.end_of_structure_idx,
        )
        self.assertEqual(dataset.max_layers, self.metadata_dataset.max_layers)

    def test_adapter_rejects_bad_target_rows_and_indices(self) -> None:
        # given / when / then
        with self.assertRaisesRegex(ValueError, "shape"):
            SingleTargetDataset(
                self.metadata_dataset, np.zeros((111, 2)), number_of_rows=1
            )
        invalid_target = self.target_rta.copy()
        invalid_target[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            SingleTargetDataset(self.metadata_dataset, invalid_target, number_of_rows=1)
        with self.assertRaisesRegex(ValueError, "number_of_rows"):
            SingleTargetDataset(
                self.metadata_dataset, self.target_rta, number_of_rows=0
            )
        dataset = SingleTargetDataset(
            self.metadata_dataset, self.target_rta, number_of_rows=1
        )
        for index in (-1, 1):
            with self.assertRaises(IndexError):
                _ = dataset[index]

    def test_rta_dataset_context_manager_closes_reader_idempotently(self) -> None:
        # given
        dataset_path, _ = get_test_asset_paths()

        # when
        with RTADataset(
            dataset_path,
            cache_data=False,
            dataset_type=DatasetType.TRAIN,
            mode=RTADatasetMode.TARGETS,
        ) as dataset:
            self.assertEqual(dataset.num_wavelengths, 111)
        dataset.close()

        # then
        self.assertIsNone(dataset._reader)


class TestTemperatureControlledTransformerInverseDesigner(unittest.TestCase):
    def setUp(self) -> None:
        dataset_path, _ = get_test_asset_paths()
        with RTADataset(
            dataset_path,
            cache_data=False,
            dataset_type=DatasetType.TRAIN,
            mode=RTADatasetMode.TARGETS,
        ) as dataset:
            self.model = build_temperature_model(dataset)
            self.target_rta = torch.zeros((1, dataset.num_wavelengths, 3))
            self.current_materials = torch.tensor(
                [[dataset.start_of_structure_idx]], dtype=torch.long
            )
            self.current_thicknesses = torch.zeros((1, 1))

    def test_forward_scales_only_material_logits(self) -> None:
        # given
        self.model.eval()
        output_at_one = self.model.forward(
            self.target_rta, self.current_materials, self.current_thicknesses
        )

        # when
        self.model.set_material_temperature(2.0)
        output_at_two = self.model.forward(
            self.target_rta, self.current_materials, self.current_thicknesses
        )

        # then
        finite = torch.isfinite(output_at_one.material_logits)
        torch.testing.assert_close(
            output_at_two.material_logits[finite],
            output_at_one.material_logits[finite] / 2.0,
        )
        torch.testing.assert_close(
            output_at_two.thickness_mu, output_at_one.thickness_mu
        )
        torch.testing.assert_close(
            output_at_two.thickness_kappa, output_at_one.thickness_kappa
        )
        torch.testing.assert_close(output_at_two.value, output_at_one.value)
        self.assertEqual(self.model.material_temperature, 2.0)

    def test_temperature_rejects_non_real_non_finite_and_non_positive_values(
        self,
    ) -> None:
        # given / when / then
        for value in (True, "1", float("nan"), float("inf"), 0.0, -1.0):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.model.set_material_temperature(value)

    def test_decode_records_an_independent_copy_of_candidates(self) -> None:
        # given
        with self.assertRaisesRegex(RuntimeError, "No decoded"):
            self.model.get_last_decode_output()

        # when
        output = self.model.decode(
            rta_targets=self.target_rta,
            greedy=True,
            max_steps=5,
            num_samples=2,
        )
        saved = self.model.get_last_decode_output()
        output.materials.fill_(-1)

        # then
        self.assertFalse(torch.all(saved.materials == -1))
        second_copy = self.model.get_last_decode_output()
        saved.materials.fill_(-2)
        self.assertFalse(torch.all(second_copy.materials == -2))


if __name__ == "__main__":
    unittest.main()

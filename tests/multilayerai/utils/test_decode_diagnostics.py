import unittest

import torch

from multilayerai.utils.decode_diagnostics import compute_decode_aggregate_metrics


class TestDecodeDiagnostics(unittest.TestCase):
    def test_compute_decode_aggregate_metrics_raises_on_invalid_shapes(self) -> None:
        # given
        materials = torch.zeros((2, 3, 4), dtype=torch.long)
        is_valid = torch.zeros((2, 3), dtype=torch.float32)

        # when / then
        with self.assertRaises(ValueError):
            _ = compute_decode_aggregate_metrics(
                materials=materials,
                is_valid=is_valid,
                padding_idx=0,
                end_of_structure_idx=2,
                air_material_idx=3,
            )

    def test_compute_decode_aggregate_metrics_raises_on_shape_mismatch(self) -> None:
        # given
        materials = torch.zeros((2, 3), dtype=torch.long)
        is_valid = torch.zeros((2, 4), dtype=torch.float32)

        # when / then
        with self.assertRaises(ValueError):
            _ = compute_decode_aggregate_metrics(
                materials=materials,
                is_valid=is_valid,
                padding_idx=0,
                end_of_structure_idx=2,
                air_material_idx=3,
            )

    def test_compute_decode_aggregate_metrics_raises_on_invalid_is_valid_dims(self) -> None:
        # given
        materials = torch.zeros((2, 3), dtype=torch.long)
        is_valid = torch.zeros((2, 3, 1), dtype=torch.float32)

        # when / then
        with self.assertRaises(ValueError):
            _ = compute_decode_aggregate_metrics(
                materials=materials,
                is_valid=is_valid,
                padding_idx=0,
                end_of_structure_idx=2,
                air_material_idx=3,
            )

    def test_compute_decode_aggregate_metrics_handles_empty_batch(self) -> None:
        # given
        materials = torch.zeros((0, 5), dtype=torch.long)
        is_valid = torch.zeros((0, 5), dtype=torch.float32)

        # when
        metrics = compute_decode_aggregate_metrics(
            materials=materials,
            is_valid=is_valid,
            padding_idx=0,
            end_of_structure_idx=2,
            air_material_idx=3,
        )

        # then
        self.assertEqual(metrics["decode_num_examples"], 0.0)
        self.assertEqual(metrics["decode_invalid_rate"], 0.0)
        self.assertEqual(metrics["decode_length_mean"], 0.0)

    def test_compute_decode_aggregate_metrics_reports_invalid_reasons_and_lengths(
        self,
    ) -> None:
        # given
        padding_idx = 0
        end_of_structure_idx = 2
        air_material_idx = 3
        materials = torch.tensor(
            [
                [air_material_idx, 4, end_of_structure_idx, padding_idx, padding_idx],
                [air_material_idx, 4, 5, 6, 7],
                [air_material_idx, 4, end_of_structure_idx, padding_idx, padding_idx],
                [4, end_of_structure_idx, padding_idx, padding_idx, padding_idx],
            ],
            dtype=torch.long,
        )
        is_valid = torch.tensor(
            [
                [1, 1, 1, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
            ],
            dtype=torch.float32,
        )

        # when
        metrics = compute_decode_aggregate_metrics(
            materials=materials,
            is_valid=is_valid,
            padding_idx=padding_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
        )

        # then
        self.assertEqual(metrics["decode_num_examples"], 4.0)
        self.assertAlmostEqual(metrics["decode_invalid_rate"], 0.75, places=7)
        self.assertAlmostEqual(
            metrics["decode_invalid_missing_air_start_rate"], 0.25, places=7
        )
        self.assertAlmostEqual(metrics["decode_invalid_unfinished_rate"], 0.25, places=7)
        self.assertAlmostEqual(
            metrics["decode_invalid_invalid_sequence_rate"], 0.25, places=7
        )
        self.assertAlmostEqual(metrics["decode_length_mean"], 3.25, places=7)
        self.assertEqual(metrics["decode_length_min"], 2.0)
        self.assertEqual(metrics["decode_length_max"], 5.0)
        self.assertEqual(metrics["decode_length_median"], 3.0)


if __name__ == "__main__":
    unittest.main()

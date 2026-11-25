import os
import tempfile
import unittest
from typing import Any, Dict, Optional, Tuple

import h5py
import numpy as np

from multilayerai.dataset.dataset_type import DatasetType
from multilayerai.targets.hdf5_writer import (
    create_targets_dataset_file,
    write_targets_chunk,
)
from multilayerai.targets.metadata_schema import FamilyId, Origin, Variant
from multilayerai.targets.parameter_bounds import TargetParameterBounds


class TestExtendedFamilyMetadata(unittest.TestCase):
    def test_new_family_identifiers_extend_existing_codes_without_renumbering(
        self,
    ) -> None:
        # given
        expected_values = {
            FamilyId.F4B: 6,
            FamilyId.F5: 7,
            FamilyId.F6: 8,
            FamilyId.F7: 9,
        }

        # when
        observed_values = {
            family_identifier: family_identifier.value
            for family_identifier in expected_values
        }

        # then
        self.assertEqual(observed_values, expected_values)

    def _generator_config(
        self, enabled_template_ids: Optional[Tuple[int, ...]] = None
    ) -> Dict[str, Any]:
        f7_bounds = TargetParameterBounds().to_dict()["F7"]
        if enabled_template_ids is not None:
            f7_bounds["template_id"] = {"choices": list(enabled_template_ids)}
        return {"parameter_bounds": {"F7": f7_bounds}}

    def _write_metadata(
        self,
        metadata: Dict[str, np.ndarray],
        generator_config: Any = None,
    ) -> None:
        num_rows = int(metadata["family_id"].shape[0])
        target_rta = np.zeros((num_rows, 2, 3), dtype=np.float32)
        target_rta[:, :, 0] = 1.0
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_path = os.path.join(temporary_directory, "targets.hdf5")
            with h5py.File(dataset_path, "w") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.array([3.0, 14.0], dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=0,
                    generator_config=(
                        self._generator_config()
                        if generator_config is None
                        else generator_config
                    ),
                )
                write_targets_chunk(
                    file=writer,
                    dataset_type=DatasetType.TRAIN,
                    chunk_idx=0,
                    target_rta=target_rta,
                    metadata=metadata,
                )

    def _synthetic_metadata(
        self,
        family_id: FamilyId,
        params: Dict[str, float],
        edge_width_um: Optional[float] = None,
    ) -> Dict[str, np.ndarray]:
        metadata = {
            "origin": np.array([Origin.SYNTHETIC.value], dtype=np.int8),
            "family_id": np.array([family_id.value], dtype=np.int16),
            "variant": np.array([Variant.SMOOTH.value], dtype=np.int8),
            "pair_id": np.array([-1], dtype=np.int64),
            "retention_source_dataset_type": np.array([-1], dtype=np.int8),
            "retention_source_index": np.array([-1], dtype=np.int64),
        }
        if edge_width_um is not None:
            metadata["w"] = np.array([edge_width_um], dtype=np.float32)
        for parameter_name, parameter_value in params.items():
            metadata[parameter_name] = np.array([parameter_value], dtype=np.float32)
        return metadata

    def _f7_params(self, template_id: int, count: int = 0) -> Dict[str, float]:
        if template_id == 0:
            params = {
                "template_id": 0.0,
                "center": 8.0,
                "top_material_index": 0.0,
                "spacer_material_index": 1.0,
                "back_material_index": 0.0,
            }
            num_layers = 3
        elif template_id == 1:
            params = {
                "template_id": 1.0,
                "center": 8.0,
                "cavity_count": float(count),
                "metal_material_index": 0.0,
                "spacer_material_index": 1.0,
                "back_material_index": 0.0,
                "detuning_fraction": 0.1,
            }
            num_layers = 2 * count + 1
        else:
            params = {
                "template_id": 2.0,
                "center": 4.0,
                "pair_count": float(count),
                "high_material_index": 0.0,
                "low_material_index": 0.0,
                "back_material_index": 0.0,
            }
            num_layers = 2 * count + 2
        for layer_index in range(num_layers):
            params[f"layer_{layer_index}_um"] = 0.1 + 0.01 * layer_index
        return params

    def test_accepts_f5_and_f6_reconstructive_metadata(self) -> None:
        # given
        cases = [
            self._synthetic_metadata(
                FamilyId.F5,
                {
                    "lambda1": 5.0,
                    "band_width": 2.0,
                    "A_blk": 0.8,
                    "T_hi": 0.9,
                    "rho": 0.1,
                    "symmetric_split": 0.4,
                    "submode": 1.0,
                    "snap": 0.0,
                },
                edge_width_um=0.1,
            ),
            self._synthetic_metadata(
                FamilyId.F6,
                {
                    "center": 8.0,
                    "sigma": 0.3,
                    "amplitude": 0.9,
                    "baseline": 0.05,
                    "snap": 1.0,
                },
            ),
        ]

        # when & then
        for metadata in cases:
            with self.subTest(family_id=int(metadata["family_id"][0])):
                self._write_metadata(metadata)

    def test_rejects_nonbinary_f5_and_f6_flags(self) -> None:
        # given
        cases = [
            (
                FamilyId.F5,
                {
                    "lambda1": 5.0,
                    "band_width": 2.0,
                    "A_blk": 0.8,
                    "T_hi": 0.9,
                    "rho": 0.1,
                    "symmetric_split": 0.4,
                    "submode": 0.5,
                    "snap": 0.0,
                },
                0.1,
                "binary submode",
            ),
            (
                FamilyId.F6,
                {
                    "center": 8.0,
                    "sigma": 0.3,
                    "amplitude": 0.9,
                    "baseline": 0.05,
                    "snap": 2.0,
                },
                None,
                "binary snap",
            ),
        ]

        # when & then
        for family_id, params, edge_width_um, expected_message in cases:
            with self.subTest(family_id=family_id):
                with self.assertRaisesRegex(ValueError, expected_message):
                    self._write_metadata(
                        self._synthetic_metadata(
                            family_id,
                            params,
                            edge_width_um=edge_width_um,
                        )
                    )

    def test_accepts_every_rendered_template_and_supported_count(self) -> None:
        # given
        parameter_cases = [self._f7_params(0)]
        parameter_cases.extend(self._f7_params(1, count) for count in (1, 2, 3))
        parameter_cases.extend(self._f7_params(2, count) for count in (3, 4, 5, 6))

        # when & then
        for params in parameter_cases:
            with self.subTest(
                template_id=params["template_id"],
                count=params.get("cavity_count", params.get("pair_count")),
            ):
                self._write_metadata(self._synthetic_metadata(FamilyId.F7, params))

    def test_accepts_exact_template_center_boundaries(self) -> None:
        # given
        parameter_cases = []
        for center in (3.5, 13.0):
            parameter_cases.append({**self._f7_params(0), "center": center})
            parameter_cases.append({**self._f7_params(1, 1), "center": center})
        for center in (3.5, 4.2):
            parameter_cases.append({**self._f7_params(2, 3), "center": center})

        # when & then
        for params in parameter_cases:
            with self.subTest(
                template_id=params["template_id"],
                center=params["center"],
            ):
                self._write_metadata(self._synthetic_metadata(FamilyId.F7, params))

    def test_accepts_tamm_metadata_when_only_tamm_template_is_enabled(self) -> None:
        # given
        metadata = self._synthetic_metadata(FamilyId.F7, self._f7_params(2, 3))
        generator_config = self._generator_config(enabled_template_ids=(2,))

        # when
        self._write_metadata(metadata, generator_config=generator_config)

        # then
        self.assertEqual(
            generator_config["parameter_bounds"]["F7"]["template_id"], {"choices": [2]}
        )

    def test_rejects_invalid_template_and_count_values(self) -> None:
        # given
        invalid_cases = [
            ({**self._f7_params(0), "template_id": 0.5}, "template_id"),
            ({**self._f7_params(0), "template_id": 3.0}, "template_id"),
            ({**self._f7_params(1, 1), "cavity_count": 1.5}, "cavity_count"),
            ({**self._f7_params(1, 1), "cavity_count": 4.0}, "cavity_count"),
            ({**self._f7_params(2, 3), "pair_count": 2.0}, "pair_count"),
            ({**self._f7_params(2, 3), "pair_count": np.nan}, "pair_count"),
        ]

        # when & then
        for params, expected_message in invalid_cases:
            with self.subTest(params=params):
                with self.assertRaisesRegex(ValueError, expected_message):
                    self._write_metadata(self._synthetic_metadata(FamilyId.F7, params))

    def test_rejects_invalid_center_detuning_material_and_layer_values(self) -> None:
        # given
        invalid_cases = [
            ({**self._f7_params(0), "center": 3.4}, "Salisbury center"),
            ({**self._f7_params(0), "center": 13.1}, "Salisbury center"),
            ({**self._f7_params(1, 1), "center": 13.1}, "multi-cavity center"),
            ({**self._f7_params(2, 3), "center": 4.3}, "Tamm center"),
            (
                {**self._f7_params(1, 1), "detuning_fraction": 0.0},
                "detuning_fraction",
            ),
            (
                {**self._f7_params(1, 1), "detuning_fraction": 1.0},
                "detuning_fraction",
            ),
            (
                {**self._f7_params(1, 1), "metal_material_index": -1.0},
                "non-negative integer",
            ),
            (
                {**self._f7_params(2, 3), "high_material_index": 0.5},
                "non-negative integer",
            ),
            ({**self._f7_params(0), "layer_0_um": 0.0}, "must be positive"),
        ]

        # when & then
        for params, expected_message in invalid_cases:
            with self.subTest(params=params):
                with self.assertRaisesRegex(ValueError, expected_message):
                    self._write_metadata(self._synthetic_metadata(FamilyId.F7, params))

    def test_rejects_material_indexes_outside_configured_choice_lists(self) -> None:
        # given
        invalid_cases = [
            ({**self._f7_params(0), "top_material_index": 2.0}, "top_material_index"),
            (
                {**self._f7_params(0), "spacer_material_index": 2.0},
                "spacer_material_index",
            ),
            (
                {**self._f7_params(0), "back_material_index": 2.0},
                "back_material_index",
            ),
            (
                {**self._f7_params(1, 1), "metal_material_index": 2.0},
                "metal_material_index",
            ),
            (
                {**self._f7_params(1, 1), "spacer_material_index": 3.0},
                "spacer_material_index",
            ),
            (
                {**self._f7_params(1, 1), "back_material_index": 2.0},
                "back_material_index",
            ),
            (
                {**self._f7_params(2, 3), "high_material_index": 1.0},
                "high_material_index",
            ),
            (
                {**self._f7_params(2, 3), "low_material_index": 1.0},
                "low_material_index",
            ),
            (
                {**self._f7_params(2, 3), "back_material_index": 1.0},
                "back_material_index",
            ),
        ]

        # when & then
        for params, expected_message in invalid_cases:
            with self.subTest(params=params):
                with self.assertRaisesRegex(ValueError, expected_message):
                    self._write_metadata(self._synthetic_metadata(FamilyId.F7, params))

    def test_rejects_f7_rows_without_matching_generator_provenance(self) -> None:
        # given
        params = self._f7_params(1, 1)

        # when & then
        with self.assertRaisesRegex(ValueError, "require generator_config_json"):
            self._write_metadata(
                self._synthetic_metadata(FamilyId.F7, params),
                generator_config={},
            )
        with self.assertRaisesRegex(ValueError, "enabled by generator provenance"):
            self._write_metadata(
                self._synthetic_metadata(FamilyId.F7, params),
                generator_config=self._generator_config(enabled_template_ids=(0,)),
            )

    def test_rejects_malformed_f7_generator_provenance(self) -> None:
        # given
        metadata = self._synthetic_metadata(FamilyId.F7, self._f7_params(0))
        invalid_cases = [
            ([], "require generator_config_json"),
            ({"parameter_bounds": []}, "require generator_config_json"),
            ({"parameter_bounds": {"F7": []}}, "require generator_config_json"),
            (
                {"parameter_bounds": {"F7": {"template_id": []}}},
                "template_id.choices must be present",
            ),
            (
                {"parameter_bounds": {"F7": {"template_id": {"choices": "0"}}}},
                "template_id.choices must be a non-empty list",
            ),
            (
                {"parameter_bounds": {"F7": {"template_id": {"choices": []}}}},
                "template_id.choices must be a non-empty list",
            ),
            (
                {"parameter_bounds": {"F7": {"template_id": {"choices": [3]}}}},
                "invalid template_id choices",
            ),
            (
                {"parameter_bounds": {"F7": {"template_id": {"choices": [0]}}}},
                "complete material-choice generator provenance",
            ),
        ]

        # when & then
        for generator_config, expected_message in invalid_cases:
            with self.subTest(generator_config=generator_config):
                with self.assertRaisesRegex(ValueError, expected_message):
                    self._write_metadata(
                        metadata,
                        generator_config=generator_config,
                    )

    def test_rejects_missing_required_and_populated_unused_template_fields(
        self,
    ) -> None:
        # given
        missing_required = self._f7_params(0)
        del missing_required["layer_2_um"]
        populated_unused = {
            **self._f7_params(0),
            "pair_count": 3.0,
        }
        cases = [
            (missing_required, "finite layer_2_um"),
            (populated_unused, "pair_count=NaN"),
        ]

        # when & then
        for params, expected_message in cases:
            with self.subTest(params=params):
                with self.assertRaisesRegex(ValueError, expected_message):
                    self._write_metadata(self._synthetic_metadata(FamilyId.F7, params))


if __name__ == "__main__":
    unittest.main()

import json
import os
import tempfile
import unittest
from typing import Any, Dict

import h5py
import numpy as np

from multilayerai.dataset import RTADataset, RTADatasetMode, RTATargetSample
from multilayerai.dataset.dataset_type import DatasetType
from multilayerai.targets.hdf5_writer import (
    NUM_LAYERS_NONE_GROUP_KEY,
    TARGETS_SCHEMA_VERSION,
    create_targets_dataset_file,
    write_targets_chunk,
)
from multilayerai.targets.metadata_schema import FamilyId, Origin, Variant


class TestHdf5Writer(unittest.TestCase):

    def test_unknown_origin_sentinel_is_invalid_for_test_retention_rows(self) -> None:
        # given
        with (
            tempfile.TemporaryDirectory() as directory,
            h5py.File(os.path.join(directory, "targets.hdf5"), "w") as writer,
        ):
            create_targets_dataset_file(
                writer, np.arange(4, dtype=np.float32), {"Air": 0}, 2, {}
            )
            metadata = self._retention_metadata(1, DatasetType.TEST, np.array([5]))
            metadata["retention_source_dataset_type"][:] = -1
            # when / then
            with self.assertRaises(ValueError) as context:
                write_targets_chunk(
                    writer, DatasetType.TEST, 0, self._target_rta(1, 4), metadata
                )
            self.assertEqual(
                str(context.exception),
                "Retention rows must set retention_source_dataset_type to a valid split ID. First failing row index: 0.",
            )
            self.assertEqual(writer["TEST"].attrs["num_rows"], 0)

    def _base_generator_config(self) -> Dict[str, Any]:
        return {
            "seed": 123,
            "train_num_rows": 4,
            "val_num_rows": 2,
            "hard_edge_fraction": 0.2,
        }

    def _base_metadata(self, num_rows: int) -> Dict[str, np.ndarray]:
        return {
            "origin": np.zeros((num_rows,), dtype=np.int8),
            "family_id": np.full((num_rows,), 2, dtype=np.int16),
            "variant": np.zeros((num_rows,), dtype=np.int8),
            "pair_id": np.full((num_rows,), -1, dtype=np.int64),
            "retention_source_dataset_type": np.full(num_rows, -1, dtype=np.int8),
            "retention_source_index": np.full(num_rows, -1, dtype=np.int64),
            "w": np.full((num_rows,), 0.12, dtype=np.float32),
            "A_35": np.full((num_rows,), 0.2, dtype=np.float64),
            "A_58": np.full((num_rows,), 0.8, dtype=np.float64),
            "A_814": np.full((num_rows,), 0.05, dtype=np.float64),
        }

    def _target_rta(self, num_rows: int, num_wavelengths: int) -> np.ndarray:
        reflectivity = np.full((num_rows, num_wavelengths), 0.7, dtype=np.float32)
        transmissivity = np.zeros((num_rows, num_wavelengths), dtype=np.float32)
        absorptivity = 1.0 - reflectivity
        return np.stack((reflectivity, transmissivity, absorptivity), axis=-1)

    def _retention_metadata(
        self,
        num_rows: int,
        source_dataset_type: DatasetType,
        source_indices: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        return {
            "origin": np.ones((num_rows,), dtype=np.int8),
            "family_id": np.zeros((num_rows,), dtype=np.int16),
            "variant": np.zeros((num_rows,), dtype=np.int8),
            "pair_id": np.full((num_rows,), -1, dtype=np.int64),
            "retention_source_dataset_type": np.full(
                (num_rows,), int(source_dataset_type.value), dtype=np.int8
            ),
            "retention_source_index": source_indices.astype(np.int64, copy=False),
        }

    def _f0_metadata(
        self, num_rows: int, variant: int, pair_id: int
    ) -> Dict[str, np.ndarray]:
        return {
            "origin": np.full((num_rows,), Origin.SYNTHETIC.value, dtype=np.int8),
            "family_id": np.full((num_rows,), FamilyId.F0.value, dtype=np.int16),
            "variant": np.full((num_rows,), variant, dtype=np.int8),
            "pair_id": np.full((num_rows,), pair_id, dtype=np.int64),
            "retention_source_dataset_type": np.full((num_rows,), -1, dtype=np.int8),
            "retention_source_index": np.full((num_rows,), -1, dtype=np.int64),
            "ge_top_um": np.full((num_rows,), 0.3, dtype=np.float32),
            "ag_ultrathin_um": np.full((num_rows,), 0.01, dtype=np.float32),
            "ge_mid_um": np.full((num_rows,), 0.6, dtype=np.float32),
            "ag_back_um": np.full((num_rows,), 0.04, dtype=np.float32),
        }

    def test_create_targets_dataset_file_sets_required_attributes_and_groups(
        self,
    ) -> None:
        # given
        wavelengths_um = np.linspace(3.0, 14.0, 4, dtype=np.float32)
        materials_to_indices = {"Air": 0, "Ge": 1, "Ag": 2, "Si": 3}
        generator_config = self._base_generator_config()

        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                # when
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=wavelengths_um,
                    materials_to_indices=materials_to_indices,
                    max_layers=8,
                    generator_config=generator_config,
                )

                # then
                self.assertTrue(bool(writer.attrs["initialized"]))
                np.testing.assert_allclose(
                    writer.attrs["wavelengths_um"], wavelengths_um
                )
                self.assertEqual(int(writer.attrs["max_layers"]), 8)
                self.assertEqual(int(writer.attrs["num_rows"]), 0)
                self.assertEqual(
                    int(writer.attrs["targets_schema_version"]),
                    TARGETS_SCHEMA_VERSION,
                )
                self.assertEqual(
                    json.loads(writer.attrs["materials_to_indices"]),
                    materials_to_indices,
                )
                self.assertEqual(
                    json.loads(writer.attrs["indices_to_materials"]),
                    {"0": "Air", "1": "Ge", "2": "Ag", "3": "Si"},
                )
                self.assertEqual(
                    json.loads(writer.attrs["dataset_type_to_index"]),
                    {"TRAIN": 0, "VALIDATION": 1, "TEST": 2},
                )
                self.assertEqual(
                    json.loads(writer.attrs["generator_config_json"]), generator_config
                )
                for dataset_type in DatasetType:
                    split_name = dataset_type.name
                    self.assertIn(split_name, writer)
                    self.assertEqual(int(writer[split_name].attrs["num_rows"]), 0)
                    self.assertIn(NUM_LAYERS_NONE_GROUP_KEY, writer[split_name])

    def test_create_targets_dataset_file_is_idempotent_for_initialized_file(
        self,
    ) -> None:
        # given
        wavelengths_um = np.linspace(3.0, 14.0, 4, dtype=np.float32)
        materials_to_indices = {"Air": 0, "Ge": 1}
        initial_generator_config = self._base_generator_config()
        new_generator_config = {"seed": 999}

        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=wavelengths_um,
                    materials_to_indices=materials_to_indices,
                    max_layers=5,
                    generator_config=initial_generator_config,
                )
                writer.attrs["num_rows"] = 7

                # when
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.array([99.0], dtype=np.float32),
                    materials_to_indices={"X": 0},
                    max_layers=1,
                    generator_config=new_generator_config,
                )

                # then
                np.testing.assert_allclose(
                    writer.attrs["wavelengths_um"], wavelengths_um
                )
                self.assertEqual(int(writer.attrs["max_layers"]), 5)
                self.assertEqual(int(writer.attrs["num_rows"]), 7)
                self.assertEqual(
                    json.loads(writer.attrs["generator_config_json"]),
                    initial_generator_config,
                )

    def test_write_targets_chunk_writes_data_and_updates_row_counters(self) -> None:
        # given
        wavelengths_um = np.linspace(3.0, 14.0, 4, dtype=np.float32)
        materials_to_indices = {"Air": 0, "Ge": 1}

        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=wavelengths_um,
                    materials_to_indices=materials_to_indices,
                    max_layers=5,
                    generator_config=self._base_generator_config(),
                )

                # when
                train_target_rta = self._target_rta(num_rows=3, num_wavelengths=4)
                train_metadata = self._base_metadata(num_rows=3)
                write_targets_chunk(
                    file=writer,
                    dataset_type=DatasetType.TRAIN,
                    chunk_idx=0,
                    target_rta=train_target_rta,
                    metadata=train_metadata,
                )

                validation_target_rta = self._target_rta(num_rows=2, num_wavelengths=4)
                validation_metadata = self._retention_metadata(
                    num_rows=2,
                    source_dataset_type=DatasetType.VALIDATION,
                    source_indices=np.array([5, 9], dtype=np.int64),
                )
                write_targets_chunk(
                    file=writer,
                    dataset_type=DatasetType.VALIDATION,
                    chunk_idx=1,
                    target_rta=validation_target_rta,
                    metadata=validation_metadata,
                )

                # then
                self.assertEqual(int(writer.attrs["num_rows"]), 5)
                self.assertEqual(int(writer["TRAIN"].attrs["num_rows"]), 3)
                self.assertEqual(int(writer["VALIDATION"].attrs["num_rows"]), 2)

                train_chunk = writer["TRAIN"][NUM_LAYERS_NONE_GROUP_KEY]["chunk_idx=0"]
                self.assertEqual(int(train_chunk.attrs["num_rows"]), 3)
                self.assertEqual(train_chunk["RTA"].dtype, np.dtype(np.float32))
                self.assertEqual(train_chunk["dataset_type"].dtype, np.dtype(np.int8))
                np.testing.assert_array_equal(
                    train_chunk["dataset_type"][:],
                    np.full(3, DatasetType.TRAIN.value, dtype=np.int8),
                )
                self.assertEqual(
                    train_chunk["metadata"]["origin"].dtype,
                    np.dtype(np.int8),
                )
                self.assertEqual(
                    train_chunk["metadata"]["family_id"].dtype,
                    np.dtype(np.int16),
                )
                self.assertEqual(
                    train_chunk["metadata"]["A_35"].dtype,
                    np.dtype(np.float32),
                )
                self.assertEqual(
                    train_chunk["metadata"]["A_58"].dtype,
                    np.dtype(np.float32),
                )
                self.assertEqual(
                    train_chunk["metadata"]["A_814"].dtype,
                    np.dtype(np.float32),
                )
                self.assertTrue(np.all(np.isfinite(train_chunk["metadata"]["w"][:])))
                self.assertTrue(np.all(np.isnan(train_chunk["metadata"]["lambda1"][:])))

                validation_chunk = writer["VALIDATION"][NUM_LAYERS_NONE_GROUP_KEY][
                    "chunk_idx=1"
                ]
                np.testing.assert_array_equal(
                    validation_chunk["dataset_type"][:],
                    np.full(2, DatasetType.VALIDATION.value, dtype=np.int8),
                )
                self.assertTrue(np.all(np.isnan(validation_chunk["metadata"]["w"][:])))

    def test_write_targets_chunk_raises_when_required_metadata_column_is_missing(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )
                metadata = self._base_metadata(num_rows=2)
                del metadata["pair_id"]

                # when & then
                with self.assertRaises(ValueError):
                    write_targets_chunk(
                        file=writer,
                        dataset_type=DatasetType.TRAIN,
                        chunk_idx=0,
                        target_rta=self._target_rta(num_rows=2, num_wavelengths=4),
                        metadata=metadata,
                    )

    def test_write_targets_chunk_raises_when_target_shape_is_invalid(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )
                invalid_target_rta = np.zeros((2, 4, 2), dtype=np.float32)

                # when & then
                with self.assertRaises(ValueError) as context:
                    write_targets_chunk(
                        file=writer,
                        dataset_type=DatasetType.TRAIN,
                        chunk_idx=0,
                        target_rta=invalid_target_rta,
                        metadata=self._base_metadata(num_rows=2),
                    )
                self.assertEqual(
                    str(context.exception),
                    "target_rta must have shape [N, W, 3]. Received shape=(2, 4, 2).",
                )

    def test_write_targets_chunk_raises_when_wavelength_dimension_mismatches(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )

                # when & then
                with self.assertRaises(ValueError) as context:
                    write_targets_chunk(
                        file=writer,
                        dataset_type=DatasetType.TRAIN,
                        chunk_idx=0,
                        target_rta=self._target_rta(num_rows=2, num_wavelengths=5),
                        metadata=self._base_metadata(num_rows=2),
                    )
                self.assertEqual(
                    str(context.exception),
                    "target_rta wavelength dimension does not match file wavelengths. "
                    "Received W=5, expected W=4.",
                )

    def test_write_targets_chunk_raises_when_target_contains_non_finite_values(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )
                target_rta = self._target_rta(num_rows=2, num_wavelengths=4)
                target_rta[0, 0, 0] = np.nan

                # when & then
                with self.assertRaises(ValueError) as context:
                    write_targets_chunk(
                        file=writer,
                        dataset_type=DatasetType.TRAIN,
                        chunk_idx=0,
                        target_rta=target_rta,
                        metadata=self._base_metadata(num_rows=2),
                    )
                self.assertEqual(
                    str(context.exception),
                    "target_rta contains non-finite values.",
                )

    def test_write_targets_chunk_raises_when_metadata_rows_do_not_match_targets(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )
                metadata = self._base_metadata(num_rows=2)
                metadata["origin"] = np.zeros(3, dtype=np.int8)

                # when & then
                with self.assertRaises(ValueError):
                    write_targets_chunk(
                        file=writer,
                        dataset_type=DatasetType.TRAIN,
                        chunk_idx=0,
                        target_rta=self._target_rta(num_rows=2, num_wavelengths=4),
                        metadata=metadata,
                    )

    def test_write_targets_chunk_raises_when_chunk_already_exists(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )
                metadata = self._base_metadata(num_rows=2)
                write_targets_chunk(
                    file=writer,
                    dataset_type=DatasetType.TRAIN,
                    chunk_idx=0,
                    target_rta=self._target_rta(num_rows=2, num_wavelengths=4),
                    metadata=metadata,
                )

                # when & then
                with self.assertRaises(ValueError):
                    write_targets_chunk(
                        file=writer,
                        dataset_type=DatasetType.TRAIN,
                        chunk_idx=0,
                        target_rta=self._target_rta(num_rows=2, num_wavelengths=4),
                        metadata=metadata,
                    )

    def test_create_targets_dataset_file_raises_when_wavelengths_are_invalid(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                # when & then
                with self.assertRaises(ValueError):
                    create_targets_dataset_file(
                        file=writer,
                        wavelengths_um=np.zeros((2, 2), dtype=np.float32),
                        materials_to_indices={"Air": 0},
                        max_layers=4,
                        generator_config=self._base_generator_config(),
                    )

    def test_create_targets_dataset_file_raises_when_materials_are_empty(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                # when & then
                with self.assertRaises(ValueError):
                    create_targets_dataset_file(
                        file=writer,
                        wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                        materials_to_indices={},
                        max_layers=4,
                        generator_config=self._base_generator_config(),
                    )

    def test_create_targets_dataset_file_raises_when_max_layers_is_negative(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                # when & then
                with self.assertRaises(ValueError):
                    create_targets_dataset_file(
                        file=writer,
                        wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                        materials_to_indices={"Air": 0},
                        max_layers=-1,
                        generator_config=self._base_generator_config(),
                    )

    def test_write_targets_chunk_raises_when_file_is_not_initialized(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                # when & then
                with self.assertRaises(ValueError):
                    write_targets_chunk(
                        file=writer,
                        dataset_type=DatasetType.TRAIN,
                        chunk_idx=0,
                        target_rta=self._target_rta(num_rows=2, num_wavelengths=4),
                        metadata=self._base_metadata(num_rows=2),
                    )

    def test_write_targets_chunk_raises_when_chunk_idx_is_negative(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )

                # when & then
                with self.assertRaises(ValueError):
                    write_targets_chunk(
                        file=writer,
                        dataset_type=DatasetType.TRAIN,
                        chunk_idx=-1,
                        target_rta=self._target_rta(num_rows=2, num_wavelengths=4),
                        metadata=self._base_metadata(num_rows=2),
                    )

    def test_write_targets_chunk_raises_when_split_group_is_missing(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )
                del writer[DatasetType.VALIDATION.name]

                # when & then
                with self.assertRaises(ValueError):
                    write_targets_chunk(
                        file=writer,
                        dataset_type=DatasetType.VALIDATION,
                        chunk_idx=0,
                        target_rta=self._target_rta(num_rows=2, num_wavelengths=4),
                        metadata=self._base_metadata(num_rows=2),
                    )

    def test_write_targets_chunk_raises_when_num_layers_none_group_is_missing(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )
                del writer[DatasetType.TRAIN.name][NUM_LAYERS_NONE_GROUP_KEY]

                # when & then
                with self.assertRaises(ValueError):
                    write_targets_chunk(
                        file=writer,
                        dataset_type=DatasetType.TRAIN,
                        chunk_idx=0,
                        target_rta=self._target_rta(num_rows=2, num_wavelengths=4),
                        metadata=self._base_metadata(num_rows=2),
                    )

    def test_write_targets_chunk_raises_when_metadata_column_is_not_1d(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )
                metadata = self._base_metadata(num_rows=2)
                metadata["origin"] = np.zeros((2, 1), dtype=np.int8)

                # when & then
                with self.assertRaises(ValueError):
                    write_targets_chunk(
                        file=writer,
                        dataset_type=DatasetType.TRAIN,
                        chunk_idx=0,
                        target_rta=self._target_rta(num_rows=2, num_wavelengths=4),
                        metadata=metadata,
                    )

    def test_create_targets_dataset_file_raises_when_materials_missing_air(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                # when & then
                with self.assertRaises(ValueError):
                    create_targets_dataset_file(
                        file=writer,
                        wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                        materials_to_indices={"Ge": 0, "Ag": 1},
                        max_layers=4,
                        generator_config=self._base_generator_config(),
                    )

    def test_create_targets_dataset_file_raises_when_material_indices_are_not_contiguous(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                # when & then
                with self.assertRaises(ValueError):
                    create_targets_dataset_file(
                        file=writer,
                        wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                        materials_to_indices={"Air": 0, "Ge": 2},
                        max_layers=4,
                        generator_config=self._base_generator_config(),
                    )

    def test_create_targets_dataset_file_raises_when_material_indices_are_not_unique(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                # when & then
                with self.assertRaises(ValueError):
                    create_targets_dataset_file(
                        file=writer,
                        wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                        materials_to_indices={"Air": 0, "Ge": 0},
                        max_layers=4,
                        generator_config=self._base_generator_config(),
                    )

    def test_write_targets_chunk_raises_when_target_values_are_out_of_bounds(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )
                target_rta = self._target_rta(num_rows=2, num_wavelengths=4)
                target_rta[0, 0, 0] = 1.2

                # when & then
                with self.assertRaises(ValueError) as context:
                    write_targets_chunk(
                        file=writer,
                        dataset_type=DatasetType.TRAIN,
                        chunk_idx=0,
                        target_rta=target_rta,
                        metadata=self._base_metadata(num_rows=2),
                    )
                self.assertEqual(
                    str(context.exception),
                    "target_rta values must be within [0, 1] with tolerance=1e-6.",
                )

    def test_write_targets_chunk_raises_when_target_value_is_below_lower_bound(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )
                target_rta = self._target_rta(num_rows=2, num_wavelengths=4)
                target_rta[0, 0, 0] = -0.1

                # when & then
                with self.assertRaises(ValueError) as context:
                    write_targets_chunk(
                        file=writer,
                        dataset_type=DatasetType.TRAIN,
                        chunk_idx=0,
                        target_rta=target_rta,
                        metadata=self._base_metadata(num_rows=2),
                    )
                self.assertEqual(
                    str(context.exception),
                    "target_rta values must be within [0, 1] with tolerance=1e-6.",
                )

    def test_write_targets_chunk_accepts_values_at_bounds_tolerance(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )
                target_rta = self._target_rta(num_rows=2, num_wavelengths=4)
                target_rta[0, 0] = np.array([-1e-6, 1.0 + 1e-6, 0.0], dtype=np.float32)

                # when
                write_targets_chunk(
                    file=writer,
                    dataset_type=DatasetType.TRAIN,
                    chunk_idx=0,
                    target_rta=target_rta,
                    metadata=self._base_metadata(num_rows=2),
                )

                # then
                np.testing.assert_array_equal(
                    writer[DatasetType.TRAIN.name]["num_layers=None"]["chunk_idx=0"][
                        "RTA"
                    ][:],
                    target_rta,
                )

    def test_write_targets_chunk_raises_when_target_sum_constraint_is_violated(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )
                target_rta = self._target_rta(num_rows=2, num_wavelengths=4)
                target_rta[0, 0, 2] = 0.1
                max_error = float(np.max(np.abs(target_rta.sum(axis=2) - 1.0)))

                # when & then
                with self.assertRaises(ValueError) as context:
                    write_targets_chunk(
                        file=writer,
                        dataset_type=DatasetType.TRAIN,
                        chunk_idx=0,
                        target_rta=target_rta,
                        metadata=self._base_metadata(num_rows=2),
                    )
                self.assertEqual(
                    str(context.exception),
                    "target_rta must satisfy R+T+A≈1 with atol=1e-6. "
                    f"Observed max absolute error={max_error}.",
                )

    def test_write_targets_chunk_rejects_sum_error_within_default_relative_tolerance(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )
                target_rta = self._target_rta(num_rows=2, num_wavelengths=4)
                target_rta[0, 0, 2] += np.float32(5e-6)
                max_error = float(np.max(np.abs(target_rta.sum(axis=2) - 1.0)))

                # when & then
                with self.assertRaises(ValueError) as context:
                    write_targets_chunk(
                        file=writer,
                        dataset_type=DatasetType.TRAIN,
                        chunk_idx=0,
                        target_rta=target_rta,
                        metadata=self._base_metadata(num_rows=2),
                    )
                self.assertEqual(
                    str(context.exception),
                    "target_rta must satisfy R+T+A≈1 with atol=1e-6. "
                    f"Observed max absolute error={max_error}.",
                )

    def test_write_targets_chunk_raises_when_wavelength_attribute_is_invalid(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )
                del writer.attrs["wavelengths_um"]

                # when & then
                with self.assertRaises(ValueError) as context:
                    write_targets_chunk(
                        file=writer,
                        dataset_type=DatasetType.TRAIN,
                        chunk_idx=0,
                        target_rta=self._target_rta(num_rows=2, num_wavelengths=4),
                        metadata=self._base_metadata(num_rows=2),
                    )
                self.assertEqual(
                    str(context.exception),
                    "File attribute wavelengths_um is missing or invalid.",
                )

    def test_write_targets_chunk_raises_when_retention_metadata_has_nonzero_family_id(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )
                metadata = self._base_metadata(num_rows=2)
                metadata["origin"] = np.ones((2,), dtype=np.int8)
                metadata["retention_source_dataset_type"] = np.full(
                    (2,), DatasetType.VALIDATION.value, dtype=np.int8
                )
                metadata["retention_source_index"] = np.array([2, 5], dtype=np.int64)

                # when & then
                with self.assertRaises(ValueError):
                    write_targets_chunk(
                        file=writer,
                        dataset_type=DatasetType.TRAIN,
                        chunk_idx=0,
                        target_rta=self._target_rta(num_rows=2, num_wavelengths=4),
                        metadata=metadata,
                    )

    def test_write_targets_chunk_raises_when_retention_metadata_has_paired_pair_id(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )
                metadata = self._retention_metadata(
                    num_rows=2,
                    source_dataset_type=DatasetType.TRAIN,
                    source_indices=np.array([1, 3], dtype=np.int64),
                )
                metadata["pair_id"] = np.array([0, 0], dtype=np.int64)

                # when & then
                with self.assertRaises(ValueError):
                    write_targets_chunk(
                        file=writer,
                        dataset_type=DatasetType.TRAIN,
                        chunk_idx=0,
                        target_rta=self._target_rta(num_rows=2, num_wavelengths=4),
                        metadata=metadata,
                    )

    def test_write_targets_chunk_raises_when_origin_is_out_of_int8_range(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )
                metadata = self._base_metadata(num_rows=2)
                metadata["origin"] = np.array([256, 256], dtype=np.int64)

                # when & then
                with self.assertRaises(ValueError):
                    write_targets_chunk(
                        file=writer,
                        dataset_type=DatasetType.TRAIN,
                        chunk_idx=0,
                        target_rta=self._target_rta(num_rows=2, num_wavelengths=4),
                        metadata=metadata,
                    )

    def test_write_targets_chunk_raises_when_origin_is_unsigned_integer(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )
                metadata = self._base_metadata(num_rows=2)
                metadata["origin"] = np.array([1, 1], dtype=np.uint8)

                # when & then
                with self.assertRaises(ValueError):
                    write_targets_chunk(
                        file=writer,
                        dataset_type=DatasetType.TRAIN,
                        chunk_idx=0,
                        target_rta=self._target_rta(num_rows=2, num_wavelengths=4),
                        metadata=metadata,
                    )

    def test_write_targets_chunk_raises_when_variant_is_out_of_int8_range(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )
                metadata = self._base_metadata(num_rows=2)
                metadata["variant"] = np.array([256, 256], dtype=np.int64)

                # when & then
                with self.assertRaises(ValueError):
                    write_targets_chunk(
                        file=writer,
                        dataset_type=DatasetType.TRAIN,
                        chunk_idx=0,
                        target_rta=self._target_rta(num_rows=2, num_wavelengths=4),
                        metadata=metadata,
                    )

    def test_write_targets_chunk_raises_when_retention_source_dataset_type_is_out_of_int8_range(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )
                metadata = self._base_metadata(num_rows=2)
                metadata["retention_source_dataset_type"] = np.array(
                    [256, 256], dtype=np.int64
                )

                # when & then
                with self.assertRaises(ValueError):
                    write_targets_chunk(
                        file=writer,
                        dataset_type=DatasetType.TRAIN,
                        chunk_idx=0,
                        target_rta=self._target_rta(num_rows=2, num_wavelengths=4),
                        metadata=metadata,
                    )

    def test_write_targets_chunk_raises_when_family_id_is_out_of_int16_range(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )
                metadata = self._base_metadata(num_rows=2)
                metadata["family_id"] = np.array([40000, 40000], dtype=np.int64)

                # when & then
                with self.assertRaises(ValueError):
                    write_targets_chunk(
                        file=writer,
                        dataset_type=DatasetType.TRAIN,
                        chunk_idx=0,
                        target_rta=self._target_rta(num_rows=2, num_wavelengths=4),
                        metadata=metadata,
                    )

    def test_write_targets_chunk_raises_when_retention_source_split_mismatches_output_split(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )
                metadata = self._retention_metadata(
                    num_rows=2,
                    source_dataset_type=DatasetType.VALIDATION,
                    source_indices=np.array([1, 3], dtype=np.int64),
                )

                # when & then
                with self.assertRaises(ValueError):
                    write_targets_chunk(
                        file=writer,
                        dataset_type=DatasetType.TRAIN,
                        chunk_idx=0,
                        target_rta=self._target_rta(num_rows=2, num_wavelengths=4),
                        metadata=metadata,
                    )

    def test_write_targets_chunk_raises_when_hard_boxy_row_has_negative_pair_id(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )
                metadata = self._base_metadata(num_rows=2)
                metadata["variant"] = np.full((2,), Variant.HARD.value, dtype=np.int8)
                metadata["w"] = np.full((2,), np.nan, dtype=np.float32)
                metadata["pair_id"] = np.full((2,), -1, dtype=np.int64)

                # when & then
                with self.assertRaises(ValueError):
                    write_targets_chunk(
                        file=writer,
                        dataset_type=DatasetType.TRAIN,
                        chunk_idx=0,
                        target_rta=self._target_rta(num_rows=2, num_wavelengths=4),
                        metadata=metadata,
                    )

    def test_write_targets_chunk_raises_when_smooth_boxy_row_has_invalid_negative_pair_id(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )
                metadata = self._base_metadata(num_rows=2)
                metadata["pair_id"] = np.full((2,), -2, dtype=np.int64)

                # when & then
                with self.assertRaises(ValueError):
                    write_targets_chunk(
                        file=writer,
                        dataset_type=DatasetType.TRAIN,
                        chunk_idx=0,
                        target_rta=self._target_rta(num_rows=2, num_wavelengths=4),
                        metadata=metadata,
                    )

    def test_write_targets_chunk_raises_when_f0_row_is_hard_variant(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )
                metadata = self._f0_metadata(
                    num_rows=2, variant=Variant.HARD.value, pair_id=-1
                )

                # when & then
                with self.assertRaises(ValueError):
                    write_targets_chunk(
                        file=writer,
                        dataset_type=DatasetType.TRAIN,
                        chunk_idx=0,
                        target_rta=self._target_rta(num_rows=2, num_wavelengths=4),
                        metadata=metadata,
                    )

    def test_write_targets_chunk_preserves_unknown_metadata_columns(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )
                metadata = self._base_metadata(num_rows=2)
                metadata["custom_score"] = np.array([0.5, 0.25], dtype=np.float64)
                write_targets_chunk(
                    file=writer,
                    dataset_type=DatasetType.TRAIN,
                    chunk_idx=0,
                    target_rta=self._target_rta(num_rows=2, num_wavelengths=4),
                    metadata=metadata,
                )

                # when
                custom_score = writer["TRAIN"][NUM_LAYERS_NONE_GROUP_KEY][
                    "chunk_idx=0"
                ]["metadata"]["custom_score"][:]

                # then
                np.testing.assert_allclose(custom_score, np.array([0.5, 0.25]))

    def test_write_targets_chunk_raises_for_unknown_string_metadata_column(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )
                metadata = self._base_metadata(num_rows=2)
                metadata["custom_label"] = np.array(["x", "y"], dtype=np.str_)

                # when & then
                with self.assertRaises(ValueError):
                    write_targets_chunk(
                        file=writer,
                        dataset_type=DatasetType.TRAIN,
                        chunk_idx=0,
                        target_rta=self._target_rta(num_rows=2, num_wavelengths=4),
                        metadata=metadata,
                    )

    def test_write_targets_chunk_raises_when_smooth_boxy_row_has_missing_w(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )
                metadata = self._base_metadata(num_rows=2)
                del metadata["w"]

                # when & then
                with self.assertRaises(ValueError):
                    write_targets_chunk(
                        file=writer,
                        dataset_type=DatasetType.TRAIN,
                        chunk_idx=0,
                        target_rta=self._target_rta(num_rows=2, num_wavelengths=4),
                        metadata=metadata,
                    )

    def test_writer_file_is_loadable_by_rta_dataset_targets_mode(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "rl_targets.hdf5")
            with h5py.File(dataset_path, "a") as writer:
                create_targets_dataset_file(
                    file=writer,
                    wavelengths_um=np.linspace(3.0, 14.0, 4, dtype=np.float32),
                    materials_to_indices={"Air": 0, "Ge": 1},
                    max_layers=2,
                    generator_config=self._base_generator_config(),
                )
                write_targets_chunk(
                    file=writer,
                    dataset_type=DatasetType.TRAIN,
                    chunk_idx=0,
                    target_rta=self._target_rta(num_rows=3, num_wavelengths=4),
                    metadata=self._base_metadata(num_rows=3),
                )

            dataset = RTADataset(
                dataset_path=dataset_path,
                cache_data=False,
                dataset_type=DatasetType.TRAIN,
                mode=RTADatasetMode.TARGETS,
            )

            # when
            sample = dataset[0]

            # then
            self.assertEqual(len(dataset), 3)
            self.assertIsInstance(sample, RTATargetSample)
            self.assertEqual(sample.target_rta.shape, (4, 3))
            self.assertEqual(sample.target_rta.dtype, np.dtype(np.float32))

import unittest
from unittest.mock import patch

import h5py
import numpy as np

from multilayerai.dataset.dataset_type import DatasetType
from multilayerai.dataset import static_writer
from multilayerai.dataset.static_writer import StaticSplitWriter, write_data


class TestStaticSplitWriter(unittest.TestCase):
    def setUp(self) -> None:
        self.file = h5py.File(
            "static-writer.hdf5", "w", driver="core", backing_store=False
        )
        self.addCleanup(self.file.close)
        self.file.attrs["num_rows"] = 0
        self.file.create_group("TRAIN").attrs["num_rows"] = 0

    def test_inconsistent_column_shapes_raise_before_writing(self) -> None:
        # given
        structures = np.zeros((2, 3))
        spectra = np.zeros((1, 3, 3))

        # when / then
        with self.assertRaises(ValueError) as error:
            write_data(
                self.file, 1, 0, 3, DatasetType.TRAIN, structures, structures, spectra
            )
        self.assertEqual(
            str(error.exception),
            "Static structures and R/T/A columns must have matching shapes.",
        )
        self.assertEqual(len(self.file["TRAIN"]), 0)

    def test_each_incompatible_column_is_rejected_before_any_chunk_is_created(
        self,
    ) -> None:
        # given
        structures = np.zeros((2, 3))
        cases = [
            (structures[:, :2], structures, np.zeros((2, 4, 3))),
            (structures, structures[:1], np.zeros((2, 4, 3))),
            (structures, structures, np.zeros((2, 3, 3))),
            (structures, structures, np.zeros((2, 4, 2))),
        ]
        # when / then
        for materials, thicknesses, spectra in cases:
            with (
                self.subTest(
                    shapes=(materials.shape, thicknesses.shape, spectra.shape)
                ),
                self.assertRaisesRegex(ValueError, "matching shapes"),
            ):
                write_data(
                    self.file,
                    1,
                    0,
                    4,
                    DatasetType.TRAIN,
                    materials,
                    thicknesses,
                    spectra,
                )
            self.assertEqual(len(self.file["TRAIN"]), 0)

    def test_buffered_split_appends_preserve_column_alignment_offsets_and_exact_chunk_sizes(
        self,
    ) -> None:
        # given
        self.file.create_group("TEST").attrs["num_rows"] = 0
        quotas = {DatasetType.TRAIN: {2: 3}, DatasetType.TEST: {2: 4}}
        writer = StaticSplitWriter(self.file, quotas, 3)
        materials = np.arange(28).reshape(7, 4)
        thicknesses = materials + 0.25
        spectra = np.arange(42).reshape(7, 2, 3) / 64
        labels = np.array([2, 0, 2, 0, 0, 2, 2])
        # when
        for start, stop in ((0, 2), (2, 7)):
            writer.append(
                2,
                labels[start:stop],
                materials[start:stop],
                thicknesses[start:stop],
                spectra[start:stop],
            )
        writer.verify_counts()
        # then
        self.assertEqual(self.file.attrs["num_rows"], 7)
        for split, positions in [
            (DatasetType.TRAIN, [1, 3, 4]),
            (DatasetType.TEST, [0, 2, 5, 6]),
        ]:
            group = self.file[split.name]
            self.assertEqual(group.attrs["num_rows"], len(positions))
            chunks = group["num_layers=2"]
            self.assertEqual(len(chunks), (len(positions) + 2) // 3)
            for i in range(len(chunks)):
                chunk = chunks[f"chunk_idx={i}"]
                selected = positions[3 * i : 3 * i + 3]
                self.assertEqual(chunk.attrs["num_rows"], len(selected))
                for key, expected, dtype in [
                    ("RTA", spectra[selected], "float32"),
                    ("structures_materials", materials[selected], "int32"),
                    ("structures_thicknesses", thicknesses[selected], "float32"),
                    ("num_layers", np.full(len(selected), 2), "int32"),
                    ("dataset_type", labels[selected], "int8"),
                ]:
                    self.assertEqual(chunk[key].dtype, np.dtype(dtype))
                    np.testing.assert_array_equal(chunk[key][:], expected)

    def test_writer_rejects_excess_rows_and_detects_unfilled_quotas(self) -> None:
        # given
        writer = StaticSplitWriter(self.file, {DatasetType.TRAIN: {1: 1}}, 2)
        structures = np.zeros((2, 3))
        spectra = np.zeros((2, 3, 3))

        # when / then
        with patch.object(
            static_writer,
            "write_data",
            side_effect=AssertionError(
                "An invalid quota must fail before the first write"
            ),
        ):
            for layer, labels in ((1, [0, 0]), (2, [0])):
                with (
                    self.subTest(layer=layer),
                    self.assertRaisesRegex(ValueError, "More TRAIN rows"),
                ):
                    writer.append(
                        layer, np.array(labels), structures, structures, spectra
                    )
        with self.assertRaises(RuntimeError) as error:
            writer.verify_counts()
        self.assertEqual(
            str(error.exception),
            "Generated static rows differ from the requested split and layer counts.",
        )
        self.assertEqual(len(self.file["TRAIN"]), 0)

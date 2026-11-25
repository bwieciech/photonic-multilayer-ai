import tempfile
import unittest
from pathlib import Path

from multilayerai.utils.refractiveindex_info import RefractiveIndexInfoCsvParser


class TestMaterialTableIdentity(unittest.TestCase):
    def test_reloading_material_directory_reads_replaced_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "Glass_sample.csv"
            for index in (1.5, 1.8):
                path.write_text(f"wl,n\n1,{index}\n2,{index}\n")
                loaded = RefractiveIndexInfoCsvParser.build_refractive_index_map(
                    directory
                )
                self.assertEqual(loaded["Glass"](1.5), index)

    def test_rejects_ambiguous_material_alias(self):
        with tempfile.TemporaryDirectory() as directory:
            for sample in ("one", "two"):
                (Path(directory) / f"Glass_{sample}.csv").write_text(
                    "wl,n\n1,1.5\n2,1.5\n"
                )
            with self.assertRaisesRegex(ValueError, "Glass"):
                RefractiveIndexInfoCsvParser.build_refractive_index_map(directory)

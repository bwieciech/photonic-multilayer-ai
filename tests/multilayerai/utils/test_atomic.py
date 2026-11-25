import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from multilayerai.utils.atomic import atomic_output_path


class TestAtomicOutputPath(unittest.TestCase):
    def test_failed_writer_preserves_previous_output(self):
        with TemporaryDirectory() as directory:
            path = Path(directory, "checkpoint.pth")
            path.write_bytes(b"complete")
            with self.assertRaises(OSError), atomic_output_path(str(path)) as temporary:
                Path(temporary).write_bytes(b"partial")
                raise OSError("interrupted write")
            self.assertEqual(path.read_bytes(), b"complete")
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_no_overwrite_preserves_result_published_while_writer_runs(self):
        with TemporaryDirectory() as directory:
            path = Path(directory, "dataset.hdf5")
            with self.assertRaises(FileExistsError), atomic_output_path(
                str(path), overwrite=False
            ) as temporary:
                Path(temporary).write_bytes(b"second")
                path.write_bytes(b"first")
            self.assertEqual(path.read_bytes(), b"first")
            self.assertEqual(list(path.parent.iterdir()), [path])

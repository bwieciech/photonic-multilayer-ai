import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from multilayerai.scripts import download_refractive_indices as downloader


class TestOpticalConstantDownload(unittest.TestCase):
    def test_downloads_once_and_reuses_verified_csv(self):
        csv = b"wl,n\n3,1.4\n14,1.5\n"
        source = "data/test/optical/Example%20Glass/nk/Mock.csv"
        sources = {source: hashlib.sha256(csv).hexdigest()}
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(downloader, "SOURCES", sources),
            patch.object(downloader, "urlopen", return_value=io.BytesIO(csv)) as fetch,
        ):
            root = Path(temp)
            downloader.download_indices(root)
            self.assertEqual((root / "Example%20Glass_Mock.csv").read_bytes(), csv)
            downloader.download_indices(root)
            fetch.assert_called_once_with(downloader.BASE_URL + source, timeout=30)

    def test_mismatched_response_or_local_file_does_not_replace_data(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(downloader, "SOURCES", {"data/Mock/Test.csv": "0" * 64}),
            patch.object(downloader, "urlopen", return_value=io.BytesIO(b"changed")),
        ):
            root = Path(temp)
            path = root / "Mock_Test.csv"
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                downloader.download_indices(root)
            self.assertFalse(path.exists())
            path.write_bytes(b"local measurements")
            with self.assertRaisesRegex(ValueError, "differs from the reference"):
                downloader.download_indices(root)
            self.assertEqual(path.read_bytes(), b"local measurements")

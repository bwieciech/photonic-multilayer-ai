import unittest
from contextlib import closing

import faiss
import numpy as np

from multilayerai.dataset.raw_spectrum_store import RawSpectrumStore
from multilayerai.dataset.spectrum_similarity_filter import normalize_spectra


class TestRawSpectrumStore(unittest.TestCase):
    def test_mixed_neighbor_ids_preserve_original_rows_and_order_across_the_owned_range(
        self,
    ) -> None:
        # given
        prefix = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
        raw = np.array([[3, 4, 0], [1, 2, 4]], dtype=np.float32)
        external = np.array([[0, 0, 1]], dtype=np.float32)
        index = faiss.IndexFlatIP(3)
        index.add(prefix)
        with closing(RawSpectrumStore(index)) as store:
            store.append(raw, normalize_spectra(raw))
            index.add(external)

            # when
            single = store.nearest(4)
            mixed = store.gather(np.array([2, 1, 4, 3, 0], dtype=np.int64))

            # then
            np.testing.assert_array_equal(single, external)
            np.testing.assert_array_equal(
                mixed, [raw[0], prefix[1], external[0], raw[1], prefix[0]]
            )
            with self.assertRaises(ValueError):
                store.append(raw, normalize_spectra(raw))
            self.assertEqual(index.ntotal, 5)

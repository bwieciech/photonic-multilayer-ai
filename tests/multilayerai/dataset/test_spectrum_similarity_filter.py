import unittest
from unittest.mock import patch

import faiss
import numpy as np

from multilayerai.dataset.spectrum_similarity_filter import (
    COMPARISON_BLOCK_SIZE,
    SpectrumSimilarityFilter,
)


class TestSpectrumSimilarityFilter(unittest.TestCase):
    def test_capacity_boundary_adds_normalized_float32_vectors_without_a_search(
        self,
    ) -> None:
        # given
        index = faiss.IndexFlatIP(3)
        index.add(np.array([[1, 0, 0]], dtype=np.float32))
        similarity_filter = SpectrumSimilarityFilter(index, 0.8, 2)
        spectra = np.array([[[0, 3, 4]], [[1e-30, 0, 0]]], dtype=np.float64)

        # when
        with (
            patch.object(index, "search", wraps=index.search) as search,
            patch.object(index, "add", wraps=index.add) as add,
        ):
            accepted = similarity_filter.accept(spectra)

        # then
        search.assert_not_called()
        vectors = add.call_args.args[0]
        self.assertEqual(vectors.dtype, np.float32)
        np.testing.assert_array_equal(
            vectors, np.array([[0, 0.6, 0.8], [1e-30, 0, 0]], dtype=np.float32)
        )
        np.testing.assert_array_equal(accepted, [True, True])

    def test_previous_batches_and_the_current_batch_share_one_allowance(self) -> None:
        # given
        index = faiss.IndexFlatIP(3)
        similarity_filter = SpectrumSimilarityFilter(index, 0.9, 1)
        similarity_filter.accept(np.array([[[1.0, 0.0, 0.0]]]))
        batch = np.array([[[0.98, 0.02, 0]], [[0.96, 0.04, 0]], [[0, 1, 0]]])

        # when
        accepted = similarity_filter.accept(batch)

        # then
        np.testing.assert_array_equal(accepted, [True, False, True])
        self.assertEqual(index.ntotal, 3)

    def test_rejected_candidate_does_not_exclude_a_later_spectrum(self) -> None:
        # given
        index = faiss.IndexFlatIP(3)
        similarity_filter = SpectrumSimilarityFilter(index, 0.7, 0)
        batch = np.array([[[1, 0, 0]], [[4, 3, 0]], [[3, 4, 0]]])

        # when
        accepted = similarity_filter.accept(batch)

        # then
        np.testing.assert_array_equal(accepted, [True, False, True])
        np.testing.assert_allclose(
            index.reconstruct_n(0, 2), [[1, 0, 0], [0.6, 0.8, 0]]
        )

    def test_scores_equal_to_the_threshold_are_allowed_in_both_searches(self) -> None:
        # given
        index = faiss.IndexFlatIP(3)
        similarity_filter = SpectrumSimilarityFilter(index, 0.0, 0)
        batch = np.array([[[1, 0, 0]], [[0, 1, 0]], [[0, 0, 0]]])

        # when
        first = similarity_filter.accept(batch)
        second = similarity_filter.accept(np.array([[[0, 0, 1]], [[0, 1, 0]]]))

        # then
        np.testing.assert_array_equal(first, [True, True, True])
        np.testing.assert_array_equal(second, [True, False])
        np.testing.assert_array_equal(index.reconstruct(2), [0, 0, 0])

    def test_one_large_batch_and_multiple_calls_keep_the_same_rows(self) -> None:
        # given
        boundary = COMPARISON_BLOCK_SIZE
        batch = np.zeros((boundary + 10, 2, 3))
        batch[: boundary + 2, :, 0] = 1
        batch[boundary + 2 :, :, 1] = 1
        expected = np.zeros(len(batch), dtype=bool)
        expected[:6] = True
        expected[boundary + 2 : boundary + 8] = True
        one_batch = SpectrumSimilarityFilter(faiss.IndexFlatIP(6), 0.995, 5)
        multiple_batches = SpectrumSimilarityFilter(faiss.IndexFlatIP(6), 0.995, 5)

        # when
        together = one_batch.accept(batch)
        separate = np.concatenate(
            [multiple_batches.accept(part) for part in np.array_split(batch, 7)]
        )

        # then
        np.testing.assert_array_equal(together, expected)
        np.testing.assert_array_equal(separate, expected)

    def test_empty_batch_leaves_the_index_empty(self) -> None:
        # given
        index = faiss.IndexFlatIP(3)
        similarity_filter = SpectrumSimilarityFilter(index, 0.99, 0)

        # when
        accepted = similarity_filter.accept(np.empty((0, 1, 3)))

        # then
        np.testing.assert_array_equal(accepted, np.empty(0, dtype=bool))
        self.assertEqual(index.ntotal, 0)

    def test_missing_and_negative_allowances_raise_value_error(self) -> None:
        # given
        index = faiss.IndexFlatIP(3)

        # when / then
        for allowance in (None, -1):
            with (
                self.subTest(allowance=allowance),
                self.assertRaises(ValueError) as error,
            ):
                SpectrumSimilarityFilter(index, 0.99, allowance)
            self.assertEqual(
                str(error.exception),
                "max_num_neighbors_above_threshold must be a non-negative integer when closest_neighbor_threshold is set.",
            )

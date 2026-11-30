import unittest
from contextlib import closing
from unittest.mock import patch

import faiss
import numpy as np

from multilayerai.dataset.spectrum_similarity_filter import (
    COMPARISON_BLOCK_SIZE,
    SpectrumSimilarityFilter,
    normalize_spectra,
)
from tests.multilayerai.testutils.target_dataset_fixtures import float32_cutoff_pair


class TestSpectrumSimilarityFilter(unittest.TestCase):

    def test_oppositely_signed_roundoff_in_one_row_cannot_hide_the_next_rows_overlap(
        self,
    ) -> None:
        # given
        spectra = np.zeros((3, 3, 3), dtype=np.float32)
        spectra[0, :, 0] = 1
        spectra[1, :, 1] = 1
        spectra[2, :, 2] = 1
        spectra[1, :, 0] = [-(2.0**-24), 2.0**-24, -(2.0**-100)]
        spectra[2, :, 0] = -spectra[1, :, 0]
        similarity = SpectrumSimilarityFilter(faiss.IndexFlatIP(9), 0.0)
        # when
        accepted = similarity.accept(spectra)
        # then
        # The R-channel sums are exactly -2^-100 and +2^-100; direct float64 sums lose both.
        np.testing.assert_array_equal(accepted, [True, True, False])

    def test_rounding_up_to_the_cutoff_does_not_exclude_a_distinct_stored_spectrum(
        self,
    ) -> None:
        # given
        rows = float32_cutoff_pair()
        rows[1, 1, 0] = np.nextafter(rows[1, 1, 0], np.float32(1))
        raw = rows.reshape(2, -1).astype(np.float64)
        unit = normalize_spectra(rows).astype(np.float64)
        self.assertLess(np.dot(*raw) / np.prod(np.linalg.norm(raw, axis=1)), 0.995)
        self.assertGreater(np.dot(*unit) / np.prod(np.linalg.norm(unit, axis=1)), 0.995)
        # when / then
        batched = SpectrumSimilarityFilter(faiss.IndexFlatIP(6), 0.995)
        self.assertTrue(batched.accept_group(rows))
        separate = SpectrumSimilarityFilter(faiss.IndexFlatIP(6), 0.995)
        separate.add_references(rows[:1])
        np.testing.assert_array_equal(separate.matches(rows[1:]), [False])

    def test_near_tie_in_prefilled_index_cannot_hide_a_match_in_later_raw_rows(
        self,
    ) -> None:
        # given
        rows = float32_cutoff_pair()
        first, query = normalize_spectra(rows)
        prefix = normalize_spectra((first + 0.00001 * (first - query))[None, :])
        index = faiss.IndexFlatIP(6)
        index.add(prefix)
        similarity = SpectrumSimilarityFilter(index, 0.995)
        similarity.add_references(rows[:1])
        nearest = np.array([[0.995]], dtype=np.float32), np.array([[0]], dtype=np.int64)
        # when
        with patch.object(index, "search", return_value=nearest):
            matches = similarity.matches(rows[1:])
        # then
        np.testing.assert_array_equal(matches, [True])

    def test_retry_after_index_failure_keeps_raw_rows_aligned_and_close_releases_scratch(
        self,
    ) -> None:
        # given
        from tempfile import TemporaryFile
        from multilayerai.dataset import raw_spectrum_store

        scratch = TemporaryFile()
        self.addCleanup(scratch.close)
        rows = float32_cutoff_pair()
        index = faiss.IndexFlatIP(6)
        with patch.object(raw_spectrum_store, "TemporaryFile", return_value=scratch):
            similarity = SpectrumSimilarityFilter(index, 0.995)
        # when
        with (
            patch.object(index, "add", side_effect=RuntimeError("index failure")),
            self.assertRaisesRegex(RuntimeError, "index failure"),
        ):
            similarity.add_references(np.zeros_like(rows))
        similarity.add_references(rows[:1])
        observed = similarity.matches(rows[1:])
        similarity.close()
        # then
        self.assertEqual(index.ntotal, 1)
        np.testing.assert_array_equal(observed, [True])
        self.assertTrue(scratch.closed)

    def test_stored_rta_above_cutoff_is_rejected_even_when_float32_unit_vectors_fall_below(
        self,
    ) -> None:
        # given
        vectors = float32_cutoff_pair()
        raw = vectors.reshape(2, -1).astype(np.float64)
        unit = normalize_spectra(vectors).astype(np.float64)

        def cosine(rows):
            return np.dot(*rows) / np.prod(np.linalg.norm(rows, axis=1))

        self.assertGreater(cosine(raw), 0.995)
        self.assertLess(cosine(unit), 0.995)
        # when / then
        together = SpectrumSimilarityFilter(faiss.IndexFlatIP(6), 0.995)
        np.testing.assert_array_equal(together.accept(vectors), [True, False])
        with self.subTest(method="pair"):
            paired = SpectrumSimilarityFilter(faiss.IndexFlatIP(6), 0.995)
            self.assertFalse(paired.accept_group(vectors))
            self.assertEqual(paired.index.ntotal, 0)
        with self.subTest(method="index"):
            indexed = SpectrumSimilarityFilter(faiss.IndexFlatIP(6), 0.995)
            self.assertTrue(indexed.accept_group(vectors[:1]))
            repeated = np.repeat(vectors[1:], 2, axis=0)
            np.testing.assert_array_equal(indexed.matches(repeated), [True, True])
            self.assertFalse(indexed.accept_group(vectors[1:]))
            self.assertEqual(indexed.index.ntotal, 1)

    def test_exact_fractional_cosine_uses_original_binary_scales_in_each_coordinate(
        self,
    ) -> None:
        # given
        rows = np.array([[1, 0, 0], [0.375, 0.5, 0]], dtype=np.float32)
        # 3/5 is strictly greater than the closest Python float to 0.6.
        # when / then
        for cutoff, expected in ((0.6, False), (np.nextafter(0.6, 1.0), True)):
            filter_ = SpectrumSimilarityFilter(faiss.IndexFlatIP(3), cutoff)
            self.assertEqual(filter_.accept_group(rows), expected)

    def test_normalization_zeros_only_entries_that_are_subnormal_after_division(
        self,
    ) -> None:
        # given
        tiny = np.finfo(np.float32).tiny
        spectra = np.array(
            [[2, tiny, -tiny, 2 * tiny, -2 * tiny], [0, 0, -tiny / 2, 0, 0]],
            dtype=np.float32,
        )
        spectra.setflags(write=False)

        # when
        vectors = normalize_spectra(spectra)

        # then
        self.assertEqual(vectors.dtype, np.float32)
        np.testing.assert_array_equal(
            vectors, [[1, 0, 0, tiny, -tiny], [0, 0, -1, 0, 0]]
        )

    def test_subnormal_cosines_match_float64_for_batch_group_and_indexed_decisions(
        self,
    ) -> None:
        # given
        tiny = np.finfo(np.float32).tiny
        subnormal = tiny / 4
        for coordinate in (-2 * subnormal, -subnormal, -subnormal / 2):
            with self.subTest(coordinate=coordinate):
                pair = np.array(
                    [[1, subnormal, 0], [coordinate, 1, tiny]], dtype=np.float32
                )
                pair.setflags(write=False)
                left, right = pair.astype(np.float64)
                cosine = (left @ right) / (np.linalg.norm(left) * np.linalg.norm(right))
                match = cosine > 0

                # when / then
                with closing(
                    SpectrumSimilarityFilter(faiss.IndexFlatIP(3), 0)
                ) as batch:
                    np.testing.assert_array_equal(batch.accept(pair), [True, not match])
                with closing(
                    SpectrumSimilarityFilter(faiss.IndexFlatIP(3), 0)
                ) as group:
                    self.assertEqual(group.accept_group(pair), not match)
                with closing(
                    SpectrumSimilarityFilter(faiss.IndexFlatIP(3), 0)
                ) as indexed:
                    indexed.add_references(pair[:1])
                    np.testing.assert_array_equal(indexed.matches(pair[1:]), [match])
                    np.testing.assert_array_equal(
                        indexed.matches_normalized(pair[1:]), [match]
                    )

    def test_external_normalized_query_is_cleaned_for_search_and_range_search(
        self,
    ) -> None:
        # given
        tiny = np.finfo(np.float32).tiny
        # The third coordinate rounds up to the smallest normal float32.
        rounds_to_tiny = np.nextafter(np.float64(tiny), 0.0)
        query = np.array([[1, -tiny / 2, rounds_to_tiny]], dtype=np.float64)
        query.setflags(write=False)
        index = faiss.IndexFlatIP(3)
        with closing(SpectrumSimilarityFilter(index, 0)) as similarity:
            similarity.add_references(np.array([[0, 1, 0]], dtype=np.float32))

            # when
            with (
                patch.object(index, "search", wraps=index.search) as search,
                patch.object(
                    index, "range_search", wraps=index.range_search
                ) as range_search,
            ):
                matches = similarity.matches_normalized(query)

        # then
        np.testing.assert_array_equal(matches, [False])
        for operation in (search, range_search):
            operation.assert_called_once()
            np.testing.assert_array_equal(
                operation.call_args.args[0],
                np.array([[1, 0, tiny]], dtype=np.float32),
                strict=True,
            )

    def test_nonzero_signals_straddle_zero_cutoff_for_orthogonal_and_faintly_overlapping_spectra(
        self,
    ) -> None:
        # given
        faint = np.float32(2**-40)
        reference = np.array([[1, faint, 0]], dtype=np.float32)
        queries = np.array([[0, 0, 1], [0, faint, 1]], dtype=np.float32)
        # when / then
        for cutoff, expected in (
            (np.nextafter(0.0, -1.0), [True, True]),
            (0.0, [False, True]),
            (np.nextafter(0.0, 1.0), [False, True]),
        ):
            with self.subTest(cutoff=cutoff):
                similarity = SpectrumSimilarityFilter(faiss.IndexFlatIP(3), cutoff)
                similarity.add_references(reference)
                np.testing.assert_array_equal(similarity.matches(queries), expected)

    def test_exact_half_overlap_after_normalization_passes_equality_and_rejects_smaller_cutoffs(
        self,
    ) -> None:
        # given
        for size in (32, 100):
            query = np.r_[np.ones(size), np.zeros(size // 2)]
            other = np.r_[np.zeros(size // 2), np.ones(size)]
            # when / then
            for sign in (1, -1):
                vectors = np.stack([query, sign * other])
                exact = sign * 0.5
                for cutoff in (
                    exact,
                    np.nextafter(exact, -1.0),
                    np.nextafter(exact, 1.0),
                ):
                    with self.subTest(sign=sign, cutoff=cutoff):
                        filter_ = SpectrumSimilarityFilter(
                            faiss.IndexFlatIP(len(query)), cutoff
                        )
                        self.assertEqual(filter_.accept_group(vectors), exact <= cutoff)
                        references = SpectrumSimilarityFilter(
                            faiss.IndexFlatIP(len(query)), cutoff
                        )
                        self.assertTrue(references.accept_group(vectors[:1]))
                        self.assertEqual(
                            references.accept_group(vectors[1:]), exact <= cutoff
                        )

    def test_identical_vectors_above_cutoffs_at_float32_error_bounds_always_conflict(
        self,
    ) -> None:
        # given
        rows = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
        # when / then
        for steps in range(1, 25):
            cutoff = 1 - float(steps * np.finfo(np.float32).eps)
            with self.subTest(cutoff=cutoff):
                together = SpectrumSimilarityFilter(faiss.IndexFlatIP(3), cutoff)
                self.assertFalse(together.accept_group(rows))
                separate = SpectrumSimilarityFilter(faiss.IndexFlatIP(3), cutoff)
                self.assertTrue(separate.accept_group(rows[:1]))
                self.assertFalse(separate.accept_group(rows[1:]))

    def test_zero_signal_has_zero_cosine_on_either_side_of_near_zero_cutoff(
        self,
    ) -> None:
        # given
        zero = np.zeros((1, 3), dtype=np.float32)
        signal = np.eye(3, dtype=np.float32)[:1]
        # when / then
        for threshold, expected in ((-1e-9, True), (0.0, False), (1e-9, False)):
            for reference, query in ((zero, signal), (signal, zero)):
                with self.subTest(threshold=threshold, query=query):
                    similarity = SpectrumSimilarityFilter(
                        faiss.IndexFlatIP(3), threshold
                    )
                    self.assertTrue(similarity.accept_group(reference))
                    np.testing.assert_array_equal(
                        similarity.matches_normalized(query), [expected]
                    )

    def test_empty_queries_and_a_cutoff_of_one_need_no_index_search(self) -> None:
        # given
        index = faiss.IndexFlatIP(3)
        index.add(np.eye(3, dtype=np.float32))
        # when / then
        with patch.object(
            index,
            "search",
            side_effect=AssertionError("search cannot reject any candidate"),
        ):
            self.assertFalse(
                SpectrumSimilarityFilter(index, 1)
                .matches_normalized(np.eye(3, dtype=np.float32))
                .any()
            )
            empty = SpectrumSimilarityFilter(index, 0.995).matches_normalized(
                np.empty((0, 3), dtype=np.float32)
            )
            self.assertEqual(empty.shape, (0,))
            self.assertEqual(empty.dtype, np.bool_)

    def test_unambiguous_nearest_scores_do_not_reconstruct_indexed_spectra(
        self,
    ) -> None:
        # given
        index = faiss.IndexFlatIP(3)
        index.add(np.eye(3, dtype=np.float32)[:1])
        query = np.eye(3, dtype=np.float32)
        # when
        with (
            patch.object(
                index, "reconstruct", side_effect=AssertionError("unambiguous score")
            ),
            patch.object(index, "search", wraps=index.search) as search,
        ):
            matched = SpectrumSimilarityFilter(index, 0.8).matches_normalized(query)
        # then
        np.testing.assert_array_equal(matched, [True, False, False])
        self.assertEqual(search.call_args.args[1], 1)

    def test_ambiguous_neighbors_are_checked_once_in_bounded_blocks_for_every_query(
        self,
    ) -> None:
        # given
        block = COMPARISON_BLOCK_SIZE
        index = faiss.IndexFlatIP(3)
        cosine = np.full(2 * block + 1, 0.7999998)
        cosine[-1] = 0.8000002
        index.add(
            normalize_spectra(
                np.stack(
                    [cosine, np.sqrt(1 - cosine**2), np.zeros_like(cosine)], axis=1
                )
            )
        )
        queries = np.repeat(np.array([[1, 0, 0]], dtype=np.float32), 2, axis=0)
        nearest = np.full((2, 1), 0.8, dtype=np.float32), np.zeros(
            (2, 1), dtype=np.int64
        )
        # when
        with (
            patch.object(index, "search", return_value=nearest),
            patch.object(
                index, "reconstruct_batch", wraps=index.reconstruct_batch
            ) as reconstruct,
        ):
            matched = SpectrumSimilarityFilter(index, 0.8).matches_normalized(queries)
        # then
        np.testing.assert_array_equal(matched, [True, True])
        sizes = [len(call.args[0]) for call in reconstruct.call_args_list]
        self.assertLessEqual(max(sizes), block)
        self.assertLessEqual(sum(sizes), len(cosine) * len(queries))

    def test_subsequent_independent_survivor_cannot_resurrect_an_earlier_collision(
        self,
    ) -> None:
        # given
        batch = np.eye(3)[[0, 1, 0, 2, 1]]
        similarity = SpectrumSimilarityFilter(faiss.IndexFlatIP(3), 0.9)
        # when
        accepted = similarity.accept(batch)
        # then
        np.testing.assert_array_equal(accepted, [True, True, False, True, False])
        np.testing.assert_array_equal(similarity.index.reconstruct_n(0, 3), np.eye(3))

    def test_antiparallel_vectors_tie_at_minus_one_and_orthogonal_vectors_exceed_it(
        self,
    ) -> None:
        # given
        vectors = np.array([[1, 1], [-1, -1], [1, -1], [0, 0]], dtype=np.float32)
        # when / then
        for threshold in (-1.0, np.nextafter(-1.0, 0.0)):
            with self.subTest(threshold=threshold):
                batched = SpectrumSimilarityFilter(faiss.IndexFlatIP(2), threshold)
                separate = SpectrumSimilarityFilter(faiss.IndexFlatIP(2), threshold)
                self.assertTrue(batched.accept_group(vectors[:2]))
                self.assertTrue(separate.accept_group(vectors[:1]))
                np.testing.assert_array_equal(
                    separate.matches_normalized(normalize_spectra(vectors)),
                    [True, False, True, True],
                )

    def test_strict_cosine_boundaries_agree_for_queries_and_atomic_pairs(self) -> None:
        # given
        query = np.r_[np.ones(16), np.zeros(4)]
        neighbor = np.r_[np.zeros(4), np.ones(16)]
        # Sixteen unit entries in each spectrum, twelve shared coordinates.
        for sign in (-1, 1):
            cosine = sign * 12 / 16
            vectors = np.stack([query, sign * neighbor])
            # when / then
            for threshold, matches in (
                (np.nextafter(cosine, -1.0), True),
                (cosine, False),
                (np.nextafter(cosine, 1.0), False),
            ):
                with self.subTest(threshold=threshold):
                    batched = SpectrumSimilarityFilter(faiss.IndexFlatIP(20), threshold)
                    indexed = SpectrumSimilarityFilter(faiss.IndexFlatIP(20), threshold)
                    self.assertEqual(batched.accept_group(vectors), not matches)
                    self.assertTrue(indexed.accept_group(vectors[:1]))
                    np.testing.assert_array_equal(
                        indexed.matches_normalized(normalize_spectra(vectors)),
                        [True, matches],
                    )

    def test_empty_index_adds_normalized_float32_vectors_without_a_search(
        self,
    ) -> None:
        # given
        index = faiss.IndexFlatIP(3)
        similarity_filter = SpectrumSimilarityFilter(index, 0.8)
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
            vectors, np.array([[0, 0.6, 0.8], [1, 0, 0]], dtype=np.float32)
        )
        np.testing.assert_array_equal(accepted, [True, True])

    def test_each_neighbor_above_the_threshold_rejects_a_candidate(self) -> None:
        # given
        index = faiss.IndexFlatIP(3)
        similarity_filter = SpectrumSimilarityFilter(index, 0.9)
        similarity_filter.accept(np.array([[[1.0, 0.0, 0.0]]]))
        batch = np.array([[[0.98, 0.02, 0]], [[0.96, 0.04, 0]], [[0, 1, 0]]])

        # when
        accepted = similarity_filter.accept(batch)

        # then
        np.testing.assert_array_equal(accepted, [False, False, True])
        self.assertEqual(index.ntotal, 2)

    def test_rejected_candidate_does_not_exclude_a_later_spectrum(self) -> None:
        # given
        index = faiss.IndexFlatIP(3)
        similarity_filter = SpectrumSimilarityFilter(index, 0.7)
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
        similarity_filter = SpectrumSimilarityFilter(index, 0.0)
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
        expected[0] = True
        expected[boundary + 2] = True
        one_batch = SpectrumSimilarityFilter(faiss.IndexFlatIP(6), 0.995)
        multiple_batches = SpectrumSimilarityFilter(faiss.IndexFlatIP(6), 0.995)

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
        similarity_filter = SpectrumSimilarityFilter(index, 0.99)

        # when
        accepted = similarity_filter.accept(np.empty((0, 1, 3)))

        # then
        np.testing.assert_array_equal(accepted, np.empty(0, dtype=bool))
        self.assertEqual(index.ntotal, 0)

    def test_invalid_thresholds_and_nonfinite_spectra_raise_value_error(self) -> None:
        # given
        index = faiss.IndexFlatIP(3)

        # when / then
        for threshold in (None, -1.1, 1.1, True, "0.5", float("nan")):
            with (
                self.subTest(threshold=threshold),
                self.assertRaises(ValueError) as error,
            ):
                SpectrumSimilarityFilter(index, threshold)
            self.assertEqual(
                str(error.exception),
                "closest_neighbor_threshold must be between -1 and 1.",
            )
        with self.assertRaises(ValueError) as error:
            SpectrumSimilarityFilter(index, 0.995).accept(np.array([[[0, 1, np.nan]]]))
        self.assertEqual(
            str(error.exception), "Spectrum similarity requires finite R/T/A values."
        )

    def test_group_conflicts_never_partially_insert_and_queries_leave_the_index_unchanged(
        self,
    ) -> None:
        # given
        filter_ = SpectrumSimilarityFilter(faiss.IndexFlatIP(3), 0.9)
        examples = np.eye(3)[:, None, :]

        # when
        internal_conflict = filter_.accept_group(examples[[0, 0]])
        valid_pair = filter_.accept_group(examples[[1, 2]])
        prior_conflict = filter_.accept_group(examples[[0, 2]])
        matches = filter_.matches_normalized(normalize_spectra(examples))

        # then
        self.assertFalse(internal_conflict)
        self.assertTrue(valid_pair)
        self.assertFalse(prior_conflict)
        np.testing.assert_array_equal(matches, [False, True, True])
        np.testing.assert_array_equal(
            filter_.index.reconstruct_n(0, 2), np.eye(3)[[1, 2]]
        )

    def test_identical_stored_spectra_match_immediately_below_one_and_pass_at_one(
        self,
    ) -> None:
        # given
        spectrum = np.full((1, 111, 3), 0.333, dtype=np.float32)
        duplicate = np.repeat(spectrum, 2, axis=0)

        # when / then
        for threshold, expected in ((np.nextafter(1.0, 0.0), False), (1.0, True)):
            with self.subTest(threshold=threshold):
                together = SpectrumSimilarityFilter(faiss.IndexFlatIP(333), threshold)
                separate = SpectrumSimilarityFilter(faiss.IndexFlatIP(333), threshold)
                np.testing.assert_array_equal(
                    together.accept(duplicate), [True, expected]
                )
                self.assertTrue(separate.accept(spectrum)[0])
                self.assertEqual(separate.accept_group(spectrum), expected)
                self.assertEqual(
                    separate.matches_normalized(normalize_spectra(spectrum))[0],
                    not expected,
                )

    def test_neighbor_just_below_threshold_is_accepted_in_both_comparisons(
        self,
    ) -> None:
        # given
        first = np.array([[1, 0, 0]], dtype=np.float32)
        other = np.array([[0.8, 0.6, 0]], dtype=np.float32)
        threshold = 0.8000001

        # when / then
        batch_filter = SpectrumSimilarityFilter(faiss.IndexFlatIP(3), threshold)
        self.assertTrue(batch_filter.accept_group(np.vstack([first, other])))
        indexed_filter = SpectrumSimilarityFilter(faiss.IndexFlatIP(3), threshold)
        self.assertTrue(indexed_filter.accept_group(first))
        self.assertTrue(indexed_filter.accept_group(other))

    def test_zero_candidate_has_zero_cosine_against_indexed_reference(self) -> None:
        # given
        similarity_filter = SpectrumSimilarityFilter(faiss.IndexFlatIP(3), 0)
        similarity_filter.accept_group(np.eye(3)[:1])

        # when / then
        self.assertTrue(similarity_filter.accept_group(np.zeros((1, 3))))

    def test_roundoff_in_nearest_neighbor_ranking_does_not_hide_an_above_threshold_match(
        self,
    ) -> None:
        # given
        index = faiss.IndexFlatIP(3)
        cosine = np.array([0.8000002, 0.7999998])
        index.add(
            normalize_spectra(
                np.stack([cosine, np.sqrt(1 - cosine**2), np.zeros(2)], axis=1)
            )
        )
        similarity_filter = SpectrumSimilarityFilter(index, 0.8)
        ambiguous_nearest = (
            np.array([[0.8]], dtype=np.float32),
            np.array([[1]], dtype=np.int64),
        )

        # when
        with patch.object(index, "search", return_value=ambiguous_nearest):
            matches = similarity_filter.matches_normalized(
                np.array([[1, 0, 0]], dtype=np.float32)
            )

        # then
        np.testing.assert_array_equal(matches, [True])

    def test_near_threshold_matches_are_refined_for_later_batch_rows(self) -> None:
        # given
        vectors = np.zeros((3, 21), dtype=np.float32)
        vectors[0, -1] = 1
        vectors[1, :16] = 1
        vectors[2, 4:20] = 1
        similarity = SpectrumSimilarityFilter(
            faiss.IndexFlatIP(21), np.nextafter(0.75, 0.0)
        )
        # when
        accepted = similarity.accept(vectors)
        # then
        np.testing.assert_array_equal(accepted, [True, True, False])

    def test_multiple_near_threshold_references_each_use_their_own_norm(self) -> None:
        # given
        index = faiss.IndexFlatIP(3)
        reference = normalize_spectra(np.array([[0.8, 0.6, 0]]))
        index.add(np.vstack([reference, reference]))
        similarity = SpectrumSimilarityFilter(index, 0.8000001)
        # when
        matches = similarity.matches_normalized(
            np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        )
        # then
        np.testing.assert_array_equal(matches, [False])

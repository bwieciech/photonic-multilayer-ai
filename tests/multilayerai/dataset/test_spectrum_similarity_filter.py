import math
import unittest
from typing import List
from unittest.mock import patch

import faiss
import numpy as np
from numpy.typing import NDArray

from multilayerai.dataset.spectrum_similarity_filter import (
    COMPARISON_BLOCK_SIZE,
    SpectrumSimilarityFilter,
    validate_min_mean_absolute_difference,
)
from tests.multilayerai.testutils.spectrum_differences import (
    pairwise_mean_absolute_differences,
)
from tests.multilayerai.testutils.target_dataset_fixtures import rounded_cutoff_pair


def greedily_kept_rows(spectra: NDArray[np.float32], threshold: float) -> List[int]:
    kept: List[int] = []
    for row in range(len(spectra)):
        candidate = spectra[row : row + 1]
        if (
            not kept
            or pairwise_mean_absolute_differences(candidate, spectra[kept]).min()
            >= threshold
        ):
            kept.append(row)
    return kept


class TestValidateMinMeanAbsoluteDifference(unittest.TestCase):
    def test_values_outside_zero_to_one_and_non_numbers_raise_value_error(self) -> None:
        # given
        invalid = (None, -0.01, 1.01, True, "0.5", float("nan"), float("inf"))

        # when / then
        for threshold in invalid:
            with (
                self.subTest(threshold=threshold),
                self.assertRaises(ValueError) as error,
            ):
                validate_min_mean_absolute_difference(threshold)
            self.assertEqual(
                str(error.exception),
                "min_mean_absolute_difference must be a number in [0, 1].",
            )

    def test_inclusive_endpoints_and_numpy_scalars_are_accepted(self) -> None:
        # given
        valid = (0, 0.05, 1, np.float32(0.5), np.int64(1))

        # when / then
        for threshold in valid:
            with self.subTest(threshold=threshold):
                self.assertIsNone(validate_min_mean_absolute_difference(threshold))


class TestSpectrumSimilarityFilter(unittest.TestCase):
    def test_invalid_threshold_raises_value_error(self) -> None:
        # given
        threshold = 1.01

        # when / then
        with self.assertRaises(ValueError) as error:
            SpectrumSimilarityFilter(3, threshold)
        self.assertEqual(
            str(error.exception),
            "min_mean_absolute_difference must be a number in [0, 1].",
        )

    def test_valid_threshold_is_stored_as_float(self) -> None:
        # given
        threshold = np.float32(0.5)

        # when
        similarity = SpectrumSimilarityFilter(3, threshold)

        # then
        self.assertIs(type(similarity.threshold), float)
        self.assertEqual(similarity.threshold, 0.5)

    def test_candidates_closer_than_the_threshold_to_an_accepted_spectrum_are_rejected(
        self,
    ) -> None:
        # given
        similarity = SpectrumSimilarityFilter(6, 0.05)
        reference = np.array([[[0.5, 0.3, 0.2], [0.1, 0.1, 0.8]]])
        batch = np.concatenate([reference + 0.04, reference + 0.06, reference - 0.06])

        # when
        first = similarity.accept(reference)
        accepted = similarity.accept(batch)

        # then
        np.testing.assert_array_equal(first, [True])
        np.testing.assert_array_equal(accepted, [False, True, True])
        stored = similarity.index.reconstruct_n(0, 3)
        self.assertEqual(stored.dtype, np.float32)
        np.testing.assert_array_equal(
            stored,
            np.concatenate([reference, batch[1:]]).reshape(3, 6).astype(np.float32),
        )

    def test_difference_is_averaged_over_every_wavelength_and_channel(self) -> None:
        # given
        reference = np.full((1, 2, 3), 0.25)
        near = reference.copy()
        near[0, 1, 2] += 0.24
        far = reference.copy()
        far[0, 0, 1] += 0.36
        similarity = SpectrumSimilarityFilter(6, 0.05)
        similarity.add_references(reference)

        # when
        matches = similarity.matches(np.concatenate([near, far]))

        # then
        # One of six values differs, so the means are 0.04 and 0.06.
        np.testing.assert_array_equal(matches, [True, False])

    def test_scaled_copy_of_a_spectrum_is_distinct_when_its_values_differ(self) -> None:
        # given
        spectrum = np.array([[[0.1, 0.2, 0.3]]])
        batch = np.concatenate([spectrum, 2 * spectrum])

        # when
        together = SpectrumSimilarityFilter(3, 0.05).accept(batch)
        grouped = SpectrumSimilarityFilter(3, 0.05).accept_group(batch)

        # then
        np.testing.assert_array_equal(together, [True, True])
        self.assertTrue(grouped)

    def test_difference_equal_to_the_threshold_passes_and_any_smaller_one_conflicts(
        self,
    ) -> None:
        # given
        first = np.full((1, 111, 3), 0.25, dtype=np.float32)
        second = first + np.float32(1 / 64)
        pair = np.concatenate([first, second])
        exact = 1 / 64

        # when / then
        for threshold, distinct in (
            (np.nextafter(exact, 0.0), True),
            (exact, True),
            (np.nextafter(exact, 1.0), False),
        ):
            with self.subTest(threshold=threshold):
                together = SpectrumSimilarityFilter(333, threshold)
                np.testing.assert_array_equal(together.accept(pair), [True, distinct])
                grouped = SpectrumSimilarityFilter(333, threshold)
                self.assertEqual(grouped.accept_group(pair), distinct)
                indexed = SpectrumSimilarityFilter(333, threshold)
                indexed.add_references(first)
                np.testing.assert_array_equal(indexed.matches(second), [not distinct])
                self.assertEqual(indexed.accept_group(second), distinct)

    def test_difference_below_the_cutoff_by_less_than_float_rounding_still_conflicts(
        self,
    ) -> None:
        # given
        pair = rounded_cutoff_pair()
        rounded_sum = np.abs(pair[0].astype(np.float64) - pair[1]).sum()
        self.assertEqual(rounded_sum, 6 * 0.25)
        together = SpectrumSimilarityFilter(6, 0.25)
        grouped = SpectrumSimilarityFilter(6, 0.25)
        indexed = SpectrumSimilarityFilter(6, 0.25)
        indexed.add_references(pair[:1])

        # when
        accepted_together = together.accept(pair)
        accepted_group = grouped.accept_group(pair)
        matches = indexed.matches(pair[1:])
        accepted_after_reference = indexed.accept_group(pair[1:])

        # then
        np.testing.assert_array_equal(accepted_together, [True, False])
        self.assertFalse(accepted_group)
        self.assertEqual(grouped.index.ntotal, 0)
        np.testing.assert_array_equal(matches, [True])
        self.assertFalse(accepted_after_reference)

    def test_difference_above_the_cutoff_by_less_than_float_rounding_stays_distinct(
        self,
    ) -> None:
        # given
        pair = np.zeros((2, 2, 3), dtype=np.float32)
        pair[0, 0] = [1, 0.5, 2.0**-100]
        together = SpectrumSimilarityFilter(6, 0.25)
        indexed = SpectrumSimilarityFilter(6, 0.25)
        indexed.add_references(pair[:1])

        # when
        accepted = together.accept(pair)
        matches = indexed.matches(pair[1:])

        # then
        np.testing.assert_array_equal(accepted, [True, True])
        np.testing.assert_array_equal(matches, [False])

    def test_tied_references_at_the_cutoff_cannot_hide_a_closer_one_ranked_after_them(
        self,
    ) -> None:
        # given
        tie = np.array([[1, 0.5, 0, 0, 0, 0]], dtype=np.float32)
        closer = tie.copy()
        closer[0, 1] -= np.float32(2.0**-25)
        query = np.zeros((1, 6), dtype=np.float32)
        similarity = SpectrumSimilarityFilter(6, 0.25)
        similarity.add_references(np.repeat(tie, 5, axis=0))

        # when
        only_ties = similarity.matches(query)
        similarity.add_references(closer)
        with_closer = similarity.matches(query)

        # then
        # The float32 sum of the closer row also rounds to the cutoff of 1.5.
        np.testing.assert_array_equal(only_ties, [False])
        np.testing.assert_array_equal(with_closer, [True])

    def test_reference_beyond_the_cutoff_ends_the_search_for_a_closer_one(self) -> None:
        # given
        tie = np.array([[1, 0.5, 0, 0, 0, 0]], dtype=np.float32)
        similarity = SpectrumSimilarityFilter(6, 0.25)
        similarity.add_references(np.concatenate([tie, np.ones((3, 6))]))

        # when
        with patch.object(
            similarity.index, "search", wraps=similarity.index.search
        ) as search:
            matches = similarity.matches(np.zeros((1, 6), dtype=np.float32))

        # then
        np.testing.assert_array_equal(matches, [False])
        self.assertEqual([call.args[1] for call in search.call_args_list], [1, 2])

    def test_index_distance_within_float32_rounding_of_the_cutoff_is_decided_exactly(
        self,
    ) -> None:
        # given
        below = rounded_cutoff_pair().reshape(2, 6)
        tied = np.zeros((2, 6), dtype=np.float32)
        tied[0, :2] = [1, 0.5]

        # when / then
        for pair, reported, conflicts in (
            (tied, 1.5 * (1 - 1e-6), False),
            (below, 1.5 * (1 + 1e-6), True),
        ):
            with self.subTest(conflicts=conflicts):
                similarity = SpectrumSimilarityFilter(6, 0.25)
                similarity.add_references(pair[:1])
                nearest = (
                    np.array([[reported]], dtype=np.float32),
                    np.array([[0]], dtype=np.int64),
                )
                with patch.object(similarity.index, "search", return_value=nearest):
                    matches = similarity.matches(pair[1:])
                np.testing.assert_array_equal(matches, [conflicts])

    def test_batch_distance_within_float32_rounding_of_the_cutoff_is_decided_exactly(
        self,
    ) -> None:
        # given
        below = rounded_cutoff_pair().reshape(2, 6)
        tied = np.zeros((2, 6), dtype=np.float32)
        tied[0, :2] = [1, 0.5]

        # when / then
        for pair, reported, conflicts in (
            (tied, 1.5 * (1 - 1e-6), False),
            (below, 1.5 * (1 + 1e-6), True),
        ):
            with self.subTest(conflicts=conflicts):
                distances = np.array([[0, reported], [reported, 0]], dtype=np.float32)
                with patch.object(faiss, "pairwise_distances", return_value=distances):
                    grouped = SpectrumSimilarityFilter(6, 0.25).accept_group(pair)
                    together = SpectrumSimilarityFilter(6, 0.25).accept(pair)
                self.assertEqual(grouped, not conflicts)
                np.testing.assert_array_equal(together, [True, not conflicts])

    def test_distances_clear_of_the_cutoff_are_decided_without_exact_sums(self) -> None:
        # given
        reference = np.full((1, 6), 0.5, dtype=np.float32)
        batch = np.concatenate([reference + 0.04, reference + 0.06, reference + 0.07])
        similarity = SpectrumSimilarityFilter(6, 0.05)
        similarity.add_references(reference)

        # when
        with patch.object(math, "fsum", side_effect=AssertionError("clear distance")):
            matches = similarity.matches(batch)
            accepted = similarity.accept(batch)

        # then
        np.testing.assert_array_equal(matches, [True, False, False])
        np.testing.assert_array_equal(accepted, [False, True, False])

    def test_zero_threshold_accepts_duplicates_without_any_comparison(self) -> None:
        # given
        duplicates = np.full((3, 1, 3), 0.25, dtype=np.float32)
        similarity = SpectrumSimilarityFilter(3, 0)
        forbidden = AssertionError("a zero threshold rejects nothing")

        # when
        with (
            patch.object(similarity.index, "search", side_effect=forbidden),
            patch.object(faiss, "pairwise_distances", side_effect=forbidden),
        ):
            accepted = similarity.accept(duplicates)
            accepted_group = similarity.accept_group(duplicates)
            matches = similarity.matches(duplicates)

        # then
        np.testing.assert_array_equal(accepted, [True, True, True])
        self.assertTrue(accepted_group)
        np.testing.assert_array_equal(matches, [False, False, False])
        self.assertEqual(similarity.index.ntotal, 6)

    def test_empty_index_matches_nothing_without_a_search(self) -> None:
        # given
        queries = np.full((3, 1, 3), 0.25, dtype=np.float32)
        similarity = SpectrumSimilarityFilter(3, 0.05)

        # when
        with patch.object(
            similarity.index, "search", side_effect=AssertionError("empty index")
        ):
            matches = similarity.matches(queries)

        # then
        np.testing.assert_array_equal(matches, [False, False, False])

    def test_empty_queries_return_an_empty_boolean_mask_without_a_search(self) -> None:
        # given
        similarity = SpectrumSimilarityFilter(3, 0.05)
        similarity.add_references(np.full((1, 1, 3), 0.25, dtype=np.float32))

        # when
        with patch.object(
            similarity.index, "search", side_effect=AssertionError("no queries")
        ):
            matches = similarity.matches(np.empty((0, 1, 3), dtype=np.float32))

        # then
        self.assertEqual(matches.shape, (0,))
        self.assertEqual(matches.dtype, np.bool_)

    def test_threshold_of_one_rejects_every_spectrum_short_of_a_full_swing(
        self,
    ) -> None:
        # given
        similarity = SpectrumSimilarityFilter(3, 1)
        similarity.add_references(np.zeros((1, 1, 3)))
        batch = np.array([[[1, 1, 0]], [[1, 1, 1]], [[0, 1, 0]]], dtype=np.float32)

        # when
        accepted = similarity.accept(batch)

        # then
        np.testing.assert_array_equal(accepted, [False, True, False])

    def test_rejected_candidate_does_not_exclude_a_later_spectrum(self) -> None:
        # given
        similarity = SpectrumSimilarityFilter(3, 0.05)
        batch = np.array([[[0.1] * 3], [[0.14] * 3], [[0.18] * 3]])

        # when
        accepted = similarity.accept(batch)

        # then
        # The third row is within 0.05 of the rejected second row only.
        np.testing.assert_array_equal(accepted, [True, False, True])
        np.testing.assert_array_equal(
            similarity.index.reconstruct_n(0, 2),
            batch[[0, 2], 0].astype(np.float32),
        )

    def test_subsequent_independent_survivor_cannot_resurrect_an_earlier_collision(
        self,
    ) -> None:
        # given
        batch = np.eye(3)[[0, 1, 0, 2, 1]]
        similarity = SpectrumSimilarityFilter(3, 0.05)

        # when
        accepted = similarity.accept(batch)

        # then
        np.testing.assert_array_equal(accepted, [True, True, False, True, False])
        np.testing.assert_array_equal(similarity.index.reconstruct_n(0, 3), np.eye(3))

    def test_one_large_batch_and_multiple_calls_keep_the_same_rows(self) -> None:
        # given
        boundary = COMPARISON_BLOCK_SIZE
        batch = np.zeros((boundary + 10, 2, 3))
        batch[: boundary + 2, :, 0] = 1
        batch[boundary + 2 :, :, 1] = 1
        expected = np.zeros(len(batch), dtype=bool)
        expected[0] = True
        expected[boundary + 2] = True
        one_batch = SpectrumSimilarityFilter(6, 0.05)
        multiple_batches = SpectrumSimilarityFilter(6, 0.05)

        # when
        together = one_batch.accept(batch)
        separate = np.concatenate(
            [multiple_batches.accept(part) for part in np.array_split(batch, 7)]
        )

        # then
        np.testing.assert_array_equal(together, expected)
        np.testing.assert_array_equal(separate, expected)

    def test_large_batch_is_compared_in_blocks_of_bounded_size(self) -> None:
        # given
        boundary = COMPARISON_BLOCK_SIZE
        batch = np.zeros((boundary + 10, 2, 3))
        batch[: boundary + 2, :, 0] = 1
        batch[boundary + 2 :, :, 1] = 1
        similarity = SpectrumSimilarityFilter(6, 0.05)

        # when
        with patch.object(
            faiss, "pairwise_distances", wraps=faiss.pairwise_distances
        ) as compare:
            similarity.accept(batch)

        # then
        # Two rows of the second block already match the index and drop out.
        self.assertEqual(
            [len(call.args[0]) for call in compare.call_args_list], [boundary, 8]
        )

    def test_decisions_agree_with_float64_differences_for_clustered_spectra(
        self,
    ) -> None:
        # given
        random_generator = np.random.default_rng(7)
        centers = random_generator.random((40, 4, 3))
        noise = random_generator.normal(0, 0.03, (600, 4, 3))
        spectra = centers[random_generator.integers(0, 40, 600)] + noise
        spectra = spectra.astype(np.float32)
        queries = centers + random_generator.normal(0, 0.03, centers.shape)
        queries = queries.astype(np.float32)
        threshold = 0.03
        kept = greedily_kept_rows(spectra, threshold)
        expected = np.zeros(len(spectra), dtype=bool)
        expected[kept] = True
        closest = pairwise_mean_absolute_differences(queries, spectra[kept]).min(axis=1)
        self.assertTrue(100 < len(kept) < 500)
        self.assertTrue(0 < (closest < threshold).sum() < len(queries))
        similarity = SpectrumSimilarityFilter(12, threshold)

        # when
        accepted = similarity.accept(spectra)
        matches = similarity.matches(queries)

        # then
        np.testing.assert_array_equal(accepted, expected)
        np.testing.assert_array_equal(matches, closest < threshold)
        self.assertEqual(similarity.index.ntotal, len(kept))

    def test_empty_batch_leaves_the_index_empty(self) -> None:
        # given
        similarity = SpectrumSimilarityFilter(3, 0.05)

        # when
        accepted = similarity.accept(np.empty((0, 1, 3)))

        # then
        self.assertEqual(accepted.shape, (0,))
        self.assertEqual(accepted.dtype, np.bool_)
        self.assertEqual(similarity.index.ntotal, 0)

    def test_nonfinite_spectra_raise_value_error_and_leave_the_index_empty(
        self,
    ) -> None:
        # given
        # 1e300 is finite as float64 but overflows the float32 values compared.
        values = (np.nan, np.inf, 1e300)

        # when / then
        for value in values:
            similarity = SpectrumSimilarityFilter(3, 0.05)
            for method in (
                similarity.accept,
                similarity.accept_group,
                similarity.add_references,
                similarity.matches,
            ):
                with (
                    self.subTest(value=value, method=method.__name__),
                    np.errstate(over="ignore"),
                    self.assertRaises(ValueError) as error,
                ):
                    method(np.array([[[0, 1, value]]]))
                self.assertEqual(
                    str(error.exception),
                    "Spectrum similarity requires finite R/T/A values.",
                )
            self.assertEqual(similarity.index.ntotal, 0)

    def test_group_conflicts_never_partially_insert_and_queries_leave_index_unchanged(
        self,
    ) -> None:
        # given
        similarity = SpectrumSimilarityFilter(3, 0.05)
        examples = np.eye(3)[:, None, :]

        # when
        internal_conflict = similarity.accept_group(examples[[0, 0]])
        valid_pair = similarity.accept_group(examples[[1, 2]])
        prior_conflict = similarity.accept_group(examples[[0, 2]])
        matches = similarity.matches(examples)

        # then
        self.assertFalse(internal_conflict)
        self.assertTrue(valid_pair)
        self.assertFalse(prior_conflict)
        np.testing.assert_array_equal(matches, [False, True, True])
        self.assertEqual(similarity.index.ntotal, 2)
        np.testing.assert_array_equal(
            similarity.index.reconstruct_n(0, 2), np.eye(3)[[1, 2]]
        )

    def test_references_are_stored_without_filtering_and_any_of_them_can_match(
        self,
    ) -> None:
        # given
        references = np.array([[[0.2] * 3], [[0.2] * 3], [[0.8] * 3]])
        queries = np.array([[[0.79] * 3], [[0.5] * 3], [[0.21] * 3]])
        similarity = SpectrumSimilarityFilter(3, 0.05)

        # when
        similarity.add_references(references[:2])
        similarity.add_references(references[2:])
        matches = similarity.matches(queries)

        # then
        self.assertEqual(similarity.index.ntotal, 3)
        np.testing.assert_array_equal(matches, [True, False, True])

    def test_strided_and_column_major_inputs_are_compared_like_contiguous_rows(
        self,
    ) -> None:
        # given
        rows = np.array([[[0.1, 0.2, 0.7]], [[0.9, 0.05, 0.05]], [[0.11, 0.2, 0.69]]])
        strided = np.repeat(rows, 2, axis=0)[::2]
        column_major = np.asfortranarray(rows)
        self.assertFalse(strided.flags.c_contiguous)

        # when / then
        for batch in (strided, column_major):
            similarity = SpectrumSimilarityFilter(3, 0.05)
            np.testing.assert_array_equal(similarity.accept(batch), [True, True, False])
            np.testing.assert_array_equal(
                similarity.index.reconstruct_n(0, 2),
                rows[:2, 0].astype(np.float32),
            )

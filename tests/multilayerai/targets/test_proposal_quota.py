import unittest

import numpy as np

from multilayerai.dataset.dataset_type import DatasetType
from multilayerai.dataset.spectrum_similarity_filter import SpectrumSimilarityFilter
from multilayerai.targets.metadata_schema import FamilyId
from multilayerai.targets.proposal_quota import TargetProposalQuota


class TestTargetProposalQuota(unittest.TestCase):
    def test_unfiltered_batch_returns_a_boolean_mask_for_row_selection(self) -> None:
        # given
        rows = np.eye(3, dtype=np.float32)
        quota = TargetProposalQuota(3, DatasetType.TEST, FamilyId.F0, None, 100)

        # when
        first_mask = quota.accept_batch(rows[:2])
        second_mask = quota.accept_batch(rows[2:])

        # then
        np.testing.assert_array_equal(rows[:2][first_mask], rows[:2])
        np.testing.assert_array_equal(rows[2:][second_mask], rows[2:])
        self.assertEqual(quota.accepted, 3)
        with self.assertRaises(StopIteration):
            next(quota.batches(2))

    def test_conflicting_pair_is_retried_and_rejected_member_remains_available(
        self,
    ) -> None:
        # given
        first, second = np.eye(2, dtype=np.float32)
        similarity_filter = SpectrumSimilarityFilter(2, 0.05)
        quota = TargetProposalQuota(
            1, DatasetType.TEST, FamilyId.F4A, similarity_filter, 100
        )
        proposals = ((first, first), (first, second))

        # when
        outcomes = [
            quota.accept_group(*proposals[candidates.start])
            for candidates in quota.batches(1)
        ]

        # then
        self.assertEqual(outcomes, [False, True])
        np.testing.assert_array_equal(
            similarity_filter.index.reconstruct_n(0, 2), np.stack((first, second))
        )

    def test_batch_refills_rejected_rows_with_new_indices_and_stops_after_saturation(
        self,
    ) -> None:
        # given
        similarity_filter = SpectrumSimilarityFilter(2, 0.05)
        quota = TargetProposalQuota(
            3, DatasetType.TEST, FamilyId.F0, similarity_filter, 4
        )
        batches = quota.batches(2)
        row = np.array([[0, 1]], dtype=np.float32)

        # when / then
        self.assertEqual(list(next(batches)), [0, 1])
        np.testing.assert_array_equal(
            quota.accept_batch(np.repeat(row, 2, axis=0)), [True, False]
        )
        self.assertEqual(list(next(batches)), [2, 3])
        for _ in range(3):
            quota.accept_batch(np.repeat(row, 2, axis=0))
            next(batches)
        quota.accept_batch(np.repeat(row, 2, axis=0))
        with self.assertRaises(RuntimeError) as error:
            next(batches)
        self.assertEqual(
            str(error.exception),
            "No distinct F0 proposals in 4 consecutive batches for TEST: "
            "requested 3, accepted 1, attempted 10.",
        )

    def test_null_rejection_limit_keeps_proposing_until_a_distinct_row_arrives(
        self,
    ) -> None:
        # given
        similarity_filter = SpectrumSimilarityFilter(2, 0.05)
        quota = TargetProposalQuota(
            2, DatasetType.TEST, FamilyId.F0, similarity_filter, None
        )
        repeated, distinct = np.eye(2, dtype=np.float32)
        rejected_batches = 150
        proposals = [repeated] * (rejected_batches + 1) + [distinct]

        # when
        outcomes = [
            bool(quota.accept_batch(proposals[candidates.start][None, :])[0])
            for candidates in quota.batches(1)
        ]

        # then
        self.assertEqual(outcomes, [True] + [False] * rejected_batches + [True])
        self.assertEqual(quota.accepted, 2)

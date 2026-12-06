import unittest

import numpy as np

from multilayerai.dataset.dataset_type import DatasetType
from multilayerai.dataset.spectrum_similarity_filter import SpectrumSimilarityFilter
from multilayerai.targets.center_wavelength_holdout import CenterWavelengthHoldout
from multilayerai.targets.metadata_schema import FamilyId
from multilayerai.targets.proposal_quota import TargetProposalQuota


class TestTargetProposalQuota(unittest.TestCase):
    def test_unfiltered_batch_returns_a_boolean_mask_for_row_selection(self) -> None:
        # given
        rows = np.eye(3, dtype=np.float32)
        quota = TargetProposalQuota(3, DatasetType.TEST, FamilyId.F0, None, 100, None)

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
            1, DatasetType.TEST, FamilyId.F4A, similarity_filter, 100, None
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
            3, DatasetType.TEST, FamilyId.F0, similarity_filter, 4, None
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
            "No F0 proposals accepted in 4 consecutive batches for TEST: "
            "requested 3, accepted 1, attempted 10.",
        )

    def test_null_rejection_limit_keeps_proposing_until_a_distinct_row_arrives(
        self,
    ) -> None:
        # given
        similarity_filter = SpectrumSimilarityFilter(2, 0.05)
        quota = TargetProposalQuota(
            2, DatasetType.TEST, FamilyId.F0, similarity_filter, None, None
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

    def test_admits_applies_the_holdout_to_the_split_and_family_of_the_quota(
        self,
    ) -> None:
        # given
        holdout = CenterWavelengthHoldout(0.25, ((8.0, 8.5),), ((5.5, 6.0),))
        band_centered_in_test = {"lambda1": 4.5, "lambda2": 7.0}
        band_centered_in_train = {"lambda1": 4.0, "lambda2": 5.0}
        peak_centered_in_validation = {"center": 8.25}
        quotas = {
            (split, family): TargetProposalQuota(1, split, family, None, None, holdout)
            for split in DatasetType
            for family in (FamilyId.F3, FamilyId.F6)
        }

        # when
        admitting_splits = {
            name: [
                split.name
                for split in DatasetType
                if quotas[split, family].admits(params)
            ]
            for name, family, params in (
                ("test band", FamilyId.F3, band_centered_in_test),
                ("train band", FamilyId.F3, band_centered_in_train),
                ("validation peak", FamilyId.F6, peak_centered_in_validation),
            )
        }

        # then
        self.assertEqual(
            admitting_splits,
            {
                "test band": ["TEST"],
                "train band": ["TRAIN"],
                "validation peak": ["VALIDATION"],
            },
        )

    def test_admits_every_proposal_when_no_holdout_is_configured(self) -> None:
        # given
        quota = TargetProposalQuota(1, DatasetType.TEST, FamilyId.F3, None, None, None)

        # when / then
        self.assertTrue(quota.admits({"lambda1": 4.0, "lambda2": 5.0}))

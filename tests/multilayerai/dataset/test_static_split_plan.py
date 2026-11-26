import unittest
from dataclasses import replace

import numpy as np

from multilayerai.configuration.dataset_configuration import DatasetConfiguration
from multilayerai.dataset.dataset_type import DatasetType
from multilayerai.dataset.static_split_plan import (
    build_layer_quotas,
    shuffle_split_labels,
)


class TestStaticSplitPlan(unittest.TestCase):
    def setUp(self) -> None:
        self.config = DatasetConfiguration(
            ".",
            ".",
            num_training_structures=100,
            num_validation_structures=17,
            num_test_structures=10,
            num_layers_lo=2,
            num_layers_hi=4,
            layer_counts_by_split={"TEST": {"2": 3, "4": 7}},
        )

    def test_drawn_and_explicit_quotas_and_seeded_labels_are_exact(self) -> None:
        # given
        quotas = build_layer_quotas(self.config, np.random.default_rng(12))

        # when
        labels = shuffle_split_labels(quotas, np.random.default_rng(0))
        replay = shuffle_split_labels(quotas, np.random.default_rng(0))
        different = shuffle_split_labels(quotas, np.random.default_rng(1))

        # then
        self.assertEqual([sum(quotas[s].values()) for s in DatasetType], [100, 17, 10])
        self.assertEqual(quotas[DatasetType.TEST], {2: 3, 4: 7})
        self.assertEqual(
            quotas, build_layer_quotas(self.config, np.random.default_rng(12))
        )
        for layer, values in labels.items():
            self.assertEqual(values.dtype, np.int8)
            np.testing.assert_array_equal(values, replay[layer])
            for split in DatasetType:
                self.assertEqual(
                    np.count_nonzero(values == split.value), quotas[split].get(layer, 0)
                )
        self.assertTrue(
            any(not np.array_equal(labels[layer], different[layer]) for layer in labels)
        )

    def test_invalid_counts_and_unknown_splits_fail_before_sampling(self) -> None:
        # given
        cases = {
            "Split sizes must be non-negative integers.": [
                {"num_training_structures": False},
                {"num_validation_structures": 17.5},
                {"num_test_structures": -1},
            ],
            "Chunk size and the inclusive layer range must be positive and valid.": [
                {"max_chunk_size": 0},
                {"max_chunk_size": 3.5},
                {"num_layers_lo": 0},
                {"num_layers_lo": True},
                {"num_layers_hi": 4.5},
                {"num_layers_lo": 5},
            ],
            "layer_counts_by_split must map known split names to layer counts.": [
                {"layer_counts_by_split": {"TRAINING": {}}},
                {"layer_counts_by_split": []},
            ],
            "Invalid layer counts for TEST.": [
                {"layer_counts_by_split": {"TEST": {"5": 10}}},
                {"layer_counts_by_split": {"TEST": {"2": -1, "3": 11}}},
                {"layer_counts_by_split": {"TEST": {"2": True}}},
                {"layer_counts_by_split": {"TEST": [10]}},
            ],
            "Layer counts for TEST must sum to 10.": [
                {"layer_counts_by_split": {"TEST": {"2": 1}}},
                {"layer_counts_by_split": {"TEST": {2: 4, "2": 10}}},
            ],
        }

        # when / then
        for message, invalid in cases.items():
            for fields in invalid:
                with (
                    self.subTest(fields=fields),
                    self.assertRaises(ValueError) as error,
                ):
                    build_layer_quotas(
                        replace(self.config, **fields), np.random.default_rng(0)
                    )
                self.assertEqual(str(error.exception), message)

    def test_one_layer_and_zero_quotas_assign_labels_only_to_requested_splits(
        self,
    ) -> None:
        # given
        config = replace(
            self.config,
            max_chunk_size=1,
            num_layers_lo=1,
            num_layers_hi=1,
            num_training_structures=0,
            num_validation_structures=0,
            num_test_structures=1,
            layer_counts_by_split={"TRAIN": {"1": 0}},
        )
        # when
        quotas = build_layer_quotas(config, np.random.default_rng(1))
        labels = shuffle_split_labels(quotas, np.random.default_rng(2))
        # then
        self.assertEqual(
            quotas,
            {
                DatasetType.TRAIN: {},
                DatasetType.VALIDATION: {},
                DatasetType.TEST: {1: 1},
            },
        )
        self.assertEqual(set(labels), {1})
        np.testing.assert_array_equal(labels[1], [DatasetType.TEST.value])

    def test_uniform_draw_samples_every_configured_layer_including_endpoints(
        self,
    ) -> None:
        # given
        config = replace(
            self.config,
            num_training_structures=60_000,
            num_layers_lo=3,
            num_layers_hi=8,
            layer_counts_by_split=None,
        )
        # when
        quotas = build_layer_quotas(config, np.random.default_rng(421))
        # then
        self.assertEqual(set(quotas[DatasetType.TRAIN]), set(range(3, 9)))
        for count in quotas[DatasetType.TRAIN].values():
            self.assertGreater(count, 9500)
            self.assertLess(count, 10500)

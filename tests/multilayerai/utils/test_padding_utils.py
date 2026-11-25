import unittest

import numpy as np

from multilayerai.utils.padding import (
    pad_with,
    preprocess_differing_length_sequences_for_tmm,
)


class TestPaddingUtils(unittest.TestCase):
    def test_pad_with_supports_left_and_right_array_columns(self) -> None:
        # given
        arr = np.array([[1, 2], [3, 4]], dtype=int)
        left_column = np.array([[9], [8]], dtype=int)
        right_column = np.array([[7], [6]], dtype=int)
        expected = np.array([[9, 1, 2, 7], [8, 3, 4, 6]], dtype=int)

        # when
        padded = pad_with(arr, l_element=left_column, r_element=right_column)

        # then
        np.testing.assert_array_equal(padded, expected)

    def test_preprocess_differing_length_sequences_for_tmm_raises_for_empty_sequence(
        self,
    ) -> None:
        # given
        alias_sequences = [[], ["Air", "Air"]]
        thickness_sequences = [[], [np.inf, np.inf]]
        refractive_indices_by_alias = {"Air": lambda wavelength_um: 1.0}

        # when / then
        with self.assertRaises(ValueError):
            preprocess_differing_length_sequences_for_tmm(
                alias_sequences=alias_sequences,
                thickness_sequences=thickness_sequences,
                refractive_indices_by_alias=refractive_indices_by_alias,
            )


if __name__ == "__main__":
    unittest.main()

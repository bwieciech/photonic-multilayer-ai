import unittest
import numpy as np

from multilayerai.utils.tmm import (
    extract_structures,
    compute_rta_norm,
)
from multilayerai.utils.padding import preprocess_differing_length_sequences_for_tmm


class TestInverseDesignerUtils(unittest.TestCase):
    def test_extract_structures_with_eos_and_boundaries(self):
        # given
        # Two sequences; EOS at positions 2 and 1 respectively
        materials_seq = np.array([[1, 2, 99, 5], [3, 99, 4, 4]], dtype=int)
        thicknesses_seq = np.array(
            [[0.1, 0.2, 0.0, 0.0], [0.3, 0.0, 0.0, 0.0]], dtype=float
        )
        end_token_idx = 99
        indices_to_alias = {1: "SiO2", 2: "Ag", 3: "Au", 4: "TiN"}

        # when
        is_valid, aliases, thicks = extract_structures(
            materials_seq,
            thicknesses_seq,
            end_token_idx,
            indices_to_alias,
            air_alias="Air",
        )

        # then
        self.assertEqual(is_valid, [True, True])
        self.assertEqual(aliases[0], ["Air", "SiO2", "Ag"])
        self.assertTrue(np.isinf(thicks[0][0]) and np.isinf(thicks[0][-1]))
        self.assertEqual(aliases[1], ["Air", "Au"])
        self.assertEqual(thicks[1], [np.inf, np.inf])

    def test_extract_structures_without_eos_marks_sequence_invalid(self):
        # given
        materials_seq = np.array([[1, 2, 3]], dtype=int)
        thicknesses_seq = np.array([[0.1, 0.2, 0.3]], dtype=float)
        end_token_idx = 99
        indices_to_alias = {1: "SiO2", 2: "Ag", 3: "Au"}

        # when
        is_valid, aliases, thicks = extract_structures(
            materials_seq,
            thicknesses_seq,
            end_token_idx,
            indices_to_alias,
            air_alias="Air",
        )

        # then
        self.assertEqual(is_valid, [False])
        self.assertEqual(aliases[0], ["Air", "SiO2", "Ag", "Au"])
        self.assertEqual(thicks[0], [np.inf, 0.1, 0.2, np.inf])

    def test_pad_for_tmm_repeats_last_material_and_zero_thickness(self):
        # given
        aliases = [["Air", "Au", "Air"], ["Air", "SiO2", "Ag", "Air"]]
        thicks = [[np.inf, 0.3, np.inf], [np.inf, 0.1, 0.2, np.inf]]
        rif_map = {
            "Air": lambda wl: 1.0,
            "Au": lambda wl: 0.5 + 5j,
            "SiO2": lambda wl: 1.5,
            "Ag": lambda wl: 0.2 + 3j,
        }

        # when
        n_funcs, d_lists = preprocess_differing_length_sequences_for_tmm(aliases, thicks, rif_map)

        # then
        self.assertEqual(n_funcs.shape, (2, 4))  # padded to the max length
        self.assertEqual(d_lists.shape, (2, 4))
        # Padding inserted before final boundary; final entry remains inf, penultimate is 0
        self.assertTrue(np.isinf(d_lists[0, -1]))
        self.assertEqual(d_lists[0, -2], 0.0)

    def test_compute_rta_shapes(self):
        # given
        n_funcs = np.array(
            [
                [lambda wl: 1.0, lambda wl: 1.5, lambda wl: 1.0],
                [lambda wl: 1.0, lambda wl: 2.0, lambda wl: 1.0],
            ],
            dtype=object,
        )
        d_lists = np.array([[np.inf, 0.2, np.inf], [np.inf, 0.1, np.inf]], dtype=float)
        wavelengths = np.linspace(3, 5, 5)

        # when
        rta = compute_rta_norm(n_funcs, d_lists, wavelengths_um=wavelengths, device="cpu")

        # then
        self.assertEqual(rta.shape, (2, 5, 3))


if __name__ == "__main__":
    unittest.main()

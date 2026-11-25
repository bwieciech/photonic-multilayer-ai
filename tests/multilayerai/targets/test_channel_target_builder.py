import unittest

import numpy as np

from multilayerai.targets import build_channel_target
from multilayerai.targets.target_families import build_opaque_back_target


class TestChannelTargetBuilder(unittest.TestCase):
    def test_build_channel_target_returns_hand_computed_rta_values(self) -> None:
        # given
        reflectance = np.array([-0.2, 0.25, 0.625, 1.2], dtype=float)
        transmittance = np.array([0.5, 0.5, 0.125, 0.8], dtype=float)
        expected = np.array(
            [
                [0.0, 0.5, 0.5],
                [0.25, 0.5, 0.25],
                [0.625, 0.125, 0.25],
                [1.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )

        # when
        target_rta = build_channel_target(
            reflectance=reflectance,
            transmittance=transmittance,
        )

        # then
        self.assertEqual(target_rta.dtype, np.float32)
        np.testing.assert_array_equal(target_rta, expected)

    def test_build_channel_target_clips_overfull_rows_in_reflectance_first_order(
        self,
    ) -> None:
        # given
        reflectance = np.array([0.75, -0.2, 1.4], dtype=float)
        transmittance = np.array([0.7, 1.4, 0.4], dtype=float)
        expected = np.array(
            [
                [0.75, 0.25, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )

        # when
        target_rta = build_channel_target(
            reflectance=reflectance,
            transmittance=transmittance,
        )

        # then
        np.testing.assert_array_equal(target_rta, expected)

    def test_build_channel_target_enforces_reflectance_priority_after_float32_cast(
        self,
    ) -> None:
        # given
        reflectance = np.array([0.8112704063545555], dtype=np.float64)
        transmittance = np.array([0.49423051685049757], dtype=np.float64)
        expected_reflectance = np.float32(reflectance[0])
        expected_transmittance = np.float32(1.0) - expected_reflectance

        # when
        target_rta = build_channel_target(
            reflectance=reflectance,
            transmittance=transmittance,
        )

        # then
        self.assertEqual(target_rta[0, 0], expected_reflectance)
        self.assertEqual(target_rta[0, 1], expected_transmittance)
        self.assertEqual(target_rta[0, 2], np.float32(0.0))

    def test_build_channel_target_conserves_random_input_energy_exactly(self) -> None:
        # given
        rng = np.random.default_rng(20260823)
        reflectance = rng.uniform(-1.0, 2.0, size=8192)
        transmittance = rng.uniform(-1.0, 2.0, size=8192)

        # when
        target_rta = build_channel_target(
            reflectance=reflectance,
            transmittance=transmittance,
        )

        # then
        self.assertEqual(target_rta.shape, (8192, 3))
        self.assertTrue(np.all(target_rta >= 0.0))
        self.assertTrue(np.all(target_rta <= 1.0))
        np.testing.assert_array_equal(
            target_rta.sum(axis=1, dtype=np.float32),
            np.ones(8192, dtype=np.float32),
        )
        np.testing.assert_allclose(
            target_rta[:, 2],
            np.float32(1.0) - (target_rta[:, 0] + target_rta[:, 1]),
            atol=np.finfo(np.float32).eps,
            rtol=0.0,
        )

    def test_build_channel_target_rejects_non_vector_inputs(self) -> None:
        # given
        vector = np.zeros(3, dtype=float)
        matrix = np.zeros((3, 1), dtype=float)

        # when
        with self.assertRaises(ValueError) as reflectance_context:
            build_channel_target(reflectance=matrix, transmittance=vector)
        with self.assertRaises(ValueError) as transmittance_context:
            build_channel_target(reflectance=vector, transmittance=matrix)

        # then
        self.assertEqual(
            str(reflectance_context.exception),
            "reflectance must be 1D. Received shape=(3, 1).",
        )
        self.assertEqual(
            str(transmittance_context.exception),
            "transmittance must be 1D. Received shape=(3, 1).",
        )

    def test_build_channel_target_rejects_mismatched_shapes(self) -> None:
        # given
        reflectance = np.zeros(2, dtype=float)
        transmittance = np.zeros(3, dtype=float)

        # when
        with self.assertRaises(ValueError) as context:
            build_channel_target(
                reflectance=reflectance,
                transmittance=transmittance,
            )

        # then
        self.assertEqual(
            str(context.exception),
            "reflectance and transmittance must have matching shapes. "
            "Received reflectance=(2,), transmittance=(3,).",
        )

    def test_build_channel_target_rejects_non_finite_values(self) -> None:
        # given
        finite = np.zeros(2, dtype=float)
        non_finite_inputs = (
            (np.array([np.nan, 0.0]), finite),
            (finite, np.array([np.inf, 0.0])),
        )

        # when
        for reflectance, transmittance in non_finite_inputs:
            with self.subTest(
                reflectance=reflectance,
                transmittance=transmittance,
            ):
                with self.assertRaises(ValueError) as context:
                    build_channel_target(
                        reflectance=reflectance,
                        transmittance=transmittance,
                    )

                # then
                self.assertEqual(
                    str(context.exception),
                    "reflectance and transmittance must contain finite values.",
                )

    def test_build_channel_target_rejects_complex_values(self) -> None:
        # given
        real_values = np.zeros(2, dtype=float)
        complex_values = np.array([0.25 + 0.5j, 0.0], dtype=complex)

        # when
        for reflectance, transmittance in (
            (complex_values, real_values),
            (real_values, complex_values),
        ):
            with self.subTest(
                reflectance=reflectance,
                transmittance=transmittance,
            ):
                with self.assertRaises(ValueError) as context:
                    build_channel_target(
                        reflectance=reflectance,
                        transmittance=transmittance,
                    )

                # then
                self.assertEqual(
                    str(context.exception),
                    "reflectance and transmittance must be real-valued.",
                )

    def test_build_opaque_back_target_matches_seeded_legacy_algorithm(self) -> None:
        # given
        rng = np.random.default_rng(20260823)
        absorptivity = rng.uniform(0.0, 1.0, size=8192)
        expected = np.stack(
            (
                1.0 - absorptivity,
                np.zeros_like(absorptivity),
                absorptivity,
            ),
            axis=-1,
        ).astype(np.float32)

        # when
        target_rta = build_opaque_back_target(absorptivity=absorptivity)

        # then
        np.testing.assert_array_equal(target_rta, expected)

    def test_build_opaque_back_target_preserves_legacy_boundary_dtype_bits(
        self,
    ) -> None:
        # given
        absorptivity_by_dtype = (
            np.array(
                [0.0, 1e-8, 0.1, 0.5, np.nextafter(1.0, 0.0), 1.0],
                dtype=np.float32,
            ),
            np.array(
                [0.0, 1e-300, 1e-20, 0.1, 0.5, np.nextafter(1.0, 0.0), 1.0],
                dtype=np.float64,
            ),
        )

        # when & then
        for absorptivity in absorptivity_by_dtype:
            with self.subTest(dtype=absorptivity.dtype):
                expected = np.stack(
                    (
                        1.0 - absorptivity,
                        np.zeros_like(absorptivity),
                        absorptivity,
                    ),
                    axis=-1,
                ).astype(np.float32)
                target_rta = build_opaque_back_target(absorptivity=absorptivity)
                np.testing.assert_array_equal(target_rta, expected)

    def test_build_opaque_back_target_preserves_validation_before_cast(self) -> None:
        # given
        absorptivity = np.array([-1.000000001e-6], dtype=np.float64)

        # when
        with self.assertRaises(ValueError) as context:
            build_opaque_back_target(absorptivity=absorptivity)

        # then
        self.assertEqual(
            str(context.exception),
            "target_rta values must stay within [0, 1].",
        )

    def test_build_opaque_back_target_preserves_legacy_invalid_input_rejection(
        self,
    ) -> None:
        # given
        invalid_absorptivity = (
            np.array([-0.2], dtype=np.float32),
            np.array([1.2], dtype=np.float64),
            np.array([np.nan], dtype=np.float64),
        )

        # when & then
        for absorptivity in invalid_absorptivity:
            with self.subTest(absorptivity=absorptivity):
                with self.assertRaises(ValueError):
                    build_opaque_back_target(absorptivity=absorptivity)


if __name__ == "__main__":
    unittest.main()

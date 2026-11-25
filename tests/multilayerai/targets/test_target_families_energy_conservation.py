import unittest

import numpy as np
from numpy.typing import NDArray

from multilayerai.targets.target_families import (
    HARD_VARIANT,
    SMOOTH_VARIANT,
    build_boxy_target_family_library,
)


class TestTargetFamiliesEnergyConservation(unittest.TestCase):
    def setUp(self) -> None:
        self.wavelengths_um = np.linspace(3.0, 14.0, 111, dtype=float)

    def _assert_target_is_physical(self, target_rta: NDArray[np.float32]) -> None:
        self.assertEqual(target_rta.shape, (111, 3))
        self.assertTrue(np.all(np.isfinite(target_rta)))
        self.assertTrue(np.all(target_rta >= -1e-6))
        self.assertTrue(np.all(target_rta <= 1.0 + 1e-6))
        np.testing.assert_allclose(
            target_rta.sum(axis=1),
            np.ones((111,), dtype=float),
            atol=1e-6,
            rtol=0.0,
        )

    def test_boxy_families_generate_physical_targets_for_both_variants(self) -> None:
        # given
        rng = np.random.default_rng(2026)
        families = build_boxy_target_family_library()
        generated_targets = []

        # when
        for family_name, family in families.items():
            for _ in range(16):
                params = family.sample_params(rng)
                smooth_width_um = family.sample_edge_width_um(rng)
                smooth_target = family.render(
                    wavelengths_um=self.wavelengths_um,
                    params=params,
                    variant=SMOOTH_VARIANT,
                    w=smooth_width_um,
                )
                hard_target = family.render(
                    wavelengths_um=self.wavelengths_um,
                    params=params,
                    variant=HARD_VARIANT,
                    w=None,
                )
                generated_targets.append((family_name, smooth_target))
                generated_targets.append((family_name, hard_target))

        # then
        self.assertEqual(len(generated_targets), 6 * 16 * 2)
        for _, target_rta in generated_targets:
            self._assert_target_is_physical(target_rta)


if __name__ == "__main__":
    unittest.main()

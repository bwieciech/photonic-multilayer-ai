import unittest

import numpy as np

from multilayerai.targets.motif_sim_family import F0MotifSimulatedFamily
from tests.multilayerai.testutils.refractive_index_fixtures import (
    make_minimal_refractive_index_dir,
)


class TestMotifSimFamilyRunsTmm(unittest.TestCase):
    def setUp(self) -> None:
        self._refractive_indices_tmp = make_minimal_refractive_index_dir(
            aliases_to_nk={
                "Ge": (4.0, 0.0),
                "Si": (3.4, 0.0),
                "Ag": (0.15, 4.5),
            }
        )
        self.refractive_indices_dir = self._refractive_indices_tmp.name
        self.wavelengths_um = np.linspace(3.0, 14.0, 111, dtype=np.float32)

    def tearDown(self) -> None:
        self._refractive_indices_tmp.cleanup()

    def test_sample_target_runs_tmm_and_returns_physical_target(self) -> None:
        # given
        family = F0MotifSimulatedFamily(
            refractive_indices_dir=self.refractive_indices_dir,
            device="cpu",
        )
        rng = np.random.default_rng(123)

        # when
        target_sample = family.sample_target(self.wavelengths_um, rng=rng)

        # then
        self.assertEqual(target_sample.target_rta.shape, (111, 3))
        self.assertTrue(np.all(np.isfinite(target_sample.target_rta)))
        self.assertTrue(np.all(target_sample.target_rta >= -1e-6))
        self.assertTrue(np.all(target_sample.target_rta <= 1.0 + 1e-6))
        np.testing.assert_allclose(
            target_sample.target_rta.sum(axis=1),
            np.ones((111,), dtype=np.float32),
            atol=1e-6,
            rtol=0.0,
        )


if __name__ == "__main__":
    unittest.main()

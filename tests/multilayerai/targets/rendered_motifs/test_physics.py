import unittest

import numpy as np

from multilayerai.targets.parameter_bounds import ParameterRange
from multilayerai.targets.rendered_motifs.bounds import (
    F7ParameterBounds,
    IntegerChoices,
    MaterialChoices,
    MultiCavityParameterBounds,
)
from multilayerai.targets.rendered_motifs.common import (
    calculate_quarter_wave_thickness_um,
)
from multilayerai.targets.rendered_motifs.family import F7RenderedMotifFamily
from multilayerai.targets.target_families import SMOOTH_VARIANT
from tests.multilayerai.testutils.asset_paths import get_test_asset_paths
from tests.multilayerai.testutils.reference_tmm import reference_rta


class TestRenderedMotifPhysics(unittest.TestCase):
    def test_quarter_wave_salisbury_stack_matches_scalar_transfer_matrix(
        self,
    ) -> None:
        # given
        _, refractive_indices_dir = get_test_asset_paths()
        wavelengths_um = np.linspace(3.0, 14.0, 111, dtype=float)
        center_wavelength_um = 4.0
        family = F7RenderedMotifFamily(
            refractive_indices_dir=refractive_indices_dir,
            device="cpu",
        )
        spacer_thickness_um = calculate_quarter_wave_thickness_um(
            center_wavelength_um=center_wavelength_um,
            refractive_index_function=family.refractive_indices_by_alias["Ge"],
        )
        params = {
            "template_id": 0,
            "center": center_wavelength_um,
            "top_material_index": 1,
            "spacer_material_index": 1,
            "back_material_index": 0,
            "layer_0_um": 0.010,
            "layer_1_um": spacer_thickness_um,
            "layer_2_um": 0.100,
        }

        # when
        target_rta = family.render(
            wavelengths_um=wavelengths_um,
            params=params,
            variant=SMOOTH_VARIANT,
            w=None,
        )

        # then
        self.assertEqual(target_rta.shape, (111, 3))
        self.assertEqual(target_rta.dtype, np.float32)
        self.assertTrue(np.all(target_rta >= -1e-6))
        self.assertTrue(np.all(target_rta <= 1.0 + 1e-6))
        np.testing.assert_allclose(
            target_rta.sum(axis=1),
            np.ones(111, dtype=np.float32),
            atol=1e-6,
            rtol=0.0,
        )
        structure = family.build_structure(params)
        expected = reference_rta(
            structure.aliases,
            structure.thicknesses_um,
            wavelengths_um,
            family.refractive_indices_by_alias,
        )
        np.testing.assert_allclose(target_rta, expected, atol=1e-7, rtol=1e-6)

    def test_multiple_cavity_counts_match_scalar_transfer_matrix(
        self,
    ) -> None:
        # given
        _, refractive_indices_dir = get_test_asset_paths()
        wavelengths_um = np.linspace(3.0, 14.0, 111, dtype=float)
        for cavity_count in (1, 2, 3):
            with self.subTest(cavity_count=cavity_count):
                multi_cavity_bounds = MultiCavityParameterBounds(
                    center_wavelength_um=ParameterRange(8.0, 8.0),
                    cavity_counts=IntegerChoices((cavity_count,)),
                    metal_materials=MaterialChoices(("Ag",)),
                    spacer_materials=MaterialChoices(("Ge",)),
                    back_materials=MaterialChoices(("Ag",)),
                    metal_thickness_um=ParameterRange(0.01, 0.01),
                    back_thickness_um=ParameterRange(0.20, 0.20),
                    detuning_fraction=ParameterRange(0.10, 0.10),
                    spacer_jitter=ParameterRange(1.0, 1.0),
                )
                family = F7RenderedMotifFamily(
                    refractive_indices_dir=refractive_indices_dir,
                    device="cpu",
                    parameter_bounds=F7ParameterBounds(
                        template_ids=IntegerChoices((1,)),
                        multi_cavity=multi_cavity_bounds,
                    ),
                )
                params = family.sample_params(np.random.default_rng(1))
                target_rta = family.render(
                    wavelengths_um=wavelengths_um,
                    params=params,
                    variant=SMOOTH_VARIANT,
                    w=None,
                )
                structure = family.build_structure(params)
                expected = reference_rta(
                    structure.aliases,
                    structure.thicknesses_um,
                    wavelengths_um,
                    family.refractive_indices_by_alias,
                )
                np.testing.assert_allclose(target_rta, expected, atol=1e-7, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()

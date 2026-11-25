import unittest

import numpy as np

from multilayerai.targets.parameter_bounds import ParameterRange
from multilayerai.targets.rendered_motifs.bounds import (
    MaterialChoices,
    SalisburyParameterBounds,
)
from multilayerai.targets.rendered_motifs.salisbury import (
    build_salisbury_structure,
    sample_salisbury_params,
)


class TestSalisburyTemplate(unittest.TestCase):
    def test_sampling_uses_ag_and_tin_thickness_ranges(self) -> None:
        # given
        refractive_indices = {
            "Si": lambda wavelength_um: 4.0,
            "Ge": lambda wavelength_um: 4.0,
        }

        # when
        samples = [
            sample_salisbury_params(
                rng=np.random.default_rng(seed),
                bounds=SalisburyParameterBounds(),
                refractive_indices_by_alias=refractive_indices,
            )
            for seed in range(64)
        ]

        # then
        self.assertEqual(
            {int(params["top_material_index"]) for params in samples}, {0, 1}
        )
        for params in samples:
            top_thickness_um = float(params["layer_0_um"])
            if int(params["top_material_index"]) == 0:
                self.assertTrue(0.005 <= top_thickness_um <= 0.020)
            else:
                self.assertTrue(0.010 <= top_thickness_um <= 0.080)
            self.assertTrue(0.10 <= float(params["layer_2_um"]) <= 0.50)

    def test_fixed_bounds_produce_reconstructable_long_wavelength_stack(self) -> None:
        # given
        bounds = SalisburyParameterBounds(
            center_wavelength_um=ParameterRange(13.0, 13.0),
            top_materials=MaterialChoices(("TiN",)),
            spacer_materials=MaterialChoices(("Ge",)),
            back_materials=MaterialChoices(("Ag",)),
            ag_top_thickness_um=ParameterRange(0.005, 0.005),
            tin_top_thickness_um=ParameterRange(0.040, 0.040),
            back_thickness_um=ParameterRange(0.20, 0.20),
            spacer_jitter=ParameterRange(1.0, 1.0),
        )
        refractive_indices = {"Ge": lambda wavelength_um: 4.0}

        # when
        params = sample_salisbury_params(
            rng=np.random.default_rng(12),
            bounds=bounds,
            refractive_indices_by_alias=refractive_indices,
        )
        structure = build_salisbury_structure(params=params, bounds=bounds)

        # then
        self.assertEqual(
            params,
            {
                "template_id": 0,
                "center": 13.0,
                "top_material_index": 0,
                "spacer_material_index": 0,
                "back_material_index": 0,
                "layer_0_um": 0.04,
                "layer_1_um": 0.8125,
                "layer_2_um": 0.2,
            },
        )
        self.assertGreater(float(params["layer_1_um"]), 0.5)
        self.assertEqual(
            structure.aliases,
            ("Air", "TiN", "Ge", "Ag", "Air"),
        )
        self.assertEqual(
            structure.thicknesses_um,
            (np.inf, 0.04, 0.8125, 0.2, np.inf),
        )

    def test_sampling_rejects_an_unsupported_top_material(self) -> None:
        # given
        bounds = SalisburyParameterBounds(
            top_materials=MaterialChoices(("Au",)),
        )

        # when / then
        with self.assertRaisesRegex(
            ValueError,
            "Unsupported Salisbury top material: Au.",
        ):
            sample_salisbury_params(
                rng=np.random.default_rng(13),
                bounds=bounds,
                refractive_indices_by_alias={
                    "Si": lambda wavelength_um: 3.4,
                    "Ge": lambda wavelength_um: 4.0,
                },
            )


if __name__ == "__main__":
    unittest.main()

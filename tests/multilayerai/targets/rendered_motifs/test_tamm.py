import unittest

import numpy as np

from multilayerai.targets.parameter_bounds import ParameterRange
from multilayerai.targets.rendered_motifs.bounds import (
    IntegerChoices,
    MaterialChoices,
    TammParameterBounds,
)
from multilayerai.targets.rendered_motifs.tamm import (
    build_tamm_structure,
    sample_tamm_params,
)


def build_fixed_bounds(pair_counts: IntegerChoices) -> TammParameterBounds:
    return TammParameterBounds(
        center_wavelength_um=ParameterRange(4.0, 4.0),
        pair_counts=pair_counts,
        high_index_materials=MaterialChoices(("Ge",)),
        low_index_materials=MaterialChoices(("ZnSe",)),
        back_materials=MaterialChoices(("Ag",)),
        back_thickness_um=ParameterRange(0.30, 0.30),
        thickness_jitter=ParameterRange(1.0, 1.0),
    )


class TestTammTemplate(unittest.TestCase):
    def test_three_pair_stack_uses_quarter_wave_layers_and_terminal_spacer(
        self,
    ) -> None:
        # given
        bounds = build_fixed_bounds(IntegerChoices((3,)))
        refractive_indices = {
            "Ge": lambda wavelength_um: 4.0,
            "ZnSe": lambda wavelength_um: 2.0,
        }

        # when
        params = sample_tamm_params(
            rng=np.random.default_rng(31),
            bounds=bounds,
            refractive_indices_by_alias=refractive_indices,
        )
        structure = build_tamm_structure(params=params, bounds=bounds)

        # then
        self.assertEqual(params["pair_count"], 3)
        self.assertEqual(
            [params[f"layer_{index}_um"] for index in range(8)],
            [0.25, 0.5, 0.25, 0.5, 0.25, 0.5, 0.25, 0.3],
        )
        self.assertEqual(
            structure.aliases,
            ("Air", "Ge", "ZnSe", "Ge", "ZnSe", "Ge", "ZnSe", "Ge", "Ag", "Air"),
        )

    def test_every_finite_layer_including_back_uses_configured_jitter(self) -> None:
        # given
        bounds = TammParameterBounds(
            center_wavelength_um=ParameterRange(4.0, 4.0),
            pair_counts=IntegerChoices((3,)),
            high_index_materials=MaterialChoices(("Ge",)),
            low_index_materials=MaterialChoices(("ZnSe",)),
            back_materials=MaterialChoices(("Ag",)),
            back_thickness_um=ParameterRange(0.30, 0.30),
            thickness_jitter=ParameterRange(0.90, 0.90),
        )
        refractive_indices = {
            "Ge": lambda wavelength_um: 4.0,
            "ZnSe": lambda wavelength_um: 2.5,
        }

        # when
        params = sample_tamm_params(
            rng=np.random.default_rng(32),
            bounds=bounds,
            refractive_indices_by_alias=refractive_indices,
        )

        # then
        np.testing.assert_allclose(
            [params[f"layer_{index}_um"] for index in range(8)],
            [0.225, 0.36, 0.225, 0.36, 0.225, 0.36, 0.225, 0.27],
            atol=1e-15,
            rtol=0.0,
        )

    def test_sampling_rejects_any_finite_layer_outside_trainer_bounds(self) -> None:
        # given
        invalid_cases = (
            (
                build_fixed_bounds(IntegerChoices((3,))),
                {"Ge": lambda wavelength_um: 1000.0, "ZnSe": lambda wavelength_um: 2.0},
            ),
            (
                build_fixed_bounds(IntegerChoices((3,))),
                {"Ge": lambda wavelength_um: 4.0, "ZnSe": lambda wavelength_um: 1.0},
            ),
            (
                TammParameterBounds(
                    center_wavelength_um=ParameterRange(4.0, 4.0),
                    pair_counts=IntegerChoices((3,)),
                    high_index_materials=MaterialChoices(("Ge",)),
                    low_index_materials=MaterialChoices(("ZnSe",)),
                    back_materials=MaterialChoices(("Ag",)),
                    back_thickness_um=ParameterRange(0.50, 0.50),
                    thickness_jitter=ParameterRange(1.10, 1.10),
                ),
                {"Ge": lambda wavelength_um: 4.0, "ZnSe": lambda wavelength_um: 4.0},
            ),
        )

        # when / then
        for bounds, refractive_indices in invalid_cases:
            with self.subTest(bounds=bounds, refractive_indices=refractive_indices):
                with self.assertRaisesRegex(
                    ValueError,
                    "finite-layer thickness must stay within",
                ):
                    sample_tamm_params(
                        rng=np.random.default_rng(33),
                        bounds=bounds,
                        refractive_indices_by_alias=refractive_indices,
                    )

    def test_sampling_accepts_exact_trainer_thickness_boundaries(self) -> None:
        # given
        boundary_cases = ((0.01, 100.0), (0.50, 2.0))

        # when / then
        for boundary_um, refractive_index in boundary_cases:
            with self.subTest(boundary_um=boundary_um):
                bounds = TammParameterBounds(
                    center_wavelength_um=ParameterRange(4.0, 4.0),
                    pair_counts=IntegerChoices((3,)),
                    high_index_materials=MaterialChoices(("Ge",)),
                    low_index_materials=MaterialChoices(("ZnSe",)),
                    back_materials=MaterialChoices(("Ag",)),
                    back_thickness_um=ParameterRange(boundary_um, boundary_um),
                    thickness_jitter=ParameterRange(1.0, 1.0),
                )
                params = sample_tamm_params(
                    rng=np.random.default_rng(34),
                    bounds=bounds,
                    refractive_indices_by_alias={
                        "Ge": lambda wavelength_um, value=refractive_index: value,
                        "ZnSe": lambda wavelength_um, value=refractive_index: value,
                    },
                )
                self.assertEqual(
                    [params[f"layer_{index}_um"] for index in range(8)],
                    [boundary_um] * 8,
                )

    def test_structure_rejects_pair_count_outside_configured_choices(self) -> None:
        # given
        bounds = build_fixed_bounds(IntegerChoices((3, 4, 5, 6)))
        params = {
            "template_id": 2,
            "pair_count": 2,
            "high_material_index": 0,
            "low_material_index": 0,
            "back_material_index": 0,
        }

        # when / then
        with self.assertRaisesRegex(
            ValueError,
            "pair_count must be one of the configured choices. Received 2.",
        ):
            build_tamm_structure(params=params, bounds=bounds)


if __name__ == "__main__":
    unittest.main()

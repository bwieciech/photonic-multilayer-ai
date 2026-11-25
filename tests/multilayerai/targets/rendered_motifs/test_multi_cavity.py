import unittest
from typing import Callable, Dict, List

import numpy as np

from multilayerai.targets.parameter_bounds import ParameterRange
from multilayerai.targets.rendered_motifs.bounds import (
    IntegerChoices,
    MaterialChoices,
    MultiCavityParameterBounds,
)
from multilayerai.targets.rendered_motifs.multi_cavity import (
    build_multi_cavity_structure,
    calculate_phase_matched_mim_cavity_thickness_um,
    sample_multi_cavity_params,
)


def build_fixed_bounds(cavity_counts: IntegerChoices) -> MultiCavityParameterBounds:
    return MultiCavityParameterBounds(
        center_wavelength_um=ParameterRange(8.0, 8.0),
        cavity_counts=cavity_counts,
        metal_materials=MaterialChoices(("Ag",)),
        spacer_materials=MaterialChoices(("Ge",)),
        back_materials=MaterialChoices(("Al",)),
        metal_thickness_um=ParameterRange(0.04, 0.04),
        back_thickness_um=ParameterRange(0.30, 0.30),
        detuning_fraction=ParameterRange(0.10, 0.10),
        spacer_jitter=ParameterRange(1.0, 1.0),
    )


def build_constant_refractive_indices() -> Dict[str, Callable[[float], complex]]:
    return {
        "Ge": lambda wavelength_um: 4.0,
        "Ag": lambda wavelength_um: 40.0j,
        "Al": lambda wavelength_um: 40.0j,
    }


class TestMultiCavityTemplate(unittest.TestCase):
    def test_one_cavity_uses_the_undisturbed_center(self) -> None:
        # given
        bounds = build_fixed_bounds(IntegerChoices((1,)))

        # when
        params = sample_multi_cavity_params(
            rng=np.random.default_rng(22),
            bounds=bounds,
            refractive_indices_by_alias=build_constant_refractive_indices(),
        )
        structure = build_multi_cavity_structure(params=params, bounds=bounds)

        # then
        self.assertAlmostEqual(float(params["layer_1_um"]), 0.936548965138893)
        self.assertEqual(
            structure.aliases,
            ("Air", "Ag", "Ge", "Al", "Air"),
        )
        np.testing.assert_allclose(
            structure.thicknesses_um,
            (np.inf, 0.04, 0.936548965138893, 0.3, np.inf),
            rtol=1e-12,
        )

    def test_three_cavities_are_mutually_detuned_and_reconstructable(self) -> None:
        # given
        bounds = build_fixed_bounds(IntegerChoices((3,)))

        # when
        params = sample_multi_cavity_params(
            rng=np.random.default_rng(23),
            bounds=bounds,
            refractive_indices_by_alias=build_constant_refractive_indices(),
        )
        structure = build_multi_cavity_structure(params=params, bounds=bounds)

        # then
        self.assertEqual(params["cavity_count"], 3)
        np.testing.assert_allclose(
            [params["layer_1_um"], params["layer_3_um"], params["layer_5_um"]],
            [0.8428940686250037, 0.936548965138893, 1.0302038616527824],
            atol=1e-15,
            rtol=0.0,
        )
        self.assertEqual(
            structure.aliases,
            ("Air", "Ag", "Ge", "Ag", "Ge", "Ag", "Ge", "Al", "Air"),
        )
        self.assertEqual(len(structure.thicknesses_um), 9)

    def test_long_wavelength_detuning_uses_in_domain_index_for_target_spacers(
        self,
    ) -> None:
        # given
        bounds = MultiCavityParameterBounds(
            center_wavelength_um=ParameterRange(13.0, 13.0),
            cavity_counts=IntegerChoices((3,)),
            metal_materials=MaterialChoices(("Ag",)),
            spacer_materials=MaterialChoices(("Ge",)),
            back_materials=MaterialChoices(("Al",)),
            metal_thickness_um=ParameterRange(0.04, 0.04),
            back_thickness_um=ParameterRange(0.30, 0.30),
            detuning_fraction=ParameterRange(0.15, 0.15),
            spacer_jitter=ParameterRange(1.0, 1.0),
        )
        lookup_wavelengths_um: List[float] = []

        def tracked_spacer_index(wavelength_um: float) -> complex:
            lookup_wavelengths_um.append(wavelength_um)
            return 4.0

        def tracked_metal_index(wavelength_um: float) -> complex:
            lookup_wavelengths_um.append(wavelength_um)
            return 40.0j

        # when
        params = sample_multi_cavity_params(
            rng=np.random.default_rng(24),
            bounds=bounds,
            refractive_indices_by_alias={
                "Ge": tracked_spacer_index,
                "Ag": tracked_metal_index,
                "Al": tracked_metal_index,
            },
        )

        # then
        np.testing.assert_allclose(
            [params["layer_1_um"], params["layer_3_um"], params["layer_5_um"]],
            [1.293608258098096, 1.5218920683507011, 1.7501758786033061],
            atol=1e-15,
            rtol=0.0,
        )
        self.assertEqual(lookup_wavelengths_um, [13.0] * 9)
        self.assertGreater(float(params["layer_5_um"]), 0.5)

    def test_detuned_cavities_use_terminal_back_phase_and_multiply_jitter(
        self,
    ) -> None:
        # given
        bounds = MultiCavityParameterBounds(
            center_wavelength_um=ParameterRange(8.0, 8.0),
            cavity_counts=IntegerChoices((3,)),
            metal_materials=MaterialChoices(("Ag",)),
            spacer_materials=MaterialChoices(("Ge",)),
            back_materials=MaterialChoices(("Al",)),
            metal_thickness_um=ParameterRange(0.04, 0.04),
            back_thickness_um=ParameterRange(0.30, 0.30),
            detuning_fraction=ParameterRange(0.10, 0.10),
            spacer_jitter=ParameterRange(0.90, 0.90),
        )
        refractive_index_calls: List[str] = []

        def spacer_index(wavelength_um: float) -> complex:
            refractive_index_calls.append("spacer")
            return 4.0

        def metal_index(wavelength_um: float) -> complex:
            refractive_index_calls.append("metal")
            return 20.0j

        def back_index(wavelength_um: float) -> complex:
            refractive_index_calls.append("back")
            return 40.0j

        expected_spacer_thicknesses_um = [
            calculate_phase_matched_mim_cavity_thickness_um(
                resonance_wavelength_um=resonance_wavelength_um,
                refractive_index_wavelength_um=8.0,
                spacer_refractive_index_function=lambda wavelength_um: 4.0,
                left_metal_refractive_index_function=lambda wavelength_um: 20.0j,
                right_metal_refractive_index_function=(
                    (lambda wavelength_um: 20.0j)
                    if cavity_index < 2
                    else (lambda wavelength_um: 40.0j)
                ),
            )
            * 0.90
            for cavity_index, resonance_wavelength_um in enumerate((7.2, 8.0, 8.8))
        ]

        # when
        params = sample_multi_cavity_params(
            rng=np.random.default_rng(25),
            bounds=bounds,
            refractive_indices_by_alias={
                "Ge": spacer_index,
                "Ag": metal_index,
                "Al": back_index,
            },
        )

        # then
        self.assertEqual(
            refractive_index_calls,
            [
                "spacer",
                "metal",
                "metal",
                "spacer",
                "metal",
                "metal",
                "spacer",
                "metal",
                "back",
            ],
        )
        np.testing.assert_allclose(
            [params["layer_1_um"], params["layer_3_um"], params["layer_5_um"]],
            expected_spacer_thicknesses_um,
            atol=1e-15,
            rtol=0.0,
        )

    def test_phase_matching_rejects_invalid_spacer_or_metal_indices(self) -> None:
        # given
        valid_spacer = lambda wavelength_um: 4.0
        valid_metal = lambda wavelength_um: 40.0j
        invalid_cases = (
            (
                lambda wavelength_um: np.nan,
                valid_metal,
                "spacer must have a finite",
            ),
            (
                lambda wavelength_um: -1.0,
                valid_metal,
                "spacer must have a positive real",
            ),
            (
                lambda wavelength_um: 0.0,
                valid_metal,
                "spacer must have a positive real",
            ),
            (
                valid_spacer,
                lambda wavelength_um: complex(1.0, np.nan),
                "left metal must have a finite",
            ),
        )

        # when / then
        for spacer_index, metal_index, error_pattern in invalid_cases:
            with self.subTest(error_pattern=error_pattern):
                with self.assertRaisesRegex(ValueError, error_pattern):
                    calculate_phase_matched_mim_cavity_thickness_um(
                        resonance_wavelength_um=8.0,
                        refractive_index_wavelength_um=8.0,
                        spacer_refractive_index_function=spacer_index,
                        left_metal_refractive_index_function=metal_index,
                        right_metal_refractive_index_function=valid_metal,
                    )

        with self.assertRaisesRegex(ValueError, "right metal must have a finite"):
            calculate_phase_matched_mim_cavity_thickness_um(
                resonance_wavelength_um=8.0,
                refractive_index_wavelength_um=8.0,
                spacer_refractive_index_function=valid_spacer,
                left_metal_refractive_index_function=valid_metal,
                right_metal_refractive_index_function=(
                    lambda wavelength_um: complex(1.0, np.nan)
                ),
            )

    def test_phase_matching_accepts_unit_positive_spacer_index(self) -> None:
        # given
        spacer_index = lambda wavelength_um: 1.0
        metal_index = lambda wavelength_um: 40.0j

        # when
        thickness_um = calculate_phase_matched_mim_cavity_thickness_um(
            resonance_wavelength_um=8.0,
            refractive_index_wavelength_um=8.0,
            spacer_refractive_index_function=spacer_index,
            left_metal_refractive_index_function=metal_index,
            right_metal_refractive_index_function=metal_index,
        )

        # then
        self.assertGreater(thickness_um, 0.0)

    def test_structure_rejects_cavity_count_outside_configured_choices(self) -> None:
        # given
        bounds = build_fixed_bounds(IntegerChoices((1, 2, 3)))
        params = {
            "template_id": 1,
            "cavity_count": 4,
            "metal_material_index": 0,
            "spacer_material_index": 0,
            "back_material_index": 0,
        }

        # when / then
        with self.assertRaisesRegex(
            ValueError,
            "cavity_count must be one of the configured choices. Received 4.",
        ):
            build_multi_cavity_structure(params=params, bounds=bounds)


if __name__ == "__main__":
    unittest.main()

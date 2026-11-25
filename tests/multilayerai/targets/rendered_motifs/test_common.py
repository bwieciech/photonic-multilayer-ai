import unittest
from typing import List

import numpy as np

from multilayerai.targets.parameter_bounds import ParameterRange
from multilayerai.targets.rendered_motifs.common import (
    MAXIMUM_FINITE_THICKNESS_UM,
    MINIMUM_FINITE_THICKNESS_UM,
    RenderedMotifTemplate,
    add_layer_thickness_params,
    build_air_boundary_structure,
    calculate_quarter_wave_thickness_um,
    get_layer_thicknesses_um,
    get_material_alias,
    get_param_as_float,
    get_param_as_int,
    require_template,
    sample_choice_index,
    sample_integer_choice,
    sample_jittered_quarter_wave_thickness_um,
    sample_uniform,
)


class ScriptedRng:
    def __init__(
        self,
        random_values: List[float],
        uniform_values: List[float],
    ) -> None:
        self.random_values = iter(random_values)
        self.uniform_values = iter(uniform_values)

    def random(self) -> float:
        return float(next(self.random_values))

    def uniform(self, low: float, high: float) -> float:
        value = float(next(self.uniform_values))
        if value < low or value > high:
            raise AssertionError(f"Scripted value {value} is outside [{low}, {high}].")
        return value


class TestRenderedMotifCommon(unittest.TestCase):
    def test_choice_helpers_select_boundaries_and_reject_empty_choices(self) -> None:
        # given
        rng = ScriptedRng(random_values=[0.0, 1.0, 0.5], uniform_values=[])

        # when
        first_index = sample_choice_index(rng, 3)  # type: ignore[arg-type]
        last_index = sample_choice_index(rng, 3)  # type: ignore[arg-type]
        integer_choice = sample_integer_choice(
            rng, (10, 20, 30)  # type: ignore[arg-type]
        )

        # then
        self.assertEqual(first_index, 0)
        self.assertEqual(last_index, 2)
        self.assertEqual(integer_choice, 20)
        with self.assertRaisesRegex(
            ValueError,
            "Cannot sample from an empty choice collection.",
        ):
            sample_choice_index(rng, 0)  # type: ignore[arg-type]

    def test_uniform_and_quarter_wave_helpers_return_expected_values(self) -> None:
        # given
        rng = ScriptedRng(random_values=[], uniform_values=[0.75])
        parameter_range = ParameterRange(0.5, 1.0)

        # when
        sampled_value = sample_uniform(rng, parameter_range)  # type: ignore[arg-type]
        quarter_wave_um = calculate_quarter_wave_thickness_um(
            center_wavelength_um=8.0,
            refractive_index_function=lambda wavelength_um: 4.0 + 0.2j,
        )

        # then
        self.assertEqual(sampled_value, 0.75)
        self.assertEqual(quarter_wave_um, 0.5)

    def test_quarter_wave_helper_rejects_nonphysical_real_index(self) -> None:
        # given
        invalid_indices = (0.0 + 1.0j, -2.0 + 1.0j, np.nan + 1.0j)

        # when / then
        for invalid_index in invalid_indices:
            with self.subTest(invalid_index=invalid_index):
                with self.assertRaisesRegex(
                    ValueError,
                    "Quarter-wave material must have a finite positive real",
                ):
                    calculate_quarter_wave_thickness_um(
                        center_wavelength_um=8.0,
                        refractive_index_function=(
                            lambda wavelength_um, value=invalid_index: value
                        ),
                    )

    def test_jittered_quarter_wave_helper_can_preserve_or_clip_spacers(self) -> None:
        # given
        unbounded_rng = ScriptedRng(random_values=[], uniform_values=[1.1])
        bounded_high_rng = ScriptedRng(random_values=[], uniform_values=[1.1])
        bounded_low_rng = ScriptedRng(random_values=[], uniform_values=[0.9])

        # when
        unbounded_um = sample_jittered_quarter_wave_thickness_um(
            rng=unbounded_rng,  # type: ignore[arg-type]
            center_wavelength_um=12.0,
            refractive_index_function=lambda wavelength_um: 2.0,
            jitter_range=ParameterRange(0.9, 1.1),
            enforce_trainer_bounds=False,
        )
        bounded_high_um = sample_jittered_quarter_wave_thickness_um(
            rng=bounded_high_rng,  # type: ignore[arg-type]
            center_wavelength_um=12.0,
            refractive_index_function=lambda wavelength_um: 2.0,
            jitter_range=ParameterRange(0.9, 1.1),
            enforce_trainer_bounds=True,
        )
        bounded_low_um = sample_jittered_quarter_wave_thickness_um(
            rng=bounded_low_rng,  # type: ignore[arg-type]
            center_wavelength_um=0.01,
            refractive_index_function=lambda wavelength_um: 4.0,
            jitter_range=ParameterRange(0.9, 1.1),
            enforce_trainer_bounds=True,
        )

        # then
        self.assertAlmostEqual(unbounded_um, 1.65)
        self.assertEqual(bounded_high_um, MAXIMUM_FINITE_THICKNESS_UM)
        self.assertEqual(bounded_low_um, MINIMUM_FINITE_THICKNESS_UM)

    def test_parameter_readers_validate_presence_finiteness_and_integer_values(
        self,
    ) -> None:
        # given
        params = {"finite": 1.25, "integer": 2, "fractional": 2.5, "nan": np.nan}

        # when / then
        self.assertEqual(get_param_as_float(params, "finite"), 1.25)
        self.assertEqual(get_param_as_int(params, "integer"), 2)
        with self.assertRaisesRegex(
            ValueError,
            "Missing rendered motif parameter: missing.",
        ):
            get_param_as_float(params, "missing")
        with self.assertRaisesRegex(
            ValueError,
            "Rendered motif parameter nan must be finite.",
        ):
            get_param_as_float(params, "nan")
        with self.assertRaisesRegex(
            ValueError,
            "Rendered motif parameter fractional must be an integer",
        ):
            get_param_as_int(params, "fractional")

    def test_material_and_thickness_readers_validate_metadata(self) -> None:
        # given
        params = {
            "material": 1,
            "negative_material": -1,
            "large_material": 2,
            "layer_0_um": 0.1,
            "layer_1_um": 0.2,
        }

        # when
        material = get_material_alias(params, "material", ("Ag", "TiN"))
        thicknesses_um = get_layer_thicknesses_um(params=params, num_layers=2)

        # then
        self.assertEqual(material, "TiN")
        self.assertEqual(thicknesses_um, [0.1, 0.2])
        for key in ("negative_material", "large_material"):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, "is out of range"):
                    get_material_alias(params, key, ("Ag", "TiN"))
        params["layer_1_um"] = 0.0
        with self.assertRaisesRegex(
            ValueError,
            "finite-layer thicknesses must be positive",
        ):
            get_layer_thicknesses_um(params=params, num_layers=2)

    def test_structure_and_metadata_helpers_round_trip_layers(self) -> None:
        # given
        base_params = {"template_id": 0, "center": 8.0}

        # when
        params = add_layer_thickness_params(base_params, (0.01, 0.5, 0.2))
        structure = build_air_boundary_structure(
            finite_aliases=("TiN", "Ge", "Ag"),
            finite_thicknesses_um=get_layer_thicknesses_um(params, 3),
        )
        require_template(params, RenderedMotifTemplate.SALISBURY)

        # then
        self.assertEqual(base_params, {"template_id": 0, "center": 8.0})
        self.assertEqual(
            structure.aliases,
            ("Air", "TiN", "Ge", "Ag", "Air"),
        )
        self.assertEqual(structure.thicknesses_um[1:4], (0.01, 0.5, 0.2))
        self.assertTrue(np.isinf(structure.thicknesses_um[0]))
        self.assertTrue(np.isinf(structure.thicknesses_um[-1]))
        with self.assertRaisesRegex(ValueError, "Expected template_id=1"):
            require_template(params, RenderedMotifTemplate.MULTI_CAVITY)
        with self.assertRaisesRegex(ValueError, "matching lengths"):
            build_air_boundary_structure(
                finite_aliases=("Ag",),
                finite_thicknesses_um=(0.1, 0.2),
            )


if __name__ == "__main__":
    unittest.main()

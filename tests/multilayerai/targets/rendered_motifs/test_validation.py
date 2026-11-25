import unittest
from dataclasses import replace
from typing import Any, Tuple

import numpy as np

from multilayerai.targets.parameter_bounds import ParameterRange
from multilayerai.targets.rendered_motifs.bounds import (
    F7ParameterBounds,
    IntegerChoices,
    MaterialChoices,
)
from multilayerai.targets.rendered_motifs.validation import (
    required_f7_material_aliases,
    validate_f7_parameter_bounds,
)


class TestF7ParameterBoundsValidation(unittest.TestCase):
    def assert_invalid(self, bounds: Any, error_pattern: str) -> None:
        with self.assertRaisesRegex(ValueError, error_pattern):
            validate_f7_parameter_bounds(bounds)

    def test_default_and_supported_subset_bounds_are_valid(self) -> None:
        # given
        defaults = F7ParameterBounds()
        subset = replace(
            defaults,
            template_ids=IntegerChoices((0, 2)),
            salisbury=replace(
                defaults.salisbury,
                top_materials=MaterialChoices(("TiN",)),
                spacer_materials=MaterialChoices(("Ge",)),
                back_materials=MaterialChoices(("Ag",)),
            ),
            multi_cavity=replace(
                defaults.multi_cavity,
                cavity_counts=IntegerChoices((2, 3)),
                metal_materials=MaterialChoices(("Ag",)),
                spacer_materials=MaterialChoices(("ZnSe",)),
                back_materials=MaterialChoices(("Al",)),
            ),
            tamm=replace(
                defaults.tamm,
                pair_counts=IntegerChoices((4, 6)),
            ),
        )

        # when
        default_result = validate_f7_parameter_bounds(defaults)
        subset_result = validate_f7_parameter_bounds(subset)

        # then
        self.assertIsNone(default_result)
        self.assertIsNone(subset_result)

    def test_required_material_aliases_follow_each_enabled_template(self) -> None:
        # given
        defaults = F7ParameterBounds()
        cases = (
            (
                replace(defaults, template_ids=IntegerChoices((1,))),
                {"Air", "Ag", "Al", "Ge", "Si", "TiN", "ZnSe"},
            ),
            (
                replace(defaults, template_ids=IntegerChoices((2,))),
                {"Air", "Ag", "Ge", "ZnSe"},
            ),
        )

        # when & then
        for bounds, expected_aliases in cases:
            with self.subTest(template_ids=bounds.template_ids.choices):
                self.assertEqual(
                    required_f7_material_aliases(bounds),
                    expected_aliases,
                )

    def test_fixed_ranges_and_exact_tamm_trainer_boundaries_are_valid(self) -> None:
        # given
        defaults = F7ParameterBounds()
        bounds = replace(
            defaults,
            salisbury=replace(
                defaults.salisbury,
                center_wavelength_um=ParameterRange(8.0, 8.0),
            ),
            tamm=replace(
                defaults.tamm,
                back_thickness_um=ParameterRange(0.01, 0.50),
                thickness_jitter=ParameterRange(1.0, 1.0),
            ),
        )

        # when
        result = validate_f7_parameter_bounds(bounds)

        # then
        self.assertIsNone(result)

    def test_rejects_wrong_top_level_and_nested_bound_types(self) -> None:
        # given
        defaults = F7ParameterBounds()
        invalid_cases: Tuple[Tuple[Any, str], ...] = (
            (None, "parameter_bounds must use F7ParameterBounds"),
            (
                replace(defaults, template_ids=None),  # type: ignore[arg-type]
                "template_ids must use IntegerChoices",
            ),
            (
                replace(defaults, salisbury=None),  # type: ignore[arg-type]
                "salisbury bounds must use SalisburyParameterBounds",
            ),
            (
                replace(defaults, multi_cavity=None),  # type: ignore[arg-type]
                "multi_cavity bounds must use MultiCavityParameterBounds",
            ),
            (
                replace(defaults, tamm=None),  # type: ignore[arg-type]
                "tamm bounds must use TammParameterBounds",
            ),
        )

        # when / then
        for bounds, error_pattern in invalid_cases:
            with self.subTest(error_pattern=error_pattern):
                self.assert_invalid(bounds, error_pattern)

    def test_rejects_invalid_integer_choice_collections(self) -> None:
        # given
        defaults = F7ParameterBounds()
        invalid_choices = (
            (IntegerChoices(()), "must not be empty"),
            (IntegerChoices((True,)), "must contain integers"),
            (IntegerChoices((0, 0)), "must not contain duplicates"),
            (IntegerChoices((99,)), "contains unsupported choices"),
        )

        # when / then
        for choices, error_pattern in invalid_choices:
            with self.subTest(choices=choices):
                self.assert_invalid(
                    replace(defaults, template_ids=choices),
                    error_pattern,
                )

        self.assert_invalid(
            replace(
                defaults,
                multi_cavity=replace(
                    defaults.multi_cavity,
                    cavity_counts=IntegerChoices((0, 4)),
                ),
            ),
            "multi_cavity.cavity_counts contains unsupported choices",
        )
        self.assert_invalid(
            replace(
                defaults,
                tamm=replace(
                    defaults.tamm,
                    pair_counts=IntegerChoices((2, 7)),
                ),
            ),
            "tamm.pair_counts contains unsupported choices",
        )

    def test_rejects_invalid_material_choice_collections(self) -> None:
        # given
        defaults = F7ParameterBounds()
        malformed_choices = (
            (None, "must use MaterialChoices"),
            (MaterialChoices(()), "must not be empty"),
            (MaterialChoices((1,)), "must contain non-empty"),  # type: ignore[arg-type]
            (MaterialChoices(("",)), "must contain non-empty"),
            (MaterialChoices(("Ag", "Ag")), "must not contain duplicates"),
            (MaterialChoices(("Au",)), "contains unsupported material aliases"),
        )

        # when / then
        for choices, error_pattern in malformed_choices:
            with self.subTest(choices=choices):
                self.assert_invalid(
                    replace(
                        defaults,
                        salisbury=replace(
                            defaults.salisbury,
                            top_materials=choices,  # type: ignore[arg-type]
                        ),
                    ),
                    error_pattern,
                )

    def test_rejects_out_of_role_materials_for_every_template_slot(self) -> None:
        # given
        defaults = F7ParameterBounds()
        invalid_bounds = (
            replace(
                defaults,
                salisbury=replace(
                    defaults.salisbury,
                    spacer_materials=MaterialChoices(("Au",)),
                ),
            ),
            replace(
                defaults,
                salisbury=replace(
                    defaults.salisbury,
                    back_materials=MaterialChoices(("TiN",)),
                ),
            ),
            replace(
                defaults,
                multi_cavity=replace(
                    defaults.multi_cavity,
                    metal_materials=MaterialChoices(("Au",)),
                ),
            ),
            replace(
                defaults,
                multi_cavity=replace(
                    defaults.multi_cavity,
                    spacer_materials=MaterialChoices(("Al",)),
                ),
            ),
            replace(
                defaults,
                multi_cavity=replace(
                    defaults.multi_cavity,
                    back_materials=MaterialChoices(("TiN",)),
                ),
            ),
            replace(
                defaults,
                tamm=replace(
                    defaults.tamm,
                    high_index_materials=MaterialChoices(("Si",)),
                ),
            ),
            replace(
                defaults,
                tamm=replace(
                    defaults.tamm,
                    low_index_materials=MaterialChoices(("SiO2",)),
                ),
            ),
            replace(
                defaults,
                tamm=replace(
                    defaults.tamm,
                    back_materials=MaterialChoices(("Al",)),
                ),
            ),
        )

        # when / then
        for bounds in invalid_bounds:
            with self.subTest(bounds=bounds):
                self.assert_invalid(bounds, "unsupported material aliases")

    def test_rejects_malformed_parameter_ranges(self) -> None:
        # given
        defaults = F7ParameterBounds()
        invalid_ranges: Tuple[Tuple[Any, str], ...] = (
            (None, "must use ParameterRange"),
            (ParameterRange(np.nan, 13.0), "bounds must be finite"),
            (ParameterRange(3.5, np.inf), "bounds must be finite"),
            (ParameterRange(8.0, 7.0), "minimum must not exceed"),
            (ParameterRange(3.4, 13.0), "must stay within"),
            (ParameterRange(3.5, 13.1), "must stay within"),
        )

        # when / then
        for parameter_range, error_pattern in invalid_ranges:
            with self.subTest(parameter_range=parameter_range):
                self.assert_invalid(
                    replace(
                        defaults,
                        salisbury=replace(
                            defaults.salisbury,
                            center_wavelength_um=parameter_range,  # type: ignore[arg-type]
                        ),
                    ),
                    error_pattern,
                )

    def test_rejects_each_out_of_envelope_physical_range(self) -> None:
        # given
        defaults = F7ParameterBounds()
        invalid_bounds = (
            replace(
                defaults,
                salisbury=replace(
                    defaults.salisbury, ag_top_thickness_um=ParameterRange(0.004, 0.020)
                ),
            ),
            replace(
                defaults,
                salisbury=replace(
                    defaults.salisbury, ag_top_thickness_um=ParameterRange(0.005, 0.021)
                ),
            ),
            replace(
                defaults,
                salisbury=replace(
                    defaults.salisbury,
                    tin_top_thickness_um=ParameterRange(0.010, 0.081),
                ),
            ),
            replace(
                defaults,
                salisbury=replace(
                    defaults.salisbury, back_thickness_um=ParameterRange(0.010, 0.501)
                ),
            ),
            replace(
                defaults,
                salisbury=replace(
                    defaults.salisbury, spacer_jitter=ParameterRange(0.89, 1.10)
                ),
            ),
            replace(
                defaults,
                multi_cavity=replace(
                    defaults.multi_cavity,
                    center_wavelength_um=ParameterRange(3.4, 13.0),
                ),
            ),
            replace(
                defaults,
                multi_cavity=replace(
                    defaults.multi_cavity,
                    center_wavelength_um=ParameterRange(3.5, 13.1),
                ),
            ),
            replace(
                defaults,
                multi_cavity=replace(
                    defaults.multi_cavity,
                    metal_thickness_um=ParameterRange(0.009, 0.080),
                ),
            ),
            replace(
                defaults,
                multi_cavity=replace(
                    defaults.multi_cavity,
                    metal_thickness_um=ParameterRange(0.010, 0.501),
                ),
            ),
            replace(
                defaults,
                multi_cavity=replace(
                    defaults.multi_cavity, back_thickness_um=ParameterRange(0.10, 0.501)
                ),
            ),
            replace(
                defaults,
                multi_cavity=replace(
                    defaults.multi_cavity, spacer_jitter=ParameterRange(0.90, 1.11)
                ),
            ),
            replace(
                defaults,
                tamm=replace(
                    defaults.tamm, center_wavelength_um=ParameterRange(3.5, 4.3)
                ),
            ),
            replace(
                defaults,
                tamm=replace(
                    defaults.tamm, thickness_jitter=ParameterRange(0.89, 1.10)
                ),
            ),
            replace(
                defaults,
                tamm=replace(
                    defaults.tamm,
                    back_thickness_um=ParameterRange(0.10, 0.501),
                    thickness_jitter=ParameterRange(0.90, 0.90),
                ),
            ),
        )

        # when / then
        for bounds in invalid_bounds:
            with self.subTest(bounds=bounds):
                self.assert_invalid(bounds, "must stay within")

    def test_rejects_nonpositive_or_unit_multi_cavity_detuning(self) -> None:
        # given
        defaults = F7ParameterBounds()
        invalid_detuning_ranges = (
            ParameterRange(0.0, 0.15),
            ParameterRange(0.05, 1.0),
        )

        # when / then
        for detuning_range in invalid_detuning_ranges:
            with self.subTest(detuning_range=detuning_range):
                self.assert_invalid(
                    replace(
                        defaults,
                        multi_cavity=replace(
                            defaults.multi_cavity,
                            detuning_fraction=detuning_range,
                        ),
                    ),
                    "detuning_fraction must stay within",
                )

    def test_rejects_tamm_back_ranges_whose_jitter_crosses_trainer_limits(self) -> None:
        # given
        defaults = F7ParameterBounds()
        invalid_back_ranges = (
            ParameterRange(0.010, 0.45),
            ParameterRange(0.10, 0.46),
        )

        # when / then
        for back_range in invalid_back_ranges:
            with self.subTest(back_range=back_range):
                self.assert_invalid(
                    replace(
                        defaults,
                        tamm=replace(
                            defaults.tamm,
                            back_thickness_um=back_range,
                        ),
                    ),
                    "jittered back thickness must stay within",
                )


if __name__ == "__main__":
    unittest.main()

import unittest

from multilayerai.targets.parameter_bounds import ParameterRange, TargetParameterBounds
from multilayerai.targets.rendered_motifs import (
    IntegerChoices,
    MaterialChoices,
)


class TestRenderedMotifConfiguration(unittest.TestCase):
    def test_partial_nested_configuration_resolves_every_supported_field(self) -> None:
        # given
        raw_bounds = {
            "F7": {
                "template_id": {"choices": [2, 0]},
                "salisbury": {
                    "center": {"min": 4.0, "max": 12.0},
                    "top_materials": {"choices": ["TiN"]},
                    "spacer_materials": {"choices": ["Ge"]},
                    "back_materials": {"choices": ["Al"]},
                    "ag_top_thickness_um": {"min": 0.006, "max": 0.019},
                    "tin_top_thickness_um": {"min": 0.02, "max": 0.07},
                    "back_thickness_um": {"min": 0.2, "max": 0.4},
                    "spacer_jitter": {"min": 0.95, "max": 1.05},
                },
                "multi_cavity": {
                    "center": {"min": 5.0, "max": 11.0},
                    "cavity_count": {"choices": [3, 1]},
                    "metal_materials": {"choices": ["TiN"]},
                    "spacer_materials": {"choices": ["ZnSe", "Ge"]},
                    "back_materials": {"choices": ["Al"]},
                    "metal_thickness_um": {"min": 0.02, "max": 0.07},
                    "back_thickness_um": {"min": 0.2, "max": 0.4},
                    "detuning_fraction": {"min": 0.08, "max": 0.12},
                    "spacer_jitter": {"min": 0.95, "max": 1.05},
                },
                "tamm": {
                    "center": {"min": 3.7, "max": 4.1},
                    "pair_count": {"choices": [6, 4]},
                    "high_index_materials": {"choices": ["Ge"]},
                    "low_index_materials": {"choices": ["ZnSe"]},
                    "back_materials": {"choices": ["Ag"]},
                    "back_thickness_um": {"min": 0.2, "max": 0.4},
                    "thickness_jitter": {"min": 0.95, "max": 1.05},
                },
            }
        }

        # when
        bounds = TargetParameterBounds.from_dict(raw_bounds)
        payload = bounds.to_dict()["F7"]

        # then
        self.assertEqual(bounds.f7.template_ids, IntegerChoices((2, 0)))
        self.assertEqual(
            bounds.f7.salisbury.center_wavelength_um, ParameterRange(4.0, 12.0)
        )
        self.assertEqual(bounds.f7.salisbury.top_materials, MaterialChoices(("TiN",)))
        self.assertEqual(bounds.f7.salisbury.spacer_materials, MaterialChoices(("Ge",)))
        self.assertEqual(bounds.f7.salisbury.back_materials, MaterialChoices(("Al",)))
        self.assertEqual(bounds.f7.multi_cavity.cavity_counts, IntegerChoices((3, 1)))
        self.assertEqual(
            bounds.f7.multi_cavity.spacer_materials,
            MaterialChoices(("ZnSe", "Ge")),
        )
        self.assertEqual(bounds.f7.tamm.pair_counts, IntegerChoices((6, 4)))
        self.assertEqual(payload, raw_bounds["F7"])

    def test_empty_configuration_retains_complete_defaults(self) -> None:
        # given
        defaults = TargetParameterBounds()

        # when
        resolved = TargetParameterBounds.from_dict({})

        # then
        self.assertEqual(resolved.f7, defaults.f7)

    def test_choice_objects_without_values_retain_defaults(self) -> None:
        # given
        raw_bounds = {
            "F7": {
                "template_id": {},
                "salisbury": {"top_materials": {}},
                "multi_cavity": {"cavity_count": {}},
                "tamm": {"pair_count": {}},
            }
        }

        # when
        resolved = TargetParameterBounds.from_dict(raw_bounds)

        # then
        self.assertEqual(resolved.f7, TargetParameterBounds().f7)

    def test_partial_range_endpoints_retain_template_defaults(self) -> None:
        # given
        raw_bounds = {
            "F7": {
                "salisbury": {"center": {"min": 4.0}},
                "multi_cavity": {"metal_thickness_um": {"max": 0.07}},
                "tamm": {"back_thickness_um": {"min": 0.2}},
            }
        }

        # when
        resolved = TargetParameterBounds.from_dict(raw_bounds)

        # then
        self.assertEqual(
            resolved.f7.salisbury.center_wavelength_um,
            ParameterRange(4.0, 13.0),
        )
        self.assertEqual(
            resolved.f7.multi_cavity.metal_thickness_um,
            ParameterRange(0.010, 0.07),
        )
        self.assertEqual(
            resolved.f7.tamm.back_thickness_um,
            ParameterRange(0.2, 0.45),
        )

    def test_rejects_boolean_and_non_real_range_endpoints_with_value_error(
        self,
    ) -> None:
        # given
        invalid_cases = [
            (
                {"F7": {"salisbury": {"spacer_jitter": {"min": True}}}},
                "F7 salisbury.spacer_jitter bounds must be finite real numbers",
            ),
            (
                {"F7": {"multi_cavity": {"center": {"max": "12.0"}}}},
                "F7 multi_cavity.center_wavelength_um bounds must be finite real numbers",
            ),
        ]

        # when & then
        for raw_bounds, expected_message in invalid_cases:
            with self.subTest(raw_bounds=raw_bounds):
                with self.assertRaisesRegex(ValueError, expected_message):
                    TargetParameterBounds.from_dict(raw_bounds)

    def test_rejects_invalid_f7_and_section_containers(self) -> None:
        # given
        invalid_cases = [
            ({"F7": []}, "F7 must be a dictionary"),
            ({"F7": {"salisbury": []}}, "F7.salisbury must be a dictionary"),
            (
                {"F7": {"multi_cavity": []}},
                "F7.multi_cavity must be a dictionary",
            ),
            ({"F7": {"tamm": []}}, "F7.tamm must be a dictionary"),
        ]

        # when & then
        for raw_bounds, expected_message in invalid_cases:
            with self.subTest(raw_bounds=raw_bounds):
                with self.assertRaisesRegex(ValueError, expected_message):
                    TargetParameterBounds.from_dict(raw_bounds)

    def test_rejects_unknown_nested_keys(self) -> None:
        # given
        invalid_cases = [
            ({"F7": {"unknown": {}}}, "F7 has unknown parameter keys"),
            (
                {"F7": {"salisbury": {"unknown": {}}}},
                "F7.salisbury has unknown parameter keys",
            ),
            (
                {"F7": {"multi_cavity": {"unknown": {}}}},
                "F7.multi_cavity has unknown parameter keys",
            ),
            (
                {"F7": {"tamm": {"unknown": {}}}},
                "F7.tamm has unknown parameter keys",
            ),
        ]

        # when & then
        for raw_bounds, expected_message in invalid_cases:
            with self.subTest(raw_bounds=raw_bounds):
                with self.assertRaisesRegex(ValueError, expected_message):
                    TargetParameterBounds.from_dict(raw_bounds)

    def test_rejects_invalid_nested_range_objects(self) -> None:
        # given
        invalid_cases = [
            (
                {"F7": {"salisbury": {"center": []}}},
                "F7.salisbury.center must be a dictionary",
            ),
            (
                {"F7": {"multi_cavity": {"center": {"low": 5.0}}}},
                "F7.multi_cavity.center has unknown parameter keys",
            ),
        ]

        # when & then
        for raw_bounds, expected_message in invalid_cases:
            with self.subTest(raw_bounds=raw_bounds):
                with self.assertRaisesRegex(ValueError, expected_message):
                    TargetParameterBounds.from_dict(raw_bounds)

    def test_rejects_invalid_nested_choice_objects(self) -> None:
        # given
        invalid_cases = [
            (
                {"F7": {"template_id": []}},
                "F7.template_id must be a dictionary",
            ),
            (
                {"F7": {"template_id": {"values": [0]}}},
                "F7.template_id has unknown parameter keys",
            ),
            (
                {"F7": {"template_id": {"choices": "0"}}},
                "F7.template_id.choices must be a list or tuple",
            ),
            (
                {"F7": {"salisbury": {"top_materials": []}}},
                "F7.salisbury.top_materials must be a dictionary",
            ),
            (
                {
                    "F7": {
                        "tamm": {
                            "high_index_materials": {"choices": ["Si"]},
                        }
                    }
                },
                "F7 tamm.high_index_materials contains unsupported material aliases",
            ),
            (
                {
                    "F7": {
                        "tamm": {
                            "low_index_materials": {"choices": ["Ge"]},
                        }
                    }
                },
                "F7 tamm.low_index_materials contains unsupported material aliases",
            ),
            (
                {
                    "F7": {
                        "tamm": {
                            "back_materials": {"choices": ["Al"]},
                        }
                    }
                },
                "F7 tamm.back_materials contains unsupported material aliases",
            ),
        ]

        # when & then
        for raw_bounds, expected_message in invalid_cases:
            with self.subTest(raw_bounds=raw_bounds):
                with self.assertRaisesRegex(ValueError, expected_message):
                    TargetParameterBounds.from_dict(raw_bounds)


if __name__ == "__main__":
    unittest.main()

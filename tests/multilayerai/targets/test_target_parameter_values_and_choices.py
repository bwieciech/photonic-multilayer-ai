import unittest
from dataclasses import replace
from typing import Any, Dict, List, Tuple

import numpy as np

from multilayerai.targets.parameter_bounds import (
    F2ParameterBounds,
    ParameterChoices,
    ParameterValue,
    TargetParameterBounds,
)


class TestTargetParameterValuesAndChoices(unittest.TestCase):
    def test_f2_value_and_choices_override_resolves_and_serializes(self) -> None:
        # given
        raw_bounds = {
            "F2": {
                "lambda1": {"value": np.float64(7.5)},
                "lambda2": {"choices": [9.0, np.float64(11.0), 13.0]},
            }
        }

        # when
        bounds = TargetParameterBounds.from_dict(raw_bounds)
        payload = bounds.to_dict()["F2"]

        # then
        self.assertEqual(bounds.f2.band_start_um, ParameterValue(7.5))
        self.assertEqual(
            bounds.f2.band_end_choices_um,
            ParameterChoices((9.0, np.float64(11.0), 13.0)),
        )
        self.assertEqual(payload["lambda1"], {"value": 7.5})
        self.assertEqual(payload["lambda2"], {"choices": [9.0, 11.0, 13.0]})
        self.assertTrue(type(payload["lambda1"]["value"]) is float)
        self.assertTrue(
            all(type(choice) is float for choice in payload["lambda2"]["choices"])
        )

    def test_empty_value_and_choices_objects_retain_leaf_defaults(self) -> None:
        # given
        raw_bounds = {"F2": {"lambda1": {}, "lambda2": {}}}

        # when
        bounds = TargetParameterBounds.from_dict(raw_bounds)

        # then
        self.assertEqual(bounds.f2.band_start_um, ParameterValue(8.0))
        self.assertEqual(
            bounds.f2.band_end_choices_um,
            ParameterChoices((13.0, 14.0)),
        )

    def test_rejects_invalid_value_and_choices_containers_or_keys(self) -> None:
        # given
        invalid_cases: List[Tuple[Dict[str, Any], str]] = [
            ({"F2": {"lambda1": []}}, "lambda1 must be a dictionary"),
            (
                {"F2": {"lambda1": {"minimum": 8.0}}},
                "lambda1 has unknown value keys",
            ),
            ({"F2": {"lambda2": []}}, "lambda2 must be a dictionary"),
            (
                {"F2": {"lambda2": {"values": [13.0]}}},
                "lambda2 has unknown choices keys",
            ),
            (
                {"F2": {"lambda2": {"choices": "13.0"}}},
                "lambda2.choices must be a list or tuple",
            ),
        ]

        # when & then
        for raw_bounds, expected_message in invalid_cases:
            with self.subTest(raw_bounds=raw_bounds):
                with self.assertRaisesRegex(ValueError, expected_message):
                    TargetParameterBounds.from_dict(raw_bounds)

    def test_rejects_non_finite_non_numeric_or_non_positive_value(self) -> None:
        # given
        invalid_cases = [
            (True, "finite real number"),
            ("8.0", "finite real number"),
            (np.nan, "finite real number"),
            (np.inf, "finite real number"),
            (0.0, "must be positive"),
            (-1.0, "must be positive"),
        ]

        # when & then
        for value, expected_message in invalid_cases:
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, expected_message):
                    TargetParameterBounds.from_dict(
                        {"F2": {"lambda1": {"value": value}}}
                    )

    def test_rejects_invalid_choice_entries_and_empty_choices(self) -> None:
        # given
        invalid_cases = [
            ([], "must not be empty"),
            ([True], "finite real number"),
            (["13.0"], "finite real number"),
            ([np.nan], "finite real number"),
            ([np.inf], "finite real number"),
            ([0.0], "must be positive"),
            ([-1.0], "must be positive"),
        ]

        # when & then
        for choices, expected_message in invalid_cases:
            with self.subTest(choices=choices):
                with self.assertRaisesRegex(ValueError, expected_message):
                    TargetParameterBounds.from_dict(
                        {"F2": {"lambda2": {"choices": choices}}}
                    )

    def test_rejects_band_end_choices_not_above_band_start(self) -> None:
        # given
        invalid_choices = ([7.0, 8.0], [8.1, 8.0])

        # when & then
        for choices in invalid_choices:
            with self.subTest(choices=choices):
                with self.assertRaisesRegex(
                    ValueError,
                    "lambda2 choices must be greater than .*lambda1.value",
                ):
                    TargetParameterBounds.from_dict(
                        {
                            "F2": {
                                "lambda1": {"value": 8.0},
                                "lambda2": {"choices": choices},
                            }
                        }
                    )

    def test_accepts_positive_subunit_value_and_choice(self) -> None:
        # given
        raw_bounds = {
            "F2": {
                "lambda1": {"value": 0.5},
                "lambda2": {"choices": [0.75]},
            }
        }

        # when
        bounds = TargetParameterBounds.from_dict(raw_bounds)

        # then
        self.assertEqual(bounds.f2.band_start_um, ParameterValue(0.5))
        self.assertEqual(
            bounds.f2.band_end_choices_um,
            ParameterChoices((0.75,)),
        )

    def test_validate_rejects_invalid_direct_value_and_choices_types(self) -> None:
        # given
        invalid_f2_bounds_and_messages = [
            (replace(F2ParameterBounds(), band_start_um=8.0), "ParameterValue"),
            (
                replace(F2ParameterBounds(), band_end_choices_um=(13.0, 14.0)),
                "ParameterChoices",
            ),
            (
                replace(
                    F2ParameterBounds(),
                    band_end_choices_um=ParameterChoices([13.0, 14.0]),
                ),
                "must be a tuple",
            ),
        ]

        # when & then
        for f2_bounds, expected_message in invalid_f2_bounds_and_messages:
            with self.subTest(f2_bounds=f2_bounds):
                with self.assertRaisesRegex(ValueError, expected_message):
                    replace(TargetParameterBounds(), f2=f2_bounds).validate()


if __name__ == "__main__":
    unittest.main()

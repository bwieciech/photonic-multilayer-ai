import os
import tempfile
import unittest
from contextlib import chdir
from dataclasses import replace
from typing import Any, Dict, Optional
from unittest.mock import patch

import numpy as np

from multilayerai.targets.generation_configuration import (
    DEFAULT_HARD_EDGE_FRACTION,
    DEFAULT_MAX_CHUNK_SIZE,
    SplitFamilyCounts,
    StandaloneDatasetMetadata,
    TargetDatasetGenerationConfig,
    TargetFamilyCounts,
)
from multilayerai.targets.parameter_bounds import (
    F0ParameterBounds,
    F1ParameterBounds,
    F2ParameterBounds,
    F3ParameterBounds,
    F4aParameterBounds,
    F4bParameterBounds,
    F5ParameterBounds,
    F6ParameterBounds,
    ParameterRange,
    TargetParameterBounds,
)
from tests.multilayerai.testutils.refractive_index_fixtures import (
    make_minimal_refractive_index_dir,
)


def make_raw_split_counts(retention: Any = None) -> Dict[str, Any]:
    return {
        "F0": 1,
        "F1": 2,
        "F2": 3,
        "F3": 4,
        "F4a": 5,
        "F4b": 6,
        "F5": 0,
        "F6": 0,
        "F7": 0,
        "retention": retention,
    }


def make_family_counts(
    train_retention: int = 0,
    validation_retention: int = 0,
    f0_rows: int = 0,
    f7_rows: int = 0,
) -> TargetFamilyCounts:
    train = SplitFamilyCounts(
        f0_rows=f0_rows,
        f1_rows=0,
        f2_rows=0,
        f3_rows=0,
        f4a_rows=0,
        f4b_rows=0,
        retention_rows=train_retention,
        f7_rows=f7_rows,
    )
    validation = replace(
        train,
        retention_rows=validation_retention,
    )
    return TargetFamilyCounts(train=train, validation=validation)


class TestTargetParameterBounds(unittest.TestCase):
    def test_defaults_match_existing_family_ranges(self) -> None:
        # given
        expected_bounds = {
            "edge_width_um": {"min": 0.05, "max": 0.30},
            "F0": {
                "ge_top_um": {"min": 0.15, "max": 0.80},
                "ag_ultrathin_um": {"min": 0.003, "max": 0.030},
                "ge_mid_um": {"min": 0.20, "max": 1.00},
                "ag_back_um": {"min": 0.015, "max": 0.150},
            },
            "F1": {
                "A_35": {"min": 0.05, "max": 0.95},
                "A_58": {"min": 0.05, "max": 0.95},
                "A_814": {"min": 0.05, "max": 0.95},
                "corner_snap_probability": 0.0,
            },
            "F2": {
                "lambda1": {"value": 8.0},
                "lambda2": {"choices": [13.0, 14.0]},
                "A_hi": {"min": 0.70, "max": 0.98},
                "A_lo": {"min": 0.01, "max": 0.25},
                "corner_snap_probability": 0.0,
            },
            "F3": {
                "lambda1": {"min": 3.2, "max": 11.5},
                "band_width": {"min": 1.0, "max": 5.0},
                "A_hi": {"min": 0.70, "max": 0.98},
                "A_lo": {"min": 0.01, "max": 0.25},
                "corner_snap_probability": 0.0,
            },
            "F4a": {
                "lambda1": {"min": 3.2, "max": 13.8},
                "band_width": {"min": 0.5, "max": 2.0},
                "A_base": {"min": 0.60, "max": 0.95},
                "A_notch": {"min": 0.01, "max": 0.25},
                "corner_snap_probability": 0.0,
            },
            "F4b": {
                "lambda1_a": {"min": 3.2, "max": 13.8},
                "lambda1_b": {"min": 3.2, "max": 13.8},
                "band_width_a": {"min": 0.5, "max": 2.0},
                "band_width_b": {"min": 0.5, "max": 2.0},
                "A_hi": {"min": 0.70, "max": 0.98},
                "A_lo": {"min": 0.01, "max": 0.25},
                "corner_snap_probability": 0.0,
            },
            "F5": {
                "lambda1": {"min": 3.2, "max": 13.8},
                "band_width": {"min": 1.0, "max": 6.0},
                "A_blk": {"min": 0.70, "max": 1.0},
                "T_hi": {"min": 0.60, "max": 1.0},
                "rho": {"min": 0.0, "max": 0.5},
                "symmetric_split": {"min": 0.25, "max": 0.5},
            },
            "F6": {
                "center": {"min": 3.5, "max": 13.5},
                "sigma": {"min": 0.10, "max": 0.60},
                "amplitude": {"min": 0.70, "max": 1.0},
                "baseline": {"min": 0.0, "max": 0.10},
            },
            "F7": {
                "template_id": {"choices": [0, 1, 2]},
                "salisbury": {
                    "center": {"min": 3.5, "max": 13.0},
                    "top_materials": {"choices": ["Ag", "TiN"]},
                    "spacer_materials": {"choices": ["Si", "Ge"]},
                    "back_materials": {"choices": ["Ag", "Al"]},
                    "ag_top_thickness_um": {"min": 0.005, "max": 0.020},
                    "tin_top_thickness_um": {"min": 0.010, "max": 0.080},
                    "back_thickness_um": {"min": 0.10, "max": 0.50},
                    "spacer_jitter": {"min": 0.90, "max": 1.10},
                },
                "multi_cavity": {
                    "center": {"min": 3.5, "max": 13.0},
                    "cavity_count": {"choices": [1, 2, 3]},
                    "metal_materials": {"choices": ["Ag", "TiN"]},
                    "spacer_materials": {"choices": ["Si", "Ge", "ZnSe"]},
                    "back_materials": {"choices": ["Ag", "Al"]},
                    "metal_thickness_um": {"min": 0.010, "max": 0.080},
                    "back_thickness_um": {"min": 0.10, "max": 0.50},
                    "detuning_fraction": {"min": 0.05, "max": 0.15},
                    "spacer_jitter": {"min": 0.90, "max": 1.10},
                },
                "tamm": {
                    "center": {"min": 3.5, "max": 4.2},
                    "pair_count": {"choices": [3, 4, 5, 6]},
                    "high_index_materials": {"choices": ["Ge"]},
                    "low_index_materials": {"choices": ["ZnSe"]},
                    "back_materials": {"choices": ["Ag"]},
                    "back_thickness_um": {"min": 0.10, "max": 0.45},
                    "thickness_jitter": {"min": 0.90, "max": 1.10},
                },
            },
        }

        # when
        bounds = TargetParameterBounds.from_dict(None)
        payload = bounds.to_dict()
        bounds.validate()

        # then
        self.assertEqual(payload, expected_bounds)

    def test_family_container_errors_identify_the_exact_family(self) -> None:
        # given
        family_names = ["F0", "F1", "F2", "F3", "F4a", "F4b", "F5", "F6", "F7"]

        # when & then
        for family_name in family_names:
            with self.subTest(family_name=family_name):
                expected_message = (
                    rf"^family_parameter_bounds\.{family_name} must be a dictionary\.$"
                )
                with self.assertRaisesRegex(ValueError, expected_message):
                    TargetParameterBounds.from_dict({family_name: []})

    def test_parameter_container_error_identifies_the_exact_parameter(self) -> None:
        # given
        raw_bounds = {"F1": {"A_35": []}}

        # when & then
        with self.assertRaisesRegex(
            ValueError,
            r"^family_parameter_bounds\.F1\.A_35 must be a dictionary\.$",
        ):
            TargetParameterBounds.from_dict(raw_bounds)

    def test_partial_override_merges_family_parameter_and_leaf_defaults(self) -> None:
        # given
        raw_bounds = {
            "edge_width_um": {"max": np.float64(0.2)},
            "F0": {"ge_top_um": {"min": 0.2}},
            "F1": {"A_35": {"max": 0.3}},
            "F2": {"A_hi": {"min": 0.8}},
            "F3": {"band_width": {"max": 4.0}},
            "F4a": {"band_width": {"min": 3.0, "max": 6.0}},
            "F4b": {"band_width_b": {"min": 0.75}},
        }

        # when
        bounds = TargetParameterBounds.from_dict(raw_bounds)
        payload = bounds.to_dict()

        # then
        self.assertEqual(payload["edge_width_um"], {"min": 0.05, "max": 0.2})
        self.assertEqual(payload["F0"]["ge_top_um"], {"min": 0.2, "max": 0.8})
        self.assertEqual(payload["F1"]["A_35"], {"min": 0.05, "max": 0.3})
        self.assertEqual(payload["F2"]["A_hi"], {"min": 0.8, "max": 0.98})
        self.assertEqual(payload["F3"]["band_width"], {"min": 1.0, "max": 4.0})
        self.assertEqual(payload["F4a"]["band_width"], {"min": 3.0, "max": 6.0})
        self.assertEqual(payload["F4b"]["band_width_b"], {"min": 0.75, "max": 2.0})
        self.assertEqual(payload["F4a"]["A_base"], {"min": 0.6, "max": 0.95})

    def test_rejects_invalid_top_level_family_and_parameter_containers(self) -> None:
        # given
        invalid_cases = [
            ([], "must be a dictionary or null"),
            ({"F8": {}}, "unknown family names"),
            ({"F4a": []}, "F4a must be a dictionary"),
            ({"F4a": {"depth": {}}}, "unknown parameter keys"),
            ({"F4a": {"band_width": []}}, "band_width must be a dictionary"),
            (
                {"F4a": {"band_width": {"low": 0.5}}},
                "unknown bound keys",
            ),
        ]

        # when & then
        for raw_bounds, expected_message in invalid_cases:
            with self.subTest(raw_bounds=raw_bounds):
                with self.assertRaisesRegex(ValueError, expected_message):
                    TargetParameterBounds.from_dict(raw_bounds)

    def test_rejects_non_finite_non_numeric_and_reversed_bounds(self) -> None:
        # given
        invalid_cases = [
            ({"F1": {"A_35": {"min": True}}}, "min must be a finite"),
            ({"F1": {"A_35": {"min": "0.1"}}}, "min must be a finite"),
            ({"F1": {"A_35": {"min": np.nan}}}, "min must be a finite"),
            ({"F1": {"A_35": {"max": False}}}, "max must be a finite"),
            ({"F1": {"A_35": {"max": np.inf}}}, "max must be a finite"),
            (
                {"F1": {"A_35": {"min": 0.4, "max": 0.3}}},
                "min must not exceed max",
            ),
        ]

        # when & then
        for raw_bounds, expected_message in invalid_cases:
            with self.subTest(raw_bounds=raw_bounds):
                with self.assertRaisesRegex(ValueError, expected_message):
                    TargetParameterBounds.from_dict(raw_bounds)

    def test_non_finite_error_identifies_the_exact_parameter_bound(self) -> None:
        # given
        raw_bounds = {"F1": {"A_35": {"min": np.nan}}}

        # when & then
        with self.assertRaisesRegex(
            ValueError,
            r"^family_parameter_bounds\.F1\.A_35\.min must be a finite real number\.$",
        ):
            TargetParameterBounds.from_dict(raw_bounds)

    def test_rejects_non_positive_physical_width_and_wavelength_bounds(self) -> None:
        # given
        parameter_paths = [
            (None, "edge_width_um"),
            ("F0", "ge_top_um"),
            ("F0", "ag_ultrathin_um"),
            ("F0", "ge_mid_um"),
            ("F0", "ag_back_um"),
            ("F3", "lambda1"),
            ("F3", "band_width"),
            ("F4a", "lambda1"),
            ("F4a", "band_width"),
            ("F4b", "lambda1_a"),
            ("F4b", "lambda1_b"),
            ("F4b", "band_width_a"),
            ("F4b", "band_width_b"),
            ("F5", "lambda1"),
            ("F5", "band_width"),
            ("F6", "center"),
            ("F6", "sigma"),
        ]

        # when & then
        for family_name, parameter_name in parameter_paths:
            raw_bounds = (
                {parameter_name: {"min": 0.0}}
                if family_name is None
                else {family_name: {parameter_name: {"min": 0.0}}}
            )
            with self.subTest(family_name=family_name, parameter_name=parameter_name):
                with self.assertRaisesRegex(ValueError, "must be positive"):
                    TargetParameterBounds.from_dict(raw_bounds)

    def test_rejects_absorptivity_bounds_outside_physical_interval(self) -> None:
        # given
        parameter_paths = [
            ("F1", "A_35"),
            ("F1", "A_58"),
            ("F1", "A_814"),
            ("F2", "A_hi"),
            ("F2", "A_lo"),
            ("F3", "A_hi"),
            ("F3", "A_lo"),
            ("F4a", "A_base"),
            ("F4a", "A_notch"),
            ("F4b", "A_hi"),
            ("F4b", "A_lo"),
            ("F5", "A_blk"),
            ("F5", "T_hi"),
            ("F5", "rho"),
            ("F5", "symmetric_split"),
            ("F6", "amplitude"),
            ("F6", "baseline"),
        ]

        # when & then
        for family_name, parameter_name in parameter_paths:
            for invalid_range in ({"min": -0.01}, {"max": 1.01}):
                with self.subTest(
                    family_name=family_name,
                    parameter_name=parameter_name,
                    invalid_range=invalid_range,
                ):
                    with self.assertRaisesRegex(ValueError, r"within \[0, 1\]"):
                        TargetParameterBounds.from_dict(
                            {family_name: {parameter_name: invalid_range}}
                        )

    def test_accepts_absorptivity_bounds_at_physical_interval_endpoints(self) -> None:
        # given
        raw_bounds = {"F1": {"A_35": {"min": 0.0, "max": 1.0}}}

        # when
        bounds = TargetParameterBounds.from_dict(raw_bounds)

        # then
        self.assertEqual(bounds.to_dict()["F1"]["A_35"], {"min": 0.0, "max": 1.0})

    def test_rejects_single_band_widths_larger_than_placement_span(self) -> None:
        # given
        invalid_cases = [
            {"F3": {"lambda1": {"min": 10.0, "max": 11.0}}},
            {"F4a": {"lambda1": {"min": 12.0, "max": 13.0}}},
            {
                "F4b": {
                    "lambda1_a": {"min": 13.0, "max": 13.5},
                    "band_width_a": {"min": 1.1, "max": 1.1},
                }
            },
            {
                "F4b": {
                    "lambda1_b": {"min": 13.0, "max": 13.5},
                    "band_width_b": {"min": 1.1, "max": 1.1},
                }
            },
        ]

        # when & then
        for raw_bounds in invalid_cases:
            with self.subTest(raw_bounds=raw_bounds):
                with self.assertRaisesRegex(ValueError, "maximum band width"):
                    TargetParameterBounds.from_dict(raw_bounds)

    def test_accepts_single_band_width_equal_to_available_end_span(self) -> None:
        # given
        raw_bounds = {
            "F3": {
                "lambda1": {"min": 12.8, "max": 12.8},
                "band_width": {"min": 1.0, "max": 1.0},
            }
        }

        # when
        bounds = TargetParameterBounds.from_dict(raw_bounds)

        # then
        self.assertEqual(bounds.to_dict()["F3"]["band_width"], {"min": 1.0, "max": 1.0})

    def test_two_band_feasibility_requires_non_overlapping_a_before_b_order(
        self,
    ) -> None:
        # given
        only_a_before_b = {
            "F4b": {
                "lambda1_a": {"min": 1.0, "max": 2.0},
                "lambda1_b": {"min": 3.0, "max": 5.0},
                "band_width_a": {"min": 0.2, "max": 0.2},
                "band_width_b": {"min": 0.2, "max": 0.2},
            }
        }
        only_b_before_a = {
            "F4b": {
                "lambda1_a": {"min": 3.0, "max": 5.0},
                "lambda1_b": {"min": 1.0, "max": 2.0},
                "band_width_a": {"min": 0.2, "max": 0.2},
                "band_width_b": {"min": 0.2, "max": 0.2},
            }
        }
        no_valid_order = {
            "F4b": {
                "lambda1_a": {"min": 1.0, "max": 2.0},
                "lambda1_b": {"min": 1.0, "max": 2.0},
                "band_width_a": {"min": 1.1, "max": 1.1},
                "band_width_b": {"min": 1.1, "max": 1.1},
            }
        }

        # when
        a_before_b_bounds = TargetParameterBounds.from_dict(only_a_before_b)

        # then
        a_before_b_bounds.validate()
        with self.assertRaisesRegex(ValueError, "band A before non-overlapping"):
            TargetParameterBounds.from_dict(only_b_before_a)
        with self.assertRaisesRegex(ValueError, "band A before non-overlapping"):
            TargetParameterBounds.from_dict(no_valid_order)

    def test_two_band_feasibility_accepts_touching_non_overlapping_order(self) -> None:
        # given
        raw_bounds = {
            "F4b": {
                "lambda1_a": {"min": 1.0, "max": 1.5},
                "lambda1_b": {"min": 1.5, "max": 2.0},
                "band_width_a": {"min": 1.0, "max": 1.0},
                "band_width_b": {"min": 0.2, "max": 0.2},
            }
        }

        # when
        bounds = TargetParameterBounds.from_dict(raw_bounds)

        # then
        self.assertEqual(
            bounds.to_dict()["F4b"]["band_width_a"],
            {"min": 1.0, "max": 1.0},
        )

    def test_two_band_feasibility_accounts_for_band_b_end_cap(self) -> None:
        # given
        raw_bounds = {
            "F4b": {
                "lambda1_a": {"min": 12.0, "max": 12.5},
                "lambda1_b": {"min": 12.0, "max": 13.8},
                "band_width_a": {"min": 1.0, "max": 1.0},
                "band_width_b": {"min": 1.0, "max": 1.0},
            }
        }
        expected_message = (
            r"^family_parameter_bounds\.F4b must allow band A before non-overlapping "
            r"band B at the configured minimum widths\.$"
        )

        # when & then
        with self.assertRaisesRegex(ValueError, expected_message):
            TargetParameterBounds.from_dict(raw_bounds)

    def test_validate_rejects_wrong_directly_constructed_family_types(self) -> None:
        # given
        defaults = TargetParameterBounds()
        invalid_bounds = [
            replace(defaults, f0={}),
            replace(defaults, f1={}),
            replace(defaults, f2={}),
            replace(defaults, f3={}),
            replace(defaults, f4a={}),
            replace(defaults, f4b={}),
            replace(defaults, f5={}),
            replace(defaults, f6={}),
            replace(defaults, f7={}),
        ]

        # when & then
        for bounds in invalid_bounds:
            with self.subTest(bounds=bounds):
                with self.assertRaisesRegex(ValueError, "must use F"):
                    bounds.validate()

    def test_validate_rejects_wrong_directly_constructed_range_type(self) -> None:
        # given
        bounds = replace(TargetParameterBounds(), edge_width_um=(0.1, 0.2))

        # when & then
        with self.assertRaisesRegex(ValueError, "must use ParameterRange"):
            bounds.validate()

    def test_validate_range_type_error_identifies_family_parameter(self) -> None:
        # given
        invalid_f1_bounds = replace(F1ParameterBounds(), absorptivity_35=(0.1, 0.2))
        bounds = replace(TargetParameterBounds(), f1=invalid_f1_bounds)

        # when & then
        with self.assertRaisesRegex(
            ValueError,
            r"^family_parameter_bounds\.F1\.A_35 must use ParameterRange\.$",
        ):
            bounds.validate()

    def test_explicit_family_bound_types_validate(self) -> None:
        # given
        bounds = TargetParameterBounds(
            edge_width_um=ParameterRange(0.1, 0.2),
            f0=F0ParameterBounds(),
            f1=F1ParameterBounds(),
            f2=F2ParameterBounds(),
            f3=F3ParameterBounds(),
            f4a=F4aParameterBounds(),
            f4b=F4bParameterBounds(),
            f5=F5ParameterBounds(),
            f6=F6ParameterBounds(),
        )

        # when
        bounds.validate()

        # then
        self.assertEqual(bounds.edge_width_um.to_dict(), {"min": 0.1, "max": 0.2})


class TestSplitFamilyCounts(unittest.TestCase):
    def test_from_dict_preserves_new_family_counts_and_cross_family_total(self) -> None:
        # given
        raw_counts = make_raw_split_counts(retention=1)
        raw_counts.update({"F5": 7, "F6": 8, "F7": 9})

        # when
        counts = SplitFamilyCounts.from_dict("TRAIN", raw_counts)

        # then
        self.assertEqual(counts.f5_rows, 7)
        self.assertEqual(counts.f6_rows, 8)
        self.assertEqual(counts.f7_rows, 9)
        self.assertEqual(counts.total_rows, 46)
        self.assertEqual(counts.to_dict(), raw_counts)

    def test_from_dict_normalizes_null_retention_and_calculates_total(self) -> None:
        # given
        raw_counts = make_raw_split_counts(retention=None)

        # when
        counts = SplitFamilyCounts.from_dict("TRAIN", raw_counts)

        # then
        self.assertEqual(counts.retention_rows, 0)
        self.assertEqual(counts.total_rows, 21)
        self.assertEqual(
            counts.to_dict(),
            {
                "F0": 1,
                "F1": 2,
                "F2": 3,
                "F3": 4,
                "F4a": 5,
                "F4b": 6,
                "F5": 0,
                "F6": 0,
                "F7": 0,
                "retention": 0,
            },
        )

    def test_from_dict_accepts_numpy_integer_counts(self) -> None:
        # given
        raw_counts = {
            key: np.int64(value)
            for key, value in make_raw_split_counts(retention=7).items()
        }

        # when
        counts = SplitFamilyCounts.from_dict("TRAIN", raw_counts)

        # then
        self.assertEqual(counts.total_rows, 28)
        self.assertTrue(all(type(value) is int for value in counts.to_dict().values()))

    def test_from_dict_rejects_invalid_container_keys_and_values(self) -> None:
        # given
        invalid_cases = []
        invalid_cases.append(([], "must be a dictionary"))
        missing = make_raw_split_counts()
        del missing["F4b"]
        invalid_cases.append((missing, "missing keys"))
        unexpected = make_raw_split_counts()
        unexpected["extra"] = 1
        invalid_cases.append((unexpected, "unexpected keys"))
        for invalid_value in (True, 1.5, "1", None):
            invalid = make_raw_split_counts()
            invalid["F0"] = invalid_value
            invalid_cases.append((invalid, "must be an integer"))
        negative = make_raw_split_counts()
        negative["F2"] = -1
        invalid_cases.append((negative, "must be non-negative"))

        # when & then
        for raw_counts, expected_message in invalid_cases:
            with self.subTest(raw_counts=raw_counts):
                with self.assertRaisesRegex(ValueError, expected_message):
                    SplitFamilyCounts.from_dict("TRAIN", raw_counts)

    def test_validate_rejects_invalid_directly_constructed_counts(self) -> None:
        # given
        invalid_cases = [
            (
                SplitFamilyCounts(0, 0, 0, 0, 0, 0, -1),
                "must be non-negative",
            ),
            (
                SplitFamilyCounts(1.5, 0, 0, 0, 0, 0, 0),
                "must be an integer",
            ),
            (
                SplitFamilyCounts(0, True, 0, 0, 0, 0, 0),
                "must be an integer",
            ),
            (
                SplitFamilyCounts(0, 0, 0, 0, 0, 0, 0, f5_rows=True),
                "must be an integer",
            ),
            (
                SplitFamilyCounts(0, 0, 0, 0, 0, 0, 0, f7_rows=-1),
                "must be non-negative",
            ),
        ]

        # when & then
        for counts, expected_message in invalid_cases:
            with self.subTest(counts=counts):
                with self.assertRaisesRegex(ValueError, expected_message):
                    counts.validate()


class TestTargetFamilyCounts(unittest.TestCase):
    def test_from_dict_builds_both_splits_and_calculates_cross_split_totals(
        self,
    ) -> None:
        # given
        raw_counts = {
            "TRAIN": make_raw_split_counts(retention=7),
            "VALIDATION": make_raw_split_counts(retention=None),
        }
        raw_counts["TRAIN"]["F7"] = 2
        raw_counts["VALIDATION"]["F7"] = 3

        # when
        counts = TargetFamilyCounts.from_dict(raw_counts)

        # then
        self.assertEqual(counts.total_retention_rows, 7)
        self.assertEqual(counts.total_f0_rows, 2)
        self.assertEqual(counts.total_f7_rows, 5)
        self.assertEqual(counts.train.total_rows, 30)
        self.assertEqual(counts.validation.total_rows, 24)
        self.assertEqual(counts.to_dict()["VALIDATION"]["retention"], 0)
        counts.validate()

    def test_test_counts_roundtrip_and_supply_cross_split_totals(self) -> None:
        # given
        legacy = {
            "TRAIN": make_raw_split_counts(retention=7),
            "VALIDATION": make_raw_split_counts(retention=0),
        }
        new_counts = {**legacy, "TEST": make_raw_split_counts(retention=4)}
        new_counts["TEST"]["F7"] = 3

        # when
        old = TargetFamilyCounts.from_dict(legacy)
        new = TargetFamilyCounts.from_dict(new_counts)

        # then
        self.assertEqual(old.test.total_rows, 0)
        self.assertEqual(new.to_dict()["TEST"], new_counts["TEST"])
        self.assertEqual(new.total_retention_rows, old.total_retention_rows + 4)
        self.assertEqual(
            new.total_f0_rows, old.total_f0_rows + new_counts["TEST"]["F0"]
        )
        self.assertEqual(new.total_f7_rows, old.total_f7_rows + 3)

    def test_each_split_validates_its_own_counts_when_constructed_directly(
        self,
    ) -> None:
        # given
        counts = make_family_counts()
        invalid = replace(counts.test, retention_rows=-1)
        # when / then
        for name in ("train", "validation", "test"):
            with (
                self.subTest(split=name),
                self.assertRaisesRegex(ValueError, "retention.*non-negative"),
            ):
                replace(counts, **{name: invalid}).validate()

    def test_from_dict_rejects_invalid_split_container_and_keys(self) -> None:
        # given
        valid_split = make_raw_split_counts()
        invalid_cases = [
            ([], "must be a dictionary"),
            ({"TRAIN": valid_split}, "missing split keys"),
            (
                {
                    "TRAIN": valid_split,
                    "VALIDATION": valid_split,
                    "HOLDOUT": valid_split,
                },
                "unexpected split keys",
            ),
        ]

        # when & then
        for raw_counts, expected_message in invalid_cases:
            with self.subTest(raw_counts=raw_counts):
                with self.assertRaisesRegex(ValueError, expected_message):
                    TargetFamilyCounts.from_dict(raw_counts)


class TestStandaloneDatasetMetadata(unittest.TestCase):
    def test_from_dict_accepts_valid_numpy_scalar_values(self) -> None:
        # given
        raw_metadata = {
            "wavelength_um_lo": np.float64(3.0),
            "wavelength_um_hi": np.float32(14.0),
            "wavelength_points": np.int64(111),
        }

        # when
        metadata = StandaloneDatasetMetadata.from_dict(raw_metadata)

        # then
        self.assertEqual(float(metadata.wavelength_um_lo), 3.0)
        self.assertEqual(float(metadata.wavelength_um_hi), 14.0)
        self.assertEqual(int(metadata.wavelength_points), 111)

    def test_from_dict_rejects_invalid_container_and_keys(self) -> None:
        # given
        valid = {
            "wavelength_um_lo": 3.0,
            "wavelength_um_hi": 14.0,
            "wavelength_points": 111,
        }
        missing = dict(valid)
        del missing["wavelength_points"]
        unexpected = dict(valid)
        unexpected["max_layers"] = 20
        invalid_cases = [
            ([], "must be a dictionary"),
            (missing, "missing keys"),
            (unexpected, "unexpected keys"),
        ]

        # when & then
        for raw_metadata, expected_message in invalid_cases:
            with self.subTest(raw_metadata=raw_metadata):
                with self.assertRaisesRegex(ValueError, expected_message):
                    StandaloneDatasetMetadata.from_dict(raw_metadata)

    def test_validate_rejects_invalid_wavelength_values(self) -> None:
        # given
        valid = StandaloneDatasetMetadata(3.0, 14.0, 111)
        invalid_cases = [
            (replace(valid, wavelength_um_lo="3"), "wavelength_um_lo"),
            (replace(valid, wavelength_um_lo=np.nan), "wavelength_um_lo"),
            (replace(valid, wavelength_um_hi="14"), "wavelength_um_hi"),
            (replace(valid, wavelength_um_hi=np.inf), "wavelength_um_hi"),
            (replace(valid, wavelength_um_hi=3.0), "must be greater"),
            (replace(valid, wavelength_points=1.5), "must be an integer"),
            (replace(valid, wavelength_points=True), "must be an integer"),
            (replace(valid, wavelength_points=1), "at least 2"),
        ]

        # when & then
        for metadata, expected_message in invalid_cases:
            with self.subTest(metadata=metadata):
                with self.assertRaisesRegex(ValueError, expected_message):
                    metadata.validate()


class TestTargetDatasetGenerationConfig(unittest.TestCase):
    def setUp(self) -> None:
        self.refractive_indices = make_minimal_refractive_index_dir(
            aliases_to_nk={
                "Ge": (4.0, 0.0),
                "Ag": (0.15, 4.5),
                "Si": (3.4, 0.0),
            }
        )

    def tearDown(self) -> None:
        self.refractive_indices.cleanup()

    def make_config(
        self,
        family_counts: Optional[TargetFamilyCounts] = None,
    ) -> TargetDatasetGenerationConfig:
        return TargetDatasetGenerationConfig(
            input_dataset_path=None,
            standalone_dataset_metadata=StandaloneDatasetMetadata(3.0, 14.0, 111),
            refractive_indices_dir=self.refractive_indices.name,
            output_dataset_path="/tmp/targets.hdf5",
            family_counts=family_counts or make_family_counts(),
            max_chunk_size=8,
            seed=1,
            hard_edge_fraction=0.2,
            strict_thickness_max_um=None,
            tmm_device="cpu",
        )

    def make_raw_config(self) -> Dict[str, Any]:
        return {
            "input_dataset_path": None,
            "standalone_dataset_metadata": {
                "wavelength_um_lo": 3.0,
                "wavelength_um_hi": 14.0,
                "wavelength_points": 111,
            },
            "refractive_indices_dir": self.refractive_indices.name,
            "output_dataset_path": "/tmp/targets.hdf5",
            "family_counts": {
                "TRAIN": make_raw_split_counts(),
                "VALIDATION": make_raw_split_counts(),
            },
        }

    def test_from_dict_builds_source_free_config_with_defaults(self) -> None:
        # given
        raw_config = self.make_raw_config()

        # when
        config = TargetDatasetGenerationConfig.from_dict(raw_config)

        # then
        self.assertIsNone(config.input_dataset_path)
        self.assertIsNotNone(config.standalone_dataset_metadata)
        self.assertEqual(config.max_chunk_size, DEFAULT_MAX_CHUNK_SIZE)
        self.assertEqual(config.seed, 123)
        self.assertEqual(config.hard_edge_fraction, DEFAULT_HARD_EDGE_FRACTION)
        self.assertIsNone(config.strict_thickness_max_um)
        self.assertEqual(config.tmm_device, "cpu")
        self.assertEqual(config.family_counts.total_retention_rows, 0)
        self.assertEqual(
            config.family_parameter_bounds.f4a.band_width_um,
            ParameterRange(0.5, 2.0),
        )

    def test_from_dict_resolves_partial_parameter_bounds(self) -> None:
        # given
        raw_config = self.make_raw_config()
        raw_config["family_parameter_bounds"] = {
            "F4a": {"band_width": {"min": 3.0, "max": 6.0}}
        }

        # when
        config = TargetDatasetGenerationConfig.from_dict(raw_config)

        # then
        self.assertEqual(
            config.family_parameter_bounds.f4a.band_width_um,
            ParameterRange(3.0, 6.0),
        )
        self.assertEqual(
            config.family_parameter_bounds.f4a.absorptivity_base,
            ParameterRange(0.60, 0.95),
        )

    def test_from_dict_accepts_legacy_parameter_bounds_alias(self) -> None:
        # given
        raw_config = self.make_raw_config()
        raw_config["parameter_bounds"] = {
            "F4a": {"band_width": {"min": 3.0, "max": 6.0}}
        }

        # when
        config = TargetDatasetGenerationConfig.from_dict(raw_config)

        # then
        self.assertEqual(
            config.family_parameter_bounds.f4a.band_width_um,
            ParameterRange(3.0, 6.0),
        )
        self.assertIs(config.parameter_bounds, config.family_parameter_bounds)

    def test_from_dict_rejects_canonical_and_legacy_bounds_together(self) -> None:
        # given
        raw_config = self.make_raw_config()
        raw_config["family_parameter_bounds"] = None
        raw_config["parameter_bounds"] = None

        # when & then
        with self.assertRaisesRegex(
            ValueError,
            "must not provide both family_parameter_bounds and parameter_bounds",
        ):
            TargetDatasetGenerationConfig.from_dict(raw_config)

    def test_from_dict_accepts_explicit_null_family_parameter_bounds(self) -> None:
        # given
        raw_config = self.make_raw_config()
        raw_config["family_parameter_bounds"] = None

        # when
        config = TargetDatasetGenerationConfig.from_dict(raw_config)

        # then
        self.assertEqual(config.family_parameter_bounds, TargetParameterBounds())

    def test_constructor_and_replace_accept_legacy_parameter_bounds_keyword(
        self,
    ) -> None:
        # given
        initial_bounds = TargetParameterBounds.from_dict(
            {"F4a": {"band_width": {"min": 3.0, "max": 6.0}}}
        )
        replacement_bounds = TargetParameterBounds.from_dict(
            {"F4a": {"band_width": {"min": 2.5, "max": 5.5}}}
        )

        # when
        config = TargetDatasetGenerationConfig(
            refractive_indices_dir=self.refractive_indices.name,
            output_dataset_path="/tmp/targets.hdf5",
            family_counts=make_family_counts(),
            parameter_bounds=initial_bounds,
            standalone_dataset_metadata=StandaloneDatasetMetadata(3.0, 14.0, 111),
        )
        replaced_config = replace(config, parameter_bounds=replacement_bounds)

        # then
        self.assertIs(config.family_parameter_bounds, initial_bounds)
        self.assertIs(replaced_config.family_parameter_bounds, replacement_bounds)

    def test_from_dict_builds_source_config_with_explicit_values(self) -> None:
        # given
        raw_config = self.make_raw_config()
        raw_config.update(
            {
                "input_dataset_path": "/tmp/source.hdf5",
                "standalone_dataset_metadata": None,
                "max_chunk_size": np.int64(7),
                "seed": np.int64(9),
                "hard_edge_fraction": np.float64(0.5),
                "strict_thickness_max_um": np.float64(0.8),
                "tmm_device": "meta",
            }
        )
        raw_config["family_counts"]["TRAIN"]["retention"] = 1

        # when
        config = TargetDatasetGenerationConfig.from_dict(raw_config)

        # then
        self.assertEqual(config.input_dataset_path, "/tmp/source.hdf5")
        self.assertIsNone(config.standalone_dataset_metadata)
        self.assertEqual(int(config.max_chunk_size), 7)
        self.assertEqual(int(config.seed), 9)
        self.assertEqual(float(config.hard_edge_fraction), 0.5)
        self.assertEqual(float(config.strict_thickness_max_um), 0.8)
        self.assertEqual(config.tmm_device, "meta")

    def test_from_dict_resolves_auto_tmm_device_from_cuda_availability(self) -> None:
        # given
        cases = [(True, "cuda"), (False, "cpu")]

        # when
        for cuda_is_available, expected_device in cases:
            with self.subTest(cuda_is_available=cuda_is_available):
                raw_config = self.make_raw_config()
                raw_config["tmm_device"] = "auto"
                with patch(
                    "multilayerai.targets.generation_configuration."
                    "torch.cuda.is_available",
                    return_value=cuda_is_available,
                ) as is_available:
                    config = TargetDatasetGenerationConfig.from_dict(raw_config)

                # then
                self.assertEqual(config.tmm_device, expected_device)
                self.assertEqual(config.resolved_tmm_device, expected_device)
                is_available.assert_called_once_with()

    def test_from_dict_rejects_invalid_top_level_container_and_keys(self) -> None:
        # given
        valid = self.make_raw_config()
        missing = dict(valid)
        del missing["family_counts"]
        unexpected = dict(valid)
        unexpected["max_layers"] = 20
        invalid_cases = [
            ([], "must be a dictionary"),
            (missing, "is missing"),
            (unexpected, "unexpected keys"),
        ]

        # when & then
        for raw_config, expected_message in invalid_cases:
            with self.subTest(raw_config=raw_config):
                with self.assertRaisesRegex(ValueError, expected_message):
                    TargetDatasetGenerationConfig.from_dict(raw_config)

    def test_validate_accepts_source_free_zero_counts_without_f0_aliases(self) -> None:
        # given
        with tempfile.TemporaryDirectory() as refractive_indices_dir:
            config = replace(
                self.make_config(),
                refractive_indices_dir=refractive_indices_dir,
            )

            # when
            config.validate()

            # then
            self.assertEqual(config.family_counts.train.total_rows, 0)

    def test_validate_rejects_invalid_metadata_mode_combinations(self) -> None:
        # given
        config = self.make_config()
        invalid_cases = [
            (
                replace(config, input_dataset_path=" "),
                "input_dataset_path must be a non-empty string",
            ),
            (
                replace(config, input_dataset_path=3),
                "input_dataset_path must be a non-empty string",
            ),
            (
                replace(config, input_dataset_path="/tmp/source.hdf5"),
                "Provide exactly one",
            ),
            (
                replace(config, standalone_dataset_metadata=None),
                "Provide exactly one",
            ),
            (
                replace(
                    config,
                    standalone_dataset_metadata=None,
                    family_counts=make_family_counts(train_retention=1),
                ),
                "Provide exactly one",
            ),
        ]

        # when & then
        for invalid_config, expected_message in invalid_cases:
            with self.subTest(config=invalid_config):
                with self.assertRaisesRegex(ValueError, expected_message):
                    invalid_config.validate()

    def test_validate_requires_source_for_positive_retention(self) -> None:
        # given
        config = replace(
            self.make_config(),
            family_counts=make_family_counts(validation_retention=1),
        )

        # when & then
        with self.assertRaisesRegex(ValueError, "required when any retention"):
            config.validate()

    def test_validate_checks_standalone_metadata_when_constructed_directly(
        self,
    ) -> None:
        # given
        config = replace(
            self.make_config(),
            standalone_dataset_metadata=StandaloneDatasetMetadata(3.0, 3.0, 111),
        )

        # when & then
        with self.assertRaisesRegex(ValueError, "must be greater"):
            config.validate()

    def test_validate_rejects_invalid_refractive_index_directory(self) -> None:
        # given
        config = self.make_config()
        missing_path = os.path.join(self.refractive_indices.name, "missing")
        invalid_cases = [
            (replace(config, refractive_indices_dir=""), "non-empty string"),
            (replace(config, refractive_indices_dir=3), "non-empty string"),
            (replace(config, refractive_indices_dir=missing_path), "must exist"),
        ]

        # when & then
        for invalid_config, expected_message in invalid_cases:
            with self.subTest(config=invalid_config):
                with self.assertRaisesRegex(ValueError, expected_message):
                    invalid_config.validate()

    def test_validate_requires_ge_ag_and_si_when_f0_is_requested(self) -> None:
        # given
        incomplete_indices = make_minimal_refractive_index_dir(
            aliases_to_nk={"Ge": (4.0, 0.0)}
        )
        self.addCleanup(incomplete_indices.cleanup)
        config = replace(
            self.make_config(family_counts=make_family_counts(f0_rows=1)),
            refractive_indices_dir=incomplete_indices.name,
        )

        # when & then
        with self.assertRaisesRegex(ValueError, "missing required aliases for F0"):
            config.validate()

    def test_validate_requires_configured_material_aliases_when_f7_is_requested(
        self,
    ) -> None:
        # given
        config = self.make_config(family_counts=make_family_counts(f7_rows=1))

        # when & then
        with self.assertRaisesRegex(
            ValueError,
            "missing required aliases for F7: .*Al.*TiN.*ZnSe",
        ):
            config.validate()

    def test_validate_requires_materials_only_for_enabled_f7_templates(self) -> None:
        # given
        parameter_bounds = TargetParameterBounds.from_dict(
            {
                "F7": {
                    "template_id": {"choices": [0]},
                    "salisbury": {
                        "top_materials": {"choices": ["Ag"]},
                        "spacer_materials": {"choices": ["Ge"]},
                        "back_materials": {"choices": ["Ag"]},
                    },
                }
            }
        )
        config = replace(
            self.make_config(family_counts=make_family_counts(f7_rows=1)),
            family_parameter_bounds=parameter_bounds,
        )

        # when
        config.validate()

        # then
        self.assertEqual(config.family_counts.total_f7_rows, 2)

    def make_source_config(
        self, input_dataset_path: str, output_dataset_path: str
    ) -> TargetDatasetGenerationConfig:
        return replace(
            self.make_config(),
            input_dataset_path=input_dataset_path,
            standalone_dataset_metadata=None,
            output_dataset_path=output_dataset_path,
        )

    def test_validate_rejects_output_path_that_refers_to_the_input_dataset(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            source_path = os.path.join(temp_dir, "source.hdf5")
            with open(source_path, "wb") as file:
                file.write(b"source")
            symlink_path = os.path.join(temp_dir, "symlink.hdf5")
            os.symlink(source_path, symlink_path)
            hard_link_path = os.path.join(temp_dir, "hard_link.hdf5")
            os.link(source_path, hard_link_path)
            colliding_output_paths = {
                "identical": source_path,
                "unnormalized": os.path.join(temp_dir, "nested", "..", "source.hdf5"),
                "symlink": symlink_path,
                "hard_link": hard_link_path,
            }

            # when & then
            for case_name, output_path in colliding_output_paths.items():
                with self.subTest(case=case_name):
                    config = self.make_source_config(source_path, output_path)
                    with self.assertRaisesRegex(
                        ValueError, "must not refer to input_dataset_path"
                    ):
                        config.validate()
            with chdir(temp_dir):
                relative_config = self.make_source_config(
                    source_path, os.path.join("nested", "..", "source.hdf5")
                )
                with self.assertRaisesRegex(
                    ValueError, "must not refer to input_dataset_path"
                ):
                    relative_config.validate()

            with open(source_path, "rb") as file:
                self.assertEqual(file.read(), b"source")

    def test_validate_accepts_output_path_distinct_from_the_input_dataset(
        self,
    ) -> None:
        # given
        with tempfile.TemporaryDirectory() as temp_dir:
            source_path = os.path.join(temp_dir, "source.hdf5")
            existing_output_path = os.path.join(temp_dir, "existing_targets.hdf5")
            for path in (source_path, existing_output_path):
                with open(path, "wb") as file:
                    file.write(b"content")
            distinct_output_paths = {
                "missing_output": os.path.join(temp_dir, "targets.hdf5"),
                "existing_other_file": existing_output_path,
            }

            # when & then
            for case_name, output_path in distinct_output_paths.items():
                with self.subTest(case=case_name):
                    self.make_source_config(source_path, output_path).validate()

    def test_validate_rejects_invalid_output_path_chunk_size_and_seed(self) -> None:
        # given
        config = self.make_config()
        invalid_cases = [
            (replace(config, output_dataset_path=" "), "must be non-empty"),
            (replace(config, output_dataset_path=3), "must be non-empty"),
            (replace(config, max_chunk_size=True), "must be an integer"),
            (replace(config, max_chunk_size=1.5), "must be an integer"),
            (replace(config, max_chunk_size=0), "must be positive"),
            (replace(config, seed=True), "seed must be an integer"),
            (replace(config, seed=1.5), "seed must be an integer"),
            (replace(config, seed=-1), "seed must be non-negative"),
        ]

        # when & then
        for invalid_config, expected_message in invalid_cases:
            with self.subTest(config=invalid_config):
                with self.assertRaisesRegex(ValueError, expected_message):
                    invalid_config.validate()

    def test_validate_rejects_invalid_edge_fraction_and_thickness_limit(self) -> None:
        # given
        config = self.make_config()
        invalid_cases = [
            (replace(config, hard_edge_fraction=True), "finite real number"),
            (replace(config, hard_edge_fraction="0.2"), "finite real number"),
            (replace(config, hard_edge_fraction=np.nan), "finite real number"),
            (replace(config, hard_edge_fraction=-0.1), "must satisfy"),
            (replace(config, hard_edge_fraction=0.6), "must satisfy"),
            (replace(config, strict_thickness_max_um=True), "finite real number"),
            (replace(config, strict_thickness_max_um="1"), "finite real number"),
            (replace(config, strict_thickness_max_um=np.inf), "finite real number"),
            (replace(config, strict_thickness_max_um=0.0), "must be positive"),
        ]

        # when & then
        for invalid_config, expected_message in invalid_cases:
            with self.subTest(config=invalid_config):
                with self.assertRaisesRegex(ValueError, expected_message):
                    invalid_config.validate()

    def test_validate_rejects_invalid_tmm_device(self) -> None:
        # given
        config = self.make_config()
        invalid_cases = [
            (replace(config, tmm_device=""), "non-empty string"),
            (replace(config, tmm_device=3), "non-empty string"),
            (replace(config, tmm_device="not a torch device"), "valid torch device"),
        ]

        # when & then
        for invalid_config, expected_message in invalid_cases:
            with self.subTest(config=invalid_config):
                with self.assertRaisesRegex(ValueError, expected_message):
                    invalid_config.validate()

    def test_validate_rejects_invalid_directly_constructed_parameter_bounds(
        self,
    ) -> None:
        # given
        config = replace(self.make_config(), family_parameter_bounds={})

        # when & then
        with self.assertRaisesRegex(ValueError, "must use TargetParameterBounds"):
            config.validate()


if __name__ == "__main__":
    unittest.main()

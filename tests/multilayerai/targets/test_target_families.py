import unittest
from typing import Dict, List, Tuple

import numpy as np
from numpy.typing import NDArray

from multilayerai.targets.parameter_bounds import TargetParameterBounds
from multilayerai.targets.target_families import (
    EDGE_WIDTH_BOUNDS_UM,
    HARD_VARIANT,
    SMOOTH_VARIANT,
    F4bTwoBandFamily,
    TargetFamily,
    TargetSample,
    box,
    box_hard,
    build_boxy_target_family_library,
    build_opaque_back_target,
    logistic_step,
    validate_target_rta,
)


class AlwaysOverlapRng:
    def __init__(self) -> None:
        self.number_of_uniform_calls = 0

    def uniform(self, low: float, high: float) -> float:
        self.number_of_uniform_calls += 1
        return (low + high) / 2.0


class F2ThresholdRng:
    @staticmethod
    def random() -> float:
        return 0.5

    @staticmethod
    def uniform(low: float, high: float) -> float:
        return (low + high) / 2.0


class F2ChoiceBoundaryRng:
    def __init__(self, random_value: float) -> None:
        self.random_value = random_value

    def random(self) -> float:
        return self.random_value

    @staticmethod
    def uniform(low: float, high: float) -> float:
        return (low + high) / 2.0


class NearAdjacentNonOverlapRng:
    def __init__(self) -> None:
        self._values = iter([1.0, 1.0, 5.0, 6.05, 0.9, 0.1])

    def uniform(self, low: float, high: float) -> float:
        _ = low
        _ = high
        return float(next(self._values))


class TouchingNonOverlapRng:
    def __init__(self) -> None:
        self._values = iter([1.0, 1.0, 5.0, 6.0, 0.9, 0.1])

    def uniform(self, low: float, high: float) -> float:
        _ = low
        _ = high
        return float(next(self._values))


class ReverseTouchingNonOverlapRng:
    def __init__(self) -> None:
        self._values = iter([1.0, 1.0, 6.0, 5.0, 0.9, 0.1])

    def uniform(self, low: float, high: float) -> float:
        _ = low
        _ = high
        return float(next(self._values))


class ReverseNonOverlapRng:
    def __init__(self) -> None:
        self._values = iter([1.0, 1.0, 8.0, 5.0, 0.9, 0.1])

    def uniform(self, low: float, high: float) -> float:
        _ = low
        _ = high
        return float(next(self._values))


class AlwaysReverseNonInterchangeableRng:
    def __init__(self) -> None:
        self.number_of_uniform_calls = 0

    def uniform(self, low: float, high: float) -> float:
        _ = low
        _ = high
        values = (1.0, 1.0, 8.0, 5.0)
        value = values[self.number_of_uniform_calls % len(values)]
        self.number_of_uniform_calls += 1
        return value


class AlwaysInvalidF3Rng:
    def __init__(self) -> None:
        self.number_of_uniform_calls = 0

    def uniform(self, low: float, high: float) -> float:
        _ = low
        self.number_of_uniform_calls += 1
        return high


class ExactUpperEdgeF3Rng:
    def __init__(self) -> None:
        self._values = iter([8.8, 5.0, 0.9, 0.1])

    def uniform(self, low: float, high: float) -> float:
        _ = low
        _ = high
        return float(next(self._values))


class UpperEdgeF4aRng:
    def __init__(self) -> None:
        self.uniform_bounds: List[Tuple[float, float]] = []

    def uniform(self, low: float, high: float) -> float:
        self.uniform_bounds.append((low, high))
        if len(self.uniform_bounds) <= 2:
            return high
        return low


class NarrowUpperEdgeF4aRng:
    def __init__(self) -> None:
        self.uniform_bounds: List[Tuple[float, float]] = []

    def uniform(self, low: float, high: float) -> float:
        self.uniform_bounds.append((low, high))
        if len(self.uniform_bounds) == 1:
            return low
        if len(self.uniform_bounds) == 2:
            return high
        return low


class RaisesBaseMethodTargetFamily(TargetFamily):
    def __init__(self):
        super().__init__(name="Dummy")

    def sample_params(self, rng: np.random.Generator):
        return super().sample_params(rng)

    def render(self, wavelengths_um, params, variant, w):
        return super().render(wavelengths_um, params, variant, w)


class TestTargetFamilies(unittest.TestCase):
    def setUp(self) -> None:
        self.wavelengths_um = np.linspace(3.0, 14.0, 111)
        self.families = build_boxy_target_family_library()

    def _assert_target_rta_is_physical(
        self, target_rta: NDArray[float], num_wavelengths: int
    ) -> None:
        self.assertEqual(target_rta.shape, (num_wavelengths, 3))
        self.assertTrue(np.all(np.isfinite(target_rta)))
        self.assertTrue(np.all(target_rta >= -1e-6))
        self.assertTrue(np.all(target_rta <= 1.0 + 1e-6))
        np.testing.assert_allclose(
            target_rta.sum(axis=1),
            np.ones(num_wavelengths),
            atol=1e-6,
            rtol=0.0,
        )

    def test_logistic_step_raises_on_non_positive_width(self) -> None:
        # given
        wavelengths_um = np.linspace(3.0, 14.0, 111)

        # when & then
        with self.assertRaises(ValueError):
            logistic_step(wavelengths_um, lambda0_um=8.0, edge_width_um=0.0)

    def test_logistic_step_does_not_overflow_for_small_edge_width(self) -> None:
        # given
        wavelengths_um = np.array([3.0, 14.0], dtype=float)

        # when
        with np.errstate(over="raise"):
            output = logistic_step(
                wavelengths_um=wavelengths_um,
                lambda0_um=14.0,
                edge_width_um=0.05,
            )

        # then
        self.assertEqual(output.shape, (2,))
        self.assertTrue(np.all(np.isfinite(output)))

    def test_logistic_step_is_monotonic_and_bounded(self) -> None:
        # given
        wavelengths_um = np.linspace(3.0, 14.0, 111, dtype=float)

        # when
        output = logistic_step(
            wavelengths_um=wavelengths_um,
            lambda0_um=8.0,
            edge_width_um=0.2,
        )

        # then
        self.assertTrue(np.all(np.diff(output) >= -1e-12))
        self.assertTrue(np.all(output >= 0.0))
        self.assertTrue(np.all(output <= 1.0))

    def test_logistic_step_preserves_sigmoid_symmetry(self) -> None:
        # given
        x_values = np.array([-8.0, -2.0, -0.5, 0.5, 2.0, 8.0], dtype=float)

        # when
        positive = logistic_step(
            wavelengths_um=x_values,
            lambda0_um=0.0,
            edge_width_um=1.0,
        )
        mirrored = logistic_step(
            wavelengths_um=-x_values,
            lambda0_um=0.0,
            edge_width_um=1.0,
        )

        # then
        np.testing.assert_allclose(
            positive + mirrored, np.ones_like(x_values), atol=1e-12
        )

    def test_box_and_box_hard_raise_when_interval_is_invalid(self) -> None:
        # given
        wavelengths_um = np.linspace(3.0, 14.0, 111)

        # when & then
        with self.assertRaises(ValueError):
            box(wavelengths_um, lambda1_um=8.0, lambda2_um=7.9, edge_width_um=0.1)
        with self.assertRaises(ValueError):
            box_hard(wavelengths_um, lambda1_um=8.0, lambda2_um=7.9)

    def test_box_hard_respects_right_boundary_flag(self) -> None:
        # given
        wavelengths_um = np.array([4.9, 5.0, 5.1], dtype=float)

        # when
        include_right = box_hard(
            wavelengths_um,
            lambda1_um=4.9,
            lambda2_um=5.0,
            include_right_boundary=True,
        )
        exclude_right = box_hard(
            wavelengths_um,
            lambda1_um=4.9,
            lambda2_um=5.0,
            include_right_boundary=False,
        )

        # then
        np.testing.assert_array_equal(include_right, np.array([1.0, 1.0, 0.0]))
        np.testing.assert_array_equal(exclude_right, np.array([1.0, 0.0, 0.0]))

    def test_build_opaque_back_target_raises_for_non_vector_input(self) -> None:
        # given
        absorptivity = np.zeros((3, 3), dtype=float)

        # when & then
        with self.assertRaises(ValueError):
            build_opaque_back_target(absorptivity=absorptivity)

    def test_validate_target_rta_raises_on_invalid_shape(self) -> None:
        # given
        invalid_target = np.zeros((111, 2), dtype=float)

        # when & then
        with self.assertRaises(ValueError):
            validate_target_rta(target_rta=invalid_target)

    def test_validate_target_rta_raises_on_out_of_bounds_values(self) -> None:
        # given
        invalid_target = np.tile(np.array([[1.1, 0.0, -0.1]], dtype=float), (111, 1))

        # when & then
        with self.assertRaises(ValueError):
            validate_target_rta(target_rta=invalid_target)

    def test_validate_target_rta_raises_on_non_finite_values(self) -> None:
        # given
        invalid_target = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=float), (111, 1))
        invalid_target[0, 0] = np.nan

        # when & then
        with self.assertRaises(ValueError):
            validate_target_rta(target_rta=invalid_target)

    def test_validate_target_rta_raises_on_energy_violation(self) -> None:
        # given
        invalid_target = np.tile(np.array([[0.5, 0.0, 0.2]], dtype=float), (111, 1))

        # when & then
        with self.assertRaises(ValueError):
            validate_target_rta(target_rta=invalid_target)

    def test_target_sample_defaults_metadata_to_empty_dict(self) -> None:
        # given
        target_rta = np.zeros((111, 3), dtype=np.float32)

        # when
        target_sample = TargetSample(
            family_name="F1",
            params={"A_35": 0.2},
            variant=SMOOTH_VARIANT,
            pair_id=-1,
            target_rta=target_rta,
        )

        # then
        self.assertEqual(target_sample.metadata, {})

    def test_family_library_contains_expected_families(self) -> None:
        # given
        expected_family_names = {
            "F1": "F1",
            "F2": "F2",
            "F3": "F3",
            "F4a": "F4a",
            "F4b": "F4b",
            "F5": "F5",
        }

        # when
        actual_family_names = {
            family_key: family.name for family_key, family in self.families.items()
        }

        # then
        self.assertEqual(actual_family_names, expected_family_names)

    def test_sample_edge_width_is_within_configured_bounds(self) -> None:
        # given
        rng = np.random.default_rng(123)

        # when
        widths = np.array(
            [self.families["F1"].sample_edge_width_um(rng) for _ in range(128)],
            dtype=float,
        )

        # then
        self.assertTrue(np.all(widths >= EDGE_WIDTH_BOUNDS_UM[0]))
        self.assertTrue(np.all(widths <= EDGE_WIDTH_BOUNDS_UM[1]))

    def test_sample_params_match_seeded_default_regression(self) -> None:
        # given
        family_names = ["F1", "F2", "F3", "F4a", "F4b"]
        expected_params = {
            "F1": {
                "A_35": 0.21104133230789257,
                "A_58": 0.6259218491436391,
                "A_814": 0.4705415610291365,
            },
            "F2": {
                "lambda1": 8.0,
                "lambda2": 13.0,
                "A_hi": 0.8791756864002432,
                "A_lo": 0.12214441627443642,
            },
            "F3": {
                "lambda1": 4.685158953506121,
                "lambda2": 8.24481161636674,
                "A_hi": 0.8308351523201758,
                "A_lo": 0.09892012650593152,
            },
            "F4a": {
                "lambda1": 9.49136885910951,
                "lambda2": 10.259771079622665,
                "A_base": 0.7635439404002198,
                "A_notch": 0.09892012650593152,
            },
            "F4b": {
                "lambda1_a": 4.78096583626814,
                "lambda2_a": 6.466743205048038,
                "lambda1_b": 11.86007589391905,
                "lambda2_b": 12.892451895383527,
                "A_hi": 0.882779744751837,
                "A_lo": 0.08159266416533661,
            },
        }
        expected_edge_width_um = 0.09473370341885905

        # when
        params = {
            name: self.families[name].sample_params(np.random.default_rng(2026))
            for name in family_names
        }
        edge_width_um = self.families["F1"].sample_edge_width_um(
            np.random.default_rng(2026)
        )

        # then
        self.assertEqual(params, expected_params)
        self.assertEqual(edge_width_um, expected_edge_width_um)

    def test_f2_sampler_emits_both_window_variants(self) -> None:
        # given
        rng = np.random.default_rng(5)
        family = self.families["F2"]

        # when
        lambda2_values = {
            int(float(family.sample_params(rng)["lambda2"])) for _ in range(256)
        }

        # then
        self.assertEqual(lambda2_values, {13, 14})

    def test_f2_sampler_uses_fixed_lower_edge_and_strict_variant_threshold(
        self,
    ) -> None:
        # given
        family = self.families["F2"]
        rng = F2ThresholdRng()

        # when
        params = family.sample_params(rng)  # type: ignore[arg-type]

        # then
        self.assertEqual(params["lambda1"], 8.0)
        self.assertEqual(params["lambda2"], 14.0)

    def test_f2_sampler_maps_three_choices_at_exact_bin_boundaries(self) -> None:
        # given
        bounds = TargetParameterBounds.from_dict(
            {"F2": {"lambda2": {"choices": [9.0, 11.0, 13.0]}}}
        )
        family = build_boxy_target_family_library(parameter_bounds=bounds)["F2"]
        boundary_cases = (
            (0.0, 9.0),
            (np.nextafter(1.0 / 3.0, 0.0), 9.0),
            (1.0 / 3.0, 11.0),
            (np.nextafter(2.0 / 3.0, 0.0), 11.0),
            (2.0 / 3.0, 13.0),
            (np.nextafter(1.0, 0.0), 13.0),
            (1.0, 13.0),
        )

        # when & then
        for random_value, expected_choice in boundary_cases:
            with self.subTest(random_value=random_value):
                params = family.sample_params(F2ChoiceBoundaryRng(random_value))
                self.assertEqual(float(params["lambda2"]), expected_choice)

    def test_f1_sampler_respects_injected_absorptivity_bounds(self) -> None:
        # given
        bounds = TargetParameterBounds.from_dict(
            {
                "F1": {
                    "A_35": {"min": 0.10, "max": 0.15},
                    "A_58": {"min": 0.80, "max": 0.85},
                    "A_814": {"min": 0.20, "max": 0.25},
                }
            }
        )
        family = build_boxy_target_family_library(bounds)["F1"]
        rng = np.random.default_rng(31)

        # when
        samples = [family.sample_params(rng) for _ in range(512)]

        # then
        self.assertTrue(all(0.10 <= float(row["A_35"]) <= 0.15 for row in samples))
        self.assertTrue(all(0.80 <= float(row["A_58"]) <= 0.85 for row in samples))
        self.assertTrue(all(0.20 <= float(row["A_814"]) <= 0.25 for row in samples))

    def test_f2_sampler_respects_injected_absorptivity_bounds(self) -> None:
        # given
        bounds = TargetParameterBounds.from_dict(
            {
                "F2": {
                    "A_hi": {"min": 0.80, "max": 0.90},
                    "A_lo": {"min": 0.10, "max": 0.20},
                }
            }
        )
        family = build_boxy_target_family_library(bounds)["F2"]
        rng = np.random.default_rng(32)

        # when
        samples = [family.sample_params(rng) for _ in range(512)]

        # then
        self.assertTrue(all(0.80 <= float(row["A_hi"]) <= 0.90 for row in samples))
        self.assertTrue(all(0.10 <= float(row["A_lo"]) <= 0.20 for row in samples))

    def test_f3_sampler_respects_injected_width_position_and_level_bounds(
        self,
    ) -> None:
        # given
        bounds = TargetParameterBounds.from_dict(
            {
                "F3": {
                    "lambda1": {"min": 4.0, "max": 12.0},
                    "band_width": {"min": 2.0, "max": 3.0},
                    "A_hi": {"min": 0.75, "max": 0.85},
                    "A_lo": {"min": 0.15, "max": 0.20},
                }
            }
        )
        family = build_boxy_target_family_library(bounds)["F3"]
        rng = np.random.default_rng(33)

        # when
        samples = [family.sample_params(rng) for _ in range(1024)]

        # then
        for row in samples:
            lambda1_um = float(row["lambda1"])
            lambda2_um = float(row["lambda2"])
            self.assertGreaterEqual(lambda1_um, 4.0)
            self.assertLessEqual(lambda1_um, 12.0)
            self.assertLessEqual(lambda2_um, 13.8)
            self.assertGreaterEqual(lambda2_um - lambda1_um, 2.0)
            self.assertLessEqual(lambda2_um - lambda1_um, 3.0)
            self.assertGreaterEqual(float(row["A_hi"]), 0.75)
            self.assertLessEqual(float(row["A_hi"]), 0.85)
            self.assertGreaterEqual(float(row["A_lo"]), 0.15)
            self.assertLessEqual(float(row["A_lo"]), 0.20)

    def test_f4a_sampler_respects_injected_bounds_without_width_clipping(
        self,
    ) -> None:
        # given
        bounds = TargetParameterBounds.from_dict(
            {
                "F4a": {
                    "band_width": {"min": 3.0, "max": 6.0},
                    "A_base": {"min": 0.70, "max": 0.80},
                    "A_notch": {"min": 0.10, "max": 0.20},
                }
            }
        )
        family = build_boxy_target_family_library(bounds)["F4a"]
        rng = np.random.default_rng(34)

        # when
        samples = [family.sample_params(rng) for _ in range(2048)]

        # then
        widths_um = np.array(
            [float(row["lambda2"]) - float(row["lambda1"]) for row in samples]
        )
        lambda2_values_um = np.array([float(row["lambda2"]) for row in samples])
        self.assertTrue(np.all(widths_um >= 3.0))
        self.assertTrue(np.all(widths_um <= 6.0))
        self.assertTrue(np.all(lambda2_values_um <= 13.8))
        self.assertTrue(np.any(lambda2_values_um > 13.7))
        self.assertTrue(all(0.70 <= float(row["A_base"]) <= 0.80 for row in samples))
        self.assertTrue(all(0.10 <= float(row["A_notch"]) <= 0.20 for row in samples))

    def test_f4a_sampler_draws_width_before_edge_constrained_start(self) -> None:
        # given
        bounds = TargetParameterBounds.from_dict(
            {"F4a": {"band_width": {"min": 3.0, "max": 6.0}}}
        )
        family = build_boxy_target_family_library(bounds)["F4a"]
        rng = UpperEdgeF4aRng()

        # when
        params = family.sample_params(rng)  # type: ignore[arg-type]

        # then
        self.assertEqual(rng.uniform_bounds[0], (3.0, 6.0))
        self.assertAlmostEqual(rng.uniform_bounds[1][0], 3.2)
        self.assertAlmostEqual(rng.uniform_bounds[1][1], 7.8)
        self.assertAlmostEqual(float(params["lambda1"]), 7.8)
        self.assertAlmostEqual(float(params["lambda2"]), 13.8)
        self.assertAlmostEqual(float(params["lambda2"]) - float(params["lambda1"]), 6.0)

    def test_f4a_narrow_width_uses_full_dynamic_upper_start_bound(self) -> None:
        # given
        family = self.families["F4a"]
        rng = NarrowUpperEdgeF4aRng()

        # when
        params = family.sample_params(rng)

        # then
        self.assertEqual(rng.uniform_bounds[0], (0.5, 2.0))
        self.assertEqual(rng.uniform_bounds[1], (3.2, 13.3))
        self.assertEqual(float(params["lambda1"]), 13.3)
        self.assertEqual(float(params["lambda2"]), 13.8)

    def test_f4b_sampler_respects_injected_two_band_bounds(self) -> None:
        # given
        bounds = TargetParameterBounds.from_dict(
            {
                "F4b": {
                    "lambda1_a": {"min": 3.5, "max": 13.0},
                    "lambda1_b": {"min": 4.0, "max": 13.5},
                    "band_width_a": {"min": 0.6, "max": 0.9},
                    "band_width_b": {"min": 1.0, "max": 1.4},
                    "A_hi": {"min": 0.80, "max": 0.90},
                    "A_lo": {"min": 0.10, "max": 0.20},
                }
            }
        )
        family = build_boxy_target_family_library(bounds)["F4b"]
        rng = np.random.default_rng(35)

        # when
        samples = [family.sample_params(rng) for _ in range(1024)]

        # then
        for row in samples:
            lambda1_a_um = float(row["lambda1_a"])
            lambda2_a_um = float(row["lambda2_a"])
            lambda1_b_um = float(row["lambda1_b"])
            lambda2_b_um = float(row["lambda2_b"])
            self.assertGreaterEqual(lambda1_a_um, 3.5)
            self.assertLessEqual(lambda1_a_um, 13.0)
            self.assertLessEqual(lambda2_a_um, 13.8)
            self.assertGreaterEqual(lambda1_b_um, 4.0)
            self.assertLessEqual(lambda1_b_um, 13.5)
            self.assertLessEqual(lambda2_b_um, 13.8)
            self.assertGreaterEqual(lambda2_a_um - lambda1_a_um, 0.6)
            self.assertLessEqual(lambda2_a_um - lambda1_a_um, 0.9)
            self.assertGreaterEqual(lambda2_b_um - lambda1_b_um, 1.0)
            self.assertLessEqual(lambda2_b_um - lambda1_b_um, 1.4)
            self.assertLessEqual(lambda2_a_um, lambda1_b_um)
            self.assertTrue(0.80 <= float(row["A_hi"]) <= 0.90)
            self.assertTrue(0.10 <= float(row["A_lo"]) <= 0.20)

    def test_family_library_threads_injected_edge_width_bounds(self) -> None:
        # given
        bounds = TargetParameterBounds.from_dict(
            {"edge_width_um": {"min": 0.12, "max": 0.13}}
        )
        families = build_boxy_target_family_library(bounds)
        rng = np.random.default_rng(36)

        # when
        sampled_widths = {
            family_name: family.sample_edge_width_um(rng)
            for family_name, family in families.items()
        }

        # then
        for width_um in sampled_widths.values():
            self.assertGreaterEqual(width_um, 0.12)
            self.assertLessEqual(width_um, 0.13)

    def test_families_render_physical_targets_for_both_variants(self) -> None:
        # given
        rng = np.random.default_rng(99)
        smooth_width_um = 0.15

        # when / then
        for family_name, family in self.families.items():
            params = family.sample_params(rng)
            smooth_target = family.render(
                self.wavelengths_um, params, variant=SMOOTH_VARIANT, w=smooth_width_um
            )
            hard_target = family.render(
                self.wavelengths_um, params, variant=HARD_VARIANT, w=smooth_width_um
            )

            self._assert_target_rta_is_physical(
                target_rta=smooth_target, num_wavelengths=len(self.wavelengths_um)
            )
            self._assert_target_rta_is_physical(
                target_rta=hard_target, num_wavelengths=len(self.wavelengths_um)
            )
            self.assertIsInstance(family, TargetFamily)
            self.assertEqual(smooth_target.dtype, np.float32)
            self.assertEqual(hard_target.dtype, np.float32)

            if family_name in {"F1", "F2", "F3", "F4a", "F4b"}:
                np.testing.assert_allclose(
                    hard_target[:, 1], np.zeros_like(hard_target[:, 1])
                )

    def test_hard_variant_ignores_edge_width_argument(self) -> None:
        # given
        rng = np.random.default_rng(100)

        # when / then
        for family in self.families.values():
            params = family.sample_params(rng)
            hard_without_edge_width = family.render(
                self.wavelengths_um,
                params,
                variant=HARD_VARIANT,
                w=None,
            )
            hard_with_edge_width = family.render(
                self.wavelengths_um,
                params,
                variant=HARD_VARIANT,
                w=0.22,
            )
            np.testing.assert_array_equal(hard_without_edge_width, hard_with_edge_width)

    def test_smooth_variant_requires_edge_width(self) -> None:
        # given
        rng = np.random.default_rng(77)

        # when / then
        for family in self.families.values():
            params = family.sample_params(rng)
            with self.assertRaises(ValueError):
                family.render(
                    self.wavelengths_um,
                    params=params,
                    variant=SMOOTH_VARIANT,
                    w=None,
                )

    def test_smooth_variant_rejects_non_positive_edge_width(self) -> None:
        # given
        rng = np.random.default_rng(78)
        family = self.families["F2"]
        params = family.sample_params(rng)

        # when & then
        with self.assertRaises(ValueError):
            family.render(
                self.wavelengths_um,
                params=params,
                variant=SMOOTH_VARIANT,
                w=0.0,
            )

    def test_smooth_variant_rejects_out_of_bounds_edge_width(self) -> None:
        # given
        rng = np.random.default_rng(80)
        family = self.families["F3"]
        params = family.sample_params(rng)

        # when & then
        with self.assertRaises(ValueError):
            family.render(
                self.wavelengths_um,
                params=params,
                variant=SMOOTH_VARIANT,
                w=1.0,
            )
        with self.assertRaises(ValueError):
            family.render(
                self.wavelengths_um,
                params=params,
                variant=SMOOTH_VARIANT,
                w=0.01,
            )

    def test_render_rejects_unknown_variant(self) -> None:
        # given
        rng = np.random.default_rng(88)
        family = self.families["F1"]
        params = family.sample_params(rng)

        # when & then
        with self.assertRaises(ValueError):
            family.render(
                self.wavelengths_um,
                params=params,
                variant="UNSUPPORTED",
                w=0.15,
            )

    def test_f3_sampler_raises_when_no_draw_fits_below_upper_edge(self) -> None:
        # given
        family = self.families["F3"]
        rng = AlwaysInvalidF3Rng()

        # when & then
        with self.assertRaisesRegex(
            RuntimeError, r"^Failed to sample valid F3 parameters\.$"
        ):
            family.sample_params(rng)  # type: ignore[arg-type]
        self.assertEqual(rng.number_of_uniform_calls, 256 * 2)

    def test_f3_sampler_accepts_band_ending_at_exact_upper_edge(self) -> None:
        # given
        family = self.families["F3"]
        rng = ExactUpperEdgeF3Rng()

        # when
        params = family.sample_params(rng)  # type: ignore[arg-type]

        # then
        self.assertEqual(float(params["lambda1"]), 8.8)
        self.assertEqual(float(params["lambda2"]), 13.8)

    def test_f4b_sampler_raises_when_rng_always_produces_overlapping_bands(
        self,
    ) -> None:
        # given
        family = F4bTwoBandFamily()
        rng = AlwaysOverlapRng()

        # when & then
        with self.assertRaisesRegex(
            RuntimeError, r"^Failed to sample valid F4b parameters\.$"
        ):
            family.sample_params(rng)  # type: ignore[arg-type]
        self.assertEqual(rng.number_of_uniform_calls, 512 * 4)

    def test_f4b_sampler_accepts_near_adjacent_non_overlapping_bands(self) -> None:
        # given
        family = F4bTwoBandFamily()
        rng = NearAdjacentNonOverlapRng()

        # when
        params = family.sample_params(rng)  # type: ignore[arg-type]

        # then
        self.assertAlmostEqual(float(params["lambda1_a"]), 5.0)
        self.assertAlmostEqual(float(params["lambda2_a"]), 6.0)
        self.assertAlmostEqual(float(params["lambda1_b"]), 6.05)
        self.assertAlmostEqual(float(params["lambda2_b"]), 7.05)

    def test_f4b_sampler_accepts_bands_that_touch_at_their_boundaries(self) -> None:
        # given
        family = F4bTwoBandFamily()
        rng = TouchingNonOverlapRng()

        # when
        params = family.sample_params(rng)  # type: ignore[arg-type]

        # then
        self.assertEqual(float(params["lambda1_a"]), 5.0)
        self.assertEqual(float(params["lambda2_a"]), 6.0)
        self.assertEqual(float(params["lambda1_b"]), 6.0)
        self.assertEqual(float(params["lambda2_b"]), 7.0)

    def test_f4b_sampler_reorders_reverse_bands_that_touch(self) -> None:
        # given
        family = F4bTwoBandFamily()
        rng = ReverseTouchingNonOverlapRng()

        # when
        params = family.sample_params(rng)  # type: ignore[arg-type]

        # then
        self.assertEqual(float(params["lambda1_a"]), 5.0)
        self.assertEqual(float(params["lambda2_a"]), 6.0)
        self.assertEqual(float(params["lambda1_b"]), 6.0)
        self.assertEqual(float(params["lambda2_b"]), 7.0)

    def test_f4b_sampler_restores_spatial_order_for_interchangeable_bands(
        self,
    ) -> None:
        # given
        family = F4bTwoBandFamily()
        rng = ReverseNonOverlapRng()

        # when
        params = family.sample_params(rng)  # type: ignore[arg-type]

        # then
        self.assertEqual(float(params["lambda1_a"]), 5.0)
        self.assertEqual(float(params["lambda2_a"]), 6.0)
        self.assertEqual(float(params["lambda1_b"]), 8.0)
        self.assertEqual(float(params["lambda2_b"]), 9.0)

    def test_f4b_sampler_does_not_swap_non_interchangeable_band_bounds(
        self,
    ) -> None:
        # given
        bounds = TargetParameterBounds.from_dict(
            {
                "F4b": {
                    "band_width_a": {"min": 0.5, "max": 1.0},
                    "band_width_b": {"min": 1.0, "max": 1.5},
                }
            }
        )
        family = F4bTwoBandFamily(parameter_bounds=bounds.f4b)
        rng = AlwaysReverseNonInterchangeableRng()

        # when & then
        with self.assertRaisesRegex(
            RuntimeError, r"^Failed to sample valid F4b parameters\.$"
        ):
            family.sample_params(rng)  # type: ignore[arg-type]
        self.assertEqual(rng.number_of_uniform_calls, 512 * 4)

    def test_render_raises_when_required_parameter_is_missing(self) -> None:
        # given
        family = self.families["F1"]
        params: Dict[str, float] = {"A_35": 0.2, "A_58": 0.8}

        # when & then
        with self.assertRaises(ValueError):
            family.render(
                wavelengths_um=self.wavelengths_um,
                params=params,
                variant=SMOOTH_VARIANT,
                w=0.2,
            )

    def test_base_class_abstract_method_fallback_raises_not_implemented(self) -> None:
        # given
        family = RaisesBaseMethodTargetFamily()
        rng = np.random.default_rng(79)

        # when & then
        with self.assertRaises(NotImplementedError):
            family.sample_params(rng)
        with self.assertRaises(NotImplementedError):
            family.render(
                self.wavelengths_um,
                params={},
                variant=SMOOTH_VARIANT,
                w=0.1,
            )

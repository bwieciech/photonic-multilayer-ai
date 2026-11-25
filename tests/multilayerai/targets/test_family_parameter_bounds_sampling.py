import unittest
from typing import Any, Dict, List

import numpy as np

from multilayerai.targets.generation_configuration import (
    TargetDatasetGenerationConfig,
)
from multilayerai.targets.motif_sim_family import F0MotifSimulatedFamily
from multilayerai.targets.target_families import (
    TargetFamily,
    TargetParams,
    build_boxy_target_family_library,
)
from tests.multilayerai.testutils.refractive_index_fixtures import (
    make_minimal_refractive_index_dir,
)


class TestFamilyParameterBoundsSampling(unittest.TestCase):
    def setUp(self) -> None:
        self.refractive_indices = make_minimal_refractive_index_dir(
            aliases_to_nk={
                "Ge": (4.0, 0.0),
                "Ag": (0.15, 4.5),
                "Si": (3.4, 0.0),
            }
        )
        self.addCleanup(self.refractive_indices.cleanup)
        self.config = TargetDatasetGenerationConfig.from_dict(self._make_raw_config())
        self.families = build_boxy_target_family_library(
            self.config.family_parameter_bounds
        )

    def _make_raw_config(self) -> Dict[str, Any]:
        zero_counts = {
            "F0": 0,
            "F1": 0,
            "F2": 0,
            "F3": 0,
            "F4a": 0,
            "F4b": 0,
            "F5": 0,
            "F6": 0,
            "F7": 0,
            "retention": 0,
        }
        return {
            "input_dataset_path": None,
            "standalone_dataset_metadata": {
                "wavelength_um_lo": 3.0,
                "wavelength_um_hi": 14.0,
                "wavelength_points": 111,
            },
            "refractive_indices_dir": self.refractive_indices.name,
            "output_dataset_path": "/tmp/targets.hdf5",
            "family_counts": {"TRAIN": zero_counts, "VALIDATION": zero_counts},
            "family_parameter_bounds": {
                "edge_width_um": {"min": 0.11, "max": 0.13},
                "F0": {
                    "ge_top_um": {"min": 0.340, "max": 0.346},
                    "ag_ultrathin_um": {"min": 0.009, "max": 0.011},
                    "ge_mid_um": {"min": 0.605, "max": 0.615},
                    "ag_back_um": {"min": 0.038, "max": 0.042},
                },
                "F1": {
                    "A_35": {"min": 0.10, "max": 0.20},
                    "A_58": {"min": 0.75, "max": 0.85},
                    "A_814": {"min": 0.20, "max": 0.30},
                },
                "F2": {
                    "lambda1": {"value": 7.5},
                    "lambda2": {"choices": [9.0, 11.0, 13.0]},
                    "A_hi": {"min": 0.80, "max": 0.90},
                    "A_lo": {"min": 0.10, "max": 0.20},
                },
                "F3": {
                    "lambda1": {"min": 4.0, "max": 8.0},
                    "band_width": {"min": 1.5, "max": 2.0},
                    "A_hi": {"min": 0.75, "max": 0.85},
                    "A_lo": {"min": 0.15, "max": 0.20},
                },
                "F4a": {
                    "lambda1": {"min": 4.0, "max": 8.0},
                    "band_width": {"min": 1.0, "max": 1.5},
                    "A_base": {"min": 0.70, "max": 0.80},
                    "A_notch": {"min": 0.10, "max": 0.20},
                },
                "F4b": {
                    "lambda1_a": {"min": 3.5, "max": 4.0},
                    "lambda1_b": {"min": 7.0, "max": 8.0},
                    "band_width_a": {"min": 0.5, "max": 0.75},
                    "band_width_b": {"min": 1.0, "max": 1.25},
                    "A_hi": {"min": 0.80, "max": 0.90},
                    "A_lo": {"min": 0.10, "max": 0.20},
                },
            },
        }

    def _sample_family(
        self,
        family: TargetFamily,
        seed: int,
        sample_count: int = 512,
    ) -> List[TargetParams]:
        rng = np.random.default_rng(seed)
        return [family.sample_params(rng) for _ in range(sample_count)]

    def _assert_observed_extrema_approach_bounds(
        self,
        values: List[float],
        minimum: float,
        maximum: float,
    ) -> None:
        span = maximum - minimum
        self.assertTrue(all(minimum <= value <= maximum for value in values))
        self.assertLessEqual(min(values), minimum + span * 0.02)
        self.assertGreaterEqual(max(values), maximum - span * 0.02)

    def test_configured_f0_bounds_control_clipped_normal_extrema(self) -> None:
        # given
        family = F0MotifSimulatedFamily(
            refractive_indices_dir=self.refractive_indices.name,
            parameter_bounds=self.config.family_parameter_bounds.f0,
        )

        # when
        samples = self._sample_family(family=family, seed=41)

        # then
        parameter_bounds = {
            "ge_top_um": (0.340, 0.346),
            "ag_ultrathin_um": (0.009, 0.011),
            "ge_mid_um": (0.605, 0.615),
            "ag_back_um": (0.038, 0.042),
        }
        for parameter_name, (minimum, maximum) in parameter_bounds.items():
            with self.subTest(parameter_name=parameter_name):
                observed_values = [float(sample[parameter_name]) for sample in samples]
                self.assertEqual(min(observed_values), minimum)
                self.assertEqual(max(observed_values), maximum)

    def test_configured_f1_and_f2_settings_control_sampled_extrema(self) -> None:
        # given
        f1_family = self.families["F1"]
        f2_family = self.families["F2"]

        # when
        f1_samples = self._sample_family(family=f1_family, seed=42)
        f2_samples = self._sample_family(family=f2_family, seed=43)

        # then
        for parameter_name, minimum, maximum in (
            ("A_35", 0.10, 0.20),
            ("A_58", 0.75, 0.85),
            ("A_814", 0.20, 0.30),
        ):
            self._assert_observed_extrema_approach_bounds(
                [float(sample[parameter_name]) for sample in f1_samples],
                minimum,
                maximum,
            )
        self.assertEqual(
            {float(sample["lambda1"]) for sample in f2_samples},
            {7.5},
        )
        self.assertEqual(
            {float(sample["lambda2"]) for sample in f2_samples},
            {9.0, 11.0, 13.0},
        )
        for parameter_name, minimum, maximum in (
            ("A_hi", 0.80, 0.90),
            ("A_lo", 0.10, 0.20),
        ):
            self._assert_observed_extrema_approach_bounds(
                [float(sample[parameter_name]) for sample in f2_samples],
                minimum,
                maximum,
            )

    def test_configured_f3_and_f4a_bounds_control_sampled_extrema(self) -> None:
        # given
        families_and_ranges = (
            (self.families["F3"], 44, "A_hi", 0.75, 0.85, "A_lo", 0.15, 0.20),
            (
                self.families["F4a"],
                45,
                "A_base",
                0.70,
                0.80,
                "A_notch",
                0.10,
                0.20,
            ),
        )

        # when & then
        for (
            family,
            seed,
            high_name,
            high_minimum,
            high_maximum,
            low_name,
            low_minimum,
            low_maximum,
        ) in families_and_ranges:
            samples = self._sample_family(family=family, seed=seed)
            lambda1_values = [float(sample["lambda1"]) for sample in samples]
            width_values = [
                float(sample["lambda2"]) - float(sample["lambda1"])
                for sample in samples
            ]
            self._assert_observed_extrema_approach_bounds(lambda1_values, 4.0, 8.0)
            self._assert_observed_extrema_approach_bounds(
                width_values,
                1.5 if family.name == "F3" else 1.0,
                2.0 if family.name == "F3" else 1.5,
            )
            self._assert_observed_extrema_approach_bounds(
                [float(sample[high_name]) for sample in samples],
                high_minimum,
                high_maximum,
            )
            self._assert_observed_extrema_approach_bounds(
                [float(sample[low_name]) for sample in samples],
                low_minimum,
                low_maximum,
            )

    def test_configured_f4b_and_edge_width_bounds_control_extrema(self) -> None:
        # given
        f4b_family = self.families["F4b"]
        rng = np.random.default_rng(46)

        # when
        samples = [f4b_family.sample_params(rng) for _ in range(512)]
        edge_widths = [f4b_family.sample_edge_width_um(rng) for _ in range(512)]

        # then
        sampled_ranges = (
            ("lambda1_a", 3.5, 4.0),
            ("lambda1_b", 7.0, 8.0),
            ("A_hi", 0.80, 0.90),
            ("A_lo", 0.10, 0.20),
        )
        for parameter_name, minimum, maximum in sampled_ranges:
            self._assert_observed_extrema_approach_bounds(
                [float(sample[parameter_name]) for sample in samples],
                minimum,
                maximum,
            )
        for lambda1_name, lambda2_name, minimum, maximum in (
            ("lambda1_a", "lambda2_a", 0.5, 0.75),
            ("lambda1_b", "lambda2_b", 1.0, 1.25),
        ):
            self._assert_observed_extrema_approach_bounds(
                [
                    float(sample[lambda2_name]) - float(sample[lambda1_name])
                    for sample in samples
                ],
                minimum,
                maximum,
            )
        self._assert_observed_extrema_approach_bounds(edge_widths, 0.11, 0.13)


if __name__ == "__main__":
    unittest.main()

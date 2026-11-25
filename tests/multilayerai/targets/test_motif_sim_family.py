import unittest
from unittest.mock import call, patch

import numpy as np
from numpy.typing import NDArray

from multilayerai.targets.motif_sim_family import F0MotifSimulatedFamily
from multilayerai.targets.parameter_bounds import F0ParameterBounds, ParameterRange
from multilayerai.targets.target_families import (
    HARD_VARIANT,
    SMOOTH_VARIANT,
    TargetSample,
)
from tests.multilayerai.testutils.refractive_index_fixtures import (
    make_minimal_refractive_index_dir,
)


class TestF0MotifSimulatedFamily(unittest.TestCase):
    def setUp(self) -> None:
        self.wavelengths_um = np.linspace(3.0, 14.0, 111, dtype=float)
        self._refractive_indices_tmp = make_minimal_refractive_index_dir(
            aliases_to_nk={
                "Ge": (4.0, 0.0),
                "Si": (3.4, 0.0),
                "Ag": (0.15, 4.5),
            }
        )
        self.refractive_indices_dir = self._refractive_indices_tmp.name
        self.family = F0MotifSimulatedFamily(
            refractive_indices_dir=self.refractive_indices_dir, device="cpu"
        )

    def tearDown(self) -> None:
        self._refractive_indices_tmp.cleanup()

    def _assert_target_rta_is_physical(self, target_rta: NDArray[float]) -> None:
        self.assertEqual(target_rta.shape, (len(self.wavelengths_um), 3))
        self.assertTrue(np.all(np.isfinite(target_rta)))
        self.assertTrue(np.all(target_rta >= -1e-6))
        self.assertTrue(np.all(target_rta <= 1.0 + 1e-6))
        np.testing.assert_allclose(
            target_rta.sum(axis=1),
            np.ones(len(self.wavelengths_um), dtype=float),
            atol=1e-6,
            rtol=0.0,
        )

    def test_sample_params_returns_values_inside_configured_bounds(self) -> None:
        # given
        rng = np.random.default_rng(1234)

        # when
        samples = [self.family.sample_params(rng) for _ in range(256)]

        # then
        self.assertTrue(
            all(0.15 <= float(sample["ge_top_um"]) <= 0.80 for sample in samples)
        )
        self.assertTrue(
            all(
                0.003 <= float(sample["ag_ultrathin_um"]) <= 0.030 for sample in samples
            )
        )
        self.assertTrue(
            all(0.20 <= float(sample["ge_mid_um"]) <= 1.00 for sample in samples)
        )
        self.assertTrue(
            all(0.015 <= float(sample["ag_back_um"]) <= 0.150 for sample in samples)
        )

    def test_init_uses_cpu_as_the_default_device(self) -> None:
        # given / when
        family = F0MotifSimulatedFamily(
            refractive_indices_dir=self.refractive_indices_dir
        )

        # then
        self.assertEqual(family.device, "cpu")

    def test_sample_params_uses_existing_distribution_parameters(self) -> None:
        # given
        rng = np.random.default_rng(1236)
        expected_params = {
            "ge_top_um": 0.31,
            "ag_ultrathin_um": 0.008,
            "ge_mid_um": 0.55,
            "ag_back_um": 0.035,
        }

        # when
        with patch(
            "multilayerai.targets.motif_sim_family._sample_clipped_normal",
            side_effect=list(expected_params.values()),
        ) as sample_clipped_normal:
            params = self.family.sample_params(rng)

        # then
        self.assertEqual(params, expected_params)
        self.assertEqual(
            sample_clipped_normal.call_args_list,
            [
                call(
                    rng=rng,
                    mean_um=0.343,
                    standard_deviation_um=0.05,
                    minimum_um=0.15,
                    maximum_um=0.80,
                ),
                call(
                    rng=rng,
                    mean_um=0.010,
                    standard_deviation_um=0.003,
                    minimum_um=0.003,
                    maximum_um=0.030,
                ),
                call(
                    rng=rng,
                    mean_um=0.610,
                    standard_deviation_um=0.08,
                    minimum_um=0.20,
                    maximum_um=1.00,
                ),
                call(
                    rng=rng,
                    mean_um=0.040,
                    standard_deviation_um=0.010,
                    minimum_um=0.015,
                    maximum_um=0.150,
                ),
            ],
        )

    def test_sample_params_respects_injected_thickness_bounds(self) -> None:
        # given
        parameter_bounds = F0ParameterBounds(
            ge_top_um=ParameterRange(0.30, 0.32),
            ag_ultrathin_um=ParameterRange(0.008, 0.009),
            ge_mid_um=ParameterRange(0.50, 0.52),
            ag_back_um=ParameterRange(0.030, 0.035),
        )
        family = F0MotifSimulatedFamily(
            refractive_indices_dir=self.refractive_indices_dir,
            device="cpu",
            parameter_bounds=parameter_bounds,
        )
        rng = np.random.default_rng(1235)

        # when
        samples = [family.sample_params(rng) for _ in range(512)]

        # then
        self.assertTrue(
            all(0.30 <= float(sample["ge_top_um"]) <= 0.32 for sample in samples)
        )
        self.assertTrue(
            all(
                0.008 <= float(sample["ag_ultrathin_um"]) <= 0.009 for sample in samples
            )
        )
        self.assertTrue(
            all(0.50 <= float(sample["ge_mid_um"]) <= 0.52 for sample in samples)
        )
        self.assertTrue(
            all(0.030 <= float(sample["ag_back_um"]) <= 0.035 for sample in samples)
        )

    def test_sample_params_match_seeded_default_regression(self) -> None:
        # given
        rng = np.random.default_rng(2026)
        expected_params = {
            "ge_top_um": 0.30334387624210507,
            "ag_ultrathin_um": 0.010721713850614824,
            "ge_mid_um": 0.4582938920320747,
            "ag_back_um": 0.05395771710108695,
        }

        # when
        params = self.family.sample_params(rng)

        # then
        self.assertEqual(params, expected_params)

    def test_get_canonical_params_returns_expected_values(self) -> None:
        # given
        expected_params = {
            "ge_top_um": 0.343,
            "ag_ultrathin_um": 0.010,
            "ge_mid_um": 0.610,
            "ag_back_um": 0.040,
        }

        # when
        canonical_params = self.family.get_canonical_params()

        # then
        self.assertEqual(canonical_params, expected_params)

    def test_render_returns_physical_target_for_smooth_variant(self) -> None:
        # given
        rng = np.random.default_rng(64)
        params = self.family.sample_params(rng)

        # when
        target_rta = self.family.render(
            wavelengths_um=self.wavelengths_um,
            params=params,
            variant=SMOOTH_VARIANT,
            w=None,
        )

        # then
        self.assertEqual(target_rta.dtype, np.float32)
        self._assert_target_rta_is_physical(target_rta=target_rta)

    def test_render_batch_returns_physical_targets_for_smooth_variant(self) -> None:
        # given
        rng = np.random.default_rng(65)
        params_batch = [self.family.sample_params(rng), self.family.sample_params(rng)]

        # when
        target_rta_batch = self.family.render_batch(
            wavelengths_um=self.wavelengths_um,
            params_batch=params_batch,
            variant=SMOOTH_VARIANT,
            w=None,
        )

        # then
        self.assertEqual(target_rta_batch.shape, (2, len(self.wavelengths_um), 3))
        self.assertEqual(target_rta_batch.dtype, np.float32)
        self._assert_target_rta_is_physical(target_rta=target_rta_batch[0])
        self._assert_target_rta_is_physical(target_rta=target_rta_batch[1])

    def test_render_batch_returns_empty_array_for_empty_batch(self) -> None:
        # given
        params_batch = []

        # when
        target_rta_batch = self.family.render_batch(
            wavelengths_um=self.wavelengths_um,
            params_batch=params_batch,
            variant=SMOOTH_VARIANT,
            w=None,
        )

        # then
        self.assertEqual(target_rta_batch.shape, (0, len(self.wavelengths_um), 3))

    def test_render_raises_when_hard_variant_is_requested(self) -> None:
        # given
        rng = np.random.default_rng(42)
        params = self.family.sample_params(rng)

        # when & then
        with self.assertRaises(ValueError):
            self.family.render(
                wavelengths_um=self.wavelengths_um,
                params=params,
                variant=HARD_VARIANT,
                w=None,
            )

    def test_render_batch_raises_when_hard_variant_is_requested(self) -> None:
        # given
        rng = np.random.default_rng(43)
        params_batch = [self.family.sample_params(rng), self.family.sample_params(rng)]

        # when & then
        with self.assertRaises(ValueError):
            self.family.render_batch(
                wavelengths_um=self.wavelengths_um,
                params_batch=params_batch,
                variant=HARD_VARIANT,
                w=None,
            )

    def test_render_batch_raises_when_w_is_provided(self) -> None:
        # given
        rng = np.random.default_rng(44)
        params_batch = [self.family.sample_params(rng)]

        # when & then
        with self.assertRaises(ValueError):
            self.family.render_batch(
                wavelengths_um=self.wavelengths_um,
                params_batch=params_batch,
                variant=SMOOTH_VARIANT,
                w=0.1,
            )

    def test_render_raises_when_required_parameter_is_missing(self) -> None:
        # given
        params = {
            "ge_top_um": 0.343,
            "ag_ultrathin_um": 0.010,
            "ge_mid_um": 0.610,
        }

        # when & then
        with self.assertRaises(ValueError):
            self.family.render(
                wavelengths_um=self.wavelengths_um,
                params=params,
                variant=SMOOTH_VARIANT,
                w=None,
            )

    def test_sample_canonical_target_returns_expected_sample(self) -> None:
        # given
        canonical_params = self.family.get_canonical_params()

        # when
        target_sample = self.family.sample_canonical_target(
            wavelengths_um=self.wavelengths_um
        )

        # then
        self.assertIsInstance(target_sample, TargetSample)
        self.assertEqual(target_sample.family_name, "F0")
        self.assertEqual(target_sample.variant, SMOOTH_VARIANT)
        self.assertEqual(target_sample.pair_id, -1)
        self.assertEqual(target_sample.params, canonical_params)
        self.assertEqual(
            target_sample.metadata,
            {
                "ge_top_um": 0.343,
                "ag_ultrathin_um": 0.010,
                "ge_mid_um": 0.610,
                "ag_back_um": 0.040,
            },
        )
        self._assert_target_rta_is_physical(target_rta=target_sample.target_rta)

    def test_sample_target_returns_target_sample_with_motif_metadata(self) -> None:
        # given
        rng = np.random.default_rng(111)

        # when
        target_sample = self.family.sample_target(
            wavelengths_um=self.wavelengths_um, rng=rng
        )

        # then
        self.assertIsInstance(target_sample, TargetSample)
        self.assertEqual(target_sample.family_name, "F0")
        self.assertEqual(target_sample.variant, SMOOTH_VARIANT)
        self.assertEqual(target_sample.pair_id, -1)
        self._assert_target_rta_is_physical(target_rta=target_sample.target_rta)
        self.assertEqual(
            set(target_sample.metadata.keys()),
            {"ge_top_um", "ag_ultrathin_um", "ge_mid_um", "ag_back_um"},
        )
        self.assertEqual(target_sample.metadata, target_sample.params)

    def test_init_raises_when_required_refractive_indices_are_missing(self) -> None:
        # given
        refractive_indices_by_alias = {
            "Air": lambda wavelength_um: 1.00027,
            "Ge": lambda wavelength_um: 4.0 + 0.1j,
            "Ag": lambda wavelength_um: 0.1 + 7.0j,
        }

        # when & then
        with patch(
            "multilayerai.targets.motif_sim_family.RefractiveIndexInfoCsvParser.build_refractive_index_map",
            return_value=refractive_indices_by_alias,
        ):
            with self.assertRaises(ValueError):
                F0MotifSimulatedFamily(
                    refractive_indices_dir=self.refractive_indices_dir, device="cpu"
                )

    def test_render_calls_tmm_with_map_loaded_by_parser(self) -> None:
        # given
        air_refractive_index_function = lambda wavelength_um: 1.00027
        ge_refractive_index_function = lambda wavelength_um: 4.0 + 0.1j
        ag_refractive_index_function = lambda wavelength_um: 0.1 + 7.0j
        si_refractive_index_function = lambda wavelength_um: 3.4 + 0.01j
        refractive_indices_by_alias = {
            "Air": air_refractive_index_function,
            "Ge": ge_refractive_index_function,
            "Ag": ag_refractive_index_function,
            "Si": si_refractive_index_function,
        }
        mocked_rta = np.full((1, len(self.wavelengths_um), 3), 1.0 / 3.0, dtype=float)
        params = {
            "ge_top_um": 0.343,
            "ag_ultrathin_um": 0.010,
            "ge_mid_um": 0.610,
            "ag_back_um": 0.040,
        }

        # when
        with patch(
            "multilayerai.targets.motif_sim_family.RefractiveIndexInfoCsvParser.build_refractive_index_map",
            return_value=refractive_indices_by_alias,
        ) as mocked_build_refractive_index_map:
            with patch(
                "multilayerai.targets.motif_sim_family.compute_rta_norm",
                return_value=mocked_rta,
            ) as mocked_compute_rta_norm:
                family = F0MotifSimulatedFamily(
                    refractive_indices_dir=self.refractive_indices_dir,
                    device="cpu",
                )
                target_rta = family.render(
                    wavelengths_um=self.wavelengths_um,
                    params=params,
                    variant=SMOOTH_VARIANT,
                    w=None,
                )

        # then
        mocked_build_refractive_index_map.assert_called_once_with(
            self.refractive_indices_dir
        )
        mocked_compute_rta_norm.assert_called_once()
        call_kwargs = mocked_compute_rta_norm.call_args.kwargs
        self.assertEqual(call_kwargs["device"], "cpu")
        n_funcs = call_kwargs["n_funcs"]
        d_lists = call_kwargs["d_lists"]
        self.assertEqual(n_funcs.shape, (1, 6))
        self.assertEqual(d_lists.shape, (1, 6))
        expected_n_funcs = [
            air_refractive_index_function,
            ge_refractive_index_function,
            ag_refractive_index_function,
            ge_refractive_index_function,
            ag_refractive_index_function,
            si_refractive_index_function,
        ]
        for idx, expected_function in enumerate(expected_n_funcs):
            self.assertIs(n_funcs[0, idx], expected_function)
        self.assertTrue(np.isinf(float(d_lists[0, 0])))
        self.assertTrue(np.isinf(float(d_lists[0, 5])))
        np.testing.assert_allclose(
            d_lists[0, 1:5].astype(float),
            np.array([0.343, 0.010, 0.610, 0.040], dtype=float),
            atol=0.0,
            rtol=0.0,
        )
        self.assertEqual(target_rta.dtype, np.float32)
        np.testing.assert_allclose(
            target_rta,
            np.full((len(self.wavelengths_um), 3), 1.0 / 3.0, dtype=np.float32),
            atol=1e-8,
            rtol=0.0,
        )

    def test_render_batch_calls_tmm_once_with_batched_inputs(self) -> None:
        # given
        mocked_rta = np.full((2, len(self.wavelengths_um), 3), 1.0 / 3.0, dtype=float)
        params_a = {
            "ge_top_um": 0.343,
            "ag_ultrathin_um": 0.010,
            "ge_mid_um": 0.610,
            "ag_back_um": 0.040,
        }
        params_b = {
            "ge_top_um": 0.300,
            "ag_ultrathin_um": 0.015,
            "ge_mid_um": 0.550,
            "ag_back_um": 0.050,
        }

        # when
        with patch(
            "multilayerai.targets.motif_sim_family.compute_rta_norm",
            return_value=mocked_rta,
        ) as mocked_compute_rta_norm:
            target_rta_batch = self.family.render_batch(
                wavelengths_um=self.wavelengths_um,
                params_batch=[params_a, params_b],
                variant=SMOOTH_VARIANT,
                w=None,
            )

        # then
        mocked_compute_rta_norm.assert_called_once()
        call_kwargs = mocked_compute_rta_norm.call_args.kwargs
        self.assertEqual(call_kwargs["n_funcs"].shape[0], 2)
        self.assertEqual(call_kwargs["d_lists"].shape[0], 2)
        self.assertEqual(target_rta_batch.shape, (2, len(self.wavelengths_um), 3))

    def test_render_raises_when_tmm_output_shape_is_invalid(self) -> None:
        # given
        params = {
            "ge_top_um": 0.343,
            "ag_ultrathin_um": 0.010,
            "ge_mid_um": 0.610,
            "ag_back_um": 0.040,
        }
        invalid_rta = np.full((2, len(self.wavelengths_um), 3), 1.0 / 3.0, dtype=float)

        # when & then
        with patch(
            "multilayerai.targets.motif_sim_family.compute_rta_norm",
            return_value=invalid_rta,
        ):
            with self.assertRaises(ValueError):
                self.family.render(
                    wavelengths_um=self.wavelengths_um,
                    params=params,
                    variant=SMOOTH_VARIANT,
                    w=None,
                )

    def test_render_batch_raises_when_tmm_output_shape_is_invalid(self) -> None:
        # given
        params = {
            "ge_top_um": 0.343,
            "ag_ultrathin_um": 0.010,
            "ge_mid_um": 0.610,
            "ag_back_um": 0.040,
        }
        invalid_rta = np.full((1, len(self.wavelengths_um), 3), 1.0 / 3.0, dtype=float)

        # when & then
        with patch(
            "multilayerai.targets.motif_sim_family.compute_rta_norm",
            return_value=invalid_rta,
        ):
            with self.assertRaises(ValueError):
                self.family.render_batch(
                    wavelengths_um=self.wavelengths_um,
                    params_batch=[params, params],
                    variant=SMOOTH_VARIANT,
                    w=None,
                )

import unittest
from typing import Callable, Dict

import numpy as np
import torch
from numpy.typing import NDArray
from tmm import coh_tmm

from multilayerai.tmm_vectorized.tmm_vectorized import (
    T_from_t,
    coh_tmm_flattened_stacks,
    coh_tmm_vec,
    interface_r,
    interface_t,
    is_forward_angle,
    power_entering_from_r,
    unpolarized_RT_vec,
)
from multilayerai.utils.refractiveindex_info import RefractiveIndexInfoCsvParser
from tests.multilayerai.testutils.asset_paths import get_test_asset_paths
from tests.multilayerai.testutils.reference_tmm import reference_rta

WAVELENGTHS_UM = np.linspace(3.0, 14.0, 111, dtype=float)


# Compare different stack depths, asymmetric boundaries and absorbing films.
REFERENCE_STACKS = (
    (("Air", "Ge", "Air"), (np.inf, 0.25, np.inf)),
    (("Air", "Al", "MgF2", "Si"), (np.inf, 0.10, 0.32, np.inf)),
    (("Air", "Ge", "Al", "Ge", "Air"), (np.inf, 0.3, 0.09, 0.5, np.inf)),
)


def build_refractive_index_map() -> Dict[str, Callable[[float], complex]]:
    _, materials_dir = get_test_asset_paths()
    refractive_indices_by_alias = (
        RefractiveIndexInfoCsvParser.build_refractive_index_map(materials_dir)
    )
    refractive_indices_by_alias["Air"] = lambda wavelength_um: 1.00027
    return refractive_indices_by_alias


def compute_rta_from_rt_results(
    results: Dict[str, NDArray[np.float_]],
) -> NDArray[np.float_]:
    R = results["R"]
    T = results["T"]
    if R.ndim != 3 or T.ndim != 3:
        raise ValueError(f"Invalid RT shapes: R={R.shape}, T={T.shape}")
    if R.shape != T.shape:
        raise ValueError(f"Mismatched RT shapes: R={R.shape}, T={T.shape}")

    R_flat = R[0, :, 0]
    T_flat = T[0, :, 0]
    A_flat = 1.0 - R_flat - T_flat
    return np.stack((R_flat, T_flat, A_flat), axis=-1)


class TestTmmVectorized(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.refractive_indices_by_alias = build_refractive_index_map()

    def test_internal_fields_and_angles_match_independent_multilayer_reference(
        self,
    ) -> None:
        # given
        indices = np.array(
            [
                [1.0, 1.6 + 0.03j, 2.4 + 0.17j, 1.35],
                [1.4, 2.1 + 0.09j, 1.8 + 0.02j, 1.2],
            ]
        )
        thicknesses = np.array(
            [[np.inf, 0.24, 0.57, np.inf], [np.inf, 0.48, 0.13, np.inf]]
        )
        angles = np.array([0.23, 0.59])
        wavelengths = np.array([1.1, 1.7])
        for pol in ("s", "p"):
            with self.subTest(pol=pol):
                # when
                actual = coh_tmm_flattened_stacks(
                    pol, indices, thicknesses, angles, wavelengths
                )
                # then
                self.assertEqual(actual["pol"], pol)
                self.assertEqual(tuple(actual["vw_list"].shape), (2, 4, 2))
                self.assertEqual(tuple(actual["th_list"].shape), (2, 4))
                for name, original in (
                    ("n_list", indices),
                    ("d_list", thicknesses),
                    ("th_0", angles),
                    ("wavelengths", wavelengths),
                ):
                    np.testing.assert_array_equal(actual[name].numpy(), original)
                for row in range(len(indices)):
                    reference = coh_tmm(
                        pol,
                        indices[row],
                        thicknesses[row],
                        angles[row],
                        wavelengths[row],
                    )
                    for name in (
                        "r",
                        "t",
                        "R",
                        "T",
                        "power_entering",
                        "th_list",
                        "kz_list",
                        "vw_list",
                    ):
                        np.testing.assert_allclose(
                            actual[name][row].numpy(),
                            reference[name],
                            atol=1e-13,
                            rtol=1e-13,
                        )

    def test_thick_evanescent_gap_reflects_all_incident_power(self):
        for pol in ("s", "p"):
            rt = coh_tmm_vec(pol, [1.5, 1.0, 1.5], [np.inf, 1000, np.inf], 1.0, [1.55])
            np.testing.assert_allclose(rt["R"], 1, atol=1e-14)
            np.testing.assert_allclose(rt["T"], 0, atol=1e-28)

    def test_scalar_wavelength_simulates_every_cpu_batch_at_normal_incidence(
        self,
    ) -> None:
        # given
        wavelength = 1.51
        indices = np.tile([1.0, 2.4 + 0.09j, 1.5], (211, 1))
        depth = np.linspace(0.07, 0.61, len(indices))
        thicknesses = np.column_stack(
            (np.full(len(depth), np.inf), depth, np.full(len(depth), np.inf))
        )
        positions = [0, 99, 100, 199, 200, 210]
        expected = [
            coh_tmm("s", indices[i], thicknesses[i], 0.0, wavelength) for i in positions
        ]

        # when
        with torch.device("meta"):
            unpolarized = unpolarized_RT_vec(
                indices, thicknesses, 0.0, wavelength, device="cpu"
            )
            polarized = coh_tmm_vec(
                "s", indices, thicknesses, 0.0, wavelength, device="cpu"
            )

        # then
        for result in (unpolarized, polarized):
            for channel in ("R", "T"):
                self.assertEqual(result[channel].shape, (211, 1, 1))
                np.testing.assert_allclose(
                    result[channel][positions, 0, 0],
                    [row[channel] for row in expected],
                    atol=1e-13,
                    rtol=1e-13,
                )

    def test_grid_of_dispersive_stacks_and_angles_matches_scalar_polarized_solutions(
        self,
    ) -> None:
        # given
        def film(
            wavelength: NDArray[np.float64] | float,
        ) -> NDArray[np.complex128] | complex:
            return 1.6 + 0.13 * wavelength + 0.09j

        stacks = np.array([[1.0, film, 1.45], [1.2, 2.7, film]], dtype=object)
        thicknesses = np.array([[np.inf, 0.11, np.inf], [np.inf, 0.37, np.inf]])
        wavelengths = np.array([1.0, 1.9, 2.7])
        angles = np.array([0.08, 0.46])
        for polarization in ("s", "p"):
            expected = np.empty((2, 3, 2, 2))
            for row, stack in enumerate(stacks):
                for column, wavelength in enumerate(wavelengths):
                    indices = [
                        value(wavelength) if callable(value) else value
                        for value in stack
                    ]
                    for angle_index, angle in enumerate(angles):
                        reference = coh_tmm(
                            polarization, indices, thicknesses[row], angle, wavelength
                        )
                        expected[row, column, angle_index] = (
                            reference["R"],
                            reference["T"],
                        )

            # when
            with torch.device("meta"):
                result = coh_tmm_vec(
                    polarization, stacks, thicknesses, angles, wavelengths, device="cpu"
                )

            # then
            actual = np.stack((result["R"], result["T"]), axis=-1)
            self.assertEqual(actual.shape, expected.shape)
            np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=1e-13)

    def test_forward_angle_distinguishes_propagating_and_decaying_evanescent_waves(
        self,
    ) -> None:
        # given
        angles = torch.tensor(
            [0.2, np.pi - 0.2, np.pi / 2 - 0.3j, np.pi / 2 + 0.3j], dtype=torch.cdouble
        )
        indices = torch.ones_like(angles)
        expected = torch.tensor([True, False, True, False])

        # when
        forward = is_forward_angle(indices, angles)

        # then
        self.assertEqual(forward.shape, (4,))
        torch.testing.assert_close(forward, expected)

    def test_matched_interface_transmits_all_power_near_grazing_incidence(self):
        for pol in ("s", "p"):
            rt = coh_tmm_vec(
                pol, [1.0, 1.0], [np.inf, np.inf], np.pi / 2 - 1e-9, [1.55]
            )
            np.testing.assert_allclose(rt["R"], 0, atol=1e-14)
            np.testing.assert_allclose(rt["T"], 1, rtol=1e-14)

    def test_zero_dimensional_index_response_and_mismatched_stack_counts(self):
        def constant(wavelengths):
            return np.asarray(1.5)

        result = coh_tmm_vec("s", [1.0, constant], [np.inf, np.inf], 0, [1.5, 2.5])
        np.testing.assert_allclose(result["R"], 0.04)
        with self.assertRaisesRegex(ValueError, "matching stacks"):
            coh_tmm_vec("s", [[1.0, 1.5]], [[np.inf, np.inf]] * 2, 0, [1.55])

    def test_complex_incident_angle_and_internal_fields_match_scalar_reference(self):
        indices = np.array([1 + 0.05j, 2.8 + 0.1j, 1.5])
        thicknesses = np.array([np.inf, 0.88, np.inf])
        angle = np.arcsin(0.5 / indices[0])
        for pol in ("s", "p"):
            result = coh_tmm_flattened_stacks(
                pol, indices[None, :], thicknesses[None, :], [angle], [1.55]
            )
            reference = coh_tmm(pol, indices, thicknesses, angle, 1.55)
            for key in ("R", "T", "r", "t", "vw_list", "kz_list", "power_entering"):
                np.testing.assert_allclose(
                    result[key][0].numpy(), reference[key], atol=1e-13
                )

    def test_unpolarized_rt_vec_accepts_list_inputs_and_default_device(self) -> None:
        # given
        n_list = [[1.0, 1.5, 1.0]]
        d_list = [[np.inf, 0.25, np.inf]]
        wavelengths_um = [0.5, 0.75, 1.0]

        # when
        default_device_results = unpolarized_RT_vec(
            n_list,
            d_list,
            th_0=0.0,
            wavelengths=wavelengths_um,
        )
        cpu_results = unpolarized_RT_vec(
            np.array(n_list, dtype=object),
            np.array(d_list, dtype=float),
            th_0=0.0,
            wavelengths=np.array(wavelengths_um, dtype=float),
            device="cpu",
        )

        # then
        self.assertEqual(default_device_results["R"].shape, (1, 3, 1))
        self.assertEqual(default_device_results["T"].shape, (1, 3, 1))
        np.testing.assert_allclose(default_device_results["R"], cpu_results["R"])
        np.testing.assert_allclose(default_device_results["T"], cpu_results["T"])

    def test_unpolarized_rt_vec_accepts_one_dimensional_stack_inputs(self) -> None:
        # given
        n_list = np.array([1.0, 1.5, 1.0], dtype=object)
        d_list = np.array([np.inf, 0.25, np.inf], dtype=float)
        wavelengths_um = np.array([0.5, 0.75], dtype=float)

        # when
        results = unpolarized_RT_vec(
            n_list,
            d_list,
            th_0=0.0,
            wavelengths=wavelengths_um,
            device="cpu",
        )

        # then
        self.assertEqual(results["R"].shape, (1, 2, 1))
        self.assertEqual(results["T"].shape, (1, 2, 1))

    def test_unpolarized_rt_vec_raises_when_n_and_d_shapes_differ(self) -> None:
        # given
        n_list = np.array([[1.0, 1.5, 1.0]], dtype=object)
        d_list = np.array([[np.inf, 0.25, np.inf], [np.inf, 0.40, np.inf]])

        # when / then
        with self.assertRaises(ValueError):
            _ = unpolarized_RT_vec(
                n_list,
                d_list,
                th_0=0.0,
                wavelengths=np.array([0.5], dtype=float),
                device="cpu",
            )

    def test_coh_tmm_vec_accepts_one_dimensional_stack_inputs(self) -> None:
        # given
        n_list = np.array([1.0, 1.5, 1.0], dtype=object)
        d_list = np.array([np.inf, 0.25, np.inf], dtype=float)
        wavelengths_um = np.array([0.5, 0.75], dtype=float)

        # when
        results = coh_tmm_vec(
            "s",
            n_list,
            d_list,
            th_0=0.0,
            wavelengths=wavelengths_um,
            device="cpu",
        )

        # then
        self.assertEqual(results["R"].shape, (1, 2, 1))
        self.assertEqual(results["T"].shape, (1, 2, 1))

    def test_unpolarized_rt_vec_at_normal_incidence_matches_each_polarization(
        self,
    ) -> None:
        # given
        n_list = np.array(
            [
                [1.0, 1.5, 1.0],
                [1.0, 2.0, 1.0],
            ],
            dtype=object,
        )
        d_list = np.array(
            [
                [np.inf, 0.25, np.inf],
                [np.inf, 0.40, np.inf],
            ],
            dtype=float,
        )
        wavelengths_um = np.array([0.5, 0.75, 1.0], dtype=float)

        # when
        unpolarized_results = unpolarized_RT_vec(
            n_list,
            d_list,
            th_0=0.0,
            wavelengths=wavelengths_um,
            device="cpu",
        )
        s_results = coh_tmm_vec(
            "s",
            n_list,
            d_list,
            th_0=0.0,
            wavelengths=wavelengths_um,
            device="cpu",
        )
        p_results = coh_tmm_vec(
            "p",
            n_list,
            d_list,
            th_0=0.0,
            wavelengths=wavelengths_um,
            device="cpu",
        )

        # then
        np.testing.assert_allclose(unpolarized_results["R"], s_results["R"])
        np.testing.assert_allclose(unpolarized_results["T"], s_results["T"])
        np.testing.assert_allclose(unpolarized_results["R"], p_results["R"])
        np.testing.assert_allclose(unpolarized_results["T"], p_results["T"])

    def test_unpolarized_rt_vec_at_oblique_incidence_averages_polarizations(
        self,
    ) -> None:
        # given
        n_list = np.array(
            [
                [1.0, 1.5, 1.0],
                [1.0, 2.0, 1.0],
            ],
            dtype=object,
        )
        d_list = np.array(
            [
                [np.inf, 0.25, np.inf],
                [np.inf, 0.40, np.inf],
            ],
            dtype=float,
        )
        wavelengths_um = np.array([0.5, 0.75, 1.0], dtype=float)
        angles = np.array([0.10, 0.25], dtype=float)

        # when
        unpolarized_results = unpolarized_RT_vec(
            n_list,
            d_list,
            th_0=angles,
            wavelengths=wavelengths_um,
            device="cpu",
        )
        s_results = coh_tmm_vec(
            "s",
            n_list,
            d_list,
            th_0=angles,
            wavelengths=wavelengths_um,
            device="cpu",
        )
        p_results = coh_tmm_vec(
            "p",
            n_list,
            d_list,
            th_0=angles,
            wavelengths=wavelengths_um,
            device="cpu",
        )

        # then
        self.assertEqual(unpolarized_results["R"].shape, (2, 3, 2))
        self.assertEqual(unpolarized_results["T"].shape, (2, 3, 2))
        np.testing.assert_allclose(
            unpolarized_results["R"], 0.5 * (s_results["R"] + p_results["R"])
        )
        np.testing.assert_allclose(
            unpolarized_results["T"], 0.5 * (s_results["T"] + p_results["T"])
        )

    def test_coh_tmm_flattened_stacks_rt_only_matches_full_output(self) -> None:
        # given
        n_list = np.array(
            [
                [1.0, 1.5, 1.0],
                [1.0, 2.0, 1.0],
            ],
            dtype=complex,
        )
        d_list = np.array(
            [
                [np.inf, 0.25, np.inf],
                [np.inf, 0.40, np.inf],
            ],
            dtype=float,
        )
        th_0 = np.array([0.0, 0.20], dtype=float)
        wavelengths_um = np.array([0.5, 0.75], dtype=float)

        # when
        full_results = coh_tmm_flattened_stacks(
            "s",
            n_list,
            d_list,
            th_0,
            wavelengths_um,
            device="cpu",
        )
        rt_only_results = coh_tmm_flattened_stacks(
            "s",
            n_list,
            d_list,
            th_0,
            wavelengths_um,
            device="cpu",
            return_intermediates=False,
        )

        # then
        self.assertEqual(set(rt_only_results.keys()), {"R", "T"})
        self.assertIn("vw_list", full_results)
        np.testing.assert_allclose(
            rt_only_results["R"].detach().cpu().numpy(),
            full_results["R"].detach().cpu().numpy(),
        )
        np.testing.assert_allclose(
            rt_only_results["T"].detach().cpu().numpy(),
            full_results["T"].detach().cpu().numpy(),
        )

    def test_coh_tmm_flattened_stacks_p_polarization_full_output_has_power_entering(
        self,
    ) -> None:
        # given
        n_list = np.array([[1.0, 1.5, 1.0]], dtype=complex)
        d_list = np.array([[np.inf, 0.25, np.inf]], dtype=float)
        th_0 = np.array([0.20], dtype=float)
        wavelengths_um = np.array([0.5], dtype=float)

        # when
        results = coh_tmm_flattened_stacks(
            "p",
            n_list,
            d_list,
            th_0,
            wavelengths_um,
            device="cpu",
        )

        # then
        self.assertIn("power_entering", results)
        self.assertEqual(results["power_entering"].shape, (1,))

    def test_coh_tmm_flattened_stacks_raises_when_boundary_thicknesses_are_finite(
        self,
    ) -> None:
        # given
        n_list = np.array([[1.0, 1.5, 1.0]], dtype=complex)
        d_list = np.array([[0.0, 0.25, np.inf]], dtype=float)

        # when / then
        with self.assertRaises(ValueError):
            _ = coh_tmm_flattened_stacks(
                "s",
                n_list,
                d_list,
                th_0=np.array([0.0], dtype=float),
                wavelengths=np.array([0.5], dtype=float),
                device="cpu",
            )

    def test_coh_tmm_flattened_stacks_raises_when_incident_phase_is_complex(
        self,
    ) -> None:
        # given
        n_list = np.array([[1.0 + 1.0j, 1.5, 1.0]], dtype=complex)
        d_list = np.array([[np.inf, 0.25, np.inf]], dtype=float)

        # when / then
        with self.assertRaises(ValueError):
            _ = coh_tmm_flattened_stacks(
                "s",
                n_list,
                d_list,
                th_0=np.array([0.20], dtype=float),
                wavelengths=np.array([0.5], dtype=float),
                device="cpu",
            )

    def test_coh_tmm_flattened_stacks_raises_when_incident_angle_is_backward(
        self,
    ) -> None:
        # given
        n_list = np.array([[1.0, 1.5, 1.0]], dtype=complex)
        d_list = np.array([[np.inf, 0.25, np.inf]], dtype=float)

        # when / then
        with self.assertRaises(ValueError):
            _ = coh_tmm_flattened_stacks(
                "s",
                n_list,
                d_list,
                th_0=np.array([np.pi], dtype=float),
                wavelengths=np.array([0.5], dtype=float),
                device="cpu",
            )

    def test_is_forward_angle_raises_for_gain_materials(self) -> None:
        # given
        refractive_indices = torch.tensor([1.0 - 0.1j], dtype=torch.cdouble)
        theta = torch.tensor([0.0], dtype=torch.float64)

        # when / then
        with self.assertRaises(ValueError):
            _ = is_forward_angle(refractive_indices, theta)

    def test_transmitted_power_matches_complex_reference_values(self) -> None:
        # given
        transmission_amplitude = torch.tensor(
            [0.7 + 0.2j, 1.1 - 0.3j], dtype=torch.cdouble
        )
        incident_index = torch.tensor([1.5 + 0.2j, 2.1 + 0.4j], dtype=torch.cdouble)
        final_index = torch.tensor([2.2 + 0.4j, 1.3 + 0.25j], dtype=torch.cdouble)
        incident_angle = torch.tensor([0.3 + 0.07j, 0.6 - 0.12j], dtype=torch.cdouble)
        final_angle = torch.tensor([0.2 - 0.05j, 0.45 + 0.08j], dtype=torch.cdouble)
        expected_s = torch.tensor(
            [0.7927487623088127, 0.8949207579035109], dtype=torch.float64
        )
        expected_p = torch.tensor(
            [0.8002737085054494, 0.8547211018102658], dtype=torch.float64
        )

        # when
        transmitted_s = T_from_t(
            "s",
            transmission_amplitude,
            incident_index,
            final_index,
            incident_angle,
            final_angle,
        )
        transmitted_p = T_from_t(
            "p",
            transmission_amplitude,
            incident_index,
            final_index,
            incident_angle,
            final_angle,
        )

        # then
        torch.testing.assert_close(transmitted_s, expected_s, rtol=0.0, atol=1e-15)
        torch.testing.assert_close(transmitted_p, expected_p, rtol=0.0, atol=1e-15)

    def test_power_entering_matches_complex_reference_values(self) -> None:
        # given
        reflection_amplitude = torch.tensor(
            [0.2 + 0.15j, -0.1 + 0.05j], dtype=torch.cdouble
        )
        incident_index = torch.tensor([1.5 + 0.2j, 2.1 + 0.4j], dtype=torch.cdouble)
        incident_angle = torch.tensor([0.3 + 0.07j, 0.6 - 0.12j], dtype=torch.cdouble)
        expected_s = torch.tensor(
            [0.9709182025437862, 1.0151483656478364], dtype=torch.float64
        )
        expected_p = torch.tensor(
            [0.89088014969321, 0.9767895268075216], dtype=torch.float64
        )

        # when
        entering_s = power_entering_from_r(
            "s", reflection_amplitude, incident_index, incident_angle
        )
        entering_p = power_entering_from_r(
            "p", reflection_amplitude, incident_index, incident_angle
        )

        # then
        torch.testing.assert_close(entering_s, expected_s, rtol=0.0, atol=1e-15)
        torch.testing.assert_close(entering_p, expected_p, rtol=0.0, atol=1e-15)

    def test_power_helpers_use_positive_epsilon_for_zero_real_denominator(
        self,
    ) -> None:
        # given
        incident_index = torch.tensor([1j], dtype=torch.cdouble)
        incident_angle = torch.tensor([0j], dtype=torch.cdouble)
        final_index = torch.tensor([1 + 0j], dtype=torch.cdouble)
        transmission_amplitude = torch.tensor([1 + 0j], dtype=torch.cdouble)
        reflection_amplitude = torch.tensor([0.2 + 0.1j], dtype=torch.cdouble)
        expected_transmitted = torch.tensor([4503599627370496.0], dtype=torch.float64)
        expected_entering_s = torch.tensor([900719925474099.2], dtype=torch.float64)
        expected_entering_p = torch.tensor([-900719925474099.2], dtype=torch.float64)

        # when
        transmitted_s = T_from_t(
            "s",
            transmission_amplitude,
            incident_index,
            final_index,
            incident_angle,
            incident_angle,
        )
        transmitted_p = T_from_t(
            "p",
            transmission_amplitude,
            incident_index,
            final_index,
            incident_angle,
            incident_angle,
        )
        entering_s = power_entering_from_r(
            "s", reflection_amplitude, incident_index, incident_angle
        )
        entering_p = power_entering_from_r(
            "p", reflection_amplitude, incident_index, incident_angle
        )

        # then
        torch.testing.assert_close(
            transmitted_s, expected_transmitted, rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(
            transmitted_p, expected_transmitted, rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(entering_s, expected_entering_s, rtol=0.0, atol=0.0)
        torch.testing.assert_close(entering_p, expected_entering_p, rtol=0.0, atol=0.0)

    def test_invalid_polarization_raises_for_interface_and_power_helpers(
        self,
    ) -> None:
        # given
        n_i = torch.tensor([1.0], dtype=torch.cdouble)
        n_f = torch.tensor([1.5], dtype=torch.cdouble)
        theta_i = torch.tensor([0.0], dtype=torch.float64)
        theta_f = torch.tensor([0.0], dtype=torch.cdouble)
        t = torch.tensor([1.0], dtype=torch.cdouble)
        r = torch.tensor([0.0], dtype=torch.cdouble)

        # when / then
        with self.assertRaises(ValueError):
            _ = interface_r("x", n_i, n_f, theta_i, theta_f)
        with self.assertRaises(ValueError):
            _ = interface_t("x", n_i, n_f, theta_i, theta_f)
        with self.assertRaises(ValueError) as context:
            _ = T_from_t("x", t, n_i, n_f, theta_i, theta_f)
        self.assertEqual(str(context.exception), "polarization must be 's' or 'p'")
        with self.assertRaises(ValueError) as context:
            _ = power_entering_from_r("x", r, n_i, theta_i)
        self.assertEqual(str(context.exception), "polarization must be 's' or 'p'")

    def test_unpolarized_rt_vec_matches_scalar_solver_on_synthetic_materials(
        self,
    ) -> None:
        # given
        wavelengths_um = WAVELENGTHS_UM
        refractive_indices_by_alias = self.refractive_indices_by_alias

        for aliases, thicknesses in REFERENCE_STACKS:
            expected_rta = reference_rta(
                aliases, thicknesses, wavelengths_um, refractive_indices_by_alias
            )
            n_list = [[refractive_indices_by_alias[name] for name in aliases]]
            d_list = [thicknesses]

            # when
            results = unpolarized_RT_vec(
                n_list,
                d_list,
                th_0=0.0,
                wavelengths=wavelengths_um,
                device="cpu",
            )
            simulated_rta = compute_rta_from_rt_results(results)

            # then
            np.testing.assert_allclose(
                simulated_rta,
                expected_rta,
                rtol=1e-6,
                atol=1e-6,
                err_msg=repr(aliases),
            )

    def test_coh_tmm_vec_matches_scalar_solver_on_synthetic_materials(
        self,
    ) -> None:
        # given
        wavelengths_um = WAVELENGTHS_UM
        refractive_indices_by_alias = self.refractive_indices_by_alias

        for aliases, thicknesses in REFERENCE_STACKS:
            expected_rta = reference_rta(
                aliases, thicknesses, wavelengths_um, refractive_indices_by_alias
            )
            n_list = [[refractive_indices_by_alias[name] for name in aliases]]
            d_list = [thicknesses]

            # when
            results_s = coh_tmm_vec(
                "s",
                n_list,
                d_list,
                th_0=0.0,
                wavelengths=wavelengths_um,
                device="cpu",
            )
            results_p = coh_tmm_vec(
                "p",
                n_list,
                d_list,
                th_0=0.0,
                wavelengths=wavelengths_um,
                device="cpu",
            )

            simulated_rta_s = compute_rta_from_rt_results(results_s)
            simulated_rta_p = compute_rta_from_rt_results(results_p)

            # then
            np.testing.assert_allclose(
                simulated_rta_s,
                simulated_rta_p,
                rtol=1e-12,
                atol=1e-12,
                err_msg=repr(aliases),
            )
            np.testing.assert_allclose(
                simulated_rta_s,
                expected_rta,
                rtol=1e-6,
                atol=1e-6,
                err_msg=repr(aliases),
            )

    def test_compute_rta_from_rt_results_raises_on_invalid_shapes(self) -> None:
        # given
        invalid_rt = {
            "R": np.zeros((1, 3), dtype=float),
            "T": np.zeros((1, 3), dtype=float),
        }

        # when / then
        with self.assertRaises(ValueError):
            _ = compute_rta_from_rt_results(invalid_rt)

        # given
        mismatched_rt = {
            "R": np.zeros((1, 2, 1), dtype=float),
            "T": np.zeros((1, 3, 1), dtype=float),
        }

        # when / then
        with self.assertRaises(ValueError):
            _ = compute_rta_from_rt_results(mismatched_rt)

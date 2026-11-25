import unittest
from unittest.mock import Mock

import numpy as np
import torch
from numpy.typing import NDArray
from tmm import coh_tmm

from multilayerai.tmm_vectorized.differentiable_tmm import (
    SUPPORTED_TMM_BACKENDS,
    ReflectanceTransmittanceAbsorptance,
    build_layer_index_tensor,
    differentiable_coherent_tmm_s_normal,
    differentiable_unpolarized_rta_norm,
    evaluate_refractive_index_row,
    validate_tmm_backend,
)
from multilayerai.tmm_vectorized.tmm_vectorized import unpolarized_RT_vec

WAVELENGTHS_UM = np.round(np.arange(3.0, 14.0 + 1e-9, 0.1), 3)


def constant_index(value: complex):
    return lambda wavelengths: np.full(np.asarray(wavelengths).shape, value)


def single_interface_indices_and_thicknesses(
    incident_index: complex, substrate_index: complex, num_wavelengths: int
):
    layer_indices = torch.tensor(
        [[incident_index, substrate_index]] * num_wavelengths, dtype=torch.cdouble
    )
    thicknesses = torch.tensor(
        [[float("inf"), float("inf")]] * num_wavelengths, dtype=torch.float64
    )
    return layer_indices, thicknesses


class ExactValueErrorMixin:
    def assert_raises_value_error_with_message(self, expected_message, callable_):
        with self.assertRaises(ValueError) as raised:
            callable_()
        self.assertEqual(str(raised.exception), expected_message)


class TestValidateTmmBackend(unittest.TestCase):
    def test_supported_backends_pass_validation(self):
        # given
        supported = SUPPORTED_TMM_BACKENDS

        # when & then
        for backend in supported:
            validate_tmm_backend(backend)
        self.assertEqual(SUPPORTED_TMM_BACKENDS, ("vectorized", "differentiable"))

    def test_unsupported_backend_raises_with_exact_message(self):
        # given
        backend = "unsupported"

        # when & then
        with self.assertRaises(ValueError) as raised:
            validate_tmm_backend(backend)
        self.assertEqual(
            str(raised.exception),
            "tmm_backend must be 'vectorized' or 'differentiable'.",
        )


class TestEvaluateRefractiveIndexRow(unittest.TestCase):
    def test_callable_receives_wavelengths_and_real_output_is_cast_to_complex(self):
        # given
        wavelengths = np.array([3.0, 5.0, 8.0])
        element = lambda wl: 2.0 + 0.1 * np.asarray(wl)

        # when
        result = evaluate_refractive_index_row(element, wavelengths)

        # then
        self.assertEqual(result.shape, wavelengths.shape)
        self.assertEqual(result.dtype, np.complex128)
        np.testing.assert_array_equal(result, (2.0 + 0.1 * wavelengths) + 0j)

    def test_callable_returning_scalar_is_broadcast_over_wavelengths(self):
        # given
        wavelengths = np.array([3.0, 5.0, 8.0, 10.0])
        element = lambda wl: 1.5

        # when
        result = evaluate_refractive_index_row(element, wavelengths)

        # then
        self.assertEqual(result.shape, wavelengths.shape)
        np.testing.assert_array_equal(result, np.full(wavelengths.shape, 1.5 + 0j))

    def test_constant_element_is_broadcast_over_wavelengths(self):
        # given
        wavelengths = np.array([3.0, 5.0])
        element = 4.0 + 0.5j

        # when
        result = evaluate_refractive_index_row(element, wavelengths)

        # then
        self.assertEqual(result.shape, wavelengths.shape)
        np.testing.assert_array_equal(result, np.full(wavelengths.shape, 4.0 + 0.5j))


class TestBuildLayerIndexTensor(unittest.TestCase):
    def test_build_layer_index_tensor_has_expected_shape_and_values(self):
        # given
        functions = np.empty((2, 3), dtype=object)
        for stack_index in range(2):
            for layer_index in range(3):
                functions[stack_index, layer_index] = constant_index(
                    float(layer_index + 1)
                )
        wavelengths = np.array([3.0, 5.0, 8.0, 10.0])

        # when
        with torch.device("meta"):
            result = build_layer_index_tensor(functions, wavelengths, "cpu")

        # then
        self.assertEqual(tuple(result.shape), (2, 3, 4))
        self.assertEqual(result.dtype, torch.cdouble)
        self.assertEqual(result.device, torch.device("cpu"))
        expected_layer_two = torch.full((4,), 2.0, dtype=torch.cdouble)
        torch.testing.assert_close(result[0, 1], expected_layer_two)


class TestMaterialSampling(unittest.TestCase):
    def test_distinct_unhashable_materials_can_share_a_working_array(self):
        grid = np.array([1.0, 2.0])
        buffer = np.empty_like(grid)

        class Material:
            __hash__ = None

            def __init__(self, index):
                self.index = index
                self.calls = 0

            def __call__(self, wavelengths):
                self.calls += 1
                np.add(wavelengths, self.index, out=buffer)
                return buffer

        first, second = Material(1.0), Material(2.0)
        indices = build_layer_index_tensor(
            np.array([[first, second, first]], dtype=object), grid, "cpu"
        )
        np.testing.assert_array_equal(indices.numpy(), [[[2, 3], [3, 4], [2, 3]]])
        self.assertEqual((first.calls, second.calls), (1, 1))

    def test_each_solver_samples_each_material_once_per_wavelength_grid(self):
        def film_index(wavelength):
            return 1.5 + 0.1 * wavelength + 0.02j

        for backend, angle in (("vectorized", 0.4), ("differentiable", 0.0)):
            with self.subTest(backend=backend):
                film = Mock(side_effect=film_index)
                spacer = Mock(return_value=np.asarray(1.3))
                # 101 stacks cross the vectorized solver's CPU batch boundary.
                stacks = np.tile([1.0, film, spacer, film, 1.4], (101, 1))
                thicknesses = np.tile([np.inf, 0.2, 0.1, 0.3, np.inf], (101, 1))
                first_grid = np.array([1.0, 1.5])
                for wavelengths in (first_grid, np.array([2.0, 3.0]), first_grid):
                    if backend == "vectorized":
                        rt = unpolarized_RT_vec(
                            stacks, thicknesses, angle, wavelengths, "cpu"
                        )
                        r, t = rt["R"][:, :, 0], rt["T"][:, :, 0]
                        spectrum = np.stack((r, t, 1 - r - t), axis=-1)
                    else:
                        spectrum = differentiable_unpolarized_rta_norm(
                            stacks, thicknesses, wavelengths, "cpu"
                        )

                    for material in (film, spacer):
                        self.assertEqual(material.call_count, 1)
                        np.testing.assert_array_equal(
                            material.call_args.args[0], wavelengths
                        )
                        material.reset_mock()

                    expected = []
                    for wl in wavelengths:
                        indices = [1.0, film_index(wl), 1.3, film_index(wl), 1.4]
                        s, p = (
                            coh_tmm(pol, indices, thicknesses[0], angle, wl)
                            for pol in ("s", "p")
                        )
                        r = 0.5 * (s["R"] + p["R"])
                        t = 0.5 * (s["T"] + p["T"])
                        expected.append((r, t, 1 - r - t))
                    np.testing.assert_allclose(
                        spectrum,
                        np.broadcast_to(expected, (101, len(wavelengths), 3)),
                        rtol=1e-12,
                        atol=1e-13,
                    )


class TestDifferentiableCoherentTmmSNormal(ExactValueErrorMixin, unittest.TestCase):
    def test_single_lossless_interface_matches_fresnel_equations(self):
        # given
        incident_index = 1.0
        substrate_index = 4.0
        wavelengths = torch.tensor([5.0, 8.0], dtype=torch.float64)
        layer_indices, thicknesses = single_interface_indices_and_thicknesses(
            incident_index, substrate_index, num_wavelengths=2
        )
        expected_reflectance = (
            (incident_index - substrate_index) / (incident_index + substrate_index)
        ) ** 2
        expected_transmittance = 1.0 - expected_reflectance

        # when
        result = differentiable_coherent_tmm_s_normal(
            layer_indices, thicknesses, wavelengths
        )

        # then
        self.assertIsInstance(result, ReflectanceTransmittanceAbsorptance)
        torch.testing.assert_close(
            result.reflectance,
            torch.full((2,), expected_reflectance, dtype=torch.float64),
        )
        torch.testing.assert_close(
            result.transmittance,
            torch.full((2,), expected_transmittance, dtype=torch.float64),
        )
        torch.testing.assert_close(
            result.absorptance,
            torch.zeros(2, dtype=torch.float64),
        )

    def test_matches_production_unpolarized_tmm_at_normal_incidence(self):
        # given
        aliases = ["incident", "layer_a", "layer_b", "substrate"]
        index_values = [1.0, 2.35 + 0.0j, 4.0 + 0.05j, 3.4 + 0.0j]
        refractive_indices = {
            alias: constant_index(value) for alias, value in zip(aliases, index_values)
        }
        thicknesses = [np.inf, 0.42, 0.31, np.inf]
        functions_row = np.array(
            [refractive_indices[alias] for alias in aliases], dtype=object
        )
        production = unpolarized_RT_vec(
            functions_row[np.newaxis, :],
            np.array([thicknesses], dtype=float),
            th_0=0.0,
            wavelengths=WAVELENGTHS_UM,
            device="cpu",
        )
        production_reflectance = production["R"][0, :, 0]
        production_transmittance = production["T"][0, :, 0]

        num_wavelengths = WAVELENGTHS_UM.shape[0]
        layer_indices = torch.tensor(
            [index_values] * num_wavelengths, dtype=torch.cdouble
        )
        thickness_tensor = torch.tensor(
            [thicknesses] * num_wavelengths, dtype=torch.float64
        )
        wavelength_tensor = torch.tensor(WAVELENGTHS_UM, dtype=torch.float64)

        # when
        result = differentiable_coherent_tmm_s_normal(
            layer_indices, thickness_tensor, wavelength_tensor
        )

        # then
        np.testing.assert_allclose(
            result.reflectance.numpy(), production_reflectance, atol=1e-10
        )
        np.testing.assert_allclose(
            result.transmittance.numpy(), production_transmittance, atol=1e-10
        )

    def test_gradient_flows_to_interior_thicknesses(self):
        # given
        index_values = [1.0, 4.0 + 0.05j, 2.35 + 0.2j, 3.4 + 0.0j]
        num_wavelengths = 5
        layer_indices = torch.tensor(
            [index_values] * num_wavelengths, dtype=torch.cdouble
        )
        interior = torch.tensor([0.4, 0.25], dtype=torch.float64, requires_grad=True)
        infinity_column = torch.full(
            (num_wavelengths, 1), float("inf"), dtype=torch.float64
        )
        thicknesses = torch.cat(
            [
                infinity_column,
                interior.unsqueeze(0).expand(num_wavelengths, -1),
                infinity_column,
            ],
            dim=1,
        )
        wavelengths = torch.linspace(3.0, 14.0, num_wavelengths, dtype=torch.float64)

        # when
        result = differentiable_coherent_tmm_s_normal(
            layer_indices, thicknesses, wavelengths
        )
        result.absorptance.mean().backward()

        # then
        self.assertIsNotNone(interior.grad)
        self.assertTrue(bool(torch.isfinite(interior.grad).all()))
        self.assertGreater(float(interior.grad.abs().sum()), 0.0)

    def test_thickness_gradient_matches_central_finite_difference(self):
        # given
        index_values = [1.0, 4.0 + 0.05j, 2.35 + 0.2j, 3.4 + 0.0j]
        num_wavelengths = 4
        layer_indices = torch.tensor(
            [index_values] * num_wavelengths, dtype=torch.cdouble
        )
        wavelengths = torch.linspace(3.0, 14.0, num_wavelengths, dtype=torch.float64)
        base_interior = torch.tensor([0.4, 0.25], dtype=torch.float64)

        def mean_absorptance(interior_thicknesses):
            infinity_column = torch.full(
                (num_wavelengths, 1), float("inf"), dtype=torch.float64
            )
            thicknesses = torch.cat(
                [
                    infinity_column,
                    interior_thicknesses.unsqueeze(0).expand(num_wavelengths, -1),
                    infinity_column,
                ],
                dim=1,
            )
            return differentiable_coherent_tmm_s_normal(
                layer_indices, thicknesses, wavelengths
            ).absorptance.mean()

        interior = base_interior.clone().requires_grad_(True)

        # when
        mean_absorptance(interior).backward()
        step = 1e-6
        finite_difference = torch.empty_like(base_interior)
        for index in range(base_interior.numel()):
            perturbation = torch.zeros_like(base_interior)
            perturbation[index] = step
            forward = mean_absorptance(base_interior + perturbation)
            backward = mean_absorptance(base_interior - perturbation)
            finite_difference[index] = (forward - backward) / (2 * step)

        # then
        torch.testing.assert_close(
            interior.grad, finite_difference, atol=1e-5, rtol=1e-4
        )

    def test_real_valued_indices_are_cast_to_complex_and_match_complex_input(self):
        # given
        index_values = [1.0, 4.0, 3.4]
        num_wavelengths = 4
        real_indices = torch.tensor(
            [index_values] * num_wavelengths, dtype=torch.float64
        )
        complex_indices = torch.tensor(
            [index_values] * num_wavelengths, dtype=torch.cdouble
        )
        thicknesses = torch.tensor(
            [[float("inf"), 0.3, float("inf")]] * num_wavelengths, dtype=torch.float64
        )
        wavelengths = torch.linspace(3.0, 14.0, num_wavelengths, dtype=torch.float64)

        # when
        real_result = differentiable_coherent_tmm_s_normal(
            real_indices, thicknesses, wavelengths
        )
        complex_result = differentiable_coherent_tmm_s_normal(
            complex_indices, thicknesses, wavelengths
        )

        # then
        self.assertEqual(real_result.reflectance.dtype, torch.float64)
        torch.testing.assert_close(real_result.reflectance, complex_result.reflectance)
        torch.testing.assert_close(
            real_result.transmittance, complex_result.transmittance
        )

    def test_highly_absorbing_layer_clamps_imaginary_phase(self):
        # given
        index_values = [1.0, 5.0 + 40.0j, 3.4 + 0.0j]
        num_wavelengths = 3
        layer_indices = torch.tensor(
            [index_values] * num_wavelengths, dtype=torch.cdouble
        )
        thicknesses = torch.tensor(
            [[float("inf"), 2.0, float("inf")]] * num_wavelengths, dtype=torch.float64
        )
        wavelengths = torch.tensor([3.0, 5.0, 8.0], dtype=torch.float64)

        # when
        result = differentiable_coherent_tmm_s_normal(
            layer_indices, thicknesses, wavelengths
        )

        # then
        self.assertTrue(bool(torch.isfinite(result.reflectance).all()))
        self.assertTrue(bool(torch.isfinite(result.transmittance).all()))
        torch.testing.assert_close(
            result.transmittance,
            torch.zeros(num_wavelengths, dtype=torch.float64),
            atol=1e-9,
            rtol=0.0,
        )

    def test_clamped_regime_matches_production_backend(self):
        # given
        index_values = [1.0, 5.0 + 40.0j, 3.4 + 0.0j]
        thicknesses = [np.inf, 5.0, np.inf]
        functions_row = np.array(
            [constant_index(value) for value in index_values], dtype=object
        )
        production = unpolarized_RT_vec(
            functions_row[np.newaxis, :],
            np.array([thicknesses], dtype=float),
            th_0=0.0,
            wavelengths=WAVELENGTHS_UM,
            device="cpu",
        )
        production_reflectance = production["R"][0, :, 0]
        production_transmittance = production["T"][0, :, 0]

        num_wavelengths = WAVELENGTHS_UM.shape[0]
        layer_indices = torch.tensor(
            [index_values] * num_wavelengths, dtype=torch.cdouble
        )
        thickness_tensor = torch.tensor(
            [thicknesses] * num_wavelengths, dtype=torch.float64
        )
        wavelength_tensor = torch.tensor(WAVELENGTHS_UM, dtype=torch.float64)

        # when
        result = differentiable_coherent_tmm_s_normal(
            layer_indices, thickness_tensor, wavelength_tensor
        )

        # then
        np.testing.assert_allclose(
            result.reflectance.numpy(), production_reflectance, atol=1e-10
        )
        np.testing.assert_allclose(
            result.transmittance.numpy(), production_transmittance, atol=1e-10
        )

    def test_mismatched_shapes_raise_value_error(self):
        # given
        layer_indices = torch.ones((2, 3), dtype=torch.cdouble)
        thicknesses = torch.ones((2, 4), dtype=torch.float64)
        wavelengths = torch.ones(2, dtype=torch.float64)

        # when & then
        self.assert_raises_value_error_with_message(
            "layer_indices and layer_thicknesses must have matching shapes.",
            lambda: differentiable_coherent_tmm_s_normal(
                layer_indices, thicknesses, wavelengths
            ),
        )

    def test_non_two_dimensional_indices_raise_value_error(self):
        # given
        layer_indices = torch.ones((2, 3, 2), dtype=torch.cdouble)
        thicknesses = torch.ones((2, 3, 2), dtype=torch.float64)
        wavelengths = torch.ones(2, dtype=torch.float64)

        # when & then
        self.assert_raises_value_error_with_message(
            "layer_indices must be a 2D (stack, layer) tensor.",
            lambda: differentiable_coherent_tmm_s_normal(
                layer_indices, thicknesses, wavelengths
            ),
        )

    def test_single_layer_stack_raises_value_error(self):
        # given
        layer_indices = torch.ones((2, 1), dtype=torch.cdouble)
        thicknesses = torch.ones((2, 1), dtype=torch.float64)
        wavelengths = torch.ones(2, dtype=torch.float64)

        # when & then
        self.assert_raises_value_error_with_message(
            "Each stack must contain at least two layers.",
            lambda: differentiable_coherent_tmm_s_normal(
                layer_indices, thicknesses, wavelengths
            ),
        )

    def test_wavelength_shape_mismatch_raises_value_error(self):
        # given
        layer_indices = torch.ones((2, 3), dtype=torch.cdouble)
        thicknesses = torch.ones((2, 3), dtype=torch.float64)
        wavelengths = torch.ones(5, dtype=torch.float64)

        # when & then
        self.assert_raises_value_error_with_message(
            "wavelengths_um must have shape (num_stacks,).",
            lambda: differentiable_coherent_tmm_s_normal(
                layer_indices, thicknesses, wavelengths
            ),
        )

    def test_long_opaque_stack_reaches_fresnel_limit_on_both_backends(self):
        indices = torch.tensor([[1, *([1 + 6j] * 30), 1.5]], dtype=torch.cdouble)
        thicknesses = torch.tensor(
            [[np.inf, *([2.0] * 30), np.inf]], dtype=torch.float64
        )
        wavelengths = torch.tensor([1.55], dtype=torch.float64)
        result = differentiable_coherent_tmm_s_normal(indices, thicknesses, wavelengths)
        reference = abs((1 - (1 + 6j)) / (1 + (1 + 6j))) ** 2
        self.assertAlmostEqual(result.reflectance.item(), reference, places=13)
        self.assertLess(result.transmittance.item(), 1e-28)
        vectorized = unpolarized_RT_vec(
            indices.numpy(), thicknesses.numpy(), 0, wavelengths.numpy()
        )
        np.testing.assert_allclose(vectorized["R"], reference, atol=1e-13)
        np.testing.assert_allclose(vectorized["T"], 0, atol=1e-28)

    def test_index_and_wavelength_gradients_match_finite_differences(self):
        indices = torch.tensor(
            [[1.0, 2.0, 1.5]], dtype=torch.float64, requires_grad=True
        )
        wavelengths = torch.tensor([1.55], dtype=torch.float64, requires_grad=True)
        thicknesses = torch.tensor([[np.inf, 0.31, np.inf]], dtype=torch.float64)

        def reflectance(n, wl):
            return differentiable_coherent_tmm_s_normal(
                n, thicknesses, wl
            ).reflectance.sum()

        gradients = torch.autograd.grad(
            reflectance(indices, wavelengths), (indices, wavelengths)
        )
        step = 1e-6
        for value, gradient in zip((indices, wavelengths), gradients):
            for i in range(value.numel()):
                delta = torch.zeros_like(value)
                delta.flatten()[i] = step
                if value is indices:
                    diff = reflectance(indices + delta, wavelengths) - reflectance(
                        indices - delta, wavelengths
                    )
                else:
                    diff = reflectance(indices, wavelengths + delta) - reflectance(
                        indices, wavelengths - delta
                    )
                self.assertAlmostEqual(
                    gradient.flatten()[i].item(), diff.item() / (2 * step), places=7
                )

    def test_complex_index_and_wavelength_gradients_match_scalar_finite_differences(
        self,
    ) -> None:
        # given
        indices = np.array([1.2 + 0.02j, 2.4 + 0.14j, 1.9 + 0.06j, 1.45 + 0.03j])
        wavelength = 1.55
        thicknesses = np.array([np.inf, 0.18, 0.31, np.inf])
        step = 1e-6

        def reference(index_row: NDArray[np.complex128], wavelength_um: float) -> float:
            return float(coh_tmm("s", index_row, thicknesses, 0.0, wavelength_um)["T"])

        expected = np.empty_like(indices)
        for position in range(indices.size):
            change = np.zeros_like(indices)
            change[position] = step
            real_slope = (
                reference(indices + change, wavelength)
                - reference(indices - change, wavelength)
            ) / (2 * step)
            imaginary_slope = (
                reference(indices + 1j * change, wavelength)
                - reference(indices - 1j * change, wavelength)
            ) / (2 * step)
            expected[position] = real_slope + 1j * imaginary_slope
        wavelength_slope = (
            reference(indices, wavelength + step)
            - reference(indices, wavelength - step)
        ) / (2 * step)
        index_tensor = torch.tensor(indices[None, :], requires_grad=True)
        wavelength_tensor = torch.tensor(
            [wavelength], dtype=torch.float64, requires_grad=True
        )

        # when
        spectrum = differentiable_coherent_tmm_s_normal(
            index_tensor, torch.from_numpy(thicknesses[None, :]), wavelength_tensor
        )
        index_gradient, wavelength_gradient = torch.autograd.grad(
            spectrum.transmittance.sum(), (index_tensor, wavelength_tensor)
        )

        # then
        self.assertEqual(index_gradient.shape, (1, indices.size))
        self.assertEqual(wavelength_gradient.shape, (1,))
        np.testing.assert_allclose(
            index_gradient.numpy()[0], expected, rtol=2e-7, atol=2e-9
        )
        self.assertAlmostEqual(wavelength_gradient.item(), wavelength_slope, places=8)

    def test_result_dtype_and_batch_size_are_pinned(self):
        # given
        num_wavelengths = 4
        layer_indices = torch.tensor(
            [[1.0, 4.0 + 0.05j, 3.4]] * num_wavelengths, dtype=torch.complex64
        )
        thicknesses = torch.tensor(
            [[float("inf"), 0.3, float("inf")]] * num_wavelengths, dtype=torch.float32
        )
        wavelengths = torch.linspace(3.0, 14.0, num_wavelengths, dtype=torch.float64)

        # when
        result = differentiable_coherent_tmm_s_normal(
            layer_indices, thicknesses, wavelengths
        )

        # then
        self.assertEqual(list(result.batch_size), [num_wavelengths])
        self.assertEqual(result.reflectance.dtype, torch.float64)
        self.assertEqual(result.transmittance.dtype, torch.float64)
        self.assertEqual(result.absorptance.dtype, torch.float64)
        self.assertEqual(tuple(result.reflectance.shape), (num_wavelengths,))

    def test_clamp_bounds_absorptance_for_diverging_phase(self):
        # given
        num_wavelengths = 2
        moderate_indices = torch.tensor(
            [[1.0, 5.0 + 40.0j, 3.4]] * num_wavelengths, dtype=torch.cdouble
        )
        thin_thicknesses = torch.tensor(
            [[float("inf"), 0.2, float("inf")]] * num_wavelengths, dtype=torch.float64
        )
        thick_thicknesses = torch.tensor(
            [[float("inf"), 12.0, float("inf")]] * num_wavelengths, dtype=torch.float64
        )
        wavelengths = torch.tensor([3.0, 5.0], dtype=torch.float64)

        # when
        thin_result = differentiable_coherent_tmm_s_normal(
            moderate_indices, thin_thicknesses, wavelengths
        )
        thick_result = differentiable_coherent_tmm_s_normal(
            moderate_indices, thick_thicknesses, wavelengths
        )

        # then
        self.assertTrue(bool(torch.isfinite(thick_result.reflectance).all()))
        self.assertTrue(bool(torch.isfinite(thick_result.transmittance).all()))
        self.assertTrue(bool(torch.isfinite(thick_result.absorptance).all()))
        torch.testing.assert_close(
            thick_result.reflectance,
            thin_result.reflectance,
            atol=1e-9,
            rtol=0.0,
        )
        torch.testing.assert_close(
            thick_result.transmittance,
            torch.zeros_like(thick_result.transmittance),
            atol=1e-9,
            rtol=0.0,
        )


class TestDifferentiableUnpolarizedRtaNorm(ExactValueErrorMixin, unittest.TestCase):
    def _example_functions_and_thicknesses(self):
        index_values = [1.0, 2.35 + 0.0j, 4.0 + 0.05j, 3.4 + 0.0j]
        functions = np.array(
            [constant_index(value) for value in index_values], dtype=object
        )
        thicknesses = np.array([np.inf, 0.42, 0.31, np.inf], dtype=float)
        return functions, thicknesses

    def test_matches_production_backend_within_tolerance(self):
        # given
        functions, thicknesses = self._example_functions_and_thicknesses()
        production = unpolarized_RT_vec(
            functions[np.newaxis, :],
            thicknesses[np.newaxis, :],
            th_0=0.0,
            wavelengths=WAVELENGTHS_UM,
            device="cpu",
        )
        expected_reflectance = production["R"][0, :, 0]
        expected_transmittance = production["T"][0, :, 0]
        expected_absorptance = 1.0 - expected_reflectance - expected_transmittance

        # when
        result = differentiable_unpolarized_rta_norm(
            functions[np.newaxis, :],
            thicknesses[np.newaxis, :],
            list(WAVELENGTHS_UM),
            device="cpu",
        )

        # then
        self.assertEqual(result.shape, (1, WAVELENGTHS_UM.shape[0], 3))
        np.testing.assert_allclose(result[0, :, 0], expected_reflectance, atol=1e-10)
        np.testing.assert_allclose(result[0, :, 1], expected_transmittance, atol=1e-10)
        np.testing.assert_allclose(result[0, :, 2], expected_absorptance, atol=1e-10)

    def test_one_dimensional_inputs_are_promoted_to_single_stack(self):
        # given
        functions, thicknesses = self._example_functions_and_thicknesses()

        # when
        result = differentiable_unpolarized_rta_norm(
            functions, thicknesses, list(WAVELENGTHS_UM), device="cpu"
        )

        # then
        self.assertEqual(result.shape, (1, WAVELENGTHS_UM.shape[0], 3))

    def test_multiple_dispersive_stacks_preserve_their_own_wavelength_spectra(
        self,
    ) -> None:
        # given
        wavelengths = np.array([1.2, 2.5, 4.8])

        def film(
            wavelength: NDArray[np.float64] | float,
        ) -> NDArray[np.complex128] | complex:
            return 1.8 + 0.05 * wavelength + 0.09j

        materials = np.array([[1.0, film, 1.45], [1.3, 2.7, film]], dtype=object)
        thicknesses = np.array([[np.inf, 0.14, np.inf], [np.inf, 0.42, np.inf]])
        expected = np.empty((2, 3, 3))
        for row, stack in enumerate(materials):
            for column, wavelength in enumerate(wavelengths):
                indices = [
                    value(wavelength) if callable(value) else value for value in stack
                ]
                reference = coh_tmm("s", indices, thicknesses[row], 0.0, wavelength)
                expected[row, column] = (
                    reference["R"],
                    reference["T"],
                    1 - reference["R"] - reference["T"],
                )

        # when
        result = differentiable_unpolarized_rta_norm(
            materials,
            thicknesses,
            wavelengths,
            device="cpu",
        )

        # then
        self.assertEqual(result.shape, expected.shape)
        np.testing.assert_allclose(result, expected, rtol=1e-13, atol=1e-13)

    def test_mismatched_shapes_raise_value_error(self):
        # given
        functions = np.array([constant_index(1.0), constant_index(2.0)], dtype=object)
        thicknesses = np.array([np.inf, 0.3, np.inf], dtype=float)

        # when & then
        self.assert_raises_value_error_with_message(
            "refractive_index_functions and thickness_lists must have matching shapes.",
            lambda: differentiable_unpolarized_rta_norm(
                functions, thicknesses, list(WAVELENGTHS_UM), device="cpu"
            ),
        )

    def test_scalar_valued_index_function_is_broadcast_and_matches_production(self):
        # given
        scalar_functions = np.array(
            [lambda wl: 1.0, lambda wl: 3.4, lambda wl: 1.5], dtype=object
        )
        thicknesses = np.array([np.inf, 0.5, np.inf], dtype=float)
        wavelengths = [3.0, 5.0, 8.0, 11.0]
        production = unpolarized_RT_vec(
            scalar_functions[np.newaxis, :],
            thicknesses[np.newaxis, :],
            th_0=0.0,
            wavelengths=np.array(wavelengths, dtype=float),
            device="cpu",
        )
        expected_reflectance = production["R"][0, :, 0]

        # when
        result = differentiable_unpolarized_rta_norm(
            scalar_functions, thicknesses, wavelengths, device="cpu"
        )

        # then
        self.assertEqual(result.shape, (1, len(wavelengths), 3))
        np.testing.assert_allclose(result[0, :, 0], expected_reflectance, atol=1e-10)


if __name__ == "__main__":
    unittest.main()

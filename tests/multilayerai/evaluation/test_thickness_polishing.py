import unittest

import numpy as np
import torch

from multilayerai.evaluation.thickness_polishing import (
    polish_thicknesses,
    simulate_stack,
)
from multilayerai.tmm_vectorized.differentiable_tmm import build_layer_index_tensor
from multilayerai.utils.tmm import compute_rta_norm

WAVELENGTHS_UM = np.linspace(3.0, 14.0, 12)


def constant_index(value: complex):
    return lambda wavelengths: value


def build_flat_index_tensor(index_values):
    functions_row = np.empty((1, len(index_values)), dtype=object)
    for position, value in enumerate(index_values):
        functions_row[0, position] = constant_index(value)
    index_tensor = build_layer_index_tensor(functions_row, WAVELENGTHS_UM, "cpu")
    return functions_row, index_tensor.permute(0, 2, 1).reshape(
        len(WAVELENGTHS_UM), len(index_values)
    )


class TestSimulateStack(unittest.TestCase):
    def test_simulate_stack_matches_vectorized_backend(self):
        # given: Air | Ge-like film | Air
        index_values = [1.0 + 0.0j, 4.0 + 0.1j, 1.0 + 0.0j]
        functions_row, index_tensor_flat = build_flat_index_tensor(index_values)
        interior = torch.tensor([0.3], dtype=torch.float64)
        wavelengths = torch.tensor(WAVELENGTHS_UM, dtype=torch.float64)
        thickness_row = np.array([[np.inf, 0.3, np.inf]])
        expected = compute_rta_norm(
            functions_row, thickness_row, WAVELENGTHS_UM, device="cpu"
        )[0]

        # when
        simulated = simulate_stack(
            index_tensor_flat, interior, wavelengths, len(WAVELENGTHS_UM)
        )

        # then
        self.assertEqual(simulated.shape, (len(WAVELENGTHS_UM), 3))
        np.testing.assert_allclose(simulated.numpy(), expected, atol=1e-8)

    def test_simulate_stack_conserves_energy(self):
        # given
        _, index_tensor_flat = build_flat_index_tensor(
            [1.0 + 0.0j, 3.4 + 0.05j, 1.5 + 0.0j]
        )
        interior = torch.tensor([0.2], dtype=torch.float64)
        wavelengths = torch.tensor(WAVELENGTHS_UM, dtype=torch.float64)

        # when
        simulated = simulate_stack(
            index_tensor_flat, interior, wavelengths, len(WAVELENGTHS_UM)
        )

        # then
        np.testing.assert_allclose(simulated.sum(dim=-1).numpy(), 1.0, atol=1e-10)


class TestPolishThicknesses(unittest.TestCase):
    def test_polish_recovers_target_thickness_and_reduces_l1(self):
        # given: the target spectrum is produced by thickness 0.3; start at 0.15
        index_values = [1.0 + 0.0j, 4.0 + 0.1j, 1.0 + 0.0j]
        _, index_tensor_flat = build_flat_index_tensor(index_values)
        wavelengths = torch.tensor(WAVELENGTHS_UM, dtype=torch.float64)
        target_interior = torch.tensor([0.3], dtype=torch.float64)
        target_rta = simulate_stack(
            index_tensor_flat, target_interior, wavelengths, len(WAVELENGTHS_UM)
        )
        initial = np.array([0.15])
        initial_l1 = float(
            (
                simulate_stack(
                    index_tensor_flat,
                    torch.tensor(initial, dtype=torch.float64),
                    wavelengths,
                    len(WAVELENGTHS_UM),
                )
                - target_rta
            )
            .abs()
            .mean()
        )

        # when
        result = polish_thicknesses(
            index_tensor_flat=index_tensor_flat,
            initial_interior_um=initial,
            target_rta=target_rta,
            wavelengths=wavelengths,
            t_min_um=0.01,
            t_max_um=0.5,
            num_steps=200,
            learning_rate=0.05,
        )

        # then
        returned_spectrum = simulate_stack(
            index_tensor_flat,
            torch.tensor(result.thicknesses_um, dtype=torch.float64),
            wavelengths,
            len(WAVELENGTHS_UM),
        )
        self.assertAlmostEqual(
            result.l1, float((returned_spectrum - target_rta).abs().mean()), places=12
        )
        self.assertLess(result.l1, initial_l1)
        self.assertLess(result.l1, 0.02)
        self.assertEqual(len(result.thicknesses_um), 1)
        self.assertAlmostEqual(result.thicknesses_um[0], 0.3, delta=0.03)

    def test_one_step_can_improve_the_initial_stack(self):
        _, indices = build_flat_index_tensor([1.0, 4.0 + 0.1j, 1.0])
        wavelengths = torch.tensor(WAVELENGTHS_UM, dtype=torch.float64)

        def spectrum(thickness):
            return simulate_stack(
                indices,
                wavelengths.new_tensor([thickness]),
                wavelengths,
                len(wavelengths),
            )

        target = spectrum(0.3)
        initial = 0.15
        result = polish_thicknesses(
            indices,
            np.array([initial]),
            target,
            wavelengths,
            t_min_um=0.01,
            t_max_um=0.5,
            num_steps=1,
            learning_rate=0.05,
        )
        self.assertLess(result.l1, float((spectrum(initial) - target).abs().mean()))
        self.assertAlmostEqual(
            result.l1,
            float((spectrum(result.thicknesses_um[0]) - target).abs().mean()),
            places=12,
        )

    def test_polish_keeps_exact_bound_and_handles_narrow_interval(self):
        _, indices = build_flat_index_tensor([1.0, 4.0 + 0.1j, 1.0])
        wavelengths = torch.tensor(WAVELENGTHS_UM, dtype=torch.float64)
        lower, upper = 0.2, 0.20000001
        target = simulate_stack(
            indices, wavelengths.new_tensor([lower]), wavelengths, len(wavelengths)
        )
        result = polish_thicknesses(
            indices, np.array([lower]), target, wavelengths, lower, upper, 2, 0.05
        )
        self.assertEqual(result.l1, 0.0)
        self.assertEqual(result.thicknesses_um, [lower])

    def test_boundary_only_polish_reports_interface_loss(self):
        _, indices = build_flat_index_tensor([1.0, 1.5])
        wavelengths = torch.tensor(WAVELENGTHS_UM, dtype=torch.float64)
        target = simulate_stack(
            indices, wavelengths.new_empty(0), wavelengths, len(wavelengths)
        )
        result = polish_thicknesses(
            indices, np.empty(0), target, wavelengths, 0.01, 0.5, 1, 0.05
        )
        self.assertEqual(result.l1, 0.0)
        self.assertEqual(result.thicknesses_um, [])

    def test_polish_respects_thickness_bounds(self):
        # given
        _, index_tensor_flat = build_flat_index_tensor(
            [1.0 + 0.0j, 4.0 + 0.1j, 2.0 + 0.2j, 1.0 + 0.0j]
        )
        wavelengths = torch.tensor(WAVELENGTHS_UM, dtype=torch.float64)
        target_rta = torch.zeros((len(WAVELENGTHS_UM), 3), dtype=torch.float64)
        target_rta[:, 0] = 1.0

        # when
        result = polish_thicknesses(
            index_tensor_flat=index_tensor_flat,
            initial_interior_um=np.array([0.05, 0.45]),
            target_rta=target_rta,
            wavelengths=wavelengths,
            t_min_um=0.01,
            t_max_um=0.5,
            num_steps=50,
            learning_rate=0.2,
        )

        # then
        for thickness in result.thicknesses_um:
            self.assertGreaterEqual(thickness, 0.01)
            self.assertLessEqual(thickness, 0.5)

    def test_polish_clips_out_of_bounds_initial_thicknesses(self):
        # given: an initial thickness above t_max must not produce NaN logits
        _, index_tensor_flat = build_flat_index_tensor(
            [1.0 + 0.0j, 4.0 + 0.1j, 1.0 + 0.0j]
        )
        wavelengths = torch.tensor(WAVELENGTHS_UM, dtype=torch.float64)
        target_rta = simulate_stack(
            index_tensor_flat,
            torch.tensor([0.25], dtype=torch.float64),
            wavelengths,
            len(WAVELENGTHS_UM),
        )

        # when
        result = polish_thicknesses(
            index_tensor_flat=index_tensor_flat,
            initial_interior_um=np.array([0.9]),
            target_rta=target_rta,
            wavelengths=wavelengths,
            t_min_um=0.01,
            t_max_um=0.5,
            num_steps=5,
            learning_rate=0.05,
        )

        # then
        self.assertTrue(np.isfinite(result.l1))
        self.assertLessEqual(result.thicknesses_um[0], 0.5)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()

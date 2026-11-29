import unittest
from typing import Tuple
from unittest.mock import MagicMock, patch

import torch

from multilayerai.model.abstract_inverse_designer import (
    InverseDesignerDecodeOutput,
    InverseDesignerStepOutput,
)
from multilayerai.training.per_target.policy_diagnostics import (
    _build_current_states,
    _build_thickness_token_mask,
    _compute_beta_entropy,
    _compute_beta_kl,
    _masked_material_distribution,
    compute_policy_diagnostics,
)


class DiagnosticDataset:
    num_tokens = 5
    padding_idx = 0
    start_of_structure_idx = 1
    end_of_structure_idx = 2
    materials_to_indices = {"Air": 3}


def build_decode_output(all_padding: bool = False) -> InverseDesignerDecodeOutput:
    materials = torch.tensor(
        [[[3, 4, 2], [3, 0, 0]]],
        dtype=torch.long,
    )
    if all_padding:
        materials.fill_(DiagnosticDataset.padding_idx)
    thicknesses = torch.tensor(
        [[[0.10, 0.20, 0.30], [0.40, 0.50, 0.60]]],
        dtype=torch.float32,
    )
    zeros = torch.zeros_like(thicknesses)
    return InverseDesignerDecodeOutput(
        materials=materials,
        thicknesses=thicknesses.clone(),
        thicknesses_state=thicknesses,
        log_prob_mat=zeros.clone(),
        log_prob_thick=zeros.clone(),
        log_prob_thick_state=zeros.clone(),
        entropy=zeros.clone(),
        entropy_state=zeros.clone(),
        is_valid=torch.ones_like(thicknesses),
        batch_size=[1, 2],
    )


def build_action_mask() -> torch.Tensor:
    return torch.tensor(
        [
            [
                [0, 0, 0, 1, 1],
                [0, 0, 1, 1, 1],
                [1, 0, 1, 0, 1],
            ],
            [
                [0, 0, 0, 1, 1],
                [1, 0, 1, 1, 0],
                [1, 0, 1, 0, 1],
            ],
        ],
        dtype=torch.float32,
    )


def build_step_outputs() -> Tuple[InverseDesignerStepOutput, InverseDesignerStepOutput]:
    shape = (2, 3, DiagnosticDataset.num_tokens)
    policy_logits = torch.arange(30, dtype=torch.float32).reshape(shape) / 7.0 - 2.0
    reference_logits = torch.flip(policy_logits, dims=(-1,)) + 0.15
    policy_mu = torch.linspace(0.20, 0.70, 30).reshape(shape)
    reference_mu = torch.linspace(0.65, 0.25, 30).reshape(shape)
    policy_kappa = torch.linspace(2.0, 5.0, 30).reshape(shape)
    reference_kappa = torch.linspace(3.0, 4.5, 30).reshape(shape)
    zeros = torch.zeros((2, 3, 1), dtype=torch.float32)
    return (
        InverseDesignerStepOutput(
            material_logits=policy_logits,
            thickness_mu=policy_mu,
            thickness_kappa=policy_kappa,
            value=zeros.clone(),
            batch_size=[2, 3],
        ),
        InverseDesignerStepOutput(
            material_logits=reference_logits,
            thickness_mu=reference_mu,
            thickness_kappa=reference_kappa,
            value=zeros.clone(),
            batch_size=[2, 3],
        ),
    )


def build_model(
    output: InverseDesignerStepOutput,
    training: bool,
    device: torch.device = torch.device("cpu"),
) -> torch.nn.Module:
    model = torch.nn.Module()
    model.register_buffer("thin_film_mask", None, persistent=False)
    model.register_buffer("substrate_mask", None, persistent=False)
    model.register_parameter(
        "device_anchor",
        torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float32, device=device)),
    )
    model.forward = MagicMock(return_value=output)
    model.train(training)
    return model


class TestPolicyDiagnosticHelpers(unittest.TestCase):
    def test_current_states_prepend_boundary_and_shift_actions(self) -> None:
        # given
        action_materials = torch.tensor([[3, 4, 2], [3, 0, 0]])
        action_thicknesses = torch.tensor(
            [[0.10, 0.20, 0.30], [0.40, 0.50, 0.60]], dtype=torch.float64
        )

        # when
        materials, thicknesses = _build_current_states(
            action_materials=action_materials,
            action_thicknesses=action_thicknesses,
            start_of_structure_idx=1,
            boundary_thickness_um=0.30,
        )

        # then
        torch.testing.assert_close(
            materials,
            torch.tensor([[1, 3, 4], [1, 3, 0]], dtype=torch.long),
        )
        torch.testing.assert_close(
            thicknesses,
            torch.tensor([[0.30, 0.10, 0.20], [0.30, 0.40, 0.50]], dtype=torch.float64),
        )

    def test_current_states_preserve_non_cpu_device_placement(self) -> None:
        # given
        action_materials = torch.empty((2, 3), dtype=torch.long, device="meta")
        action_thicknesses = torch.empty((2, 3), dtype=torch.float32, device="meta")

        # when
        materials, thicknesses = _build_current_states(
            action_materials=action_materials,
            action_thicknesses=action_thicknesses,
            start_of_structure_idx=1,
            boundary_thickness_um=0.3,
        )

        # then
        self.assertEqual(materials.device, torch.device("meta"))
        self.assertEqual(thicknesses.device, torch.device("meta"))

    def test_masked_distribution_normalizes_only_allowed_tokens(self) -> None:
        # given
        logits = torch.tensor([[[0.0, 1.0, 2.0], [2.0, 1.0, 0.0]]])
        mask = torch.tensor([[[1, 0, 1], [0, 1, 1]]], dtype=torch.float32)
        expected_logits = logits.masked_fill(~mask.bool(), -torch.inf)
        expected = torch.distributions.Categorical(logits=expected_logits)

        # when
        log_probabilities, probabilities = _masked_material_distribution(logits, mask)

        # then
        torch.testing.assert_close(
            probabilities,
            torch.where(mask.bool(), expected.probs, torch.zeros_like(expected.probs)),
        )
        torch.testing.assert_close(
            log_probabilities,
            torch.where(
                mask.bool(), expected.logits, torch.zeros_like(expected.logits)
            ),
        )
        torch.testing.assert_close(
            probabilities.sum(dim=-1), torch.ones((1, 2), dtype=torch.float32)
        )

    def test_thickness_mask_excludes_boundaries_and_first_step(self) -> None:
        # given / when
        mask = _build_thickness_token_mask(
            sequence_length=3,
            number_of_tokens=5,
            padding_idx=0,
            start_of_structure_idx=1,
            end_of_structure_idx=2,
            device=torch.device("cpu"),
            dtype=torch.float64,
        )

        # then
        expected = torch.tensor(
            [
                [
                    [0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0, 1.0],
                    [0.0, 0.0, 0.0, 1.0, 1.0],
                ]
            ],
            dtype=torch.float64,
        )
        torch.testing.assert_close(mask, expected)

    def test_zero_length_thickness_mask_preserves_token_dimension(self) -> None:
        # given / when
        mask = _build_thickness_token_mask(
            sequence_length=0,
            number_of_tokens=5,
            padding_idx=0,
            start_of_structure_idx=1,
            end_of_structure_idx=2,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )

        # then
        self.assertEqual(mask.shape, (1, 0, 5))
        self.assertEqual(mask.dtype, torch.float32)

    def test_single_step_thickness_mask_contains_no_active_tokens(self) -> None:
        # given / when
        mask = _build_thickness_token_mask(
            sequence_length=1,
            number_of_tokens=5,
            padding_idx=0,
            start_of_structure_idx=1,
            end_of_structure_idx=2,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )

        # then
        self.assertEqual(mask.device, torch.device("cpu"))
        self.assertEqual(mask.shape, (1, 1, 5))
        self.assertEqual(mask.sum().item(), 0.0)

    def test_thickness_mask_preserves_non_cpu_device_placement(self) -> None:
        # given / when
        mask = _build_thickness_token_mask(
            sequence_length=2,
            number_of_tokens=5,
            padding_idx=0,
            start_of_structure_idx=1,
            end_of_structure_idx=2,
            device=torch.device("meta"),
            dtype=torch.float32,
        )

        # then
        self.assertEqual(mask.device, torch.device("meta"))
        self.assertEqual(mask.shape, (1, 2, 5))

    def test_beta_helpers_match_torch_distributions(self) -> None:
        # given
        policy_alpha = torch.tensor([[[2.0, 3.0], [1.5, 4.0]]])
        policy_beta = torch.tensor([[[3.0, 2.0], [2.5, 1.25]]])
        reference_alpha = torch.tensor([[[2.5, 2.0], [1.25, 3.5]]])
        reference_beta = torch.tensor([[[2.0, 2.5], [3.0, 1.5]]])
        policy_distribution = torch.distributions.Beta(policy_alpha, policy_beta)
        reference_distribution = torch.distributions.Beta(
            reference_alpha, reference_beta
        )

        # when
        entropy = _compute_beta_entropy(policy_alpha, policy_beta)
        divergence = _compute_beta_kl(
            policy_alpha=policy_alpha,
            policy_beta=policy_beta,
            reference_alpha=reference_alpha,
            reference_beta=reference_beta,
        )

        # then
        torch.testing.assert_close(entropy, policy_distribution.entropy())
        torch.testing.assert_close(
            divergence,
            torch.distributions.kl_divergence(
                policy_distribution, reference_distribution
            ),
        )


class TestPolicyDiagnosticsContract(unittest.TestCase):
    def setUp(self) -> None:
        self.dataset = DiagnosticDataset()
        self.decode_output = build_decode_output()
        self.action_mask = build_action_mask()
        self.policy_output, self.reference_output = build_step_outputs()
        self.target_rta = torch.tensor(
            [[0.1, 0.2, 0.7], [0.3, 0.4, 0.3]], dtype=torch.float64
        )

    def test_diagnostics_match_independent_joint_distributions_and_handoffs(
        self,
    ) -> None:
        # given
        model = build_model(self.policy_output, training=True)
        reference_model = build_model(self.reference_output, training=False)
        policy_grad_states = []
        reference_grad_states = []

        def policy_forward(**kwargs: torch.Tensor) -> InverseDesignerStepOutput:
            policy_grad_states.append(torch.is_grad_enabled())
            return self.policy_output

        def reference_forward(**kwargs: torch.Tensor) -> InverseDesignerStepOutput:
            reference_grad_states.append(torch.is_grad_enabled())
            return self.reference_output

        model.forward.side_effect = policy_forward
        reference_model.forward.side_effect = reference_forward
        policy_logits = self.policy_output.material_logits.masked_fill(
            ~self.action_mask.bool(), -torch.inf
        )
        reference_logits = self.reference_output.material_logits.masked_fill(
            ~self.action_mask.bool(), -torch.inf
        )
        policy_material = torch.distributions.Categorical(logits=policy_logits)
        reference_material = torch.distributions.Categorical(logits=reference_logits)
        policy_alpha = (
            self.policy_output.thickness_mu * self.policy_output.thickness_kappa
        )
        policy_beta = (
            1.0 - self.policy_output.thickness_mu
        ) * self.policy_output.thickness_kappa
        reference_alpha = (
            self.reference_output.thickness_mu * self.reference_output.thickness_kappa
        )
        reference_beta = (
            1.0 - self.reference_output.thickness_mu
        ) * self.reference_output.thickness_kappa
        policy_thickness = torch.distributions.Beta(policy_alpha, policy_beta)
        reference_thickness = torch.distributions.Beta(reference_alpha, reference_beta)
        thickness_mask = torch.ones_like(policy_material.probs)
        thickness_mask[..., self.dataset.padding_idx] = 0.0
        thickness_mask[..., self.dataset.start_of_structure_idx] = 0.0
        thickness_mask[..., self.dataset.end_of_structure_idx] = 0.0
        thickness_mask[:, 0, :] = 0.0
        expected_joint_entropy = policy_material.entropy() + torch.sum(
            policy_material.probs * policy_thickness.entropy() * thickness_mask,
            dim=-1,
        )
        expected_joint_kl = torch.distributions.kl_divergence(
            policy_material, reference_material
        ) + torch.sum(
            policy_material.probs
            * torch.distributions.kl_divergence(policy_thickness, reference_thickness)
            * thickness_mask,
            dim=-1,
        )
        active = self.decode_output.materials.reshape(2, 3) != self.dataset.padding_idx
        expected_entropy = float(expected_joint_entropy[active].mean().item())
        expected_kl = float(expected_joint_kl[active].mean().clamp(min=0.0).item())

        # when
        with patch(
            "multilayerai.training.per_target.policy_diagnostics."
            "build_inverse_designer_action_mask",
            return_value=self.action_mask,
        ) as action_mask_builder:
            diagnostics = compute_policy_diagnostics(
                model=model,
                reference_model=reference_model,
                decode_output=self.decode_output,
                target_rta=self.target_rta,
                target_dataset=self.dataset,
                t_min_um=0.1,
                t_max_um=0.5,
                min_eos_step=4,
            )

        # then
        self.assertAlmostEqual(diagnostics.policy_entropy, expected_entropy, places=6)
        self.assertAlmostEqual(diagnostics.reference_kl, expected_kl, places=6)
        self.assertEqual(policy_grad_states, [False])
        self.assertEqual(reference_grad_states, [False])
        self.assertTrue(model.training)
        self.assertFalse(reference_model.training)
        expected_materials = torch.tensor([[1, 3, 4], [1, 3, 0]])
        expected_thicknesses = torch.tensor(
            [[0.30, 0.10, 0.20], [0.30, 0.40, 0.50]], dtype=torch.float32
        )
        expected_targets = (
            self.target_rta.to(torch.float32).unsqueeze(0).expand(2, -1, -1)
        )
        for forward in (model.forward, reference_model.forward):
            kwargs = forward.call_args.kwargs
            torch.testing.assert_close(kwargs["rta_targets"], expected_targets)
            torch.testing.assert_close(kwargs["current_materials"], expected_materials)
            torch.testing.assert_close(
                kwargs["current_thicknesses"], expected_thicknesses
            )
            torch.testing.assert_close(kwargs["action_mask"], self.action_mask)
        mask_kwargs = action_mask_builder.call_args.kwargs
        torch.testing.assert_close(
            mask_kwargs.pop("current_materials"), expected_materials
        )
        self.assertEqual(
            mask_kwargs,
            {
                "num_tokens": 5,
                "padding_idx": 0,
                "start_of_structure_idx": 1,
                "end_of_structure_idx": 2,
                "air_material_idx": 3,
                "min_eos_step": 4,
                "dtype": torch.float32,
                "thin_film_mask": None,
                "substrate_mask": None,
            },
        )

    def test_diagnostics_move_inputs_to_the_policy_device_and_dtypes(self) -> None:
        # given
        device = torch.device("meta")
        model = build_model(self.policy_output, training=True, device=device)
        reference_model = build_model(
            self.reference_output, training=False, device=device
        )
        decode_output = build_decode_output()
        decode_output.materials = decode_output.materials.to(torch.int32)
        decode_output.thicknesses_state = decode_output.thicknesses_state.to(
            torch.float64
        )
        action_mask = torch.ones((2, 3, 5), dtype=torch.float32, device=device)

        def inspect_policy_handoff(**kwargs: torch.Tensor) -> InverseDesignerStepOutput:
            self.assertEqual(kwargs["rta_targets"].device, device)
            self.assertEqual(kwargs["rta_targets"].dtype, torch.float32)
            self.assertEqual(kwargs["current_materials"].device, device)
            self.assertEqual(kwargs["current_materials"].dtype, torch.long)
            self.assertEqual(kwargs["current_thicknesses"].device, device)
            self.assertEqual(kwargs["current_thicknesses"].dtype, torch.float32)
            self.assertEqual(kwargs["action_mask"].device, device)
            raise RuntimeError("policy handoff reached")

        model.forward.side_effect = inspect_policy_handoff

        # when / then
        with patch(
            "multilayerai.training.per_target.policy_diagnostics."
            "build_inverse_designer_action_mask",
            return_value=action_mask,
        ):
            with self.assertRaisesRegex(RuntimeError, "policy handoff reached"):
                compute_policy_diagnostics(
                    model=model,
                    reference_model=reference_model,
                    decode_output=decode_output,
                    target_rta=self.target_rta,
                    target_dataset=self.dataset,
                    t_min_um=0.1,
                    t_max_um=0.5,
                )

    def test_diagnostics_pass_policy_device_and_dtype_to_thickness_mask(self) -> None:
        # given
        device = torch.device("meta")
        shape = (2, 3, 5)
        output = InverseDesignerStepOutput(
            material_logits=torch.zeros(shape, dtype=torch.float64, device=device),
            thickness_mu=torch.full(shape, 0.5, dtype=torch.float64, device=device),
            thickness_kappa=torch.full(shape, 2.0, dtype=torch.float64, device=device),
            value=torch.zeros((2, 3, 1), dtype=torch.float64, device=device),
            batch_size=[2, 3],
        )
        model = build_model(output, training=True, device=device)
        reference_model = build_model(output.clone(), training=False, device=device)
        action_mask = torch.ones(shape, dtype=torch.float32, device=device)

        def inspect_mask_handoff(**kwargs: object) -> torch.Tensor:
            self.assertEqual(kwargs["device"], device)
            self.assertEqual(kwargs["dtype"], torch.float64)
            raise RuntimeError("mask handoff reached")

        # when / then
        with (
            patch(
                "multilayerai.training.per_target.policy_diagnostics."
                "build_inverse_designer_action_mask",
                return_value=action_mask,
            ),
            patch(
                "multilayerai.training.per_target.policy_diagnostics."
                "_build_thickness_token_mask",
                side_effect=inspect_mask_handoff,
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "mask handoff reached"):
                compute_policy_diagnostics(
                    model=model,
                    reference_model=reference_model,
                    decode_output=self.decode_output,
                    target_rta=self.target_rta,
                    target_dataset=self.dataset,
                    t_min_um=0.1,
                    t_max_um=0.5,
                )

    def test_diagnostics_restore_modes_when_reference_forward_fails(self) -> None:
        # given
        model = build_model(self.policy_output, training=True)
        reference_model = build_model(self.reference_output, training=False)
        reference_model.forward.side_effect = RuntimeError("reference failure")

        # when / then
        with patch(
            "multilayerai.training.per_target.policy_diagnostics."
            "build_inverse_designer_action_mask",
            return_value=self.action_mask,
        ) as action_mask_builder:
            with self.assertRaisesRegex(RuntimeError, "reference failure"):
                compute_policy_diagnostics(
                    model=model,
                    reference_model=reference_model,
                    decode_output=self.decode_output,
                    target_rta=self.target_rta,
                    target_dataset=self.dataset,
                    t_min_um=0.1,
                    t_max_um=0.5,
                )
        self.assertTrue(model.training)
        self.assertFalse(reference_model.training)
        self.assertEqual(action_mask_builder.call_args.kwargs["min_eos_step"], 3)

    def test_diagnostics_return_zero_when_every_action_is_padding(self) -> None:
        # given
        model = build_model(self.policy_output, training=True)
        reference_model = build_model(self.reference_output, training=False)

        # when
        with patch(
            "multilayerai.training.per_target.policy_diagnostics."
            "build_inverse_designer_action_mask",
            return_value=self.action_mask,
        ):
            diagnostics = compute_policy_diagnostics(
                model=model,
                reference_model=reference_model,
                decode_output=build_decode_output(all_padding=True),
                target_rta=self.target_rta,
                target_dataset=self.dataset,
                t_min_um=0.1,
                t_max_um=0.5,
            )

        # then
        self.assertEqual(diagnostics.policy_entropy, 0.0)
        self.assertEqual(diagnostics.reference_kl, 0.0)

    def test_diagnostics_clamp_negative_numerical_kl_to_zero(self) -> None:
        # given
        model = build_model(self.policy_output, training=True)
        reference_model = build_model(self.policy_output.clone(), training=False)
        negative_kl = -torch.ones_like(self.policy_output.thickness_mu)

        # when
        with (
            patch(
                "multilayerai.training.per_target.policy_diagnostics."
                "build_inverse_designer_action_mask",
                return_value=self.action_mask,
            ),
            patch(
                "multilayerai.training.per_target.policy_diagnostics._compute_beta_kl",
                return_value=negative_kl,
            ),
        ):
            diagnostics = compute_policy_diagnostics(
                model=model,
                reference_model=reference_model,
                decode_output=self.decode_output,
                target_rta=self.target_rta,
                target_dataset=self.dataset,
                t_min_um=0.1,
                t_max_um=0.5,
            )

        # then
        self.assertEqual(diagnostics.reference_kl, 0.0)


if __name__ == "__main__":
    unittest.main()

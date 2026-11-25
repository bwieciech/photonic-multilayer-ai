import unittest
from typing import Optional

import torch

from multilayerai.model.abstract_inverse_designer import (
    AbstractInverseDesigner,
    InverseDesignerDecodeOutput,
    InverseDesignerStepOutput,
)


class DummyInverseDesigner(AbstractInverseDesigner):
    def __init__(self, num_tokens: int):
        super().__init__()
        self.num_tokens = num_tokens

    def forward(
        self,
        rta_targets: torch.Tensor,
        current_materials: torch.Tensor,
        current_thicknesses: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
    ) -> InverseDesignerStepOutput:
        batch_size, seq_len = current_materials.shape
        device = rta_targets.device
        material_logits = torch.zeros(
            (batch_size, seq_len, self.num_tokens), device=device
        )
        thickness_mu = torch.full(
            (batch_size, seq_len, self.num_tokens), 0.5, device=device
        )
        thickness_kappa = torch.full(
            (batch_size, seq_len, self.num_tokens), 2.0, device=device
        )
        value = torch.zeros((batch_size, seq_len, 1), device=device)
        return InverseDesignerStepOutput(
            material_logits=material_logits,
            thickness_mu=thickness_mu,
            thickness_kappa=thickness_kappa,
            value=value,
        )

    def decode(
        self,
        rta_targets: torch.Tensor,
        greedy: bool,
        max_steps: int,
        num_samples: int = 1,
    ) -> InverseDesignerDecodeOutput:
        batch_size = rta_targets.shape[0]
        effective_samples = 1 if greedy else num_samples
        device = rta_targets.device
        materials = torch.zeros(
            (batch_size, effective_samples, max_steps),
            dtype=torch.int64,
            device=device,
        )
        thicknesses = torch.zeros(
            (batch_size, effective_samples, max_steps),
            dtype=torch.float32,
            device=device,
        )
        thicknesses_state = torch.zeros(
            (batch_size, effective_samples, max_steps),
            dtype=torch.float32,
            device=device,
        )
        log_prob_mat = torch.zeros(
            (batch_size, effective_samples, max_steps), device=device
        )
        log_prob_thick = torch.zeros(
            (batch_size, effective_samples, max_steps), device=device
        )
        log_prob_thick_state = torch.zeros(
            (batch_size, effective_samples, max_steps), device=device
        )
        entropy = torch.zeros((batch_size, effective_samples, max_steps), device=device)
        entropy_state = torch.zeros(
            (batch_size, effective_samples, max_steps), device=device
        )
        is_valid = torch.ones(
            (batch_size, effective_samples, max_steps),
            dtype=torch.int64,
            device=device,
        )
        return InverseDesignerDecodeOutput(
            materials=materials,
            thicknesses=thicknesses,
            thicknesses_state=thicknesses_state,
            log_prob_mat=log_prob_mat,
            log_prob_thick=log_prob_thick,
            log_prob_thick_state=log_prob_thick_state,
            entropy=entropy,
            entropy_state=entropy_state,
            is_valid=is_valid,
        )


class NotImplementedInverseDesigner(AbstractInverseDesigner):
    def forward(
        self,
        rta_targets: torch.Tensor,
        current_materials: torch.Tensor,
        current_thicknesses: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
    ) -> InverseDesignerStepOutput:
        return super().forward(
            rta_targets=rta_targets,
            current_materials=current_materials,
            current_thicknesses=current_thicknesses,
            action_mask=action_mask,
        )

    def decode(
        self,
        rta_targets: torch.Tensor,
        greedy: bool,
        max_steps: int,
        num_samples: int = 1,
    ) -> InverseDesignerDecodeOutput:
        return super().decode(
            rta_targets=rta_targets,
            greedy=greedy,
            max_steps=max_steps,
            num_samples=num_samples,
        )


class TestAbstractInverseDesignerContract(unittest.TestCase):
    def test_forward_returns_expected_shapes(self) -> None:
        # given
        batch_size = 2
        seq_len = 4
        num_tokens = 7
        num_wavelengths = 5
        model = DummyInverseDesigner(num_tokens=num_tokens)
        rta_targets = torch.zeros((batch_size, num_wavelengths, 3))
        current_materials = torch.zeros((batch_size, seq_len), dtype=torch.int64)
        current_thicknesses = torch.zeros((batch_size, seq_len), dtype=torch.float32)

        # when
        output = model(
            rta_targets=rta_targets,
            current_materials=current_materials,
            current_thicknesses=current_thicknesses,
        )

        # then
        self.assertIsInstance(output, InverseDesignerStepOutput)
        self.assertEqual(
            output.material_logits.shape, (batch_size, seq_len, num_tokens)
        )
        self.assertEqual(output.thickness_mu.shape, (batch_size, seq_len, num_tokens))
        self.assertEqual(
            output.thickness_kappa.shape, (batch_size, seq_len, num_tokens)
        )
        self.assertEqual(output.value.shape, (batch_size, seq_len, 1))

    def test_decode_greedy_ignores_num_samples(self) -> None:
        # given
        batch_size = 3
        num_wavelengths = 6
        num_tokens = 5
        max_steps = 8
        model = DummyInverseDesigner(num_tokens=num_tokens)
        rta_targets = torch.zeros((batch_size, num_wavelengths, 3))

        # when
        output = model.decode(
            rta_targets=rta_targets, greedy=True, max_steps=max_steps, num_samples=4
        )

        # then
        self.assertIsInstance(output, InverseDesignerDecodeOutput)
        self.assertEqual(output.materials.shape, (batch_size, 1, max_steps))
        self.assertEqual(output.thicknesses.shape, (batch_size, 1, max_steps))
        self.assertEqual(output.thicknesses_state.shape, (batch_size, 1, max_steps))
        self.assertEqual(output.log_prob_mat.shape, (batch_size, 1, max_steps))
        self.assertEqual(output.log_prob_thick.shape, (batch_size, 1, max_steps))
        self.assertEqual(output.log_prob_thick_state.shape, (batch_size, 1, max_steps))
        self.assertEqual(output.entropy.shape, (batch_size, 1, max_steps))
        self.assertEqual(output.entropy_state.shape, (batch_size, 1, max_steps))
        self.assertEqual(output.is_valid.shape, (batch_size, 1, max_steps))

    def test_tensorclass_to_moves_devices_and_preserves_shapes(self) -> None:
        # given
        batch_size = 2
        seq_len = 3
        num_tokens = 4
        max_steps = 5
        step_output = InverseDesignerStepOutput(
            material_logits=torch.zeros((batch_size, seq_len, num_tokens)),
            thickness_mu=torch.zeros((batch_size, seq_len, num_tokens)),
            thickness_kappa=torch.ones((batch_size, seq_len, num_tokens)),
            value=torch.zeros((batch_size, seq_len, 1)),
        )
        decode_output = InverseDesignerDecodeOutput(
            materials=torch.zeros((batch_size, 1, max_steps), dtype=torch.int64),
            thicknesses=torch.zeros((batch_size, 1, max_steps)),
            thicknesses_state=torch.zeros((batch_size, 1, max_steps)),
            log_prob_mat=torch.zeros((batch_size, 1, max_steps)),
            log_prob_thick=torch.zeros((batch_size, 1, max_steps)),
            log_prob_thick_state=torch.zeros((batch_size, 1, max_steps)),
            entropy=torch.zeros((batch_size, 1, max_steps)),
            entropy_state=torch.zeros((batch_size, 1, max_steps)),
            is_valid=torch.ones((batch_size, 1, max_steps), dtype=torch.int64),
        )

        # when
        step_output_cpu = step_output.to("cpu")
        decode_output_cpu = decode_output.to("cpu")

        # then
        self.assertEqual(step_output_cpu.material_logits.device.type, "cpu")
        self.assertEqual(decode_output_cpu.materials.device.type, "cpu")
        self.assertEqual(
            step_output_cpu.material_logits.shape, (batch_size, seq_len, num_tokens)
        )
        self.assertEqual(decode_output_cpu.materials.shape, (batch_size, 1, max_steps))
        self.assertEqual(
            decode_output_cpu.thicknesses_state.shape, (batch_size, 1, max_steps)
        )
        self.assertEqual(
            decode_output_cpu.log_prob_thick_state.shape, (batch_size, 1, max_steps)
        )
        self.assertEqual(
            decode_output_cpu.entropy_state.shape, (batch_size, 1, max_steps)
        )

    def test_base_class_methods_raise_not_implemented_error(self) -> None:
        # given
        model = NotImplementedInverseDesigner()
        rta_targets = torch.zeros((1, 2, 3))
        current_materials = torch.zeros((1, 2), dtype=torch.int64)
        current_thicknesses = torch.zeros((1, 2), dtype=torch.float32)

        # when & then
        with self.assertRaises(NotImplementedError):
            _ = model.forward(
                rta_targets=rta_targets,
                current_materials=current_materials,
                current_thicknesses=current_thicknesses,
            )
        with self.assertRaises(NotImplementedError):
            _ = model.decode(rta_targets=rta_targets, greedy=True, max_steps=2)


if __name__ == "__main__":
    unittest.main()

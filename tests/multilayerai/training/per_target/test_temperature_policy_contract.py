import unittest
from unittest.mock import patch

import torch

from multilayerai.model.abstract_inverse_designer import (
    InverseDesignerDecodeOutput,
    InverseDesignerStepOutput,
)
from multilayerai.model.transformer.transformer_inverse_designer import (
    TransformerInverseDesigner,
)
from multilayerai.training.per_target.temperature_policy import (
    TemperatureControlledTransformerInverseDesigner,
)


def build_uninitialized_temperature_model() -> (
    TemperatureControlledTransformerInverseDesigner
):
    model = TemperatureControlledTransformerInverseDesigner.__new__(
        TemperatureControlledTransformerInverseDesigner
    )
    torch.nn.Module.__init__(model)
    model._material_temperature = 1.0
    model._last_decode_output = None
    return model


def build_step_output() -> InverseDesignerStepOutput:
    return InverseDesignerStepOutput(
        material_logits=torch.tensor([[[2.0, 4.0, -torch.inf], [6.0, 8.0, 10.0]]]),
        thickness_mu=torch.tensor([[[0.2, 0.3, 0.4], [0.5, 0.6, 0.7]]]),
        thickness_kappa=torch.tensor([[[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]]]),
        value=torch.tensor([[[0.1], [0.2]]]),
        batch_size=[1, 2],
    )


def build_decode_output() -> InverseDesignerDecodeOutput:
    materials = torch.tensor([[[3, 4, 2], [3, 5, 2]]], dtype=torch.long)
    thicknesses = torch.tensor(
        [[[0.0, 0.2, 0.0], [0.0, 0.3, 0.0]]], dtype=torch.float32
    )
    zeros = torch.zeros_like(thicknesses)
    return InverseDesignerDecodeOutput(
        materials=materials,
        thicknesses=thicknesses,
        thicknesses_state=thicknesses.clone(),
        log_prob_mat=zeros.clone(),
        log_prob_thick=zeros.clone(),
        log_prob_thick_state=zeros.clone(),
        entropy=zeros.clone(),
        entropy_state=zeros.clone(),
        is_valid=torch.ones_like(thicknesses),
        batch_size=[1, 2],
    )


class TestTemperaturePolicyContract(unittest.TestCase):
    def test_temperature_accepts_positive_values_below_and_above_one(self) -> None:
        # given
        model = build_uninitialized_temperature_model()

        # when
        model.set_material_temperature(0.7)
        below_one = model.material_temperature
        model.set_material_temperature(2)

        # then
        self.assertEqual(below_one, 0.7)
        self.assertEqual(model.material_temperature, 2.0)
        self.assertIsInstance(model.material_temperature, float)

    def test_temperature_rejects_invalid_values_with_stable_errors(self) -> None:
        # given
        model = build_uninitialized_temperature_model()

        # when / then
        for value in (True, "0.7"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError) as context:
                    model.set_material_temperature(value)
                self.assertEqual(
                    str(context.exception),
                    "material_temperature must be a real number.",
                )
        for value in (float("nan"), float("inf"), 0.0, -0.1):
            with self.subTest(value=value):
                with self.assertRaises(ValueError) as context:
                    model.set_material_temperature(value)
                self.assertEqual(
                    str(context.exception),
                    "material_temperature must be finite and > 0.",
                )

    def test_forward_scales_only_logits_and_preserves_batch_contract(self) -> None:
        # given
        model = build_uninitialized_temperature_model()
        model.set_material_temperature(2.0)
        base_output = build_step_output()
        target_rta = torch.zeros((1, 2, 3))
        current_materials = torch.tensor([[1, 3]], dtype=torch.long)
        current_thicknesses = torch.tensor([[0.25, 0.10]])
        action_mask = torch.ones((1, 2, 3))

        # when
        with patch.object(
            TransformerInverseDesigner,
            "forward",
            return_value=base_output,
        ) as base_forward:
            output = model.forward(
                rta_targets=target_rta,
                current_materials=current_materials,
                current_thicknesses=current_thicknesses,
                action_mask=action_mask,
                min_eos_step=5,
            )

        # then
        base_forward.assert_called_once_with(
            rta_targets=target_rta,
            current_materials=current_materials,
            current_thicknesses=current_thicknesses,
            action_mask=action_mask,
            min_eos_step=5,
        )
        torch.testing.assert_close(
            output.material_logits,
            base_output.material_logits / 2.0,
            equal_nan=True,
        )
        torch.testing.assert_close(output.thickness_mu, base_output.thickness_mu)
        torch.testing.assert_close(output.thickness_kappa, base_output.thickness_kappa)
        torch.testing.assert_close(output.value, base_output.value)
        self.assertEqual(output.batch_size, torch.Size([1, 2]))

    def test_decode_records_a_detached_copy_and_returns_original_output(self) -> None:
        # given
        model = build_uninitialized_temperature_model()
        base_output = build_decode_output()
        target_rta = torch.zeros((1, 2, 3))

        # when
        with patch.object(
            TransformerInverseDesigner,
            "decode",
            return_value=base_output,
        ) as base_decode:
            output = model.decode(
                rta_targets=target_rta,
                greedy=False,
                max_steps=3,
                num_samples=2,
                min_eos_step=5,
            )
        saved = model.get_last_decode_output()
        output.materials.fill_(-1)

        # then
        base_decode.assert_called_once_with(
            rta_targets=target_rta,
            greedy=False,
            max_steps=3,
            num_samples=2,
            min_eos_step=5,
        )
        self.assertIs(output, base_output)
        self.assertFalse(torch.all(saved.materials == -1))
        second_copy = model.get_last_decode_output()
        saved.materials.fill_(-2)
        self.assertFalse(torch.all(second_copy.materials == -2))

    def test_decode_defaults_to_the_training_minimum_of_three_steps(self) -> None:
        # given
        model = build_uninitialized_temperature_model()

        # when
        with patch.object(
            TransformerInverseDesigner, "decode", return_value=build_decode_output()
        ) as decode:
            model.decode(torch.zeros((1, 2, 3)), greedy=True, max_steps=5)

        # then
        self.assertEqual(decode.call_args.kwargs["min_eos_step"], 3)

    def test_last_decode_output_rejects_access_before_decode(self) -> None:
        # given
        model = build_uninitialized_temperature_model()

        # when / then
        with self.assertRaises(RuntimeError) as context:
            model.get_last_decode_output()
        self.assertEqual(str(context.exception), "No decoded candidates are available.")


if __name__ == "__main__":
    unittest.main()

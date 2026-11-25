import unittest

import numpy as np
import torch
from tensordict import TensorDict

from multilayerai.model.abstract_inverse_designer import (
    InverseDesignerDecodeOutput,
    InverseDesignerStepOutput,
)
from multilayerai.model.transformer.transformer_inverse_designer import (
    TransformerInverseDesigner,
)


class TestInverseDesignerTensorclassesTensorDictIntegration(unittest.TestCase):
    def _create_model(self) -> TransformerInverseDesigner:
        num_tokens: int = 6
        embedding_size: int = 8
        padding_token_idx: int = 0
        start_of_structure_token_idx: int = 1
        end_of_structure_idx: int = 2
        air_material_idx: int = 3
        decoder_num_heads: int = 2
        decoder_ff_hidden_dim: int = 16
        num_decoder_blocks: int = 1
        num_wavelengths: int = 4
        rta_mean: np.ndarray = np.zeros(3, dtype=np.float32)
        rta_std: np.ndarray = np.ones(3, dtype=np.float32)
        thickness_mean: float = 0.2
        thickness_std: float = 0.1
        t_min_um: float = 0.01
        t_max_um: float = 0.5

        return TransformerInverseDesigner(
            num_tokens=num_tokens,
            embedding_size=embedding_size,
            padding_token_idx=padding_token_idx,
            start_of_structure_token_idx=start_of_structure_token_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
            decoder_num_heads=decoder_num_heads,
            decoder_ff_hidden_dim=decoder_ff_hidden_dim,
            num_decoder_blocks=num_decoder_blocks,
            num_wavelengths=num_wavelengths,
            is_fan=False,
            fan_p_ratio=None,
            rta_mean=rta_mean,
            rta_std=rta_std,
            thickness_mean=thickness_mean,
            thickness_std=thickness_std,
            t_min_um=t_min_um,
            t_max_um=t_max_um,
        )

    def test_step_output_can_be_nested_and_stacked_in_tensordict(self) -> None:
        # given
        model = self._create_model()
        batch_size: int = 2
        seq_len: int = 3
        num_wavelengths: int = 4
        rta_targets = torch.zeros((batch_size, num_wavelengths, 3), dtype=torch.float32)
        current_materials = torch.tensor(
            [
                [model.start_of_structure_token_idx, model.air_material_idx, 4],
                [model.start_of_structure_token_idx, model.air_material_idx, 4],
            ],
            dtype=torch.int64,
        )
        current_thicknesses = torch.rand((batch_size, seq_len), dtype=torch.float32)

        # when
        output = model.forward(
            rta_targets=rta_targets,
            current_materials=current_materials,
            current_thicknesses=current_thicknesses,
        )
        tensordict_output = output.to_tensordict()
        outer = TensorDict({"output": output}, batch_size=output.batch_size)
        stacked = TensorDict.stack([output, output.clone()], dim=0)

        # then
        self.assertIsInstance(output, InverseDesignerStepOutput)
        self.assertEqual(output.batch_size, torch.Size([batch_size, seq_len]))
        self.assertFalse(torch.isnan(output.material_logits).any().item())
        self.assertEqual(tensordict_output.batch_size, output.batch_size)
        self.assertEqual(outer.batch_size, output.batch_size)
        self.assertTrue(
            torch.equal(outer["output"].material_logits, output.material_logits)
        )
        self.assertEqual(stacked.batch_size, torch.Size([2, batch_size, seq_len]))
        self.assertEqual(
            stacked.material_logits.shape,
            (2, batch_size, seq_len, model.num_tokens),
        )

    def test_decode_output_can_be_nested_and_stacked_in_tensordict(self) -> None:
        # given
        model = self._create_model()
        batch_size: int = 2
        num_wavelengths: int = 4
        max_steps: int = 5
        rta_targets = torch.zeros((batch_size, num_wavelengths, 3), dtype=torch.float32)

        # when
        output = model.decode(
            rta_targets=rta_targets, greedy=True, max_steps=max_steps, num_samples=3
        )
        tensordict_output = output.to_tensordict()
        outer = TensorDict({"output": output}, batch_size=output.batch_size)
        stacked = TensorDict.stack([output, output.clone()], dim=0)

        # then
        self.assertIsInstance(output, InverseDesignerDecodeOutput)
        self.assertEqual(output.batch_size, torch.Size([batch_size, 1, max_steps]))
        self.assertEqual(tensordict_output.batch_size, output.batch_size)
        self.assertEqual(outer.batch_size, output.batch_size)
        self.assertTrue(torch.equal(outer["output"].materials, output.materials))
        self.assertEqual(stacked.batch_size, torch.Size([2, batch_size, 1, max_steps]))
        self.assertEqual(
            stacked.materials.shape,
            (2, batch_size, 1, max_steps),
        )


if __name__ == "__main__":
    unittest.main()

import unittest
from collections import defaultdict
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from multilayerai.scripts.train_rta_predictor_model import validate


class TestPredictorEvaluation(unittest.TestCase):
    def test_scalar_and_parallel_validation_weight_rows_and_record_each_batch_on_the_requested_device(
        self,
    ) -> None:
        # given
        materials = torch.tensor([[1], [2], [3]])
        dataset = TensorDataset(
            materials, materials.float(), torch.ones(3), torch.zeros((3, 2, 3))
        )
        loader = DataLoader(dataset, batch_size=2, shuffle=False)
        destinations = []

        def simulate_device_transfer(tensor, device):
            destinations.append(device)
            return tensor

        for instances in (None, 2):
            with self.subTest(instances=instances):
                destinations.clear()
                history = defaultdict(list)
                model = Mock(n_instances=instances)

                def predict(tokens, thicknesses):
                    self.assertFalse(torch.is_grad_enabled())
                    first = tokens.float().unsqueeze(-1).expand(-1, 2, 3)
                    if instances is None:
                        return first
                    second = (thicknesses + 1).unsqueeze(-1).expand_as(first)
                    return torch.stack((first, second), dim=1)

                model.side_effect = predict
                # when
                with patch.object(torch.Tensor, "to", simulate_device_transfer):
                    result = validate(
                        loader, model, history, 7, 8, "Validation", "cuda:2"
                    )
                # then
                self.assertEqual(destinations, ["cuda:2"] * 6)
                if instances is None:
                    self.assertIs(type(result), float)
                    self.assertAlmostEqual(result, 14 / 3)
                    self.assertEqual(history, {7: [2.5, 9.0]})
                else:
                    np.testing.assert_allclose(result, [14 / 3, 29 / 3])
                    self.assertEqual(history, {7: [[2.5, 6.5], [9.0, 16.0]]})

import unittest

import numpy as np
import torch

from multilayerai.model.transformer.transformer_rta_predictor import (
    TransformerRTAPredictor,
)
from multilayerai.training.predictor_selection import PredictorSelection


class TestPredictorSelection(unittest.TestCase):

    def test_resumed_legacy_winner_stays_frozen_if_later_training_is_worse(
        self,
    ) -> None:
        # given
        model = TransformerRTAPredictor(6, 8, 4, 1, 16, 1, 2, False, None)
        with torch.no_grad():
            model.output_head[2].b.fill_(0.25)
        selection = PredictorSelection.restore(
            model, {"best_validation_loss": 1, "stale_epochs": 0}, None, 4
        )
        # when
        with torch.no_grad():
            model.output_head[2].b.fill_(0.75)
        self.assertFalse(selection.update(model, 2.25, 5))
        # then
        self.assertEqual(selection.epochs.item(), 4)
        self.assertTrue(selection.checkpoint_id)
        torch.testing.assert_close(
            selection.weights["output_head.2.b"],
            torch.full_like(model.output_head[2].b, 0.25),
        )
        self.assertTrue(selection.update(model, 0.125, 6))
        self.assertEqual(selection.validation_losses.item(), 0.125)
        torch.testing.assert_close(
            selection.weights["output_head.2.b"],
            torch.full_like(model.output_head[2].b, 0.75),
        )

    def test_unavailable_legacy_winner_can_resume_twice_then_select_a_new_winner(
        self,
    ) -> None:
        # given
        model = TransformerRTAPredictor(6, 8, 4, 1, 16, 1, 2, False, None)
        early = {"best_validation_loss": 1.0, "stale_epochs": 3}
        legacy = PredictorSelection.restore(model, early, None, 7)
        # when
        resumed = PredictorSelection.restore(model, early, legacy.checkpoint(), 7)
        # then
        self.assertFalse(resumed.complete)
        self.assertFalse(resumed.update(model, 1.0, 8))
        self.assertTrue(resumed.update(model, 0.9, 9))
        self.assertEqual(resumed.epochs.item(), 9)
        self.assertEqual(resumed.validation_losses.item(), 0.9)

    def test_gpu_weights_are_offloaded_for_fresh_and_legacy_selections(self) -> None:
        from torch._subclasses.fake_tensor import FakeTensorMode

        # given
        with FakeTensorMode():
            with torch.device("cuda"):
                model = TransformerRTAPredictor(6, 8, 4, 1, 16, 1, 2, False, None)
            self.assertEqual(model.output_head[2].b.device.type, "cuda")
            # when
            legacy = PredictorSelection.restore(
                model, {"best_validation_loss": 1.0, "stale_epochs": 0}, None, 1
            )
            current = PredictorSelection.restore(model, None, None, 0)
            current.update(model, 0.25, 1)
            # then
            for selection in (legacy, current):
                self.assertEqual(set(selection.weights), set(model.state_dict()))
                self.assertEqual(
                    {value.device.type for value in selection.weights.values()}, {"cpu"}
                )

    def test_partial_selection_survives_resume_and_only_strict_finite_improvements_change_it(
        self,
    ) -> None:
        # given
        model = TransformerRTAPredictor(6, 8, 4, 1, 16, [0, 1, 2], 2, False, None)
        selection = PredictorSelection.restore(model, None, None, 4)
        self.assertFalse(selection.complete)
        self.assertFalse(
            selection.update(model, np.asarray([np.inf, -np.inf, np.nan]), 5)
        )
        self.assertIsNone(selection.checkpoint_id)
        self.assertTrue(selection.update(model, np.asarray([np.nan, 0.4, np.inf]), 6))
        partial = selection.checkpoint()
        stopping = {
            "best_validation_loss": partial["validation_mse"],
            "stale_epochs": 0,
        }
        # when
        resumed = PredictorSelection.restore(model, stopping, partial, 6)
        self.assertFalse(resumed.complete)
        self.assertFalse(resumed.update(model, np.asarray([np.nan, 0.4, -np.inf]), 7))
        self.assertEqual(resumed.checkpoint_id, partial["checkpoint_id"])
        self.assertTrue(resumed.update(model, np.asarray([0.6, np.nan, 0.2]), 8))
        # then
        self.assertTrue(resumed.complete)
        self.assertNotEqual(resumed.checkpoint_id, partial["checkpoint_id"])
        self.assertEqual(resumed.first_epoch, 5)
        np.testing.assert_array_equal(resumed.epochs, [8, 6, 8])
        np.testing.assert_array_equal(resumed.validation_losses, [0.6, 0.4, 0.2])
        self.assertEqual(partial["selected_epochs"], [0, 6, 0])
        self.assertEqual(partial["validation_mse"], [np.inf, 0.4, np.inf])

    def test_parallel_depths_restore_predictions_from_their_own_best_epochs(
        self,
    ) -> None:
        # given
        model = TransformerRTAPredictor(6, 8, 4, 1, 16, [0, 1, 2], 2, False, None)
        materials = torch.tensor([[0, 1, 2, 3]])
        thickness = torch.tensor([[0.0, 0.3, 0.1, 0.0]])
        selection = PredictorSelection.restore(model, None, None, 0)
        scores = [[0.2, 0.4, 0.5], [0.3, 0.3, 0.4], [0.4, 0.4, 0.3]]
        expected = torch.empty((1, 3, 2, 3))
        # when
        with torch.no_grad():
            for index, validation in enumerate(scores):
                for parameter in model.parameters():
                    parameter.uniform_(-0.5, 0.5)
                expected[:, index] = model(materials, thickness)[:, index]
                self.assertTrue(
                    selection.update(model, np.array(validation), index + 1)
                )
            model.load_state_dict(selection.weights)
            result = model(materials, thickness)
        # then
        self.assertTrue(selection.complete)
        torch.testing.assert_close(result, expected)
        np.testing.assert_array_equal(selection.epochs, [1, 2, 3])
        np.testing.assert_array_equal(selection.validation_losses, [0.2, 0.3, 0.3])

    def test_invalid_loss_shape_and_epochs_reject_incompatible_resume_state(
        self,
    ) -> None:
        # given
        model = TransformerRTAPredictor(6, 8, 4, 1, 16, [0, 1], 2, False, None)
        # when / then
        with self.assertRaisesRegex(ValueError, "loss shape"):
            PredictorSelection.restore(model, {"best_validation_loss": [1]}, None, 2)
        for epochs in ([1], [1, 3], [-1, 1]):
            with (
                self.subTest(epochs=epochs),
                self.assertRaisesRegex(ValueError, "selected epochs"),
            ):
                PredictorSelection.restore(model, None, {"selected_epochs": epochs}, 2)

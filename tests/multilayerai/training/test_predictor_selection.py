import unittest

import numpy as np
import torch

from multilayerai.model.transformer.transformer_rta_predictor import (
    TransformerRTAPredictor,
)
from multilayerai.training.predictor_selection import PredictorSelection


class TestPredictorSelection(unittest.TestCase):
    def test_exact_delta_selects_better_weights_without_resetting_patience(
        self,
    ) -> None:
        # given
        model = TransformerRTAPredictor(6, 8, 4, 1, 16, 1, 2)
        selection = PredictorSelection.restore(model, None, None, 0)
        self.assertTrue(selection.update(model, 0.5, 1, min_delta=0.125))
        with torch.no_grad():
            model.output_head[2].b.fill_(0.25)

        # when
        reset = selection.update(model, 0.375, 2, min_delta=0.125)
        with torch.no_grad():
            model.output_head[2].b.zero_()

        # then
        self.assertIs(reset, False)
        checkpoint = selection.checkpoint()
        self.assertIsInstance(checkpoint["selected_epochs"], int)
        self.assertEqual(checkpoint["selected_epochs"], 2)
        self.assertEqual(selection.validation_losses.item(), 0.375)
        self.assertEqual(selection.patience_reference_losses.item(), 0.5)
        torch.testing.assert_close(
            selection.weights["output_head.2.b"], torch.full((6,), 0.25)
        )
        self.assertTrue(selection.update(model, 0.374, 3, min_delta=0.125))
        self.assertFalse(selection.update(model, 0.373, 4, min_delta=0.125))

    def test_parallel_depths_accumulate_gains_independently_and_keep_best_blocks(
        self,
    ) -> None:
        # given
        model = TransformerRTAPredictor(6, 8, 4, 1, 16, [0, 1], 2)
        selection = PredictorSelection.restore(model, None, None, 0)
        self.assertTrue(selection.update(model, np.array([0.6, 0.8]), 1, 0.1))
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(0.25)

        # when
        deep_reset = selection.update(model, np.array([0.55, 0.65]), 2, 0.1)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(0.5)
        shallow_reset = selection.update(model, np.array([0.48, np.nan]), 3, 0.1)

        # then
        self.assertIs(deep_reset, True)
        self.assertIs(shallow_reset, True)
        np.testing.assert_array_equal(selection.patience_reference_losses, [0.48, 0.65])
        np.testing.assert_array_equal(selection.validation_losses, [0.48, 0.65])
        np.testing.assert_array_equal(selection.epochs, [3, 2])
        for name, parameter in model.named_parameters():
            expected = torch.full_like(parameter, 0.25)
            if not name.startswith("encoder_blocks."):
                expected[0] = 0.5
            torch.testing.assert_close(selection.weights[name], expected)

    def test_saved_and_legacy_integer_losses_accumulate_fractional_gains(self) -> None:
        # given
        model = TransformerRTAPredictor(6, 8, 4, 1, 16, 1, 2)
        for reference in ({}, {"patience_reference_loss": 1}):
            with self.subTest(reference=reference):
                early = {"best_validation_loss": 1, "stale_epochs": 1, **reference}
                selection = PredictorSelection.restore(model, early, None, 2)

                # when
                small = selection.update(model, 0.94, 3, 0.1)
                cumulative = selection.update(model, 0.89, 4, 0.1)

                # then
                self.assertIs(small, False)
                self.assertIs(cumulative, True)
                self.assertEqual(selection.patience_reference_losses.item(), 0.89)

    def test_legacy_reset_requires_a_completed_epoch_and_one_finite_winner(
        self,
    ) -> None:
        # given
        for depth, loss, epoch in (
            (1, 0.2, 0),
            (1, np.inf, 2),
            ([0, 1], [0.2, 0.3], 2),
        ):
            with self.subTest(depth=depth, epoch=epoch):
                model = TransformerRTAPredictor(6, 8, 4, 1, 16, depth, 2)
                early = {"best_validation_loss": loss, "stale_epochs": 0}
                # when
                selection = PredictorSelection.restore(model, early, None, epoch)
                # then
                self.assertFalse(selection.complete)
                self.assertIsNone(selection.checkpoint_id)
                self.assertEqual(selection.weights, {})
                self.assertEqual(selection.first_epoch, epoch + 1)

    def test_resume_serializes_integral_epoch_numbers_as_integers(self) -> None:
        # given
        model = TransformerRTAPredictor(6, 8, 4, 1, 16, [0, 1], 2)
        original = PredictorSelection.restore(model, None, None, 0)
        original.update(model, np.array([0.3, 0.4]), 1)
        saved = dict(original.checkpoint(), selected_epochs=[1.0, 1.0])
        stopping = {"best_validation_loss": [0.3, 0.4], "stale_epochs": 0}

        # when
        resumed = PredictorSelection.restore(model, stopping, saved, 1)
        resumed.update(model, np.array([0.2, 0.5]), 2)

        # then
        epochs = resumed.checkpoint()["selected_epochs"]
        self.assertEqual(epochs, [2, 1])
        for epoch in epochs:
            self.assertIsInstance(epoch, int)

    def test_resume_rejects_reference_or_best_with_wrong_depth_count(self) -> None:
        # given
        model = TransformerRTAPredictor(6, 8, 4, 1, 16, [0, 1], 2)
        for best, reference in (([0.4, 0.5], [0.6]), ([0.4], [0.6, 0.7])):
            early = {"best_validation_loss": best, "patience_reference_loss": reference}
            # when / then
            with (
                self.subTest(best=best),
                self.assertRaisesRegex(ValueError, "loss shape"),
            ):
                PredictorSelection.restore(model, early, None, 3)

    def test_resumed_legacy_winner_stays_frozen_if_later_training_is_worse(
        self,
    ) -> None:
        # given
        model = TransformerRTAPredictor(6, 8, 4, 1, 16, 1, 2, False)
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
        self.assertEqual(selection.checkpoint()["first_epoch"], 1)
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
        model = TransformerRTAPredictor(6, 8, 4, 1, 16, 1, 2, False)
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
                model = TransformerRTAPredictor(6, 8, 4, 1, 16, 1, 2, False)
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
        model = TransformerRTAPredictor(6, 8, 4, 1, 16, [0, 1, 2], 2, False)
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
        model = TransformerRTAPredictor(6, 8, 4, 1, 16, [0, 1, 2], 2, False)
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
        model = TransformerRTAPredictor(6, 8, 4, 1, 16, [0, 1], 2, False)
        # when / then
        with self.assertRaisesRegex(ValueError, "loss shape"):
            PredictorSelection.restore(model, {"best_validation_loss": [1]}, None, 2)
        for epochs in ([1], [1, 3], [-1, 1]):
            with (
                self.subTest(epochs=epochs),
                self.assertRaisesRegex(ValueError, "selected epochs"),
            ):
                PredictorSelection.restore(model, None, {"selected_epochs": epochs}, 2)

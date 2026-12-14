import math
import unittest
from unittest.mock import patch

import torch

from multilayerai.model.transformer.transformer_inverse_designer import (
    TransformerInverseDesigner,
)
from multilayerai.training.wrappers.sft_inverse_designer_training_wrapper import (
    SFTInverseDesignerTrainingWrapper,
)
from tests.multilayerai.training.test_sft_inverse_designer_training_wrapper import (
    DummySFTInverseDesigner,
)


FILM, SHARED_A, SHARED_B, SUBSTRATE, AIR, PADDING, START, END = range(8)


def build_transformer(t_max_um: float = 0.50) -> TransformerInverseDesigner:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        return TransformerInverseDesigner(
            num_tokens=8,
            embedding_size=8,
            padding_token_idx=PADDING,
            start_of_structure_token_idx=START,
            end_of_structure_idx=END,
            air_material_idx=AIR,
            decoder_num_heads=2,
            decoder_ff_hidden_dim=12,
            num_decoder_blocks=1,
            num_wavelengths=1,
            rta_mean=torch.zeros(3),
            rta_std=torch.ones(3),
            t_min_um=0.01,
            t_max_um=t_max_um,
            thin_film_indices=[FILM, SHARED_A, SHARED_B],
            substrate_indices=[SHARED_A, SHARED_B, SUBSTRATE],
        )


class TestSFTTeacherForcing(unittest.TestCase):
    def setUp(self) -> None:
        self.materials = torch.tensor(
            [
                [START, AIR, FILM, SHARED_A, SHARED_B, END, PADDING, PADDING],
                [START, AIR, FILM, SHARED_A, SHARED_B, SHARED_A, SHARED_B, END],
                [START, AIR, SHARED_B, FILM, SUBSTRATE, END, PADDING, PADDING],
            ]
        )
        self.targets = torch.tensor(
            [[[0.3, 0.6, 0.1]], [[0.3, 0.6, 0.1]], [[0.6, 0.1, 0.3]]]
        )
        self.thicknesses = torch.tensor(
            [
                [0, 0, 0.09, 0.12, 0, 0, 0, 0],
                [0, 0, 0.09, 0.38, 0.42, 0.14, 0, 0],
                [0, 0, 0.33, 0.22, 0, 0, 0, 0],
            ]
        )
        self.model = DummySFTInverseDesigner(
            8, self.materials[0], self.thicknesses[0], END, PADDING
        )
        self.model.thin_film_mask = torch.tensor(
            [True, True, True, False, False, False, False, False]
        )
        self.model.substrate_mask = torch.tensor(
            [False, True, True, True, False, False, False, False]
        )
        self.wrapper = self.build_wrapper(self.model, t_max_um=0.50)

    @staticmethod
    def build_wrapper(
        model: torch.nn.Module, t_max_um: float
    ) -> SFTInverseDesignerTrainingWrapper:
        return SFTInverseDesignerTrainingWrapper(
            optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
            indices_to_alias={},
            refractive_indices_by_alias={},
            wavelengths_um=[1.0],
            t_min_um=0.01,
            t_max_um=t_max_um,
            padding_idx=PADDING,
            start_of_structure_idx=START,
            end_of_structure_idx=END,
            air_material_idx=AIR,
            max_steps=7,
            min_eos_step=4,
            thickness_loss_weight=0.35,
        )

    def test_stop_and_continue_receive_the_same_greedy_thickness_for_a_shared_prefix(
        self,
    ) -> None:
        # given
        model = build_transformer()
        # Force only the material choices. The decoder predicts every thickness.
        actions = self.materials[:, 1:]
        with patch.object(
            model, "_sample_material_indices", side_effect=actions.unbind(1)
        ):
            decoded = model.decode(
                self.targets, greedy=True, max_steps=actions.size(1), min_eos_step=4
            )
        greedy_um = decoded.thicknesses_state[:, 0]
        measured = self.thicknesses.clone()
        measured[:, 1:] = torch.where(actions == FILM, greedy_um, measured[:, 1:])
        original = measured.clone()

        # when
        with patch.object(model, "forward", wraps=model.forward) as forward:
            loss = self.wrapper._compute_sft_loss(
                model, self.targets, self.materials, measured
            )
        inputs = forward.call_args.kwargs
        loss.material_loss.backward()

        # then
        expected = torch.full_like(measured, 0.255)
        use_greedy = (actions == FILM) | (actions == SHARED_A) | (actions == SHARED_B)
        expected[:, 1:] = torch.where(use_greedy, greedy_um, expected[:, 1:])
        torch.testing.assert_close(inputs["current_thicknesses"], expected[:, :-1])
        torch.testing.assert_close(measured, original)
        self.assertFalse(inputs["current_thicknesses"].requires_grad)
        self.assertIsNone(model.thickness_output_head[-1].W.grad)
        for call in forward.call_args_list:
            prefix = call.kwargs["current_materials"]
            torch.testing.assert_close(
                call.kwargs["action_mask"],
                self.wrapper._build_action_mask(model, prefix, torch.bool),
            )
        logits = model(**inputs).material_logits
        torch.testing.assert_close(logits[0, 4], logits[1, 4])
        self.assertTrue(logits[0, 4, END].isfinite())

    def test_attention_replacement_is_used_for_feedback_and_the_loss_forward(
        self,
    ) -> None:
        # given
        model = build_transformer()
        model.kv_cache = True
        wrapper = self.build_wrapper(model, 0.50)
        cross = model.decoder_blocks[0]._cross_attention.mha
        # when
        with patch.object(cross, "forward", wraps=cross.forward) as forward:
            wrapper._compute_sft_loss(
                model, self.targets, self.materials, self.thicknesses
            )
        # then
        lengths = [call.kwargs["query"].size(1) for call in forward.call_args_list]
        self.assertEqual(lengths, [2, 3, 4, 5, 6, 7])
        self.assertEqual(model.uses_kv_cache(), True)

    def test_cached_feedback_consumes_every_prefix_and_only_updates_shared_roles(
        self,
    ) -> None:
        # given
        model = build_transformer(t_max_um=0.30)
        model.kv_cache = True
        wrapper = self.build_wrapper(model, 0.30)
        materials = torch.tensor(
            [
                [START, AIR, SHARED_A, FILM, SHARED_B, SHARED_A, SHARED_B, END],
                [START, AIR, FILM, FILM, SHARED_B, END, PADDING, PADDING],
            ]
        )
        thicknesses = torch.tensor(
            [
                [0, 0, 0.03, 0.17, 0.19, 0.09, 0, 0],
                [0, 0, 0.04, 0.05, 0, 0, 0, 0],
            ],
            dtype=torch.float64,
        )
        targets = self.targets[[0, 2]]
        prefix = materials[:, :-1]
        mask = wrapper._build_action_mask(model, prefix, torch.bool)
        inputs, _ = wrapper._sanitize_teacher_forcing_thicknesses(
            prefix, thicknesses[:, :-1], materials[:, 1:], thicknesses[:, 1:]
        )
        expected = inputs.clone()
        with torch.no_grad():
            for position in (2, 4, 5, 6):
                output = model(targets, prefix[:, :position], expected[:, :position])
                for row in range(2):
                    token = materials[row, position]
                    if token in (SHARED_A, SHARED_B):
                        expected[row, position] = model.t_min_um + output.thickness_mu[
                            row, -1, token
                        ] * (model.t_max_um - model.t_min_um)

        # when
        with (
            torch.no_grad(),
            patch.object(
                model, "_encode_rta_context", wraps=model._encode_rta_context
            ) as encode,
        ):
            wrapper._fill_dual_role_thicknesses(model, targets, prefix, inputs, mask)

        # then
        encode.assert_called_once()
        torch.testing.assert_close(inputs, expected, rtol=0, atol=1e-7)
        self.assertEqual(inputs.dtype, torch.float64)
        self.assertEqual(inputs[0, 3], thicknesses[0, 3])
        self.assertFalse(inputs.requires_grad)

    def test_feedback_loss_and_gradients_are_identical_with_and_without_reuse(
        self,
    ) -> None:
        # given
        model = build_transformer(t_max_um=0.30)
        wrapper = self.build_wrapper(model, 0.30)
        materials = torch.tensor(
            [
                [START, AIR, SHARED_A, FILM, SHARED_B, SHARED_A, SHARED_B, END],
                [START, AIR, FILM, FILM, SHARED_B, END, PADDING, PADDING],
            ]
        )
        thicknesses = torch.tensor(
            [
                [0, 0, 0.03, 0.17, 0.19, 0.09, 0, 0],
                [0, 0, 0.04, 0.05, 0, 0, 0, 0],
            ],
            dtype=torch.float64,
        )
        snapshots = []
        # when
        for enabled, encodings, tokens in ((True, 1, 6), (False, 4, 17)):
            model.kv_cache = enabled
            model.zero_grad(set_to_none=True)
            with (
                patch.object(
                    model, "_normalize_thicknesses", wraps=model._normalize_thicknesses
                ) as normalize,
                patch.object(
                    model, "_encode_rta_context", wraps=model._encode_rta_context
                ) as encode,
            ):
                result = wrapper._compute_sft_loss(
                    model, self.targets[[0, 2]], materials, thicknesses
                )
            result.loss.backward()
            feedback = normalize.call_args.args[0]
            self.assertEqual(encode.call_count, encodings + 1)
            self.assertEqual(
                [call.args[0].size(1) for call in normalize.call_args_list],
                [1] * tokens + [7],
            )
            self.assertEqual(feedback.dtype, torch.float64)
            self.assertFalse(feedback.requires_grad)
            snapshots.append(
                {
                    "feedback": feedback,
                    "loss": result.loss.detach(),
                    **{
                        name: param.grad
                        for name, param in model.named_parameters()
                        if param.grad is not None
                    },
                }
            )
        # then
        self.assertIn("rta_encoder.W", snapshots[0])
        self.assertEqual(snapshots[0].keys(), snapshots[1].keys())
        for key, value in snapshots[0].items():
            with self.subTest(field=key):
                torch.testing.assert_close(
                    value.contiguous().reshape(-1).view(torch.uint8),
                    snapshots[1][key].contiguous().reshape(-1).view(torch.uint8),
                )

    def test_model_hooks_observe_feedback_and_loss_when_caching_is_requested(
        self,
    ) -> None:
        # given
        model = build_transformer()
        wrapper = self.build_wrapper(model, 0.50)
        lengths = []

        def record(module, arguments, result):
            lengths.append((torch.is_grad_enabled(), result.thickness_mu.size(1)))

        # when
        with model.register_forward_hook(record):
            wrapper._compute_sft_loss(
                model, self.targets, self.materials, self.thicknesses
            )
        # then
        self.assertEqual(lengths, [(False, n) for n in range(2, 7)] + [(True, 7)])

    def test_full_feedback_reproduces_greedy_state_and_keeps_loss_pass_differentiable(
        self,
    ) -> None:
        # given
        model = build_transformer(t_max_um=0.30)
        model.kv_cache = True
        wrapper = self.build_wrapper(model, 0.30)
        materials = torch.tensor(
            [[START, AIR, SHARED_A, SHARED_B, SHARED_A, SHARED_B, SHARED_A, END]]
        )
        thicknesses = torch.tensor([[0, 0, 0.12, 0.17, 0.09, 0.21, 0, 0]])
        original = thicknesses.clone()
        targets = self.targets[:1]
        with patch.object(
            model, "_sample_material_indices", side_effect=materials[:, 1:].unbind(1)
        ):
            decoded = model.decode(targets, True, 7, min_eos_step=4)

        # when
        with patch.object(
            model, "_normalize_thicknesses", wraps=model._normalize_thicknesses
        ) as normalize:
            result = wrapper._compute_sft_loss(model, targets, materials, thicknesses)
        result.loss.backward()

        # then
        feedback = normalize.call_args.args[0]
        self.assertFalse(feedback.requires_grad)
        self.assertEqual(
            [call.args[0].size(1) for call in normalize.call_args_list], [1] * 6 + [7]
        )
        torch.testing.assert_close(
            feedback[:, 2:], decoded.thicknesses_state[:, 0, 1:-1], rtol=0, atol=0
        )
        torch.testing.assert_close(thicknesses, original)
        for parameter in (
            model.rta_encoder.W,
            model.thickness_output_head[-1].W,
            model.decoder_blocks[0]._causal_self_attention.mha.W_V,
        ):
            self.assertTrue(parameter.grad.isfinite().all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)

    def test_custom_bounds_match_greedy_feedback_and_stop_score_exactly(self) -> None:
        # given
        model = build_transformer(t_max_um=0.30)
        wrapper = self.build_wrapper(model, t_max_um=0.30)
        materials = torch.tensor(
            [[START, AIR, SHARED_A, SHARED_B, SHARED_A, SHARED_B, SHARED_A, END]]
        )
        thicknesses = torch.tensor([[0, 0, 0.12, 0.17, 0.09, 0.21, 0, 0]])
        actions = materials[:, 1:]
        with (
            patch.object(model, "forward", wraps=model.forward),
            patch.object(
                model, "_sample_material_indices", side_effect=actions.unbind(1)
            ),
        ):
            decoded = model.decode(
                self.targets[:1], greedy=True, max_steps=actions.size(1), min_eos_step=4
            )

        # when
        with patch.object(model, "forward", wraps=model.forward) as forward:
            wrapper._compute_sft_loss(model, self.targets[:1], materials, thicknesses)
        inputs = forward.call_args.kwargs
        stop_score = model(**inputs).material_logits[:, -1].log_softmax(-1)[:, END]

        # then
        torch.testing.assert_close(
            inputs["current_thicknesses"][:, 2:],
            decoded.thicknesses_state[:, 0, 1:-1],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            stop_score, decoded.log_prob_mat[:, 0, -1], rtol=0, atol=0
        )

    def test_feedback_uses_float32_bounds_even_for_float64_measurements(self) -> None:
        # given
        wrapper = self.build_wrapper(self.model, t_max_um=0.30)
        materials = self.materials[:1, :6]
        thicknesses = self.thicknesses[:1, :6].double()
        # The dummy head predicts a normalized mean of 0.5 for both shared layers.
        minimum_um, maximum_um = torch.tensor([0.01, 0.30], dtype=torch.float32)
        expected_um = minimum_um + 0.5 * (maximum_um - minimum_um)

        # when
        with patch.object(self.model, "forward", wraps=self.model.forward) as forward:
            wrapper._compute_sft_loss(
                self.model, self.targets[:1], materials, thicknesses
            )
        feedback = forward.call_args.kwargs["current_thicknesses"]

        # then
        torch.testing.assert_close(
            feedback[:, 3:5], expected_um.double().expand(1, 2), rtol=0, atol=0
        )

    def test_independently_optional_role_masks_use_the_predictions_only_for_shared_materials(
        self,
    ) -> None:
        # given
        model = self.model
        with torch.no_grad():
            model._thickness_mu_bias.fill_(math.log(3))
        films = model.thin_film_mask
        substrates = model.substrate_mask
        predicted = 0.01 + 0.75 * 0.49
        midpoint = 0.255
        materials = torch.tensor(
            [[START, AIR, FILM, SHARED_A, SUBSTRATE, END, PADDING, PADDING]]
        )
        thicknesses = torch.tensor([[0.10, 0.11, 0.09, 0.12, 0, 0.13, 0.14, 0.15]])
        cases = [
            (None, None, [predicted, predicted, predicted]),
            (None, substrates, [0.09, predicted, predicted]),
            (films, None, [predicted, predicted, midpoint]),
            (films, substrates, [0.09, predicted, midpoint]),
        ]
        for film_mask, substrate_mask, physical in cases:
            with self.subTest(films=film_mask, substrates=substrate_mask):
                model.thin_film_mask = film_mask
                model.substrate_mask = substrate_mask

                # when
                with patch.object(model, "forward", wraps=model.forward) as forward:
                    self.wrapper._compute_sft_loss(
                        model, self.targets[:1], materials, thicknesses
                    )

                # then
                expected = torch.tensor(
                    [[midpoint, midpoint, *physical, midpoint, midpoint]]
                )
                torch.testing.assert_close(
                    forward.call_args.kwargs["current_thicknesses"], expected
                )

    def test_loss_scores_the_observed_targets_after_substituting_the_inputs(
        self,
    ) -> None:
        # given
        model = self.model.double()
        with torch.no_grad():
            model._thickness_mu_bias.copy_(torch.linspace(-1, 1, 8))
            model._thickness_kappa_bias.copy_(torch.linspace(2, 4, 8))
            model._material_bias.copy_(torch.arange(8))
        expected_thickness = self.expected_thickness_loss()

        # when
        # Tensors live on CPU even when the process requests a different default device.
        with torch.device("meta"):
            loss = self.wrapper._compute_sft_loss(
                model, self.targets, self.materials, self.thicknesses
            )

        # then
        allowed = self.wrapper._build_action_mask(
            model, self.materials[:, :-1], torch.bool
        )
        actions = self.materials[:, 1:]
        valid = actions != PADDING
        logits = model._material_bias.expand_as(allowed).masked_fill(
            ~allowed, -torch.inf
        )[valid]
        categorical = torch.distributions.Categorical(logits=logits)
        expected_material = -categorical.log_prob(actions[valid]).mean()
        torch.testing.assert_close(loss.material_loss, expected_material)
        torch.testing.assert_close(
            loss.thickness_loss, expected_thickness, atol=1e-12, rtol=1e-12
        )
        expected_loss = expected_material + 0.35 * expected_thickness
        torch.testing.assert_close(loss.loss, expected_loss)
        parameters = tuple(model.parameters())
        torch.testing.assert_close(
            torch.autograd.grad(loss.loss, parameters),
            torch.autograd.grad(expected_loss, parameters),
        )
        self.assertEqual(loss.num_valid_tokens, 17)
        self.assertEqual(loss.num_thickness_tokens, 11)
        self.assertEqual(
            loss.material_accuracy,
            (logits.argmax(-1) == actions[valid]).sum().item() / 17,
        )

    def expected_thickness_loss(self) -> torch.Tensor:
        physical_tokens = self.materials.new_tensor(
            [FILM, SHARED_A, SHARED_B, SUBSTRATE]
        )
        layers = self.materials[torch.isin(self.materials, physical_tokens)]
        target_um = torch.tensor(
            [0.09, 0.12, 0.255, 0.09, 0.38, 0.42, 0.14, 0.255, 0.33, 0.22, 0.255]
        ).double()
        mean = self.model._thickness_mu_bias[layers].sigmoid()
        concentration = (
            torch.nn.functional.softplus(self.model._thickness_kappa_bias[layers]) + 0.5
        )
        distribution = torch.distributions.Beta(
            mean * concentration, (1 - mean) * concentration
        )
        return (
            math.log(0.49) - distribution.log_prob((target_um - 0.01) / 0.49)
        ).sum() / 17

    def test_incident_medium_alone_scores_one_action_without_a_thickness_prediction(
        self,
    ) -> None:
        # given
        model = self.model

        # when
        with patch.object(model, "forward", wraps=model.forward) as forward:
            loss = self.wrapper._compute_sft_loss(
                model,
                self.targets[:1],
                self.materials[:1, :2],
                self.thicknesses[:1, :2],
            )

        # then
        forward.assert_called_once()
        self.assertEqual(loss.num_valid_tokens, 1)
        self.assertEqual(loss.num_thickness_tokens, 0)
        self.assertEqual(loss.material_accuracy, 1.0)
        self.assertEqual(loss.loss.item(), 0.0)

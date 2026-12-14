import copy
import math
import unittest
from unittest.mock import patch

import torch
from tensordict import TensorDict

from multilayerai.configuration.transformer_inverse_designer_training_configuration import (
    TransformerInverseDesignerTrainingConfiguration,
)
from multilayerai.model.abstract_inverse_designer import InverseDesignerDecodeOutput
from multilayerai.model.transformer.transformer_inverse_designer import (
    TransformerInverseDesigner,
)
from multilayerai.scripts.train_transformer_inverse_designer import build_wrapper
from multilayerai.training.per_target.policy_diagnostics import (
    compute_policy_diagnostics,
)
from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
    validate_reference_material_roles,
)
from multilayerai.training.wrappers.dpo_inverse_designer_training_wrapper import (
    DPOPreferencePairs,
)
from tests.multilayerai.training.rl_reward_test_support import (
    FixedValidationInverseDesigner,
)
from tests.multilayerai.training.test_dpo_inverse_designer_training_wrapper import (
    DummyLogitBiasInverseDesigner,
)


class MaterialDataset:
    indices_to_materials = {0: "Film", 1: "Substrate", 2: "Other", 3: "Air"}
    materials_to_indices = {"Film": 0, "Substrate": 1, "Other": 2, "Air": 3}
    wavelengths_um = [1.0]
    padding_idx = 4
    start_of_structure_idx = 5
    end_of_structure_idx = 6
    num_tokens = 7


class TestMaterialRoleTraining(unittest.TestCase):
    def setUp(self) -> None:
        self.dataset = MaterialDataset()
        self.model = DummyLogitBiasInverseDesigner(num_tokens=self.dataset.num_tokens)
        self.model.thin_film_mask = torch.tensor(
            [True, False, False, False, False, False, False]
        )
        self.model.substrate_mask = torch.tensor(
            [False, True, False, False, False, False, False]
        )
        self.reference = copy.deepcopy(self.model)
        with torch.no_grad():
            self.model.material_bias[2] = 50.0
            self.reference.material_bias[2] = -50.0
            self.reference.material_bias[1] = math.log(3)
        self.actions = torch.tensor([[3, 0, 1, 6, 4]])
        self.thicknesses = torch.full(self.actions.shape, 0.6)
        self.targets = torch.tensor([[[0.3, 0.5, 0.2]]])
        self.active = self.actions != self.dataset.padding_idx
        self.expected_log_prob = torch.tensor([[0.0, 0.0, -math.log(2), 0.0, 0.0]])
        self.expected_kl = 0.5 * math.log(4.0 / 3.0)

    def build_wrapper(self, method: str):
        configuration = TransformerInverseDesignerTrainingConfiguration(
            dataset_path=None,
            refractive_indices_dir=None,
            output_path=None,
            training_method=method,
            t_min_um=0.1,
            t_max_um=1.1,
        )
        return build_wrapper(
            configuration, self.model, self.dataset, {}, self.reference
        )

    def test_sft_uses_only_permitted_actions_in_target_cross_entropy(self) -> None:
        # given
        wrapper = self.build_wrapper("sft")
        materials = torch.tensor([[5, 3, 0, 1, 6, 4]])
        thicknesses = torch.tensor([[0.0, 0.0, 0.2, 0.0, 0.0, 0.0]])

        # when
        with patch.object(self.model, "forward", wraps=self.model.forward) as forward:
            losses = wrapper._compute_sft_loss(
                self.model, self.targets, materials, thicknesses
            )

        # then
        inputs = forward.call_args.kwargs
        torch.testing.assert_close(inputs["rta_targets"], self.targets)
        torch.testing.assert_close(inputs["current_materials"], materials[:, :-1])
        torch.testing.assert_close(
            inputs["current_thicknesses"], torch.tensor([[0.6, 0.6, 0.2, 0.6, 0.6]])
        )
        expected_mask = torch.zeros(1, 5, self.dataset.num_tokens, dtype=torch.bool)
        expected_mask[0, 0, 3] = True
        expected_mask[0, 1, 0] = True
        expected_mask[0, 2, [0, 1]] = True
        expected_mask[0, 3, 6] = True
        expected_mask[0, 4, [0, 1]] = True
        torch.testing.assert_close(inputs["action_mask"], expected_mask)
        self.assertAlmostEqual(losses.material_loss.item(), math.log(2.0) / 4, places=6)
        self.assertEqual(losses.num_valid_tokens, 4)
        losses.loss.backward()
        torch.testing.assert_close(self.model.material_bias.grad[2], torch.tensor(0.0))

    def test_unrestricted_sft_uses_solids_for_the_first_thin_film(self) -> None:
        # given
        model = DummyLogitBiasInverseDesigner(num_tokens=self.dataset.num_tokens)
        wrapper = self.build_wrapper("sft")
        materials = torch.tensor([[5, 3, 0, 1, 6, 4]])

        # when
        losses = wrapper._compute_sft_loss(
            model, self.targets, materials, torch.full(materials.shape, 0.6)
        )

        # then
        expected = (math.log(3) + math.log(4) + math.log(5)) / 4
        self.assertAlmostEqual(losses.material_loss.item(), expected, places=6)

    def test_sft_rejects_each_forbidden_role_and_reports_the_offending_alias(
        self,
    ) -> None:
        # given
        wrapper = self.build_wrapper("sft")
        for row, expected in (
            ([5, 3, 1, 1, 6], "action 1: material 'Substrate'.*thin film"),
            ([5, 3, 0, 0, 6], "action 2: material 'Film'.*substrate"),
            ([5, 3, 0, 3, 6], "action 2: material 'Air'.*substrate"),
            ([5, 0, 0, 1, 6], "action 0: token 0"),
            ([5, 0, 0, 0, 0], "action 0: token 0"),
        ):
            with self.subTest(row=row):
                materials = torch.tensor([[5, 3, 0, 1, 6], row])

                # when / then
                with self.assertRaisesRegex(ValueError, "row 1, " + expected):
                    wrapper._compute_sft_loss(
                        self.model,
                        self.targets.expand(2, -1, -1),
                        materials,
                        torch.full(materials.shape, 0.6),
                    )

    def test_ppo_and_grpo_replay_the_restricted_policy_likelihood_and_entropy(
        self,
    ) -> None:
        for method in ("ppo", "grpo"):
            with self.subTest(method=method):
                # given
                wrapper = self.build_wrapper(method)
                # when
                with patch.object(
                    self.model, "forward", wraps=self.model.forward
                ) as forward:
                    statistics = wrapper._compute_policy_statistics(
                        self.model,
                        self.targets,
                        self.actions,
                        self.thicknesses,
                        self.active,
                    )
                # then
                self.assertEqual(
                    forward.call_args.kwargs["action_mask"].dtype, torch.float32
                )
                torch.testing.assert_close(
                    statistics.log_prob_joint, self.expected_log_prob
                )
                torch.testing.assert_close(
                    statistics.entropy_state, -self.expected_log_prob
                )

    def test_sft_reports_token_index_when_custom_alias_table_is_incomplete(
        self,
    ) -> None:
        # given
        wrapper = self.build_wrapper("sft")
        del wrapper._indices_to_alias[1]
        materials = torch.tensor([[5, 3, 1, 1, 6]])

        # when / then
        with self.assertRaisesRegex(
            ValueError, "action 1: material 1 is not allowed as a thin film"
        ):
            wrapper._compute_sft_loss(
                self.model, self.targets, materials, torch.ones_like(materials).float()
            )

    def test_evaluation_decodes_one_greedy_candidate_for_each_training_method(
        self,
    ) -> None:
        # given
        model = FixedValidationInverseDesigner(
            torch.tensor([[3, 0, 0, 0, 0]]), self.thicknesses, torch.tensor([False])
        )
        materials = torch.tensor([[5, 3, 0, 1, 6, 4]])
        batch = {
            "materials": materials,
            "thicknesses": torch.full(materials.shape, 0.6),
            "target_rta": self.targets,
        }
        for method in ("sft", "ppo", "grpo", "dpo"):
            wrapper = self.build_wrapper(method)
            wrapper._max_steps = 5
            with (
                self.subTest(method=method),
                patch.object(self.model, "decode", wraps=model.decode) as decode,
            ):
                # when
                wrapper.evaluate(self.model, [batch])

                # then
                self.assertIs(decode.call_args.kwargs["greedy"], True)
                self.assertEqual(decode.call_args.kwargs["num_samples"], 1)

    def test_rollout_collection_preserves_stochastic_mode_for_unconstrained_policies(
        self,
    ) -> None:
        # given
        model = DummyLogitBiasInverseDesigner(num_tokens=self.dataset.num_tokens)
        fixed_trajectory = FixedValidationInverseDesigner(
            torch.tensor([[3, 0, 0, 0, 0]]), self.thicknesses, torch.tensor([False])
        )
        for method, samples in (("ppo", 1), ("grpo", 8)):
            wrapper = self.build_wrapper(method)
            wrapper._max_steps = 5
            wrapper._min_eos_step = 4
            with (
                self.subTest(method=method),
                patch.object(model, "decode", wraps=fixed_trajectory.decode) as decode,
            ):
                # when
                if method == "ppo":
                    wrapper._collect_rollout(model, self.targets)
                else:
                    wrapper._collect_grouped_rollout(model, self.targets)

                # then
                self.assertIs(decode.call_args.kwargs["greedy"], False)
                self.assertEqual(decode.call_args.kwargs["num_samples"], samples)
                self.assertEqual(decode.call_args.kwargs["min_eos_step"], 4)

    def test_grpo_reference_kl_and_dpo_likelihoods_exclude_forbidden_logits(
        self,
    ) -> None:
        # given
        grpo = self.build_wrapper("grpo")
        dpo = self.build_wrapper("dpo")

        # when
        with patch.object(
            self.reference, "forward", wraps=self.reference.forward
        ) as forward:
            policy_log_prob, entropy, kl = (
                grpo._compute_policy_statistics_and_reference_kl(
                    self.model,
                    self.targets,
                    self.actions,
                    self.thicknesses,
                    self.active,
                )
            )
        policy_likelihood = dpo._compute_average_log_likelihood(
            self.model, self.targets, self.actions, self.thicknesses
        )
        reference_likelihood = dpo._compute_average_log_likelihood(
            self.reference, self.targets, self.actions, self.thicknesses
        )

        # then
        self.assertEqual(forward.call_args.kwargs["action_mask"].dtype, torch.float32)
        torch.testing.assert_close(policy_log_prob, self.expected_log_prob)
        torch.testing.assert_close(entropy, -self.expected_log_prob)
        torch.testing.assert_close(
            kl, torch.tensor([[0.0, 0.0, self.expected_kl, 0.0, 0.0]])
        )
        self.assertAlmostEqual(policy_likelihood.item(), -math.log(2.0) / 4, places=6)
        self.assertAlmostEqual(
            reference_likelihood.item(), math.log(0.75) / 4, places=6
        )

    def test_grpo_update_assigns_zero_gradient_to_forbidden_material_logits(
        self,
    ) -> None:
        # given
        wrapper = self.build_wrapper("grpo")
        wrapper._max_grad_norm = None
        wrapper._epochs_per_iter = 1
        rollout = TensorDict(
            {
                "rta_targets": self.targets,
                "action_materials": self.actions,
                "action_thicknesses_state": self.thicknesses,
                "mask_active": self.active,
                "log_prob_old": self.expected_log_prob,
                "advantages": torch.ones(1),
            },
            batch_size=[1],
        )

        # when
        statistics = wrapper._grpo_update(self.model, rollout)

        # then
        self.assertEqual(statistics.num_optimizer_steps, 1)
        self.assertAlmostEqual(statistics.approx_kl, 0.0, places=6)
        gradient = self.model.material_bias.grad
        torch.testing.assert_close(gradient[2:], torch.zeros_like(gradient[2:]))
        self.assertGreater(gradient[0].item(), 0)
        self.assertLess(gradient[1].item(), 0)

    def test_policy_hooks_affect_both_rollouts_and_likelihoods(self) -> None:
        # given
        model = TransformerInverseDesigner(
            num_tokens=7,
            embedding_size=8,
            padding_token_idx=4,
            start_of_structure_token_idx=5,
            end_of_structure_idx=6,
            air_material_idx=3,
            decoder_num_heads=2,
            decoder_ff_hidden_dim=8,
            num_decoder_blocks=1,
            num_wavelengths=1,
            rta_mean=torch.zeros(3),
            rta_std=torch.ones(3),
            t_min_um=0.1,
            t_max_um=1.1,
            max_seq_len=5,
            thin_film_indices=[0, 2],
            substrate_indices=[1],
        )
        with torch.no_grad():
            model.material_output_head[-1].W.zero_()
            model.material_output_head[-1].b[1] = 100.0

        def prefer_film(module, inputs, result):
            result.material_logits[..., 0] += 10.0

        # when
        with model.register_forward_hook(prefer_film):
            rollout = model.decode(self.targets, True, 5)
            actions = rollout.materials[:, 0]
            state = rollout.thicknesses_state[:, 0]
            for method in ("ppo", "grpo"):
                wrapper = self.build_wrapper(method)
                replay = wrapper._compute_policy_statistics(
                    model, self.targets, actions, state, actions != 4
                )
                # then
                torch.testing.assert_close(actions, torch.tensor([[3, 0, 1, 6, 4]]))
                torch.testing.assert_close(
                    replay.log_prob_joint,
                    (rollout.log_prob_mat + rollout.log_prob_thick_state)[:, 0],
                )

    def test_group_replay_passes_spectrum_prefix_and_mask_to_both_policies(
        self,
    ) -> None:
        # given
        grpo = self.build_wrapper("grpo")
        dpo = self.build_wrapper("dpo")
        history = torch.tensor([[0.6, 0.13, 0.21, 0.0, 0.0]])
        expected_mask = torch.tensor(
            [
                [
                    [0, 0, 0, 1, 0, 0, 0],
                    [1, 0, 0, 0, 0, 0, 0],
                    [1, 1, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 1],
                    [1, 1, 0, 0, 0, 0, 0],
                ]
            ],
            dtype=torch.float32,
        )
        calls = []

        def record(module, args, kwargs):
            calls.append(module)
            torch.testing.assert_close(kwargs["rta_targets"], self.targets)
            torch.testing.assert_close(
                kwargs["current_materials"], torch.tensor([[5, 3, 0, 1, 6]])
            )
            torch.testing.assert_close(
                kwargs["current_thicknesses"],
                torch.tensor([[0.6, 0.6, 0.13, 0.21, 0.0]]),
            )
            torch.testing.assert_close(kwargs["action_mask"], expected_mask)

        # when
        with (
            self.model.register_forward_pre_hook(record, with_kwargs=True),
            self.reference.register_forward_pre_hook(record, with_kwargs=True),
        ):
            grpo._compute_policy_statistics_and_reference_kl(
                self.model, self.targets, self.actions, history, self.active
            )
            for policy in (self.model, self.reference):
                dpo._compute_average_log_likelihood(
                    policy, self.targets, self.actions, history
                )

        # then
        self.assertEqual(
            calls, [self.model, self.reference, self.model, self.reference]
        )

    def test_reference_hooks_are_respected_in_group_updates_preferences_and_diagnostics(
        self,
    ) -> None:
        # given
        model = self.model
        reference = self.reference
        grpo = self.build_wrapper("grpo")
        dpo = self.build_wrapper("dpo")

        def align_logits(module, inputs, result):
            result.material_logits = result.material_logits.clone()
            result.material_logits[..., 1] = math.log(2)

        decoded = InverseDesignerDecodeOutput(
            materials=self.actions[:, None],
            thicknesses=self.thicknesses[:, None],
            thicknesses_state=self.thicknesses[:, None],
            log_prob_mat=self.active[:, None].float(),
            log_prob_thick=self.active[:, None].float(),
            log_prob_thick_state=self.active[:, None].float(),
            entropy=self.active[:, None].float(),
            entropy_state=self.active[:, None].float(),
            is_valid=self.active[:, None],
            batch_size=[1, 1, 5],
        )
        # when
        with (
            model.register_forward_hook(align_logits),
            reference.register_forward_hook(align_logits),
        ):
            _, _, kl = grpo._compute_policy_statistics_and_reference_kl(
                model, self.targets, self.actions, self.thicknesses, self.active
            )
            likelihood = dpo._compute_average_log_likelihood(
                reference, self.targets, self.actions, self.thicknesses
            )
            diagnostic = compute_policy_diagnostics(
                model, reference, decoded, self.targets[0], self.dataset, 0.1, 1.1
            )
        # then
        torch.testing.assert_close(kl, torch.zeros_like(kl))
        self.assertAlmostEqual(likelihood.item(), math.log(2 / 3) / 4, places=6)
        self.assertAlmostEqual(diagnostic.reference_kl, 0.0, places=6)

    def test_later_minimum_eos_step_matches_rollout_and_replay(self) -> None:
        # given
        model = TransformerInverseDesigner(
            num_tokens=7,
            embedding_size=8,
            padding_token_idx=4,
            start_of_structure_token_idx=5,
            end_of_structure_idx=6,
            air_material_idx=3,
            decoder_num_heads=2,
            decoder_ff_hidden_dim=8,
            num_decoder_blocks=1,
            num_wavelengths=1,
            rta_mean=torch.zeros(3),
            rta_std=torch.ones(3),
            t_min_um=0.1,
            t_max_um=1.1,
            max_seq_len=7,
            thin_film_indices=[0],
            substrate_indices=[1],
        )
        with torch.no_grad():
            model.material_output_head[-1].W.zero_()
            model.material_output_head[-1].b[1] = 1000.0
        wrapper = self.build_wrapper("ppo")
        wrapper._max_steps = 7
        cases = {
            3: [3, 0, 1, 6, 4, 4, 4],
            4: [3, 0, 0, 1, 6, 4, 4],
            5: [3, 0, 0, 0, 1, 6, 4],
        }
        for minimum, expected in cases.items():
            with self.subTest(minimum=minimum):
                wrapper._min_eos_step = minimum

                # when
                with patch.object(model, "decode", wraps=model.decode) as decode:
                    rollout = wrapper._decode(
                        model, self.targets, greedy=False, num_samples=2
                    )
                actions = rollout.materials[0]
                replay = wrapper._compute_policy_statistics(
                    model,
                    self.targets.expand(2, -1, -1),
                    actions,
                    rollout.thicknesses_state[0],
                    actions != self.dataset.padding_idx,
                )

                # then
                self.assertIs(decode.call_args.kwargs["greedy"], False)
                torch.testing.assert_close(actions, torch.tensor([expected, expected]))
                torch.testing.assert_close(
                    replay.log_prob_joint,
                    (rollout.log_prob_mat + rollout.log_prob_thick_state)[0],
                )
                torch.testing.assert_close(
                    replay.entropy_state, rollout.entropy_state[0]
                )

    def test_per_target_diagnostics_use_the_same_support_as_policy_replay(self) -> None:
        # given
        materials = self.actions.unsqueeze(1)
        thicknesses = self.thicknesses.unsqueeze(1)
        zeros = torch.zeros_like(thicknesses)
        decode = InverseDesignerDecodeOutput(
            materials=materials,
            thicknesses=thicknesses,
            thicknesses_state=thicknesses,
            log_prob_mat=zeros,
            log_prob_thick=zeros,
            log_prob_thick_state=zeros,
            entropy=zeros,
            entropy_state=zeros,
            is_valid=self.active.unsqueeze(1),
            batch_size=list(materials.shape),
        )

        # when
        output = compute_policy_diagnostics(
            self.model, self.reference, decode, self.targets[0], self.dataset, 0.1, 1.1
        )

        # then
        self.assertAlmostEqual(output.reference_kl, self.expected_kl / 4, places=6)
        self.assertAlmostEqual(output.policy_entropy, math.log(2) / 4, places=6)

        # given
        self.reference.thin_film_mask[2] = True

        # when / then
        with self.assertRaisesRegex(ValueError, "different thin-film"):
            compute_policy_diagnostics(
                self.model,
                self.reference,
                decode,
                self.targets[0],
                self.dataset,
                0.1,
                1.1,
            )

    def test_reference_models_must_use_the_same_material_roles(self) -> None:
        # given
        self.reference.thin_film_mask = self.model.thin_film_mask
        self.reference.substrate_mask[2] = True

        # when / then
        with self.assertRaisesRegex(ValueError, "different substrate"):
            validate_reference_material_roles(self.model, self.reference)

        # given
        unconstrained_model = DummyLogitBiasInverseDesigner(self.dataset.num_tokens)

        # when / then
        for policy, reference in (
            (unconstrained_model, self.model),
            (self.model, unconstrained_model),
        ):
            with self.subTest(policy_is_restricted=policy is self.model):
                with self.assertRaisesRegex(ValueError, "different thin-film"):
                    validate_reference_material_roles(policy, reference)

    def test_group_policy_updates_reject_reference_role_mismatches_before_an_optimizer_step(
        self,
    ) -> None:
        # given
        self.reference.substrate_mask[2] = True
        pairs = DPOPreferencePairs(
            rta_targets=self.targets,
            winner_materials=self.actions,
            winner_thicknesses_state=self.thicknesses,
            loser_materials=self.actions,
            loser_thicknesses_state=self.thicknesses,
            winner_rewards=torch.ones(1),
            loser_rewards=torch.zeros(1),
        )
        rollout = TensorDict(
            {
                "rta_targets": self.targets,
                "action_materials": self.actions,
                "action_thicknesses_state": self.thicknesses,
                "mask_active": self.active,
                "log_prob_old": self.expected_log_prob,
                "advantages": torch.ones(1),
            },
            batch_size=[1],
        )
        original_logits = self.model.material_bias.detach().clone()

        # when / then
        with self.assertRaisesRegex(ValueError, "different substrate"):
            self.build_wrapper("dpo")._dpo_update(self.model, pairs)
        with self.assertRaisesRegex(ValueError, "different substrate"):
            self.build_wrapper("grpo")._grpo_update(self.model, rollout)
        torch.testing.assert_close(self.model.material_bias, original_logits)

import unittest
from unittest.mock import patch

import torch
from torch.nn.modules.module import (
    register_module_forward_hook,
    register_module_forward_pre_hook,
)

from multilayerai.model.layers.mha import MultiheadAttention
from multilayerai.model.layers.positional_encoding import SinusoidalPositionalEncoding
from tests.multilayerai.model.transformer.test_decode_cache import (
    build_designer,
    spectra,
    assert_decodes_match,
)


class TestCacheFallback(unittest.TestCase):
    def test_designer_hook_can_change_material_predictions_with_either_setting(
        self,
    ) -> None:
        # given
        model = build_designer()
        calls = []

        def force_film(module, args, result):
            calls.append(result.material_logits.size(1))
            result.material_logits[..., 4] = 100.0

        # when / then
        for enabled in (True, False):
            model.kv_cache = enabled
            calls.clear()
            with model.register_forward_hook(force_film):
                self.assertFalse(model.uses_kv_cache())
                actual = model.decode(spectra(), True, 5)
            self.assertEqual(actual.materials.tolist(), [[[4] * 5]] * 2)
            self.assertEqual(calls, list(range(1, 6)))

    def test_nested_dropout_and_replaced_layers_use_original_prefixes(self) -> None:
        # given
        model = build_designer().train()
        model.layer_embedding.token_projection.append(torch.nn.Dropout(0.5))
        with torch.random.fork_rng(devices=[]):
            # when
            torch.manual_seed(47)
            result = model.decode(spectra(), True, 5, min_eos_step=5)
            self.assertFalse(model.uses_kv_cache())
            model.kv_cache = False
            torch.manual_seed(47)
            expected = model.decode(spectra(), True, 5, min_eos_step=5)
            # then
            assert_decodes_match(result, expected)

        # given / when / then
        for name in ("layer_embedding", "decoder_blocks"):
            model = build_designer()
            if name == "layer_embedding":
                model.layer_embedding = torch.nn.Identity()
            else:
                model.decoder_blocks[0] = torch.nn.Identity()
            self.assertFalse(model.supports_position_decoding())

    def test_nested_or_shared_position_tables_always_receive_the_whole_prefix(
        self,
    ) -> None:
        # given
        for encoding in ("sinusoidal", "learned_absolute"):
            model = build_designer(True, encoding)
            self.assertTrue(model.uses_kv_cache())
            model.material_output_head.insert(0, model.positional_encoder)
            with model.register_forward_hook(lambda module, args, output: None):
                expected = model.decode(spectra(), True, 7, min_eos_step=6)
            # when / then
            for enabled in (False, True):
                model.kv_cache = enabled
                self.assertFalse(model.supports_position_decoding())
                assert_decodes_match(
                    model.decode(spectra(), True, 7, min_eos_step=6), expected
                )

    def test_module_hooks_can_change_predictions_and_removal_restores_cache(
        self,
    ) -> None:
        # given
        model = build_designer(True, encoder=1)

        def force_film(module, inputs, output):
            output[..., 4] = 100.0
            return output

        # when
        handle = model.material_output_head.register_forward_hook(force_film)
        try:
            self.assertEqual(model.uses_kv_cache(), False)
            actual = model.decode(spectra(), True, 5)
        finally:
            handle.remove()
        # then
        self.assertEqual(actual.materials.tolist(), [[[3, 4, 4, 4, 4]]] * 2)
        self.assertEqual(model.uses_kv_cache(), True)
        self.assertEqual(model._forward_hooks, {})
        with model.rta_encoder_blocks[0].register_forward_pre_hook(
            lambda module, inputs: None
        ):
            self.assertEqual(model.uses_kv_cache(), False)
        with register_module_forward_hook(lambda module, inputs, output: None):
            self.assertEqual(model.uses_kv_cache(), False)
        with register_module_forward_pre_hook(lambda module, inputs: None):
            self.assertEqual(model.uses_kv_cache(), False)

    def test_interventions_require_original_attention_and_release_stale_captures(
        self,
    ) -> None:
        # given
        model = build_designer(True, encoder=1)
        cross = model.decoder_blocks[1]._cross_attention.mha
        encoder = model.rta_encoder_blocks[0].self_attention.mha
        for field in (
            "attention_pattern_override",
            "value_override",
            "head_out_override",
            "head_out_patch_spec",
            "capture_head_tensors",
            "capture_attention_pattern",
        ):
            with (
                self.subTest(field=field),
                patch.object(
                    encoder,
                    field,
                    True if field.startswith("capture") else torch.zeros(1),
                ),
            ):
                self.assertEqual(model.uses_kv_cache(), False)
        # when
        with patch.object(cross, "capture_head_tensors", True):
            captured = model.decode(spectra(), True, 4)
        self.assertEqual(cross.last_value.shape, (2, 3, 4, 3))
        self.assertEqual(cross.last_head_out.shape, (2, 4, 4, 12))
        restored = model.decode(spectra(), True, 4)
        # then
        assert_decodes_match(captured, restored, 1e-5)
        self.assertIsNone(cross.last_value)
        self.assertIsNone(cross.last_head_out)
        self.assertIsNone(cross.last_attention_output)

    def test_replaced_decoder_layers_keep_their_forward_behavior(self) -> None:
        # given
        for enabled in (False, True):
            model = build_designer(enabled)
            block = model.decoder_blocks[1]
            for layer in (
                model.positional_encoder,
                model.material_output_head,
                model.material_output_head[-1],
                model.layer_embedding.token_projection[0],
                model.thickness_output_head,
                model.value_head,
                block._feed_forward,
                block,
                block._causal_self_attention,
                block._cross_attention,
                block._causal_self_attention.mha,
                block._cross_attention.mha,
            ):
                # when
                with (
                    self.subTest(enabled=enabled, layer=type(layer)),
                    patch.object(layer, "forward", wraps=layer.forward) as forward,
                ):
                    model.decode(spectra(), True, 4)
                    # then
                    self.assertFalse(model.uses_kv_cache())
                    lengths = [
                        (
                            call.kwargs["query"]
                            if isinstance(layer, MultiheadAttention)
                            else call.args[0]
                        ).size(1)
                        for call in forward.call_args_list
                    ]
                    self.assertEqual(lengths, [1, 2, 3, 4])
                self.assertEqual(model.uses_kv_cache(), enabled)

    def test_swapping_builtin_position_encoders_keeps_their_actual_behavior(
        self,
    ) -> None:
        # given
        for encoding, replacement in (
            ("learned_absolute", torch.nn.Identity()),
            ("rope", SinusoidalPositionalEncoding(8, 12)),
        ):
            model = build_designer(False, encoding)
            model.positional_encoder = replacement
            reference = model.decode(spectra(), True, 5)
            # when
            model.kv_cache = True
            actual = model.decode(spectra(), True, 5)
            # then
            self.assertEqual(model.uses_kv_cache(), False)
            assert_decodes_match(actual, reference)

    def test_two_argument_embedding_override_receives_original_prefixes(self) -> None:
        # given
        model = build_designer(True)
        embedding = model.layer_embedding
        original = embedding.forward

        def embed(materials, thicknesses):
            return original(materials, thicknesses)

        # when
        with patch.object(embedding, "forward", side_effect=embed) as forward:
            model.decode(spectra(), True, 4)
        # then
        self.assertEqual(
            [call.args[0].size(1) for call in forward.call_args_list], [1, 2, 3, 4]
        )

    def test_distinct_self_and_cross_rotary_settings_use_independent_positions(
        self,
    ) -> None:
        # given
        for heads, rotate in ((4, False), (3, True)):
            model = build_designer(False)
            model.decoder_blocks[0]._cross_attention.mha = MultiheadAttention(
                12, heads, use_rotary_embeddings=rotate
            )
            reference = model.decode(spectra(), True, 5)
            # when
            model.kv_cache = True
            actual = model.decode(spectra(), True, 5)
            # then
            self.assertEqual(model.uses_kv_cache(), False)
            assert_decodes_match(actual, reference)

    def test_substituting_a_custom_positional_encoder_uses_full_prefixes(self) -> None:
        # given
        class TrackPositions(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lengths = []

            def forward(self, inputs: torch.Tensor) -> torch.Tensor:
                self.lengths.append(inputs.size(1))
                return inputs

        model = build_designer(True)
        replacement = TrackPositions()
        model.positional_encoder = replacement
        # when
        model.decode(spectra(), True, 4)
        # then
        self.assertEqual(replacement.lengths, [1, 2, 3, 4])

    def test_custom_cross_attention_values_affect_cached_models(self) -> None:
        # given
        model = build_designer(False)
        cross = model.decoder_blocks[0]._cross_attention.mha

        def zero_attention(query, key, value, attn_mask):
            return torch.zeros_like(query)

        # when
        original = model.decode(spectra(), True, 5)
        with patch.object(cross, "forward", zero_attention):
            reference = model.decode(spectra(), True, 5)
            self.assertFalse(
                torch.equal(original.thicknesses_state, reference.thicknesses_state)
            )
            for enabled in (True, False):
                model.kv_cache = enabled
                actual = model.decode(spectra(), True, 5)
                # then
                assert_decodes_match(actual, reference)

    def test_role_override_accepting_only_materials_sees_the_full_prefix(self) -> None:
        # given
        model = build_designer(True)
        embedding = model.layer_embedding
        original = embedding.layer_roles

        def roles(materials):
            return original(materials)

        # when
        with patch.object(embedding, "layer_roles", side_effect=roles) as override:
            result = model.decode(spectra(), True, 4)
        # then
        self.assertEqual(
            [call.args[0].size(1) for call in override.call_args_list], [1, 2, 3, 4]
        )
        model.kv_cache = False
        with patch.object(embedding, "layer_roles", side_effect=roles):
            assert_decodes_match(result, model.decode(spectra(), True, 4))

    def test_custom_material_mask_and_padding_mask_are_preserved(self) -> None:
        # given
        model = build_designer(True)
        original = model._mask_material_logits

        def force_film(logits, materials, minimum, mask):
            allowed = original(logits, materials, minimum, mask)
            allowed[:, 1:, 4] = 100
            return allowed

        # when
        with patch.object(model, "_mask_material_logits", force_film):
            result = model.decode(spectra(), True, 5)
        with patch.object(
            model, "_create_padding_mask", wraps=model._create_padding_mask
        ) as padding:
            model.decode(spectra(), True, 4)
        # then
        self.assertEqual(result.materials.tolist(), [[[3, 4, 4, 4, 4]]] * 2)
        self.assertEqual(
            [call.args[0].size(1) for call in padding.call_args_list], [1, 2, 3, 4]
        )
        self.assertEqual(model.uses_kv_cache(), True)

    def test_instance_override_runs_for_every_step_including_multi_sample_expansion(
        self,
    ) -> None:
        # given
        model = build_designer(True)
        # when
        with (
            patch.object(model, "forward", wraps=model.forward) as forward,
            torch.random.fork_rng(devices=[]),
        ):
            model.decode(spectra(), False, 4, 3, min_eos_step=6)
        # then
        self.assertEqual(
            [call.kwargs["min_eos_step"] for call in forward.call_args_list], [6] * 4
        )
        torch.testing.assert_close(
            forward.call_args.kwargs["rta_targets"],
            spectra().repeat_interleave(3, dim=0),
        )
        self.assertEqual(model.uses_kv_cache(), True)

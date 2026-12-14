import copy
import unittest
from unittest.mock import patch

import torch

from multilayerai.configuration.transformer_architecture import (
    PositionEmbeddingType,
)
from multilayerai.model.transformer.decode_cache import PositionDecoder
from multilayerai.model.abstract_inverse_designer import InverseDesignerDecodeOutput
from multilayerai.model.transformer.transformer_inverse_designer import (
    TransformerInverseDesigner,
)


def build_designer(
    kv_cache: bool = True,
    encoding: PositionEmbeddingType = "rope",
    fanformer: bool = False,
    encoder: int = 0,
    capacity: int = 8,
) -> TransformerInverseDesigner:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(61)
        model = TransformerInverseDesigner(
            num_tokens=8,
            embedding_size=12,
            padding_token_idx=0,
            start_of_structure_token_idx=1,
            end_of_structure_idx=2,
            air_material_idx=3,
            decoder_num_heads=4,
            decoder_ff_hidden_dim=24,
            num_decoder_blocks=2,
            num_wavelengths=3,
            rta_mean=torch.tensor([0.3, 0.2, 0.5]),
            rta_std=torch.tensor([0.1, 0.2, 0.3]),
            t_min_um=0.01,
            t_max_um=0.30,
            max_seq_len=capacity,
            position_embedding_type=encoding,
            is_fanformer=fanformer,
            num_encoder_blocks=encoder,
            encoder_num_heads=4,
            encoder_ff_hidden_dim=16,
            thin_film_indices=[4, 5, 6],
            substrate_indices=[3, 5, 7],
            kv_cache=kv_cache,
        )
        with torch.no_grad():
            for parameter in model.parameters():
                if parameter.ndim > 1:
                    parameter.normal_(std=0.16)
                else:
                    parameter.add_(torch.randn_like(parameter) * 0.07)
        return model.eval()


def spectra() -> torch.Tensor:
    return torch.tensor(
        [
            [[0.1, 0.7, 0.2], [0.2, 0.2, 0.6], [0.3, 0.1, 0.6]],
            [[0.9, 0.1, 0.0], [0.1, 0.1, 0.8], [0.4, 0.5, 0.1]],
        ]
    )


def assert_decodes_match(
    actual: InverseDesignerDecodeOutput,
    expected: InverseDesignerDecodeOutput,
    tolerance: float = 0.0,
) -> None:
    for field in (
        "materials",
        "thicknesses",
        "thicknesses_state",
        "log_prob_mat",
        "log_prob_thick",
        "log_prob_thick_state",
        "entropy",
        "entropy_state",
        "is_valid",
    ):
        result = getattr(actual, field)
        reference = getattr(expected, field)
        if tolerance == 0:
            torch.testing.assert_close(
                result.contiguous().view(torch.uint8),
                reference.contiguous().view(torch.uint8),
            )
        torch.testing.assert_close(
            result,
            reference,
            rtol=tolerance,
            atol=tolerance,
            msg=lambda message: f"{field}: {message}",
        )
        if result.requires_grad:
            raise AssertionError(f"Unexpected gradient for {field}")


class TestDecodeCache(unittest.TestCase):
    def test_invalid_runtime_flag_cannot_silently_change_decoding(self) -> None:
        # given
        model = build_designer(True)
        model.kv_cache = "invalid"
        # when / then
        with self.assertRaisesRegex(ValueError, "kv_cache"):
            model.decode(spectra(), True, 4)

        with self.assertRaisesRegex(ValueError, "kv_cache"):
            PositionDecoder(model, spectra(), 4)

    @torch.no_grad()
    def test_cached_prefixes_must_advance_one_position_at_a_time(self) -> None:
        # given
        model = build_designer()
        decoder = PositionDecoder(model, spectra(), 3)
        materials = torch.tensor([[1, 3, 5, 4], [1, 3, 6, 5]])
        thicknesses = materials.float() / 30

        def step(length):
            return decoder.hidden(materials[:, :length], thicknesses[:, :length])

        # when / then
        for invalid in (0, 4):
            with self.assertRaisesRegex(ValueError, "Prefix length"):
                step(invalid)
        with self.assertRaisesRegex(ValueError, "grow by one"):
            step(2)
        step(1)
        for invalid in (1, 3):
            with self.assertRaisesRegex(ValueError, "grow by one"):
                step(invalid)
        step(2)
        actual = step(3)
        model.kv_cache = False
        expected = PositionDecoder(model, spectra(), 3).hidden(
            materials[:, :3], thicknesses[:, :3]
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_constructor_rejects_a_non_boolean_cache_flag(self) -> None:
        # given / when / then
        with self.assertRaisesRegex(ValueError, "kv_cache"):
            build_designer("unknown")

    @torch.no_grad()
    def test_fixed_prefixes_match_full_forward_with_odd_heads_padding_and_shared_spectra(
        self,
    ) -> None:
        # given
        materials = torch.tensor(
            [
                [1, 3, 4, 5, 6, 7, 2],
                [1, 3, 6, 3, 2, 0, 0],
                [1, 3, 5, 4, 5, 2, 0],
                [1, 3, 5, 6, 5, 4, 3],
            ]
        )
        thicknesses = torch.linspace(0.01, 0.30, materials.numel()).reshape_as(
            materials
        )
        expanded = spectra().repeat_interleave(2, dim=0)
        for encoding in ("rope", "sinusoidal", "learned_absolute"):
            for fanformer, encoder in ((False, 0), (True, 1)):
                with self.subTest(encoding=encoding, fanformer=fanformer):
                    model = build_designer(True, encoding, fanformer, encoder)
                    expected = model(expanded, materials, thicknesses, min_eos_step=5)
                    decoder = PositionDecoder(model, spectra().flatten(1), 7)
                    # when
                    for end in range(1, 8):
                        step = model._position_predictions(
                            decoder, materials[:, :end], thicknesses[:, :end], 5
                        )
                        # then
                        self.assertEqual(step.batch_size, torch.Size([4, 1]))
                        for field in (
                            "material_logits",
                            "thickness_mu",
                            "thickness_kappa",
                            "value",
                        ):
                            torch.testing.assert_close(
                                getattr(step, field),
                                getattr(expected, field)[:, end - 1 : end],
                                rtol=2e-5,
                                atol=2e-6,
                            )

    @torch.no_grad()
    def test_incremental_mask_supports_unrestricted_roles(self) -> None:
        # given
        model = build_designer(True)
        model.thin_film_mask = None
        model.substrate_mask = None
        materials = torch.tensor([[1, 3, 5], [1, 3, 6]])
        prefix = materials.float() / 30
        expected = model(spectra(), materials, prefix)
        # when
        decoder = PositionDecoder(model, spectra(), 3)
        for end in range(1, 4):
            step = model._position_predictions(
                decoder, materials[:, :end], prefix[:, :end], 3
            )
            # then
            torch.testing.assert_close(
                step.material_logits[:, 0],
                expected.material_logits[:, end - 1],
                atol=2e-6,
                rtol=2e-5,
            )

    def test_sampled_decode_preserves_target_groups_and_random_draw_order(
        self,
    ) -> None:
        # given
        model = build_designer(True, "sinusoidal", encoder=1)
        reference = copy.deepcopy(model)
        reference.kv_cache = False
        # when
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(326)
            expected = reference.decode(spectra(), False, 7, 3, min_eos_step=5)
            state = torch.random.get_rng_state()
            torch.manual_seed(326)
            result = model.decode(spectra(), False, 7, 3, min_eos_step=5)
            # then
            assert_decodes_match(result, expected)
            torch.testing.assert_close(torch.random.get_rng_state(), state)
            self.assertEqual(result.batch_size, torch.Size([2, 3, 7]))

    def test_long_sampled_prefixes_remain_bitwise_identical_with_fourier_feedback(
        self,
    ) -> None:
        # given
        for encoding, fanformer in (("learned_absolute", True), ("rope", False)):
            model = build_designer(True, encoding, fanformer, encoder=1, capacity=18)
            with torch.random.fork_rng(devices=[]):
                # when
                torch.manual_seed(2033)
                actual = model.decode(
                    spectra().flatten(1), False, 18, 4, min_eos_step=17
                )
                state = torch.random.get_rng_state()
                model.kv_cache = False
                torch.manual_seed(2033)
                expected = model.decode(
                    spectra().flatten(1), False, 18, 4, min_eos_step=17
                )
                # then
                assert_decodes_match(actual, expected)
                torch.testing.assert_close(torch.random.get_rng_state(), state)
                self.assertGreater(torch.unique(actual.thicknesses_state).numel(), 10)

    @torch.no_grad()
    def test_uncached_decoder_rereads_prior_layers_and_spectrum_for_each_prediction(
        self,
    ) -> None:
        # given
        model = build_designer(False)
        targets = spectra()
        decoder = PositionDecoder(model, targets, 5)
        materials = torch.tensor([[1, 3, 4, 5], [1, 3, 5, 4]])
        thicknesses = materials.float() / 30
        first = decoder.hidden(materials, thicknesses)
        # when
        targets.copy_(targets.flip(0))
        thicknesses[:, 2] = 0.29
        repeated = decoder.hidden(materials, thicknesses)
        fresh = PositionDecoder(model, targets, 5).hidden(materials, thicknesses)
        # then
        self.assertIsNone(decoder.cache)
        self.assertFalse(torch.equal(first, repeated))
        torch.testing.assert_close(repeated, fresh, rtol=0, atol=0)

    def test_cached_decode_is_exact_and_isolated_across_targets_and_parameter_updates(
        self,
    ) -> None:
        # given
        model = build_designer(True, fanformer=True, encoder=1)
        reference = copy.deepcopy(model)
        reference.kv_cache = False
        with torch.random.fork_rng(devices=[]):
            for greedy in (False, True):
                targets = spectra().flip(0) if greedy else spectra()
                with torch.no_grad():
                    model.decoder_blocks[0]._cross_attention.mha.W_V.add_(0.4)
                reference.load_state_dict(model.state_dict(), strict=True)
                # when
                torch.manual_seed(9)
                expected = reference.decode(targets, greedy, 8, 3, min_eos_step=5)
                rng = torch.random.get_rng_state()
                torch.manual_seed(9)
                actual = model.decode(targets, greedy, 8, 3, min_eos_step=5)
                # then
                assert_decodes_match(actual, expected)
                torch.testing.assert_close(torch.random.get_rng_state(), rng)
                self.assertEqual(
                    actual.batch_size, torch.Size([2, 1 if greedy else 3, 8])
                )

    def test_cache_avoids_reencoding_spectra_and_replaying_earlier_tokens(self) -> None:
        for enabled, encodings, tokens in ((True, 1, 6), (False, 6, 21)):
            lengths = [1] * tokens
            # given
            model = build_designer(enabled, encoder=1)
            block = model.decoder_blocks[1]
            cross = block._cross_attention.mha
            causal = block._causal_self_attention.mha
            # when
            with (
                torch.random.fork_rng(devices=[]),
                patch.object(
                    model, "_encode_rta_context", wraps=model._encode_rta_context
                ) as encode,
                patch.object(cross, "_project", wraps=cross._project) as project,
                patch.object(causal, "_project", wraps=causal._project) as self_project,
            ):
                actual = model.decode(spectra(), False, 6, 3, min_eos_step=7)
            # then
            self.assertEqual(actual.materials.shape, (2, 3, 6))
            self.assertFalse(actual.is_valid.any())
            self.assertEqual(encode.call_count, encodings)
            self.assertEqual(encode.call_args.args[0].shape, (2, 3, 3))
            for weight in (cross.W_K, cross.W_V):
                self.assertEqual(
                    [
                        call.args[0].shape
                        for call in project.call_args_list
                        if call.args[1] is weight
                    ],
                    [(2, 3, 12)] * encodings,
                )
            for weight in (causal.W_Q, causal.W_K, causal.W_V):
                self.assertEqual(
                    [
                        call.args[0].size(1)
                        for call in self_project.call_args_list
                        if call.args[1] is weight
                    ],
                    lengths,
                )
            self.assertEqual(
                [
                    call.args[0].size(1)
                    for call in project.call_args_list
                    if call.args[1] is cross.W_Q
                ],
                lengths,
            )

    def test_mixed_stops_preserve_state_probabilities_and_entropy(self) -> None:
        # given
        model = build_designer(True)
        reference = copy.deepcopy(model)
        reference.kv_cache = False
        actions = torch.tensor([[3, 4, 7, 2, 0, 0, 0], [3, 6, 5, 4, 5, 3, 2]])
        # when
        with patch.object(
            reference, "_sample_material_indices", side_effect=actions.unbind(1)
        ):
            expected = reference.decode(spectra(), True, 8)
        with patch.object(
            model, "_sample_material_indices", side_effect=actions.unbind(1)
        ):
            actual = model.decode(spectra(), True, 8)
        # then
        assert_decodes_match(actual, expected)
        self.assertGreater(actual.thicknesses_state[0, 0, 2].item(), 0)
        self.assertEqual(actual.thicknesses[0, 0, 2].item(), 0)
        self.assertEqual(actual.is_valid.sum(-1).tolist(), [[4], [7]])

    def test_absolute_capacity_is_checked_only_when_a_position_is_consumed(
        self,
    ) -> None:
        # given
        model = build_designer(True, "learned_absolute", capacity=4)
        actions = torch.tensor([[3, 6, 7, 2], [3, 4, 7, 2]])
        # when
        with self.assertRaisesRegex(
            ValueError, "Sequence length 5 exceeds positional capacity 4"
        ):
            model.decode(spectra(), True, 8, min_eos_step=7)
        with patch.object(
            model, "_sample_material_indices", side_effect=actions.unbind(1)
        ):
            actual = model.decode(spectra(), True, 8)
        # then
        torch.testing.assert_close(actual.materials[:, 0, :4], actions)
        self.assertFalse(actual.materials[:, :, 4:].any())

    def test_empty_batch_skips_encoder(self) -> None:
        # given
        model = build_designer(True)
        # when
        with patch.object(model, "_encode_rta_context") as encode:
            actual = model.decode(spectra()[:0], False, 6, 3)
        # then
        encode.assert_not_called()
        self.assertEqual(actual.batch_size, torch.Size([0, 3, 6]))

    @torch.no_grad()
    def test_cache_storage_is_reused_and_matches_projection_precision(self) -> None:
        # given
        model = build_designer(True).double()
        decoder = PositionDecoder(model, spectra().double(), 6)
        materials = torch.tensor([[1, 3, 4], [1, 3, 6]])
        # when
        self.assertIsNone(decoder.cache[0].prefix_keys)
        self.assertIsNone(decoder.cache[0].prefix_values)
        addresses = []
        for end in range(1, 4):
            prefix = materials[:, :end]
            step = model._position_predictions(decoder, prefix, prefix.double() / 30, 3)
            keys = decoder.cache[0].prefix_keys
            values = decoder.cache[0].prefix_values
            addresses.append((keys.data_ptr(), values.data_ptr()))
            # then
            for tensor in (keys, values):
                self.assertEqual(tensor.shape, (2, 6, 4, 3))
                self.assertEqual(tensor.dtype, torch.float64)
            self.assertEqual(step.value.dtype, torch.float64)
        self.assertEqual(len(set(addresses)), 1)

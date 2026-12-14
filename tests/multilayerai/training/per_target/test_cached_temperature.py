import unittest
from unittest.mock import patch

import torch

from multilayerai.model.transformer.decode_cache import PositionDecoder
from multilayerai.model.transformer.transformer_inverse_designer import (
    TransformerInverseDesigner,
)
from multilayerai.training.per_target.temperature_policy import (
    TemperatureControlledTransformerInverseDesigner,
)
from tests.multilayerai.model.transformer.test_decode_cache import (
    spectra,
    assert_decodes_match,
)


class TestCachedTemperature(unittest.TestCase):
    def setUp(self) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(47)
            self.model = TemperatureControlledTransformerInverseDesigner(
                num_tokens=8,
                embedding_size=12,
                padding_token_idx=0,
                start_of_structure_token_idx=1,
                end_of_structure_idx=2,
                air_material_idx=3,
                decoder_num_heads=3,
                decoder_ff_hidden_dim=24,
                num_decoder_blocks=1,
                num_wavelengths=3,
                rta_mean=torch.zeros(3),
                rta_std=torch.ones(3),
                t_min_um=0.01,
                t_max_um=0.30,
            )
            with torch.no_grad():
                self.model.material_output_head[-1].b.copy_(torch.arange(8) * 0.25)

    @torch.no_grad()
    def test_position_predictions_scale_only_material_logits_once(self) -> None:
        # given
        model = self.model
        model.set_material_temperature(2.5)
        materials = torch.tensor([[1, 3, 6], [1, 3, 5]])
        targets = spectra()
        thicknesses = materials.float() / 30
        reference = TransformerInverseDesigner.forward(
            model, targets, materials, thicknesses
        )
        # when
        decoder = PositionDecoder(model, targets, 3)
        for end in range(1, 4):
            step = model._position_predictions(
                decoder, materials[:, :end], thicknesses[:, :end], 3
            )
            # then
            torch.testing.assert_close(
                step.material_logits[:, 0], reference.material_logits[:, end - 1] / 2.5
            )
            for field in ("thickness_mu", "thickness_kappa", "value"):
                torch.testing.assert_close(
                    getattr(step, field)[:, 0], getattr(reference, field)[:, end - 1]
                )

    def test_each_call_uses_current_temperature_once_and_caches_projections(
        self,
    ) -> None:
        # given
        model = self.model
        self.assertIs(model.kv_cache, True)
        for temperature in (0.25, 2.0):
            model.set_material_temperature(temperature)
            model.kv_cache = False
            expected = model.decode(spectra(), True, 6)
            model.kv_cache = True
            # when
            with patch.object(
                model, "_encode_rta_context", wraps=model._encode_rta_context
            ) as encode:
                actual = model.decode(spectra(), True, 6)
            # then
            encode.assert_called_once()
            assert_decodes_match(actual, expected)
            assert_decodes_match(model.get_last_decode_output(), actual)

    def test_base_forward_override_cannot_be_bypassed_by_temperature_model(
        self,
    ) -> None:
        # given
        model = self.model
        # when
        with patch.object(
            TransformerInverseDesigner,
            "forward",
            wraps=TransformerInverseDesigner.forward.__get__(model),
        ) as forward:
            model.decode(spectra(), True, 4)
        # then
        self.assertEqual(forward.call_count, 4)

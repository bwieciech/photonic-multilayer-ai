import unittest
from typing import List, Optional

import torch

from multilayerai.model.transformer.transformer_inverse_designer import (
    TransformerInverseDesigner,
)


def build_model(
    films: Optional[List[int]] = None,
    substrates: Optional[List[int]] = None,
    *,
    padding_token_idx: int = 0,
) -> TransformerInverseDesigner:
    return TransformerInverseDesigner(
        num_tokens=8,
        embedding_size=8,
        padding_token_idx=padding_token_idx,
        start_of_structure_token_idx=1,
        end_of_structure_idx=2,
        air_material_idx=3,
        decoder_num_heads=2,
        decoder_ff_hidden_dim=12,
        num_decoder_blocks=1,
        num_wavelengths=3,
        rta_mean=torch.zeros(3),
        rta_std=torch.ones(3),
        t_min_um=0.01,
        t_max_um=0.50,
        thin_film_indices=films,
        substrate_indices=substrates,
    )


class TestMaterialRoleConstraints(unittest.TestCase):
    def test_zero_and_last_vocabulary_ids_can_be_physical_materials(self) -> None:
        # given
        model = build_model(films=[0], substrates=[7], padding_token_idx=4)
        with torch.no_grad():
            model.material_output_head[-1].W.zero_()
            model.material_output_head[-1].b[7] = 100

        # when
        output = model.decode(torch.zeros(1, 3, 3), greedy=True, max_steps=5)

        # then
        torch.testing.assert_close(output.materials, torch.tensor([[[3, 0, 7, 2, 4]]]))
        torch.testing.assert_close(
            output.is_valid, torch.tensor([[[1.0, 1.0, 1.0, 1.0, 0.0]]])
        )

    def test_independently_configurable_masks_follow_device_and_model_vocabulary(
        self,
    ) -> None:
        # given
        unrestricted = build_model()
        film_only = build_model(films=[4])
        substrate_only = build_model(substrates=[6])
        device_moved = build_model(films=[4], substrates=[6]).to("meta")

        # when
        film_only.load_state_dict(unrestricted.state_dict(), strict=True)
        substrate_only.load_state_dict(film_only.state_dict(), strict=True)

        # then
        self.assertEqual(
            unrestricted.thin_film_mask.nonzero().flatten().tolist(), [4, 5, 6, 7]
        )
        self.assertEqual(
            unrestricted.substrate_mask.nonzero().flatten().tolist(), [3, 4, 5, 6, 7]
        )
        self.assertEqual(
            film_only.state_dict().keys(), unrestricted.state_dict().keys()
        )
        self.assertEqual(film_only.thin_film_mask.nonzero().flatten().tolist(), [4])
        self.assertEqual(
            film_only.substrate_mask.nonzero().flatten().tolist(), [3, 4, 5, 6, 7]
        )
        self.assertEqual(
            substrate_only.thin_film_mask.nonzero().flatten().tolist(), [4, 5, 6, 7]
        )
        self.assertEqual(
            substrate_only.substrate_mask.nonzero().flatten().tolist(), [6]
        )
        self.assertEqual(device_moved.thin_film_mask.device.type, "meta")
        self.assertEqual(device_moved.substrate_mask.device.type, "meta")

    def test_invalid_indices_are_rejected_with_the_role_name(self) -> None:
        # given
        invalid_films = ([], [0], [3], [-1], [8], [True], [5.0], [4, 4], (4, 5), 4)

        # when / then
        for films in invalid_films:
            with (
                self.subTest(films=films),
                self.assertRaisesRegex(ValueError, r"\bthin_film_indices\b"),
            ):
                build_model(films=films)
        with self.assertRaisesRegex(ValueError, r"\bsubstrate_indices\b"):
            build_model(substrates=[2])

    def test_raw_forward_and_external_masks_respect_overlapping_roles(self) -> None:
        # given
        model = build_model(films=[4, 5], substrates=[5, 6])
        current = torch.tensor([[1, 3, 4, 5, 6, 2, 0]])
        rta = torch.zeros(1, 3, 3)
        thicknesses = torch.full_like(current, 0.15, dtype=torch.float32)
        external_mask = torch.ones(1, 8)
        external_mask[:, 4] = 0
        expected = [[3], [4, 5], [4, 5, 6], [2, 4, 5, 6], [2], [4, 5, 6], [4, 5, 6]]

        # when
        raw = model(rta, current, thicknesses)
        restricted = model(rta, current, thicknesses, external_mask)
        # then
        self.assertEqual(
            [
                step.isfinite().nonzero().flatten().tolist()
                for step in raw.material_logits[0]
            ],
            expected,
        )
        torch.testing.assert_close(
            restricted.material_logits,
            raw.material_logits.masked_fill(external_mask == 0, -torch.inf),
        )

    def test_default_decoder_requires_a_film_before_an_air_substrate(
        self,
    ) -> None:
        # given
        model = build_model()
        with torch.no_grad():
            model.material_output_head[-1].W.zero_()
            model.material_output_head[-1].b[2] = 200.0
            model.material_output_head[-1].b[3] = 100.0

        # when
        output = model.decode(torch.zeros(1, 3, 3), greedy=True, max_steps=5)

        # then
        torch.testing.assert_close(output.materials, torch.tensor([[[3, 4, 3, 2, 0]]]))
        torch.testing.assert_close(
            output.is_valid, torch.tensor([[[1.0, 1.0, 1.0, 1.0, 0.0]]])
        )

    def test_decoding_two_disjoint_roles_replays_the_same_allowed_distribution(
        self,
    ) -> None:
        # given
        model = build_model(films=[4], substrates=[6])
        with torch.no_grad():
            output_layer = model.material_output_head[-1]
            output_layer.W.zero_()
            output_layer.b.copy_(torch.tensor([0, 0, 0, 0, 0, 120, 200, 300]))
        rta = torch.zeros(2, 3, 3)

        # when / then
        for greedy, samples in ((True, 1), (False, 5)):
            with self.subTest(greedy=greedy):
                decoded = model.decode(
                    rta, greedy=greedy, max_steps=6, num_samples=samples
                )
                expected = torch.tensor([3, 4, 6, 2, 0, 0]).expand(2, samples, 6)
                torch.testing.assert_close(decoded.materials, expected)
                torch.testing.assert_close(decoded.is_valid, (expected != 0).float())
                self.assertTrue(torch.isfinite(decoded.entropy).all())
                current = torch.tensor([[1, 3, 4, 6], [1, 3, 4, 6]])
                output = model(rta, current, torch.zeros_like(current).float())
                replayed = (
                    output.material_logits.log_softmax(-1)
                    .gather(-1, expected[:, 0, :4].unsqueeze(-1))
                    .squeeze(-1)
                )
                torch.testing.assert_close(replayed, decoded.log_prob_mat[:, 0, :4])

    def test_decode_uses_requested_minimum_before_offering_air_as_substrate(
        self,
    ) -> None:
        # given
        model = build_model(films=[4], substrates=[3])
        with torch.no_grad():
            model.material_output_head[-1].W.zero_()
            model.material_output_head[-1].b[3] = 100.0
        rta = torch.zeros(1, 3, 3)

        # when
        decoded = model.decode(rta, greedy=True, max_steps=7, min_eos_step=5)
        shortest = model.decode(rta, greedy=True, max_steps=5, min_eos_step=0)

        # then
        torch.testing.assert_close(
            decoded.materials, torch.tensor([[[3, 4, 4, 4, 3, 2, 0]]])
        )
        torch.testing.assert_close(
            shortest.materials, torch.tensor([[[3, 4, 3, 2, 0]]])
        )
        with self.assertRaisesRegex(ValueError, r"\bmin_eos_step\b"):
            model.decode(rta, greedy=True, max_steps=7, min_eos_step=-1)

    def test_validity_rejects_wrong_roles_and_accepts_a_dual_role_or_air_substrate(
        self,
    ) -> None:
        # given
        model = build_model(films=[4, 5], substrates=[3, 5, 6])
        materials = torch.tensor(
            [
                [3, 4, 6, 2],
                [3, 5, 5, 2],
                [3, 5, 3, 2],
                [4, 4, 6, 2],
                [3, 6, 5, 2],
                [3, 4, 4, 2],
                [3, 4, 6, 0],
                [3, 6, 2, 0],
            ]
        )
        eos = torch.tensor([3, 3, 3, 3, 3, 3, -1, 2])

        # when
        with torch.device("meta"):
            valid = model._compute_sequence_validity_mask(materials, eos)

        # then
        torch.testing.assert_close(
            valid, torch.tensor([True, True, True, False, False, False, False, False])
        )

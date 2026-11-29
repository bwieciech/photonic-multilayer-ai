import unittest

import torch

from multilayerai.utils.inverse_designer_action_mask import (
    build_inverse_designer_action_mask,
    build_inverse_designer_decode_step_action_mask,
)


class TestInverseDesignerActionMask(unittest.TestCase):
    def test_role_masks_match_each_decode_step_and_enforce_the_minimum_length(
        self,
    ) -> None:
        # given
        current = torch.tensor([[1, 3, 4, 5, 5, 6, 2], [1, 3, 5, 4, 4, 3, 0]])
        settings = dict(
            num_tokens=8,
            padding_idx=0,
            start_of_structure_idx=1,
            end_of_structure_idx=2,
            air_material_idx=3,
            min_eos_step=4,
            dtype=torch.float64,
            thin_film_mask=torch.tensor(
                [False, False, False, False, True, True, False, False]
            ),
            substrate_mask=torch.tensor(
                [False, False, False, True, False, True, True, False]
            ),
        )
        expected = [
            [[3], [4, 5], [4, 5], [3, 4, 5, 6], [2, 3, 4, 5, 6], [2], [3, 4, 5, 6]],
            [[3], [4, 5], [4, 5], [3, 4, 5, 6], [3, 4, 5, 6], [2], [3, 4, 5, 6]],
        ]

        # when
        with torch.device("meta"):
            full = build_inverse_designer_action_mask(current, **settings)
            steps = torch.stack(
                [
                    build_inverse_designer_decode_step_action_mask(
                        step, current[:, step], **settings
                    )
                    for step in range(current.shape[1])
                ],
                dim=1,
            )

        # then
        torch.testing.assert_close(full, steps, rtol=0, atol=0)
        self.assertEqual(full.dtype, torch.float64)
        self.assertEqual(
            [[step.nonzero().flatten().tolist() for step in row] for row in full],
            expected,
        )

    def test_each_role_mask_can_be_omitted_independently_and_one_finite_film_is_required(
        self,
    ) -> None:
        # given
        current = torch.tensor([[1, 3, 4, 4]])
        role = torch.tensor([False, False, False, False, True, False])
        settings = dict(
            num_tokens=6,
            padding_idx=0,
            start_of_structure_idx=1,
            end_of_structure_idx=2,
            air_material_idx=3,
            min_eos_step=0,
            dtype=torch.bool,
        )

        # when
        films = build_inverse_designer_action_mask(
            current, **settings, thin_film_mask=role
        )
        substrates = build_inverse_designer_action_mask(
            current, **settings, substrate_mask=role
        )

        # then
        self.assertEqual(
            [step.nonzero().flatten().tolist() for step in films[0]],
            [[3], [4], [3, 4, 5], [2, 3, 4, 5]],
        )
        self.assertEqual(
            [step.nonzero().flatten().tolist() for step in substrates[0]],
            [[3], [4, 5], [4, 5], [2, 4, 5]],
        )

    def test_build_inverse_designer_action_mask_raises_on_invalid_input(self) -> None:
        # given
        padding_idx = 0
        start_of_structure_idx = 1
        end_of_structure_idx = 2
        air_material_idx = 3
        num_tokens = 6
        min_eos_step = 3

        # when / then
        with self.assertRaises(ValueError) as context:
            _ = build_inverse_designer_action_mask(
                current_materials=torch.zeros((3,), dtype=torch.long),
                num_tokens=num_tokens,
                padding_idx=padding_idx,
                start_of_structure_idx=start_of_structure_idx,
                end_of_structure_idx=end_of_structure_idx,
                air_material_idx=air_material_idx,
                min_eos_step=min_eos_step,
                dtype=torch.float32,
            )
        self.assertEqual(
            str(context.exception),
            "current_materials must be a 2D tensor of shape (batch, seq).",
        )

        with self.assertRaises(ValueError) as context:
            _ = build_inverse_designer_action_mask(
                current_materials=torch.zeros((1, 1), dtype=torch.long),
                num_tokens=num_tokens,
                padding_idx=padding_idx,
                start_of_structure_idx=start_of_structure_idx,
                end_of_structure_idx=end_of_structure_idx,
                air_material_idx=air_material_idx,
                min_eos_step=-1,
                dtype=torch.float32,
            )
        self.assertEqual(str(context.exception), "min_eos_step must be >= 0.")

    def test_build_inverse_designer_action_mask_handles_empty_sequence(self) -> None:
        # given
        padding_idx = 0
        start_of_structure_idx = 1
        end_of_structure_idx = 2
        air_material_idx = 3
        num_tokens = 6
        min_eos_step = 3
        current_materials = torch.empty(
            (2, 0), dtype=torch.long, device=torch.device("meta")
        )

        # when
        mask = build_inverse_designer_action_mask(
            current_materials=current_materials,
            num_tokens=num_tokens,
            padding_idx=padding_idx,
            start_of_structure_idx=start_of_structure_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
            min_eos_step=min_eos_step,
            dtype=torch.float64,
        )

        # then
        self.assertEqual(mask.shape, (2, 0, num_tokens))
        self.assertEqual(mask.numel(), 0)
        self.assertEqual(mask.device, current_materials.device)
        self.assertEqual(mask.dtype, torch.float64)

    def test_build_inverse_designer_action_mask_returns_exact_batched_mask(
        self,
    ) -> None:
        # given
        padding_idx = 0
        start_of_structure_idx = 1
        end_of_structure_idx = 2
        air_material_idx = 3
        num_tokens = 6
        current_materials = torch.tensor(
            [
                [start_of_structure_idx, air_material_idx, 4, 5],
                [start_of_structure_idx, air_material_idx, 5, air_material_idx],
            ],
            dtype=torch.long,
        )
        expected_mask = torch.tensor(
            [
                [
                    [0, 0, 0, 1, 0, 0],
                    [0, 0, 0, 0, 1, 1],
                    [0, 0, 0, 1, 1, 1],
                    [0, 0, 1, 1, 1, 1],
                ],
                [
                    [0, 0, 0, 1, 0, 0],
                    [0, 0, 0, 0, 1, 1],
                    [0, 0, 0, 1, 1, 1],
                    [0, 0, 1, 0, 0, 0],
                ],
            ],
            dtype=torch.float64,
        )

        # when
        with torch.device("meta"):
            mask = build_inverse_designer_action_mask(
                current_materials=current_materials,
                num_tokens=num_tokens,
                padding_idx=padding_idx,
                start_of_structure_idx=start_of_structure_idx,
                end_of_structure_idx=end_of_structure_idx,
                air_material_idx=air_material_idx,
                min_eos_step=3,
                dtype=torch.float64,
            )

        # then
        torch.testing.assert_close(mask, expected_mask, rtol=0, atol=0)
        self.assertEqual(mask.dtype, torch.float64)

    def test_build_inverse_designer_action_mask_forces_eos_after_air(self) -> None:
        # given
        padding_idx = 0
        start_of_structure_idx = 1
        end_of_structure_idx = 2
        air_material_idx = 3
        num_tokens = 6
        min_eos_step = 3
        current_materials = torch.tensor(
            [[start_of_structure_idx, air_material_idx, 4, air_material_idx]],
            dtype=torch.long,
        )

        # when
        mask = build_inverse_designer_action_mask(
            current_materials=current_materials,
            num_tokens=num_tokens,
            padding_idx=padding_idx,
            start_of_structure_idx=start_of_structure_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
            min_eos_step=min_eos_step,
            dtype=torch.float32,
        )

        # then
        self.assertEqual(mask.shape, (1, 4, num_tokens))
        self.assertEqual(float(mask[0, 0].sum().item()), 1.0)
        self.assertEqual(float(mask[0, 0, air_material_idx].item()), 1.0)
        self.assertEqual(float(mask[0, 1, end_of_structure_idx].item()), 0.0)
        self.assertEqual(float(mask[0, 3].sum().item()), 1.0)
        self.assertEqual(float(mask[0, 3, end_of_structure_idx].item()), 1.0)

    def test_build_inverse_designer_action_mask_still_requires_a_film_when_minimum_is_zero(
        self,
    ) -> None:
        # given
        padding_idx = 0
        start_of_structure_idx = 1
        end_of_structure_idx = 2
        air_material_idx = 3
        num_tokens = 6
        current_materials = torch.tensor(
            [[start_of_structure_idx, air_material_idx]], dtype=torch.long
        )
        expected_mask = torch.tensor(
            [[[0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 1, 1]]],
            dtype=torch.float32,
        )

        # when
        mask = build_inverse_designer_action_mask(
            current_materials=current_materials,
            num_tokens=num_tokens,
            padding_idx=padding_idx,
            start_of_structure_idx=start_of_structure_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
            min_eos_step=0,
            dtype=torch.float32,
        )

        # then
        torch.testing.assert_close(mask, expected_mask, rtol=0, atol=0)

    def test_build_inverse_designer_decode_step_action_mask_does_not_force_eos_after_initial_air(
        self,
    ) -> None:
        # given
        padding_idx = 0
        start_of_structure_idx = 1
        end_of_structure_idx = 2
        air_material_idx = 3
        num_tokens = 6
        min_eos_step = 0
        previous_material = torch.tensor([air_material_idx], dtype=torch.long)

        # when
        mask = build_inverse_designer_decode_step_action_mask(
            step_idx=1,
            previous_material=previous_material,
            num_tokens=num_tokens,
            padding_idx=padding_idx,
            start_of_structure_idx=start_of_structure_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
            min_eos_step=min_eos_step,
            dtype=torch.float32,
        )

        # then
        self.assertEqual(mask.shape, (1, num_tokens))
        self.assertGreater(float(mask.sum().item()), 1.0)
        self.assertEqual(float(mask[0, end_of_structure_idx].item()), 0.0)

    def test_build_inverse_designer_decode_step_action_mask_returns_exact_batched_mask(
        self,
    ) -> None:
        # given
        padding_idx = 0
        start_of_structure_idx = 1
        end_of_structure_idx = 2
        air_material_idx = 3
        num_tokens = 6
        previous_material = torch.tensor([air_material_idx, 4], dtype=torch.long)
        expected_mask = torch.tensor(
            [[0, 0, 1, 0, 0, 0], [0, 0, 1, 1, 1, 1]],
            dtype=torch.float64,
        )

        # when
        mask = build_inverse_designer_decode_step_action_mask(
            step_idx=3,
            previous_material=previous_material,
            num_tokens=num_tokens,
            padding_idx=padding_idx,
            start_of_structure_idx=start_of_structure_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
            min_eos_step=3,
            dtype=torch.float64,
        )

        # then
        torch.testing.assert_close(mask, expected_mask, rtol=0, atol=0)
        self.assertEqual(mask.dtype, torch.float64)

    def test_build_inverse_designer_decode_step_action_mask_starts_with_only_air(
        self,
    ) -> None:
        # given
        padding_idx = 0
        start_of_structure_idx = 1
        end_of_structure_idx = 2
        air_material_idx = 3
        num_tokens = 6
        previous_material = torch.tensor([4, 5], dtype=torch.long)
        expected_mask = torch.tensor(
            [[0, 0, 0, 1, 0, 0], [0, 0, 0, 1, 0, 0]],
            dtype=torch.float32,
        )

        # when
        mask = build_inverse_designer_decode_step_action_mask(
            step_idx=0,
            previous_material=previous_material,
            num_tokens=num_tokens,
            padding_idx=padding_idx,
            start_of_structure_idx=start_of_structure_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
            min_eos_step=3,
            dtype=torch.float32,
        )

        # then
        torch.testing.assert_close(mask, expected_mask, rtol=0, atol=0)

    def test_build_inverse_designer_decode_step_action_mask_allows_eos_at_minimum_step(
        self,
    ) -> None:
        # given
        padding_idx = 0
        start_of_structure_idx = 1
        end_of_structure_idx = 2
        air_material_idx = 3
        num_tokens = 6
        previous_material = torch.tensor([4], dtype=torch.long)
        expected_mask = torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.float32)

        # when
        mask = build_inverse_designer_decode_step_action_mask(
            step_idx=3,
            previous_material=previous_material,
            num_tokens=num_tokens,
            padding_idx=padding_idx,
            start_of_structure_idx=start_of_structure_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
            min_eos_step=3,
            dtype=torch.float32,
        )

        # then
        torch.testing.assert_close(mask, expected_mask, rtol=0, atol=0)

    def test_build_inverse_designer_decode_step_action_mask_preserves_meta_device(
        self,
    ) -> None:
        # given
        padding_idx = 0
        start_of_structure_idx = 1
        end_of_structure_idx = 2
        air_material_idx = 3
        num_tokens = 6
        previous_material = torch.empty((2,), dtype=torch.long, device="meta")

        # when
        mask = build_inverse_designer_decode_step_action_mask(
            step_idx=0,
            previous_material=previous_material,
            num_tokens=num_tokens,
            padding_idx=padding_idx,
            start_of_structure_idx=start_of_structure_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
            min_eos_step=3,
            dtype=torch.float64,
        )

        # then
        self.assertEqual(mask.shape, (2, num_tokens))
        self.assertEqual(mask.device, previous_material.device)
        self.assertEqual(mask.dtype, torch.float64)

    def test_build_inverse_designer_decode_step_action_mask_forces_only_eos_after_air(
        self,
    ) -> None:
        # given
        padding_idx = 0
        start_of_structure_idx = 1
        end_of_structure_idx = 2
        air_material_idx = 3
        num_tokens = 6
        min_eos_step = 3
        previous_material = torch.tensor([air_material_idx], dtype=torch.long)

        # when
        mask = build_inverse_designer_decode_step_action_mask(
            step_idx=3,
            previous_material=previous_material,
            num_tokens=num_tokens,
            padding_idx=padding_idx,
            start_of_structure_idx=start_of_structure_idx,
            end_of_structure_idx=end_of_structure_idx,
            air_material_idx=air_material_idx,
            min_eos_step=min_eos_step,
            dtype=torch.float32,
        )

        # then
        self.assertEqual(mask.shape, (1, num_tokens))
        self.assertEqual(float(mask.sum().item()), 1.0)
        self.assertEqual(float(mask[0, end_of_structure_idx].item()), 1.0)

    def test_build_inverse_designer_decode_step_action_mask_raises_on_invalid_input(
        self,
    ) -> None:
        # given
        padding_idx = 0
        start_of_structure_idx = 1
        end_of_structure_idx = 2
        air_material_idx = 3
        num_tokens = 6
        previous_material = torch.tensor([air_material_idx], dtype=torch.long)

        # when / then
        with self.assertRaises(ValueError) as context:
            _ = build_inverse_designer_decode_step_action_mask(
                step_idx=0,
                previous_material=torch.zeros((1, 2), dtype=torch.long),
                num_tokens=num_tokens,
                padding_idx=padding_idx,
                start_of_structure_idx=start_of_structure_idx,
                end_of_structure_idx=end_of_structure_idx,
                air_material_idx=air_material_idx,
                min_eos_step=0,
                dtype=torch.float32,
            )
        self.assertEqual(
            str(context.exception),
            "previous_material must be a 1D tensor of shape (batch,).",
        )

        with self.assertRaises(ValueError) as context:
            _ = build_inverse_designer_decode_step_action_mask(
                step_idx=-1,
                previous_material=previous_material,
                num_tokens=num_tokens,
                padding_idx=padding_idx,
                start_of_structure_idx=start_of_structure_idx,
                end_of_structure_idx=end_of_structure_idx,
                air_material_idx=air_material_idx,
                min_eos_step=0,
                dtype=torch.float32,
            )
        self.assertEqual(str(context.exception), "step_idx must be >= 0.")

        with self.assertRaises(ValueError) as context:
            _ = build_inverse_designer_decode_step_action_mask(
                step_idx=0,
                previous_material=previous_material,
                num_tokens=num_tokens,
                padding_idx=padding_idx,
                start_of_structure_idx=start_of_structure_idx,
                end_of_structure_idx=end_of_structure_idx,
                air_material_idx=air_material_idx,
                min_eos_step=-1,
                dtype=torch.float32,
            )
        self.assertEqual(str(context.exception), "min_eos_step must be >= 0.")

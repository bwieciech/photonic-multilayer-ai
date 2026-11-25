import json
import unittest
from typing import Callable, Dict, Tuple
from unittest.mock import patch

import h5py
import numpy as np
from numpy.typing import NDArray

from multilayerai.utils.refractiveindex_info import RefractiveIndexInfoCsvParser
from multilayerai.utils.tmm import (
    compute_l1_reward,
    compute_rta_norm,
    extract_structures,
    finite_spectrum_mask,
    preprocess_model_outputs_for_tmm,
)
from tests.multilayerai.testutils.asset_paths import get_test_asset_paths
from tests.multilayerai.testutils.reference_tmm import reference_rta


def load_dataset_sample(
    dataset_path: str,
) -> Tuple[
    NDArray[int],
    NDArray[float],
    NDArray[float],
    Dict[int, str],
]:
    with h5py.File(dataset_path, "r") as file:
        indices_to_alias_raw = json.loads(file.attrs["indices_to_materials"])
        indices_to_alias = {
            int(key): str(value) for key, value in indices_to_alias_raw.items()
        }
        wavelengths_um = np.array(file.attrs["wavelengths_um"], dtype=float)
        split_group = file["TRAIN"]
        num_layers_key = sorted(split_group.keys())[0]
        chunk_key = sorted(split_group[num_layers_key].keys())[0]
        group = split_group[num_layers_key][chunk_key]
        materials_row = group["structures_materials"][0].astype(int)
        thicknesses_row = group["structures_thicknesses"][0].astype(float)
    return materials_row, thicknesses_row, wavelengths_um, indices_to_alias


def build_refractive_index_map(
    refractive_indices_dir: str,
) -> Dict[str, Callable[[float], complex]]:
    refractive_indices_by_alias = (
        RefractiveIndexInfoCsvParser.build_refractive_index_map(refractive_indices_dir)
    )
    if "Air" not in refractive_indices_by_alias:
        refractive_indices_by_alias["Air"] = lambda wavelength_um: 1.00027
    return refractive_indices_by_alias


def allocate_special_token_indices(
    indices_to_alias: Dict[int, str],
) -> Tuple[int, int, int]:
    next_index = max(indices_to_alias.keys(), default=-1) + 1
    start_of_structure_idx = next_index
    end_of_structure_idx = next_index + 1
    padding_idx = next_index + 2
    return start_of_structure_idx, end_of_structure_idx, padding_idx


class TestTmmBridge(unittest.TestCase):
    def test_preprocess_model_outputs_for_tmm_reproduces_rta(self) -> None:
        # given
        dataset_path, refractive_indices_dir = get_test_asset_paths()
        (
            materials_row,
            thicknesses_row,
            wavelengths_um,
            indices_to_alias,
        ) = load_dataset_sample(dataset_path)
        start_of_structure_idx, end_of_structure_idx, padding_idx = (
            allocate_special_token_indices(indices_to_alias)
        )
        materials_sequence = np.concatenate(
            [
                np.array([start_of_structure_idx], dtype=int),
                materials_row,
                np.array([end_of_structure_idx, padding_idx], dtype=int),
            ]
        )
        thicknesses_sequence = np.concatenate(
            [
                np.array([0.0], dtype=float),
                np.nan_to_num(thicknesses_row, posinf=0.0),
                np.array([0.0, 0.0], dtype=float),
            ]
        )
        materials_sequence = np.stack([materials_sequence, materials_sequence], axis=0)
        thicknesses_sequence = np.stack(
            [thicknesses_sequence, thicknesses_sequence], axis=0
        )
        materials_sequence = materials_sequence.reshape(1, 2, -1)
        thicknesses_sequence = thicknesses_sequence.reshape(1, 2, -1)
        refractive_indices_by_alias = build_refractive_index_map(refractive_indices_dir)

        # when
        refractive_indices, thicknesses = preprocess_model_outputs_for_tmm(
            materials_sequence,
            thicknesses_sequence,
            start_of_structure_idx,
            end_of_structure_idx,
            padding_idx,
            indices_to_alias,
            refractive_indices_by_alias,
        )
        simulated_rta = compute_rta_norm(
            refractive_indices, thicknesses, wavelengths_um=wavelengths_um, device="cpu"
        )

        # then
        rta_row = reference_rta(
            [indices_to_alias[index] for index in materials_row],
            thicknesses_row,
            wavelengths_um,
            refractive_indices_by_alias,
        )
        expected_rta = np.stack([rta_row, rta_row], axis=0)
        np.testing.assert_allclose(simulated_rta, expected_rta, rtol=1e-4, atol=1e-4)

    def test_preprocess_model_outputs_for_tmm_raises_when_sequence_too_short(
        self,
    ) -> None:
        # given
        air_refractive_index_function = lambda wavelength_um: 1.0
        sio_refractive_index_function = lambda wavelength_um: 2.0
        refractive_indices_by_alias = {
            "Air": air_refractive_index_function,
            "SiO": sio_refractive_index_function,
        }
        indices_to_alias = {0: "Air", 1: "SiO"}
        start_of_structure_idx, end_of_structure_idx, padding_idx = (
            allocate_special_token_indices(indices_to_alias)
        )
        materials_sequence = np.array(
            [[start_of_structure_idx, end_of_structure_idx]], dtype=int
        )
        thicknesses_sequence = np.zeros_like(materials_sequence, dtype=float)

        # when & then
        with self.assertRaises(ValueError):
            preprocess_model_outputs_for_tmm(
                materials_sequence,
                thicknesses_sequence,
                start_of_structure_idx,
                end_of_structure_idx,
                padding_idx,
                indices_to_alias,
                refractive_indices_by_alias,
            )

    def test_preprocess_model_outputs_for_tmm_raises_when_start_token_missing(
        self,
    ) -> None:
        # given
        air_refractive_index_function = lambda wavelength_um: 1.0
        sio_refractive_index_function = lambda wavelength_um: 2.0
        refractive_indices_by_alias = {
            "Air": air_refractive_index_function,
            "SiO": sio_refractive_index_function,
        }
        indices_to_alias = {0: "Air", 1: "SiO"}
        start_of_structure_idx, end_of_structure_idx, padding_idx = (
            allocate_special_token_indices(indices_to_alias)
        )
        materials_sequence = np.array([[0, 1, end_of_structure_idx]], dtype=int)
        thicknesses_sequence = np.array([[0.12, 0.33, 0.55]], dtype=float)

        # when & then
        with self.assertRaises(ValueError):
            preprocess_model_outputs_for_tmm(
                materials_sequence,
                thicknesses_sequence,
                start_of_structure_idx,
                end_of_structure_idx,
                padding_idx,
                indices_to_alias,
                refractive_indices_by_alias,
            )

    def test_preprocess_model_outputs_for_tmm_raises_when_start_token_not_first(
        self,
    ) -> None:
        # given
        air_refractive_index_function = lambda wavelength_um: 1.0
        sio_refractive_index_function = lambda wavelength_um: 2.0
        refractive_indices_by_alias = {
            "Air": air_refractive_index_function,
            "SiO": sio_refractive_index_function,
        }
        indices_to_alias = {0: "Air", 1: "SiO"}
        start_of_structure_idx, end_of_structure_idx, padding_idx = (
            allocate_special_token_indices(indices_to_alias)
        )
        materials_sequence = np.array(
            [[0, start_of_structure_idx, 0, 1, end_of_structure_idx]], dtype=int
        )
        thicknesses_sequence = np.zeros_like(materials_sequence, dtype=float)

        # when & then
        with self.assertRaises(ValueError):
            preprocess_model_outputs_for_tmm(
                materials_sequence,
                thicknesses_sequence,
                start_of_structure_idx,
                end_of_structure_idx,
                padding_idx,
                indices_to_alias,
                refractive_indices_by_alias,
            )

    def test_preprocess_model_outputs_for_tmm_raises_when_end_token_after_start(
        self,
    ) -> None:
        # given
        air_refractive_index_function = lambda wavelength_um: 1.0
        sio_refractive_index_function = lambda wavelength_um: 2.0
        refractive_indices_by_alias = {
            "Air": air_refractive_index_function,
            "SiO": sio_refractive_index_function,
        }
        indices_to_alias = {0: "Air", 1: "SiO"}
        start_of_structure_idx, end_of_structure_idx, padding_idx = (
            allocate_special_token_indices(indices_to_alias)
        )
        materials_sequence = np.array(
            [[start_of_structure_idx, end_of_structure_idx, 0]], dtype=int
        )
        thicknesses_sequence = np.zeros_like(materials_sequence, dtype=float)

        # when & then
        with self.assertRaises(ValueError):
            preprocess_model_outputs_for_tmm(
                materials_sequence,
                thicknesses_sequence,
                start_of_structure_idx,
                end_of_structure_idx,
                padding_idx,
                indices_to_alias,
                refractive_indices_by_alias,
            )

    def test_preprocess_model_outputs_for_tmm_raises_on_duplicate_start_tokens(
        self,
    ) -> None:
        # given
        air_refractive_index_function = lambda wavelength_um: 1.0
        sio_refractive_index_function = lambda wavelength_um: 2.0
        refractive_indices_by_alias = {
            "Air": air_refractive_index_function,
            "SiO": sio_refractive_index_function,
        }
        indices_to_alias = {0: "Air", 1: "SiO"}
        start_of_structure_idx, end_of_structure_idx, padding_idx = (
            allocate_special_token_indices(indices_to_alias)
        )
        materials_sequence = np.array(
            [
                [
                    start_of_structure_idx,
                    start_of_structure_idx,
                    0,
                    1,
                    end_of_structure_idx,
                ]
            ],
            dtype=int,
        )
        thicknesses_sequence = np.array([[0.29, 0.77, 0.12, 0.33, 0.55]], dtype=float)

        # when & then
        with self.assertRaises(ValueError):
            preprocess_model_outputs_for_tmm(
                materials_sequence,
                thicknesses_sequence,
                start_of_structure_idx,
                end_of_structure_idx,
                padding_idx,
                indices_to_alias,
                refractive_indices_by_alias,
            )

    def test_preprocess_model_outputs_for_tmm_raises_on_duplicate_start_token_between_start_and_end(
        self,
    ) -> None:
        # given
        air_refractive_index_function = lambda wavelength_um: 1.0
        sio_refractive_index_function = lambda wavelength_um: 2.0
        refractive_indices_by_alias = {
            "Air": air_refractive_index_function,
            "SiO": sio_refractive_index_function,
        }
        indices_to_alias = {0: "Air", 1: "SiO"}
        start_of_structure_idx, end_of_structure_idx, padding_idx = (
            allocate_special_token_indices(indices_to_alias)
        )
        materials_sequence = np.array(
            [
                [
                    start_of_structure_idx,
                    0,
                    start_of_structure_idx,
                    1,
                    end_of_structure_idx,
                ]
            ],
            dtype=int,
        )
        thicknesses_sequence = np.zeros_like(materials_sequence, dtype=float)

        # when & then
        with self.assertRaises(ValueError):
            preprocess_model_outputs_for_tmm(
                materials_sequence,
                thicknesses_sequence,
                start_of_structure_idx,
                end_of_structure_idx,
                padding_idx,
                indices_to_alias,
                refractive_indices_by_alias,
            )

    def test_preprocess_model_outputs_for_tmm_raises_when_padding_token_before_end(
        self,
    ) -> None:
        # given
        air_refractive_index_function = lambda wavelength_um: 1.0
        sio_refractive_index_function = lambda wavelength_um: 2.0
        refractive_indices_by_alias = {
            "Air": air_refractive_index_function,
            "SiO": sio_refractive_index_function,
        }
        indices_to_alias = {0: "Air", 1: "SiO"}
        start_of_structure_idx, end_of_structure_idx, padding_idx = (
            allocate_special_token_indices(indices_to_alias)
        )
        materials_sequence = np.array(
            [[start_of_structure_idx, 0, padding_idx, 1, end_of_structure_idx]],
            dtype=int,
        )
        thicknesses_sequence = np.zeros_like(materials_sequence, dtype=float)

        # when & then
        with self.assertRaises(ValueError):
            preprocess_model_outputs_for_tmm(
                materials_sequence,
                thicknesses_sequence,
                start_of_structure_idx,
                end_of_structure_idx,
                padding_idx,
                indices_to_alias,
                refractive_indices_by_alias,
            )

    def test_preprocess_model_outputs_for_tmm_raises_when_end_token_missing(
        self,
    ) -> None:
        # given
        air_refractive_index_function = lambda wavelength_um: 1.0
        sio_refractive_index_function = lambda wavelength_um: 2.0
        refractive_indices_by_alias = {
            "Air": air_refractive_index_function,
            "SiO": sio_refractive_index_function,
        }
        indices_to_alias = {0: "Air", 1: "SiO"}
        start_of_structure_idx, end_of_structure_idx, padding_idx = (
            allocate_special_token_indices(indices_to_alias)
        )
        materials_sequence = np.array([[start_of_structure_idx, 0, 1]], dtype=int)
        thicknesses_sequence = np.array([[0.29, 0.12, 0.33]], dtype=float)

        # when & then
        with self.assertRaises(ValueError):
            preprocess_model_outputs_for_tmm(
                materials_sequence,
                thicknesses_sequence,
                start_of_structure_idx,
                end_of_structure_idx,
                padding_idx,
                indices_to_alias,
                refractive_indices_by_alias,
            )

    def test_preprocess_model_outputs_for_tmm_raises_on_length_mismatch(self) -> None:
        # given
        air_refractive_index_function = lambda wavelength_um: 1.0
        sio_refractive_index_function = lambda wavelength_um: 2.0
        refractive_indices_by_alias = {
            "Air": air_refractive_index_function,
            "SiO": sio_refractive_index_function,
        }
        indices_to_alias = {0: "Air", 1: "SiO"}
        start_of_structure_idx, end_of_structure_idx, padding_idx = (
            allocate_special_token_indices(indices_to_alias)
        )
        materials_sequence = np.array(
            [[start_of_structure_idx, 0, 1, end_of_structure_idx]], dtype=int
        )
        thicknesses_sequence = np.array([[0.29, 0.77, 0.12, 0.33, 0.55]], dtype=float)

        # when & then
        with self.assertRaises(ValueError):
            preprocess_model_outputs_for_tmm(
                materials_sequence,
                thicknesses_sequence,
                start_of_structure_idx,
                end_of_structure_idx,
                padding_idx,
                indices_to_alias,
                refractive_indices_by_alias,
            )

    def test_preprocess_model_outputs_for_tmm_converts_boundary_only_sequence(
        self,
    ) -> None:
        # given
        air_refractive_index_function = lambda wavelength_um: 1.0
        sio_refractive_index_function = lambda wavelength_um: 2.0
        refractive_indices_by_alias = {
            "Air": air_refractive_index_function,
            "SiO": sio_refractive_index_function,
        }
        indices_to_alias = {0: "Air", 1: "SiO"}
        start_of_structure_idx, end_of_structure_idx, padding_idx = (
            allocate_special_token_indices(indices_to_alias)
        )
        materials_sequence = np.array(
            [[start_of_structure_idx, 0, 1, end_of_structure_idx]], dtype=int
        )
        thicknesses_sequence = np.array([[0.77, 0.12, 0.33, 0.55]], dtype=float)

        # when
        refractive_indices, thicknesses = preprocess_model_outputs_for_tmm(
            materials_sequence,
            thicknesses_sequence,
            start_of_structure_idx,
            end_of_structure_idx,
            padding_idx,
            indices_to_alias,
            refractive_indices_by_alias,
        )

        # then
        self.assertEqual(refractive_indices.shape, (1, 2))
        self.assertEqual(thicknesses.shape, (1, 2))
        self.assertIs(refractive_indices[0, 0], air_refractive_index_function)
        self.assertIs(refractive_indices[0, 1], sio_refractive_index_function)
        self.assertTrue(np.isinf(thicknesses[0, 0]))
        self.assertTrue(np.isinf(thicknesses[0, 1]))

    def test_preprocess_model_outputs_for_tmm_ignores_tokens_after_end_and_pads_sequences(
        self,
    ) -> None:
        # given
        air_refractive_index_function = lambda wavelength_um: 1.0
        sio_refractive_index_function = lambda wavelength_um: 2.0
        ge_refractive_index_function = lambda wavelength_um: 3.0
        refractive_indices_by_alias = {
            "Air": air_refractive_index_function,
            "SiO": sio_refractive_index_function,
            "Ge": ge_refractive_index_function,
        }
        indices_to_alias = {0: "Air", 1: "SiO", 2: "Ge"}
        start_of_structure_idx, end_of_structure_idx, padding_idx = (
            allocate_special_token_indices(indices_to_alias)
        )
        materials_sequence = np.array(
            [
                [start_of_structure_idx, 0, 1, end_of_structure_idx, 0],
                [start_of_structure_idx, 0, 1, 2, end_of_structure_idx],
            ],
            dtype=int,
        )
        thicknesses_sequence = np.array(
            [
                [0.29, 0.77, 0.12, 0.33, 0.12],
                [0.00, 0.55, 0.02, 0.09, 0.00],
            ],
            dtype=float,
        )

        # when
        refractive_indices, thicknesses = preprocess_model_outputs_for_tmm(
            materials_sequence,
            thicknesses_sequence,
            start_of_structure_idx,
            end_of_structure_idx,
            padding_idx,
            indices_to_alias,
            refractive_indices_by_alias,
        )

        # then
        expected_thicknesses = np.array(
            [[np.inf, 0.0, np.inf], [np.inf, 0.02, np.inf]], dtype=float
        )
        self.assertEqual(refractive_indices.shape, (2, 3))
        self.assertEqual(thicknesses.shape, (2, 3))
        self.assertIs(refractive_indices[0, 0], air_refractive_index_function)
        self.assertIs(refractive_indices[0, 1], sio_refractive_index_function)
        self.assertIs(refractive_indices[0, 2], sio_refractive_index_function)
        self.assertIs(refractive_indices[1, 0], air_refractive_index_function)
        self.assertIs(refractive_indices[1, 1], sio_refractive_index_function)
        self.assertIs(refractive_indices[1, 2], ge_refractive_index_function)
        np.testing.assert_allclose(
            thicknesses, expected_thicknesses, rtol=0.0, atol=1e-12
        )

    def test_preprocess_model_outputs_for_tmm_rejects_unknown_tokens(self) -> None:
        # given
        air_refractive_index_function = lambda wavelength_um: 1.0
        sio_refractive_index_function = lambda wavelength_um: 2.0
        refractive_indices_by_alias = {
            "Air": air_refractive_index_function,
            "SiO": sio_refractive_index_function,
        }
        indices_to_alias = {0: "Air", 1: "SiO"}
        start_of_structure_idx, end_of_structure_idx, padding_idx = (
            allocate_special_token_indices(indices_to_alias)
        )
        invalid_token = padding_idx + 10
        materials_sequence = np.array(
            [[start_of_structure_idx, 0, invalid_token, 1, end_of_structure_idx]],
            dtype=int,
        )
        thicknesses_sequence = np.zeros_like(materials_sequence, dtype=float)

        # when & then
        with self.assertRaises(ValueError):
            preprocess_model_outputs_for_tmm(
                materials_sequence,
                thicknesses_sequence,
                start_of_structure_idx,
                end_of_structure_idx,
                padding_idx,
                indices_to_alias,
                refractive_indices_by_alias,
            )

    def test_preprocess_model_outputs_for_tmm_rejects_invalid_shapes(self) -> None:
        # given
        indices_to_alias = {0: "Air"}
        start_of_structure_idx, end_of_structure_idx, padding_idx = (
            allocate_special_token_indices(indices_to_alias)
        )
        refractive_indices_by_alias = {"Air": lambda wavelength_um: 1.00027}
        materials_sequence = np.zeros((2, 2), dtype=int)
        thicknesses_sequence = np.zeros((2, 3), dtype=float)
        invalid_dimension_materials = np.zeros((2,), dtype=int)
        invalid_dimension_thicknesses = np.zeros((2,), dtype=float)

        # when & then
        with self.assertRaises(ValueError):
            preprocess_model_outputs_for_tmm(
                materials_sequence,
                thicknesses_sequence,
                start_of_structure_idx,
                end_of_structure_idx,
                padding_idx,
                indices_to_alias,
                refractive_indices_by_alias,
            )
        with self.assertRaises(ValueError):
            preprocess_model_outputs_for_tmm(
                invalid_dimension_materials,
                invalid_dimension_thicknesses,
                start_of_structure_idx,
                end_of_structure_idx,
                padding_idx,
                indices_to_alias,
                refractive_indices_by_alias,
            )

    def test_preprocess_model_outputs_for_tmm_rejects_missing_alias(self) -> None:
        # given
        indices_to_alias = {0: "Air", 1: "SiO2"}
        start_of_structure_idx, end_of_structure_idx, padding_idx = (
            allocate_special_token_indices(indices_to_alias)
        )
        materials_sequence = np.array(
            [[start_of_structure_idx, 0, 1, end_of_structure_idx]],
            dtype=int,
        )
        thicknesses_sequence = np.zeros_like(materials_sequence, dtype=float)
        refractive_indices_by_alias = {"Air": lambda wavelength_um: 1.00027}

        # when & then
        with self.assertRaises(ValueError):
            preprocess_model_outputs_for_tmm(
                materials_sequence,
                thicknesses_sequence,
                start_of_structure_idx,
                end_of_structure_idx,
                padding_idx,
                indices_to_alias,
                refractive_indices_by_alias,
            )

    def test_compute_l1_reward_supports_penalties_and_shapes(self) -> None:
        # given
        target_rta = np.array(
            [
                [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
                [[0.5, 0.5, 0.5], [0.2, 0.2, 0.2]],
            ],
            dtype=float,
        )
        simulated_rta = np.array(
            [
                [[0.0, 0.0, 0.0], [1.0, 0.0, 2.0]],
                [[0.5, 0.5, 0.5], [0.2, 0.1, 0.0]],
            ],
            dtype=float,
        )
        expected_base = np.array([-2.0 / 6.0, -0.3 / 6.0], dtype=float)
        expected_with_penalties = expected_base + np.array([-2.0, -1.5], dtype=float)

        # when
        reward_3d = compute_l1_reward(target_rta, simulated_rta)
        reward_flat = compute_l1_reward(
            target_rta.reshape(target_rta.shape[0], -1),
            simulated_rta.reshape(simulated_rta.shape[0], -1),
        )
        reward_single_wavelength = compute_l1_reward(
            target_rta[:, 0, :],
            simulated_rta[:, 0, :],
        )
        reward_with_penalties = compute_l1_reward(
            target_rta,
            simulated_rta,
            is_valid=np.array([[1], [0]], dtype=np.uint8),
            is_finished=np.array([[0], [1]], dtype=np.uint8),
            invalid_penalty=-1.5,
            unfinished_penalty=-2.0,
        )

        # then
        np.testing.assert_allclose(reward_3d, expected_base, rtol=0.0, atol=1e-8)
        np.testing.assert_allclose(reward_flat, expected_base, rtol=0.0, atol=1e-8)
        np.testing.assert_allclose(
            reward_single_wavelength, np.array([0.0, 0.0]), rtol=0.0, atol=1e-8
        )
        np.testing.assert_allclose(
            reward_with_penalties, expected_with_penalties, rtol=0.0, atol=1e-8
        )

    def test_compute_l1_reward_penalty_masks_do_not_broadcast(self) -> None:
        # given
        target_rta = np.zeros((2, 6), dtype=float)
        simulated_rta = np.zeros((2, 6), dtype=float)

        # when
        reward = compute_l1_reward(
            target_rta,
            simulated_rta,
            is_valid=np.array([[True], [False]]),
            invalid_penalty=-1.0,
        )

        # then
        self.assertEqual(reward.shape, (2,))
        np.testing.assert_allclose(
            reward, np.array([0.0, -1.0], dtype=float), rtol=0.0, atol=1e-12
        )

    def test_compute_l1_reward_rejects_invalid_inputs(self) -> None:
        # given
        valid_target = np.zeros((2, 6), dtype=float)
        valid_simulated = np.zeros((2, 6), dtype=float)
        invalid_target_3d = np.zeros((1, 2, 2), dtype=float)
        invalid_target_2d = np.zeros((1, 5), dtype=float)
        invalid_target_1d = np.zeros((3,), dtype=float)
        mismatched_simulated = np.zeros((2, 3), dtype=float)

        # when & then
        with self.assertRaises(ValueError):
            compute_l1_reward(invalid_target_3d, invalid_target_3d)
        with self.assertRaises(ValueError):
            compute_l1_reward(invalid_target_2d, invalid_target_2d)
        with self.assertRaises(ValueError):
            compute_l1_reward(invalid_target_1d, invalid_target_1d)
        with self.assertRaises(ValueError):
            compute_l1_reward(valid_target, mismatched_simulated)
        with self.assertRaises(ValueError):
            compute_l1_reward(valid_target, valid_simulated, invalid_penalty=-1.0)
        with self.assertRaises(ValueError):
            compute_l1_reward(
                valid_target,
                valid_simulated,
                invalid_penalty=-1.0,
                is_valid=np.array([True]),
            )
        with self.assertRaises(ValueError):
            compute_l1_reward(valid_target, valid_simulated, unfinished_penalty=-1.0)
        with self.assertRaises(ValueError):
            compute_l1_reward(
                valid_target,
                valid_simulated,
                unfinished_penalty=-1.0,
                is_finished=np.array([True]),
            )

    def test_extract_structures_converts_empty_stack_to_air_boundaries(self) -> None:
        # given
        end_of_structure_idx = 5
        materials_sequence = np.array([[end_of_structure_idx]], dtype=int)
        thicknesses_sequence = np.array([[0.0]], dtype=float)

        # when
        is_valid, aliases, thicknesses = extract_structures(
            materials_sequence=materials_sequence,
            thicknesses_sequence=thicknesses_sequence,
            end_of_structure_idx=end_of_structure_idx,
            indices_to_alias={},
            air_alias="Air",
        )

        # then
        self.assertEqual(is_valid, [True])
        self.assertEqual(aliases, [["Air", "Air"]])
        self.assertEqual(len(thicknesses), 1)
        self.assertTrue(np.isinf(thicknesses[0][0]))
        self.assertTrue(np.isinf(thicknesses[0][1]))


class TestComputeRtaNormBackendSelection(unittest.TestCase):
    def _example_stack(self) -> Tuple[NDArray[object], NDArray[float], NDArray[float]]:
        wavelengths_um = np.round(np.arange(3.0, 14.0 + 1e-9, 0.1), 3)
        index_values = [1.0, 2.35 + 0.0j, 4.0 + 0.05j, 3.4 + 0.0j]
        functions = np.array(
            [
                (lambda value: (lambda wl: np.full(np.asarray(wl).shape, value)))(value)
                for value in index_values
            ],
            dtype=object,
        )
        thicknesses = np.array([np.inf, 0.42, 0.31, np.inf], dtype=float)
        return functions[np.newaxis, :], thicknesses[np.newaxis, :], wavelengths_um

    def test_differentiable_backend_matches_vectorized_backend(self) -> None:
        # given
        functions, thicknesses, wavelengths_um = self._example_stack()

        # when
        vectorized_rta = compute_rta_norm(
            functions,
            thicknesses,
            wavelengths_um=wavelengths_um,
            device="cpu",
            tmm_backend="vectorized",
        )
        differentiable_rta = compute_rta_norm(
            functions,
            thicknesses,
            wavelengths_um=wavelengths_um,
            device="cpu",
            tmm_backend="differentiable",
        )

        # then
        self.assertEqual(vectorized_rta.shape, differentiable_rta.shape)
        np.testing.assert_allclose(
            differentiable_rta, vectorized_rta, atol=1e-9, rtol=0.0
        )

    def test_default_backend_is_vectorized(self) -> None:
        # given
        functions, thicknesses, wavelengths_um = self._example_stack()

        # when
        default_rta = compute_rta_norm(
            functions, thicknesses, wavelengths_um=wavelengths_um, device="cpu"
        )
        explicit_rta = compute_rta_norm(
            functions,
            thicknesses,
            wavelengths_um=wavelengths_um,
            device="cpu",
            tmm_backend="vectorized",
        )

        # then
        np.testing.assert_array_equal(default_rta, explicit_rta)

    def test_requested_reward_backend_receives_device_and_wavelength_grid(self) -> None:
        # given
        functions, thicknesses, wavelengths = self._example_stack()
        reflected = np.linspace(0.1, 0.4, len(wavelengths))[None]
        transmitted = np.full_like(reflected, 0.2)
        expected = np.stack(
            (reflected, transmitted, 1.0 - reflected - transmitted), axis=-1
        )
        device = "cuda:2"

        # when
        with (
            patch(
                "multilayerai.utils.tmm.unpolarized_RT_vec",
                return_value={"R": reflected[:, :, None], "T": transmitted[:, :, None]},
            ) as vectorized,
            patch(
                "multilayerai.utils.tmm.differentiable_unpolarized_rta_norm",
                return_value=expected.copy(),
            ) as differentiable,
        ):
            from_vectorized = compute_rta_norm(
                functions, thicknesses, wavelengths, device
            )
            from_differentiable = compute_rta_norm(
                functions, thicknesses, iter(wavelengths), device, "differentiable"
            )

        # then
        vectorized.assert_called_once_with(
            functions, thicknesses, th_0=0.0, wavelengths=wavelengths, device=device
        )
        differentiable.assert_called_once_with(
            functions, thicknesses, list(wavelengths), device=device
        )
        for actual in (from_vectorized, from_differentiable):
            self.assertEqual(actual.shape, (1, len(wavelengths), 3))
            np.testing.assert_array_equal(actual, expected)

    def test_unknown_backend_raises_value_error(self) -> None:
        # given
        functions, thicknesses, wavelengths_um = self._example_stack()

        # when & then
        with self.assertRaises(ValueError):
            compute_rta_norm(
                functions,
                thicknesses,
                wavelengths_um=wavelengths_um,
                device="cpu",
                tmm_backend="unsupported",
            )


class TestFiniteSpectrumMask(unittest.TestCase):
    def test_finite_spectrum_mask_flags_rows_with_nan_or_inf_in_any_channel(
        self,
    ) -> None:
        # given
        simulated_rta = np.full((4, 2, 3), 1.0 / 3.0, dtype=np.float64)
        simulated_rta[1, 0, 0] = np.nan
        simulated_rta[2, 1, 2] = np.inf
        simulated_rta[3, 1, 1] = -np.inf

        # when
        mask = finite_spectrum_mask(simulated_rta)

        # then
        np.testing.assert_array_equal(mask, np.array([True, False, False, False]))

    def test_finite_spectrum_mask_accepts_flattened_wavelength_channel_rows(
        self,
    ) -> None:
        # given
        simulated_rta = np.zeros((2, 6), dtype=np.float64)
        simulated_rta[1, 4] = np.nan

        # when
        mask = finite_spectrum_mask(simulated_rta)

        # then
        self.assertEqual(mask.dtype, np.bool_)
        np.testing.assert_array_equal(mask, np.array([True, False]))


if __name__ == "__main__":
    unittest.main()

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from multilayerai.configuration.transformer_inverse_designer_training_configuration import (
    TransformerInverseDesignerTrainingConfiguration,
)
from multilayerai.model.abstract_inverse_designer import InverseDesignerDecodeOutput
from multilayerai.training.per_target.dataset import SingleTargetDataset
from multilayerai.utils.tmm import (
    compute_l1_reward,
    compute_reward,
    compute_rta_norm,
    finite_spectrum_mask,
    preprocess_model_outputs_for_tmm,
)


@dataclass(frozen=True)
class VerifiedStructure:
    structure_materials: Tuple[str, ...]
    structure_thicknesses_um: Tuple[float, ...]
    training_grid_rta: NDArray[float]
    configured_reward: float
    training_grid_l1: float

    @property
    def identity(self) -> Tuple[Tuple[str, ...], Tuple[int, ...]]:
        rounded_nanometers = tuple(
            int(np.rint(thickness_um * 1000.0))
            for thickness_um in self.structure_thicknesses_um
        )
        return self.structure_materials, rounded_nanometers


@dataclass(frozen=True)
class CandidateEvaluation:
    structures: Tuple[VerifiedStructure, ...]
    configured_rewards: Tuple[float, ...]
    configured_reward_mean: float
    configured_reward_max: float
    unshaped_l1_best: Optional[float]
    unique_structure_fraction: float
    number_of_valid_structures: int
    sample_count: int


def evaluate_decoded_candidates(
    decode_output: InverseDesignerDecodeOutput,
    target_rta: NDArray[float],
    target_dataset: SingleTargetDataset,
    training_configuration: TransformerInverseDesignerTrainingConfiguration,
    refractive_indices_by_alias: Dict[str, Callable[[float], complex]],
    device: str,
) -> CandidateEvaluation:
    materials = decode_output.materials.detach().cpu().numpy().astype(np.int64)
    thicknesses = decode_output.thicknesses.detach().cpu().numpy().astype(np.float64)
    is_valid = decode_output.is_valid.detach().cpu().numpy()
    if materials.ndim != 3 or thicknesses.shape != materials.shape:
        raise ValueError(
            "Decoded materials and thicknesses must have matching 3D shapes."
        )
    if is_valid.shape != materials.shape:
        raise ValueError("Decoded validity flags must match the material shape.")

    sequence_length = int(materials.shape[-1])
    materials_flat = materials.reshape(-1, sequence_length)
    thicknesses_flat = thicknesses.reshape(-1, sequence_length)
    valid_flat = is_valid.reshape(-1, sequence_length).sum(axis=1) > 0
    finished_flat = np.any(
        materials_flat == target_dataset.end_of_structure_idx, axis=1
    )
    first_is_air = materials_flat[:, 0] == target_dataset.materials_to_indices["Air"]
    ready_mask = valid_flat & finished_flat & first_is_air
    sample_count = int(materials_flat.shape[0])

    configured_rewards = np.zeros((sample_count,), dtype=np.float64)
    if training_configuration.invalid_penalty != 0.0:
        configured_rewards = np.where(
            ~valid_flat,
            np.minimum(configured_rewards, training_configuration.invalid_penalty),
            configured_rewards,
        )
    if training_configuration.unfinished_penalty != 0.0:
        configured_rewards = np.where(
            ~finished_flat,
            np.minimum(configured_rewards, training_configuration.unfinished_penalty),
            configured_rewards,
        )

    structures: Tuple[VerifiedStructure, ...] = ()
    unshaped_l1_best: Optional[float] = None
    if np.any(ready_mask):
        ready_indices = np.flatnonzero(ready_mask)
        ready_materials = materials_flat[ready_indices]
        ready_thicknesses = thicknesses_flat[ready_indices]
        start_column = np.full(
            (ready_materials.shape[0], 1),
            target_dataset.start_of_structure_idx,
            dtype=np.int64,
        )
        start_thickness = np.zeros((ready_thicknesses.shape[0], 1), dtype=np.float64)
        materials_with_start = np.concatenate((start_column, ready_materials), axis=1)
        thicknesses_with_start = np.concatenate(
            (start_thickness, ready_thicknesses), axis=1
        )
        refractive_indices, thickness_lists = preprocess_model_outputs_for_tmm(
            materials_sequence=materials_with_start,
            thicknesses_sequence=thicknesses_with_start,
            start_of_structure_idx=target_dataset.start_of_structure_idx,
            end_of_structure_idx=target_dataset.end_of_structure_idx,
            padding_idx=target_dataset.padding_idx,
            indices_to_alias=target_dataset.indices_to_materials,
            refractive_indices_by_alias=refractive_indices_by_alias,
        )
        simulated_rta = compute_rta_norm(
            n_funcs=refractive_indices,
            d_lists=thickness_lists,
            wavelengths_um=target_dataset.wavelengths_um,
            device=device,
            tmm_backend=training_configuration.tmm_backend,
        )
        is_finite = finite_spectrum_mask(simulated_rta)
        configured_rewards[ready_indices[~is_finite]] = min(
            0.0, training_configuration.invalid_penalty
        )
        ready_indices = ready_indices[is_finite]
        simulated_rta = simulated_rta[is_finite]
        target_batch = np.repeat(
            np.asarray(target_rta, dtype=np.float64)[None, ...],
            ready_indices.shape[0],
            axis=0,
        )
        ready_configured_rewards = compute_reward(
            reward_mode=training_configuration.reward_mode,
            target_rta=target_batch,
            sim_rta=simulated_rta,
            l1_weight=training_configuration.reward_l1_weight,
            shape_weight=training_configuration.reward_shape_weight,
            band_weight=training_configuration.reward_band_weight,
        )
        ready_l1 = -compute_l1_reward(target_batch, simulated_rta)
        configured_rewards[ready_indices] = ready_configured_rewards
        if ready_l1.size > 0:
            unshaped_l1_best = float(np.min(ready_l1))

        verified_structures = []
        indices_to_materials = target_dataset.indices_to_materials
        for local_index, candidate_index in enumerate(ready_indices.tolist()):
            material_row = materials_flat[candidate_index]
            thickness_row = thicknesses_flat[candidate_index]
            end_index = int(
                np.flatnonzero(material_row == target_dataset.end_of_structure_idx)[0]
            )
            physical_indices = material_row[:end_index].tolist()
            aliases = tuple(
                indices_to_materials[int(index)] for index in physical_indices
            )
            interior_thicknesses = tuple(
                float(value) for value in thickness_row[1 : end_index - 1].tolist()
            )
            verified_structures.append(
                VerifiedStructure(
                    structure_materials=aliases,
                    structure_thicknesses_um=interior_thicknesses,
                    training_grid_rta=np.asarray(
                        simulated_rta[local_index], dtype=np.float64
                    ).copy(),
                    configured_reward=float(ready_configured_rewards[local_index]),
                    training_grid_l1=float(ready_l1[local_index]),
                )
            )
        structures = tuple(verified_structures)

    unique_identities = {structure.identity for structure in structures}
    unique_structure_fraction = float(len(unique_identities)) / float(sample_count)
    return CandidateEvaluation(
        structures=structures,
        configured_rewards=tuple(float(value) for value in configured_rewards.tolist()),
        configured_reward_mean=float(np.mean(configured_rewards)),
        configured_reward_max=float(np.max(configured_rewards)),
        unshaped_l1_best=unshaped_l1_best,
        unique_structure_fraction=unique_structure_fraction,
        number_of_valid_structures=len(structures),
        sample_count=sample_count,
    )

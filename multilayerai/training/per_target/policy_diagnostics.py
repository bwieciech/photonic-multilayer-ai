from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn.functional as torch_functional

from multilayerai.model.abstract_inverse_designer import InverseDesignerDecodeOutput
from multilayerai.training.per_target.dataset import SingleTargetDataset
from multilayerai.training.per_target.temperature_policy import (
    TemperatureControlledTransformerInverseDesigner,
)
from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
    validate_reference_material_roles,
)
from multilayerai.utils.inverse_designer_action_mask import (
    build_inverse_designer_action_mask,
)


@dataclass(frozen=True)
class PolicyDiagnostics:
    policy_entropy: float
    reference_kl: float


def compute_policy_diagnostics(
    model: TemperatureControlledTransformerInverseDesigner,
    reference_model: TemperatureControlledTransformerInverseDesigner,
    decode_output: InverseDesignerDecodeOutput,
    target_rta: torch.Tensor,
    target_dataset: SingleTargetDataset,
    t_min_um: float,
    t_max_um: float,
    min_eos_step: int = 3,
) -> PolicyDiagnostics:
    validate_reference_material_roles(model, reference_model)
    device = next(model.parameters()).device
    action_materials = decode_output.materials.reshape(
        -1, decode_output.materials.shape[-1]
    ).to(device=device, dtype=torch.long)
    action_thicknesses = decode_output.thicknesses_state.reshape(
        -1, decode_output.thicknesses_state.shape[-1]
    ).to(device=device, dtype=torch.float32)
    mask_active = action_materials != target_dataset.padding_idx
    number_of_candidates = int(action_materials.shape[0])
    target_batch = torch.as_tensor(
        target_rta, dtype=torch.float32, device=device
    ).unsqueeze(0)
    target_batch = target_batch.expand(number_of_candidates, *target_batch.shape[1:])
    current_materials, current_thicknesses = _build_current_states(
        action_materials=action_materials,
        action_thicknesses=action_thicknesses,
        start_of_structure_idx=target_dataset.start_of_structure_idx,
        boundary_thickness_um=0.5 * (float(t_min_um) + float(t_max_um)),
    )
    action_mask = build_inverse_designer_action_mask(
        current_materials=current_materials,
        num_tokens=target_dataset.num_tokens,
        padding_idx=target_dataset.padding_idx,
        start_of_structure_idx=target_dataset.start_of_structure_idx,
        end_of_structure_idx=target_dataset.end_of_structure_idx,
        air_material_idx=target_dataset.materials_to_indices["Air"],
        min_eos_step=min_eos_step,
        thin_film_mask=model.thin_film_mask,
        substrate_mask=model.substrate_mask,
        dtype=torch.float32,
    )

    model_was_training = model.training
    reference_model_was_training = reference_model.training
    model.eval()
    reference_model.eval()
    try:
        with torch.no_grad():
            policy_output = model.forward(
                rta_targets=target_batch,
                current_materials=current_materials,
                current_thicknesses=current_thicknesses,
                action_mask=action_mask,
            )
            reference_output = reference_model.forward(
                rta_targets=target_batch,
                current_materials=current_materials,
                current_thicknesses=current_thicknesses,
                action_mask=action_mask,
            )
    finally:
        model.train(model_was_training)
        reference_model.train(reference_model_was_training)

    policy_log_probabilities, policy_probabilities = _masked_material_distribution(
        policy_output.material_logits, action_mask
    )
    reference_log_probabilities, _ = _masked_material_distribution(
        reference_output.material_logits, action_mask
    )
    material_entropy = -torch.sum(
        policy_probabilities * policy_log_probabilities, dim=-1
    )
    material_kl = torch.sum(
        policy_probabilities * (policy_log_probabilities - reference_log_probabilities),
        dim=-1,
    )

    policy_alpha = policy_output.thickness_mu * policy_output.thickness_kappa
    policy_beta = (1.0 - policy_output.thickness_mu) * policy_output.thickness_kappa
    reference_alpha = reference_output.thickness_mu * reference_output.thickness_kappa
    reference_beta = (
        1.0 - reference_output.thickness_mu
    ) * reference_output.thickness_kappa
    beta_entropy = _compute_beta_entropy(policy_alpha, policy_beta)
    beta_kl = _compute_beta_kl(
        policy_alpha=policy_alpha,
        policy_beta=policy_beta,
        reference_alpha=reference_alpha,
        reference_beta=reference_beta,
    )
    thickness_token_mask = _build_thickness_token_mask(
        sequence_length=int(action_materials.shape[1]),
        number_of_tokens=target_dataset.num_tokens,
        padding_idx=target_dataset.padding_idx,
        start_of_structure_idx=target_dataset.start_of_structure_idx,
        end_of_structure_idx=target_dataset.end_of_structure_idx,
        device=device,
        dtype=policy_output.material_logits.dtype,
    )
    expected_thickness_entropy = torch.sum(
        policy_probabilities * beta_entropy * thickness_token_mask, dim=-1
    )
    expected_thickness_kl = torch.sum(
        policy_probabilities * beta_kl * thickness_token_mask, dim=-1
    )
    joint_entropy = material_entropy + expected_thickness_entropy
    joint_kl = material_kl + expected_thickness_kl
    active_count = int(mask_active.sum().item())
    if active_count == 0:
        return PolicyDiagnostics(policy_entropy=0.0, reference_kl=0.0)
    policy_entropy = joint_entropy[mask_active].mean()
    reference_kl = torch.clamp(joint_kl[mask_active].mean(), min=0.0)
    return PolicyDiagnostics(
        policy_entropy=float(policy_entropy.item()),
        reference_kl=float(reference_kl.item()),
    )


def _build_current_states(
    action_materials: torch.Tensor,
    action_thicknesses: torch.Tensor,
    start_of_structure_idx: int,
    boundary_thickness_um: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    number_of_candidates = int(action_materials.shape[0])
    current_materials = torch.cat(
        (
            torch.full(
                (number_of_candidates, 1),
                start_of_structure_idx,
                device=action_materials.device,
                dtype=torch.long,
            ),
            action_materials[:, :-1],
        ),
        dim=1,
    )
    current_thicknesses = torch.cat(
        (
            torch.full(
                (number_of_candidates, 1),
                boundary_thickness_um,
                device=action_thicknesses.device,
                dtype=action_thicknesses.dtype,
            ),
            action_thicknesses[:, :-1],
        ),
        dim=1,
    )
    return current_materials, current_thicknesses


def _masked_material_distribution(
    material_logits: torch.Tensor, action_mask: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    allowed = action_mask.to(dtype=torch.bool)
    masked_logits = material_logits.masked_fill(~allowed, -torch.inf)
    log_probabilities = torch_functional.log_softmax(masked_logits, dim=-1)
    probabilities = torch.exp(log_probabilities)
    log_probabilities = torch.where(
        allowed, log_probabilities, torch.zeros_like(log_probabilities)
    )
    probabilities = torch.where(allowed, probabilities, torch.zeros_like(probabilities))
    return log_probabilities, probabilities


def _build_thickness_token_mask(
    sequence_length: int,
    number_of_tokens: int,
    padding_idx: int,
    start_of_structure_idx: int,
    end_of_structure_idx: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    token_mask = torch.ones((number_of_tokens,), device=device, dtype=dtype)
    token_mask[padding_idx] = 0.0
    token_mask[start_of_structure_idx] = 0.0
    token_mask[end_of_structure_idx] = 0.0
    mask = (
        token_mask.view(1, 1, -1).expand(1, sequence_length, number_of_tokens).clone()
    )
    if sequence_length > 0:
        mask[:, 0, :] = 0.0
    return mask


def _compute_beta_entropy(alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    log_beta = torch.lgamma(alpha) + torch.lgamma(beta) - torch.lgamma(alpha + beta)
    return (
        log_beta
        - (alpha - 1.0) * torch.digamma(alpha)
        - (beta - 1.0) * torch.digamma(beta)
        + (alpha + beta - 2.0) * torch.digamma(alpha + beta)
    )


def _compute_beta_kl(
    policy_alpha: torch.Tensor,
    policy_beta: torch.Tensor,
    reference_alpha: torch.Tensor,
    reference_beta: torch.Tensor,
) -> torch.Tensor:
    policy_log_beta = (
        torch.lgamma(policy_alpha)
        + torch.lgamma(policy_beta)
        - torch.lgamma(policy_alpha + policy_beta)
    )
    reference_log_beta = (
        torch.lgamma(reference_alpha)
        + torch.lgamma(reference_beta)
        - torch.lgamma(reference_alpha + reference_beta)
    )
    return (
        reference_log_beta
        - policy_log_beta
        + (policy_alpha - reference_alpha)
        * (torch.digamma(policy_alpha) - torch.digamma(policy_alpha + policy_beta))
        + (policy_beta - reference_beta)
        * (torch.digamma(policy_beta) - torch.digamma(policy_alpha + policy_beta))
    )

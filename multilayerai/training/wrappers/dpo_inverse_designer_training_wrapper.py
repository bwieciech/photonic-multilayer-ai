from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as torch_functional
from numpy.typing import NDArray
from torch.utils.data import DataLoader

from multilayerai.model.abstract_inverse_designer import AbstractInverseDesigner
from multilayerai.training.reward_scores import RewardScores
from multilayerai.training.simulated_spectrum_scoring import (
    score_simulated_spectra,
)
from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
    AbstractInverseDesignerTrainingWrapper,
    EvaluationOutput,
    TrainingEpochOutput,
    TrainingStepOutput,
)
from multilayerai.tmm_vectorized.differentiable_tmm import validate_tmm_backend
from multilayerai.utils.tmm import (
    compute_rta_norm,
    preprocess_model_outputs_for_tmm,
)
from multilayerai.utils.inverse_designer_action_mask import (
    build_inverse_designer_action_mask,
)


@dataclass(frozen=True)
class DPOPreferencePairs:
    rta_targets: torch.Tensor
    winner_materials: torch.Tensor
    winner_thicknesses_state: torch.Tensor
    loser_materials: torch.Tensor
    loser_thicknesses_state: torch.Tensor
    winner_rewards: torch.Tensor
    loser_rewards: torch.Tensor


@dataclass(frozen=True)
class DPOTrainingStats:
    loss: float
    g_mean: float
    preference_accuracy: float
    empirical_kl_mean: float
    winner_reward_mean: float
    loser_reward_mean: float
    winner_log_likelihood_mean: float
    loser_log_likelihood_mean: float
    winner_reference_log_likelihood_mean: float
    loser_reference_log_likelihood_mean: float
    num_pairs: int
    num_optimizer_steps: int


class DPOInverseDesignerTrainingWrapper(AbstractInverseDesignerTrainingWrapper):
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        reference_model: AbstractInverseDesigner,
        indices_to_alias: Dict[int, str],
        refractive_indices_by_alias: Dict[str, Callable[[float], complex]],
        wavelengths_um: Sequence[float],
        t_min_um: float,
        t_max_um: float,
        padding_idx: int,
        start_of_structure_idx: int,
        end_of_structure_idx: int,
        air_material_idx: int,
        max_steps: int,
        beta: float = 0.1,
        num_candidates: int = 8,
        epochs_per_iter: int = 1,
        max_grad_norm: Optional[float] = 1.0,
        min_eos_step: int = 3,
        invalid_penalty: float = 0.0,
        unfinished_penalty: float = 0.0,
        max_eval_batches: Optional[int] = None,
        normalized_thickness_epsilon: float = 1e-6,
        tmm_backend: str = "vectorized",
        reward_mode: str = "l1",
        reward_l1_weight: float = 1.0,
        reward_shape_weight: float = 0.5,
        reward_band_weight: float = 0.5,
    ) -> None:
        if reference_model is None:
            raise ValueError("reference_model must not be None.")
        if t_min_um <= 0:
            raise ValueError("t_min_um must be > 0.")
        if t_max_um <= t_min_um:
            raise ValueError("t_max_um must be > t_min_um.")
        if max_steps <= 0:
            raise ValueError("max_steps must be > 0.")
        if beta <= 0:
            raise ValueError("beta must be > 0.")
        if num_candidates < 2:
            raise ValueError("num_candidates must be >= 2.")
        if epochs_per_iter <= 0:
            raise ValueError("epochs_per_iter must be > 0.")
        if min_eos_step < 0:
            raise ValueError("min_eos_step must be >= 0.")
        if max_eval_batches is not None and max_eval_batches <= 0:
            raise ValueError("max_eval_batches must be > 0 when provided.")
        if normalized_thickness_epsilon <= 0:
            raise ValueError("normalized_thickness_epsilon must be > 0.")
        if reward_mode not in {"l1", "shape_aware", "band_contrast"}:
            raise ValueError(
                "reward_mode must be 'l1', 'shape_aware', or 'band_contrast'."
            )
        validate_tmm_backend(tmm_backend)

        self._optimizer = optimizer
        self._optimizer_step = 0
        self._reference_model = reference_model.eval()
        for param in self._reference_model.parameters():
            param.requires_grad_(False)

        self._indices_to_alias = dict(indices_to_alias)
        self._refractive_indices_by_alias = dict(refractive_indices_by_alias)
        self._wavelengths_um = list(float(v) for v in wavelengths_um)
        self._t_min_um = float(t_min_um)
        self._t_max_um = float(t_max_um)
        self._boundary_thickness_um = 0.5 * (self._t_min_um + self._t_max_um)
        self._padding_idx = int(padding_idx)
        self._start_of_structure_idx = int(start_of_structure_idx)
        self._end_of_structure_idx = int(end_of_structure_idx)
        self._air_material_idx = int(air_material_idx)
        self._max_steps = int(max_steps)
        self._beta = float(beta)
        self._num_candidates = int(num_candidates)
        self._epochs_per_iter = int(epochs_per_iter)
        self._max_grad_norm = max_grad_norm
        self._min_eos_step = int(min_eos_step)
        self._invalid_penalty = float(invalid_penalty)
        self._unfinished_penalty = float(unfinished_penalty)
        self._max_eval_batches = max_eval_batches
        self._normalized_thickness_epsilon = float(normalized_thickness_epsilon)
        self._reward_mode = str(reward_mode)
        self._reward_l1_weight = float(reward_l1_weight)
        self._reward_shape_weight = float(reward_shape_weight)
        self._reward_band_weight = float(reward_band_weight)
        self._tmm_backend = str(tmm_backend)

    def train_step(
        self,
        model: AbstractInverseDesigner,
        batch: Optional[Any],
        global_step: int,
        epoch_index: int,
    ) -> TrainingStepOutput:
        if batch is None:
            raise ValueError("batch must not be None for training.")

        device = self._resolve_model_device(model)
        rta_targets = self._extract_rta_targets(batch=batch, device=device)
        pairs = self._construct_preference_pairs(model=model, rta_targets=rta_targets)
        num_pairs = int(pairs.rta_targets.shape[0])

        if num_pairs == 0:
            return TrainingStepOutput(
                loss=0.0,
                metrics={
                    "num_pairs": 0.0,
                    "dpo_skipped": 1.0,
                    "batch_step": float(global_step),
                },
                num_examples=0,
                global_step=global_step,
            )

        model.train()
        stats = self._dpo_update(model=model, pairs=pairs)
        metrics: Dict[str, float] = {
            "dpo_loss": float(stats.loss),
            "g_mean": float(stats.g_mean),
            "preference_accuracy": float(stats.preference_accuracy),
            "empirical_kl_mean": float(stats.empirical_kl_mean),
            "winner_reward_mean": float(stats.winner_reward_mean),
            "loser_reward_mean": float(stats.loser_reward_mean),
            "winner_log_likelihood_mean": float(stats.winner_log_likelihood_mean),
            "loser_log_likelihood_mean": float(stats.loser_log_likelihood_mean),
            "winner_reference_log_likelihood_mean": float(
                stats.winner_reference_log_likelihood_mean
            ),
            "loser_reference_log_likelihood_mean": float(
                stats.loser_reference_log_likelihood_mean
            ),
            "num_pairs": float(stats.num_pairs),
            "num_optimizer_steps": float(stats.num_optimizer_steps),
            "batch_step": float(global_step),
            "optimizer_step": float(self._optimizer_step),
        }
        return TrainingStepOutput(
            loss=float(stats.loss),
            metrics=metrics,
            num_examples=int(stats.num_pairs),
            global_step=global_step,
        )

    def train_epoch(
        self,
        model: AbstractInverseDesigner,
        dataloader: DataLoader,
        epoch_index: int,
    ) -> TrainingEpochOutput:
        step_outputs: List[TrainingStepOutput] = []
        batch_step = 0
        for batch in dataloader:
            step_outputs.append(
                self.train_step(
                    model=model,
                    batch=batch,
                    global_step=batch_step,
                    epoch_index=epoch_index,
                )
            )
            batch_step += 1

        total_examples = sum(o.num_examples for o in step_outputs)
        if total_examples == 0:
            return TrainingEpochOutput(
                epoch_index=epoch_index,
                num_steps=len(step_outputs),
                num_examples=0,
                metrics={},
            )

        weighted_metric_sums: Dict[str, float] = {}
        weighted_loss_sum = 0.0
        for output in step_outputs:
            weighted_loss_sum += float(output.loss) * float(output.num_examples)
            for key, value in output.metrics.items():
                if key in {"batch_step", "optimizer_step"}:
                    continue
                weighted_metric_sums[key] = weighted_metric_sums.get(key, 0.0) + (
                    float(value) * float(output.num_examples)
                )

        metrics = {
            key: value / float(total_examples)
            for key, value in weighted_metric_sums.items()
        }
        metrics["dpo_loss"] = weighted_loss_sum / float(total_examples)

        return TrainingEpochOutput(
            epoch_index=epoch_index,
            num_steps=len(step_outputs),
            num_examples=int(total_examples),
            metrics=metrics,
        )

    def evaluate(
        self,
        model: AbstractInverseDesigner,
        dataloader: DataLoader,
        split: str = "validation",
    ) -> EvaluationOutput:
        model.eval()
        validation_reward, metrics = self._evaluate_rewards(
            model=model, dataloader=dataloader, full_split=(split.lower() == "test")
        )
        return EvaluationOutput(
            split=split,
            loss=None,
            validation_reward=validation_reward,
            metrics={k: float(v) for k, v in metrics.items()},
        )

    def state_dict(self) -> Mapping[str, Any]:
        return {
            "optimizer": self._optimizer.state_dict(),
            "optimizer_step": int(self._optimizer_step),
            "reference_model_state_dict": self._reference_model.state_dict(),
            "t_min_um": float(self._t_min_um),
            "t_max_um": float(self._t_max_um),
            "padding_idx": int(self._padding_idx),
            "start_of_structure_idx": int(self._start_of_structure_idx),
            "end_of_structure_idx": int(self._end_of_structure_idx),
            "air_material_idx": int(self._air_material_idx),
            "max_steps": int(self._max_steps),
            "beta": float(self._beta),
            "num_candidates": int(self._num_candidates),
            "epochs_per_iter": int(self._epochs_per_iter),
            "max_grad_norm": self._max_grad_norm,
            "min_eos_step": int(self._min_eos_step),
            "invalid_penalty": float(self._invalid_penalty),
            "unfinished_penalty": float(self._unfinished_penalty),
            "max_eval_batches": self._max_eval_batches,
            "normalized_thickness_epsilon": float(self._normalized_thickness_epsilon),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if "optimizer" in state:
            self._optimizer.load_state_dict(state["optimizer"])
        self._optimizer_step = int(state.get("optimizer_step", 0))
        if "reference_model_state_dict" in state:
            self._reference_model.load_state_dict(state["reference_model_state_dict"])
        for param in self._reference_model.parameters():
            param.requires_grad_(False)
        self._reference_model.eval()

    def _dpo_update(
        self, model: AbstractInverseDesigner, pairs: DPOPreferencePairs
    ) -> DPOTrainingStats:
        losses: List[float] = []
        g_values: List[torch.Tensor] = []
        empirical_kls: List[torch.Tensor] = []

        last_metrics: Dict[str, float] = {}
        num_optimizer_steps = 0

        for _ in range(self._epochs_per_iter):
            self._optimizer.zero_grad(set_to_none=True)
            ll_winner = self._compute_average_log_likelihood(
                model=model,
                rta_targets=pairs.rta_targets,
                action_materials=pairs.winner_materials,
                action_thicknesses_state=pairs.winner_thicknesses_state,
            )
            ll_loser = self._compute_average_log_likelihood(
                model=model,
                rta_targets=pairs.rta_targets,
                action_materials=pairs.loser_materials,
                action_thicknesses_state=pairs.loser_thicknesses_state,
            )

            with torch.no_grad():
                ll_ref_winner = self._compute_average_log_likelihood(
                    model=self._reference_model,
                    rta_targets=pairs.rta_targets,
                    action_materials=pairs.winner_materials,
                    action_thicknesses_state=pairs.winner_thicknesses_state,
                )
                ll_ref_loser = self._compute_average_log_likelihood(
                    model=self._reference_model,
                    rta_targets=pairs.rta_targets,
                    action_materials=pairs.loser_materials,
                    action_thicknesses_state=pairs.loser_thicknesses_state,
                )

            g = self._beta * (ll_winner - ll_ref_winner - ll_loser + ll_ref_loser)
            loss_vec = torch_functional.softplus(-g)
            loss = loss_vec.mean()
            loss.backward()
            if self._max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=float(self._max_grad_norm)
                )
            self._optimizer.step()
            self._optimizer_step += 1
            num_optimizer_steps += 1

            losses.append(float(loss.detach().item()))
            g_values.append(g.detach())
            empirical_kls.append(
                torch.cat(
                    [
                        (ll_winner - ll_ref_winner).detach(),
                        (ll_loser - ll_ref_loser).detach(),
                    ],
                    dim=0,
                )
            )
            last_metrics = {
                "winner_log_likelihood_mean": float(ll_winner.detach().mean().item()),
                "loser_log_likelihood_mean": float(ll_loser.detach().mean().item()),
                "winner_reference_log_likelihood_mean": float(
                    ll_ref_winner.detach().mean().item()
                ),
                "loser_reference_log_likelihood_mean": float(
                    ll_ref_loser.detach().mean().item()
                ),
            }

        g_tensor = torch.cat(g_values, dim=0)
        empirical_kl_tensor = torch.cat(empirical_kls, dim=0)

        num_pairs = int(pairs.rta_targets.shape[0])
        winner_reward_mean = float(pairs.winner_rewards.detach().mean().item())
        loser_reward_mean = float(pairs.loser_rewards.detach().mean().item())
        preference_accuracy = float((g_tensor > 0).float().mean().item())

        return DPOTrainingStats(
            loss=float(np.mean(losses)) if losses else 0.0,
            g_mean=float(g_tensor.mean().item()) if g_tensor.numel() > 0 else 0.0,
            preference_accuracy=preference_accuracy,
            empirical_kl_mean=(
                float(empirical_kl_tensor.mean().item())
                if empirical_kl_tensor.numel() > 0
                else 0.0
            ),
            winner_reward_mean=winner_reward_mean,
            loser_reward_mean=loser_reward_mean,
            winner_log_likelihood_mean=last_metrics.get(
                "winner_log_likelihood_mean", 0.0
            ),
            loser_log_likelihood_mean=last_metrics.get(
                "loser_log_likelihood_mean", 0.0
            ),
            winner_reference_log_likelihood_mean=last_metrics.get(
                "winner_reference_log_likelihood_mean", 0.0
            ),
            loser_reference_log_likelihood_mean=last_metrics.get(
                "loser_reference_log_likelihood_mean", 0.0
            ),
            num_pairs=num_pairs,
            num_optimizer_steps=num_optimizer_steps,
        )

    def _construct_preference_pairs(
        self, model: AbstractInverseDesigner, rta_targets: torch.Tensor
    ) -> DPOPreferencePairs:
        device = self._resolve_model_device(model)
        model.eval()
        with torch.no_grad():
            decode_output = model.decode(
                rta_targets=rta_targets,
                greedy=False,
                max_steps=self._max_steps,
                num_samples=self._num_candidates,
            )

        materials = decode_output.materials
        thicknesses_physical = decode_output.thicknesses
        thicknesses_state = decode_output.thicknesses_state
        is_valid = decode_output.is_valid

        if materials.ndim != 3:
            raise ValueError(f"Invalid materials shape: {materials.shape}")

        batch_size, num_candidates, max_steps = materials.shape
        if num_candidates != self._num_candidates or max_steps != self._max_steps:
            raise ValueError("decode output shape does not match wrapper settings.")

        finished_mask = (materials == self._end_of_structure_idx).any(dim=-1)
        valid_mask = is_valid.sum(dim=-1) > 0
        first_is_air = materials[:, :, 0] == self._air_material_idx
        candidate_ok = finished_mask & valid_mask & first_is_air

        reward_matrix = torch.full(
            (batch_size, num_candidates), -torch.inf, device=device, dtype=torch.float32
        )
        if bool(candidate_ok.any().item()):
            flat_ok = candidate_ok.reshape(-1)
            materials_flat = materials.reshape(batch_size * num_candidates, max_steps)
            thicknesses_flat = thicknesses_physical.reshape(
                batch_size * num_candidates, max_steps
            )
            rta_flat = (
                rta_targets.unsqueeze(1)
                .expand(batch_size, num_candidates, *rta_targets.shape[1:])
                .reshape(batch_size * num_candidates, *rta_targets.shape[1:])
            )
            reward_scores = self._simulate_and_score_both(
                materials=materials_flat[flat_ok],
                thicknesses=thicknesses_flat[flat_ok],
                rta_targets=rta_flat[flat_ok],
                device=device,
            )
            scored_indices = torch.where(flat_ok)[0]
            is_finite = reward_scores.is_finite.to(device=device)
            reward_matrix.reshape(-1)[
                scored_indices[is_finite]
            ] = reward_scores.finite_configured_rewards().to(
                device=device, dtype=torch.float32
            )
            candidate_ok = candidate_ok.clone()
            candidate_ok.reshape(-1)[scored_indices[~is_finite]] = False

        selected_target_indices: List[int] = []
        winner_candidate_indices: List[int] = []
        loser_candidate_indices: List[int] = []
        winner_rewards: List[float] = []
        loser_rewards: List[float] = []

        for target_index in range(batch_size):
            ok_indices = torch.where(candidate_ok[target_index])[0]
            if int(ok_indices.numel()) < 2:
                continue
            rewards_row = reward_matrix[target_index, ok_indices]
            best_local = int(torch.argmax(rewards_row).item())
            worst_local = int(torch.argmin(rewards_row).item())
            winner_idx = int(ok_indices[best_local].item())
            loser_idx = int(ok_indices[worst_local].item())
            reward_winner = float(reward_matrix[target_index, winner_idx].item())
            reward_loser = float(reward_matrix[target_index, loser_idx].item())
            if not (reward_winner > reward_loser):
                continue
            winner_materials = materials[target_index, winner_idx]
            loser_materials = materials[target_index, loser_idx]
            if torch.equal(winner_materials, loser_materials):
                winner_thickness = thicknesses_physical[target_index, winner_idx]
                loser_thickness = thicknesses_physical[target_index, loser_idx]
                if torch.allclose(winner_thickness, loser_thickness):
                    continue

            selected_target_indices.append(target_index)
            winner_candidate_indices.append(winner_idx)
            loser_candidate_indices.append(loser_idx)
            winner_rewards.append(reward_winner)
            loser_rewards.append(reward_loser)

        if not selected_target_indices:
            empty = torch.empty((0,), device=device)
            empty_steps = torch.empty((0, self._max_steps), device=device)
            empty_rta = torch.empty((0,) + tuple(rta_targets.shape[1:]), device=device)
            return DPOPreferencePairs(
                rta_targets=empty_rta,
                winner_materials=empty_steps.long(),
                winner_thicknesses_state=empty_steps.float(),
                loser_materials=empty_steps.long(),
                loser_thicknesses_state=empty_steps.float(),
                winner_rewards=empty,
                loser_rewards=empty,
            )

        selected_targets_tensor = torch.as_tensor(
            selected_target_indices, dtype=torch.long, device=device
        )
        winner_indices_tensor = torch.as_tensor(
            winner_candidate_indices, dtype=torch.long, device=device
        )
        loser_indices_tensor = torch.as_tensor(
            loser_candidate_indices, dtype=torch.long, device=device
        )

        rta_selected = rta_targets[selected_targets_tensor]
        gather_winner = winner_indices_tensor.view(-1, 1, 1).expand(
            -1, 1, self._max_steps
        )
        gather_loser = loser_indices_tensor.view(-1, 1, 1).expand(
            -1, 1, self._max_steps
        )
        materials_selected = materials[selected_targets_tensor]
        thicknesses_state_selected = thicknesses_state[selected_targets_tensor]

        winner_materials = materials_selected.gather(1, gather_winner).squeeze(1)
        loser_materials = materials_selected.gather(1, gather_loser).squeeze(1)
        winner_thicknesses_state = thicknesses_state_selected.gather(
            1, gather_winner
        ).squeeze(1)
        loser_thicknesses_state = thicknesses_state_selected.gather(
            1, gather_loser
        ).squeeze(1)

        return DPOPreferencePairs(
            rta_targets=rta_selected,
            winner_materials=winner_materials.detach(),
            winner_thicknesses_state=winner_thicknesses_state.detach(),
            loser_materials=loser_materials.detach(),
            loser_thicknesses_state=loser_thicknesses_state.detach(),
            winner_rewards=torch.as_tensor(
                winner_rewards, dtype=torch.float32, device=device
            ),
            loser_rewards=torch.as_tensor(
                loser_rewards, dtype=torch.float32, device=device
            ),
        )

    def _compute_average_log_likelihood(
        self,
        model: AbstractInverseDesigner,
        rta_targets: torch.Tensor,
        action_materials: torch.Tensor,
        action_thicknesses_state: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, seq_len = action_materials.shape
        if seq_len == 0:
            return action_thicknesses_state.sum(dim=1)
        num_tokens = self._end_of_structure_idx + 1

        mask_valid = action_materials != self._padding_idx
        current_materials = torch.cat(
            [
                action_materials.new_full(
                    (batch_size, 1),
                    self._start_of_structure_idx,
                ),
                action_materials[:, :-1],
            ],
            dim=1,
        )
        current_thicknesses = torch.cat(
            [
                action_thicknesses_state.new_full(
                    (batch_size, 1),
                    fill_value=self._boundary_thickness_um,
                ),
                action_thicknesses_state[:, :-1],
            ],
            dim=1,
        )
        action_mask = self._build_action_mask(
            current_materials=current_materials,
            num_tokens=num_tokens,
        )

        step_output = model.forward(
            rta_targets=rta_targets,
            current_materials=current_materials,
            current_thicknesses=current_thicknesses,
            action_mask=action_mask,
        )
        material_logits = step_output.material_logits
        material_logits = material_logits.masked_fill(action_mask == 0, -torch.inf)
        log_probs = torch_functional.log_softmax(material_logits, dim=-1)

        action_materials_safe = torch.where(
            mask_valid,
            action_materials,
            torch.full_like(action_materials, self._air_material_idx),
        )
        log_prob_mat = log_probs.gather(
            -1, action_materials_safe.unsqueeze(-1)
        ).squeeze(-1)
        log_prob_mat = torch.where(
            mask_valid, log_prob_mat, torch.zeros_like(log_prob_mat)
        )

        thickness_mask = self._build_thickness_mask(
            action_materials=action_materials_safe, mask_valid=mask_valid
        )
        thickness_mu = step_output.thickness_mu.gather(
            -1, action_materials_safe.unsqueeze(-1)
        ).squeeze(-1)
        thickness_kappa = step_output.thickness_kappa.gather(
            -1, action_materials_safe.unsqueeze(-1)
        ).squeeze(-1)
        alpha = thickness_mu * thickness_kappa
        beta = (1.0 - thickness_mu) * thickness_kappa
        log_prob_thick = self._beta_log_prob_physical(
            thickness=action_thicknesses_state,
            alpha=alpha,
            beta=beta,
        )
        log_prob_thick = torch.where(
            thickness_mask, log_prob_thick, torch.zeros_like(log_prob_thick)
        )

        log_prob_joint = log_prob_mat + log_prob_thick
        log_prob_sum = log_prob_joint.sum(dim=1)
        lengths = mask_valid.sum(dim=1)
        average_log_likelihood = torch.zeros_like(log_prob_sum)
        valid_rows = mask_valid.any(dim=1)
        average_log_likelihood[valid_rows] = (
            log_prob_sum[valid_rows] / lengths[valid_rows]
        )
        return average_log_likelihood

    def _build_action_mask(
        self,
        current_materials: torch.Tensor,
        num_tokens: int,
    ) -> torch.Tensor:
        return build_inverse_designer_action_mask(
            current_materials=current_materials,
            num_tokens=num_tokens,
            padding_idx=self._padding_idx,
            start_of_structure_idx=self._start_of_structure_idx,
            end_of_structure_idx=self._end_of_structure_idx,
            air_material_idx=self._air_material_idx,
            min_eos_step=self._min_eos_step,
            dtype=torch.float32,
        )

    def _build_thickness_mask(
        self, action_materials: torch.Tensor, mask_valid: torch.Tensor
    ) -> torch.Tensor:
        batch_size, seq_len = action_materials.shape
        if seq_len == 0:
            return torch.zeros_like(action_materials, dtype=torch.bool)
        step_positions = (
            torch.arange(seq_len, device=action_materials.device)
            .unsqueeze(0)
            .expand(batch_size, seq_len)
        )
        next_tokens = torch.full_like(action_materials, self._padding_idx)
        next_tokens[:, :-1] = action_materials[:, 1:]

        mask = mask_valid.clone()
        mask &= step_positions > 0
        mask &= action_materials != self._padding_idx
        mask &= action_materials != self._start_of_structure_idx
        mask &= action_materials != self._end_of_structure_idx
        mask &= next_tokens != self._end_of_structure_idx
        return mask

    def _beta_log_prob_physical(
        self,
        thickness: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
    ) -> torch.Tensor:
        thickness_min = alpha.new_tensor(self._t_min_um)
        thickness_max = alpha.new_tensor(self._t_max_um)
        thickness_range = thickness_max - thickness_min
        normalized = (thickness.to(alpha) - thickness_min) / thickness_range
        normalized = torch.clamp(
            normalized,
            min=self._normalized_thickness_epsilon,
            max=1.0 - self._normalized_thickness_epsilon,
        )
        log_beta = torch.lgamma(alpha) + torch.lgamma(beta) - torch.lgamma(alpha + beta)
        log_prob = (
            (alpha - 1.0) * torch.log(normalized)
            + (beta - 1.0) * torch.log1p(-normalized)
            - log_beta
        )
        return log_prob - torch.log(thickness_range)

    def _evaluate_rewards(
        self,
        model: AbstractInverseDesigner,
        dataloader: DataLoader,
        full_split: bool = False,
    ) -> Tuple[Optional[float], Dict[str, float]]:
        device = self._resolve_model_device(model)
        include_penalties_in_mean = (self._invalid_penalty != 0.0) or (
            self._unfinished_penalty != 0.0
        )
        reward_sum = 0.0
        reward_count = 0
        l1_reward_sum = 0.0
        l1_reward_count = 0
        num_examples = 0
        num_finished = 0
        num_valid = 0
        num_invalid_missing_air_start = 0
        num_invalid_unfinished = 0
        num_invalid_invalid_sequence = 0
        length_sum = 0.0
        length_min = float("inf")
        length_max = 0.0
        batches_seen = 0

        with torch.no_grad():
            for batch in dataloader:
                if (
                    not full_split
                    and self._max_eval_batches is not None
                    and batches_seen >= self._max_eval_batches
                ):
                    break
                batches_seen += 1

                rta_targets = self._extract_rta_targets(batch=batch, device=device)
                batch_size = int(rta_targets.shape[0])
                num_examples += batch_size

                decode_output = model.decode(
                    rta_targets=rta_targets,
                    greedy=True,
                    max_steps=self._max_steps,
                    num_samples=1,
                )
                materials = decode_output.materials[:, 0, :]
                thicknesses = decode_output.thicknesses[:, 0, :]
                finished_mask = (materials == self._end_of_structure_idx).any(dim=-1)
                valid_mask = decode_output.is_valid[:, 0, :].sum(dim=-1) > 0

                num_finished += int(finished_mask.sum().item())
                num_valid += int(valid_mask.sum().item())

                missing_air_start_mask = materials[:, 0] != self._air_material_idx
                unfinished_mask = ~finished_mask
                invalid_missing_air_start_mask = missing_air_start_mask
                invalid_unfinished_mask = (~missing_air_start_mask) & unfinished_mask
                invalid_invalid_sequence_mask = (
                    (~missing_air_start_mask) & finished_mask & (~valid_mask)
                )
                num_invalid_missing_air_start += int(
                    invalid_missing_air_start_mask.sum().item()
                )
                num_invalid_unfinished += int(invalid_unfinished_mask.sum().item())
                num_invalid_invalid_sequence += int(
                    invalid_invalid_sequence_mask.sum().item()
                )

                lengths = (materials != self._padding_idx).sum(dim=-1)
                length_sum += float(lengths.sum().item())
                length_min = min(length_min, float(lengths.min().item()))
                length_max = max(length_max, float(lengths.max().item()))

                ready_mask = finished_mask & valid_mask
                if include_penalties_in_mean:
                    reward_vec = torch.full((batch_size,), 0.0, device=device)
                    if self._invalid_penalty != 0.0:
                        invalid_penalty = torch.full_like(
                            reward_vec, self._invalid_penalty
                        )
                        reward_vec = torch.where(
                            ~valid_mask,
                            torch.minimum(reward_vec, invalid_penalty),
                            reward_vec,
                        )
                    if self._unfinished_penalty != 0.0:
                        unfinished_penalty = torch.full_like(
                            reward_vec, self._unfinished_penalty
                        )
                        reward_vec = torch.where(
                            ~finished_mask,
                            torch.minimum(reward_vec, unfinished_penalty),
                            reward_vec,
                        )

                    if bool(ready_mask.any().item()):
                        indices = torch.where(ready_mask)[0]
                        reward_scores = self._simulate_and_score_both(
                            materials=materials[indices],
                            thicknesses=thicknesses[indices],
                            rta_targets=rta_targets[indices],
                            device=device,
                        )
                        reward_vec[indices] = reward_scores.configured_rewards.to(
                            device=device, dtype=reward_vec.dtype
                        )
                        finite_l1_rewards = reward_scores.finite_l1_rewards()
                        l1_reward_sum += float(finite_l1_rewards.sum().item())
                        l1_reward_count += int(finite_l1_rewards.numel())
                        num_valid -= reward_scores.count_non_finite()

                    reward_sum += float(reward_vec.sum().item())
                    reward_count += batch_size
                    continue

                if not bool(ready_mask.any().item()):
                    continue

                indices = torch.where(ready_mask)[0]
                reward_scores = self._simulate_and_score_both(
                    materials=materials[indices],
                    thicknesses=thicknesses[indices],
                    rta_targets=rta_targets[indices],
                    device=device,
                )
                reward_batch = reward_scores.finite_configured_rewards()
                reward_sum += float(reward_batch.sum().item())
                reward_count += int(reward_batch.numel())
                finite_l1_rewards = reward_scores.finite_l1_rewards()
                l1_reward_sum += float(finite_l1_rewards.sum().item())
                l1_reward_count += int(finite_l1_rewards.numel())
                num_valid -= reward_scores.count_non_finite()

        reward_mean = (
            None if reward_count == 0 else float(reward_sum) / float(reward_count)
        )
        denom = max(num_examples, 1)
        invalid_count = (
            num_invalid_missing_air_start
            + num_invalid_unfinished
            + num_invalid_invalid_sequence
        )
        metrics: Dict[str, float] = {
            "num_examples": float(num_examples),
            "validity_rate": float(num_valid) / max(num_examples, 1),
            "finished_rate": float(num_finished) / max(num_examples, 1),
            "decode_num_examples": float(num_examples),
            "decode_invalid_rate": float(invalid_count) / float(denom),
            "decode_invalid_missing_air_start_rate": float(
                num_invalid_missing_air_start
            )
            / float(denom),
            "decode_invalid_unfinished_rate": float(num_invalid_unfinished)
            / float(denom),
            "decode_invalid_invalid_sequence_rate": float(num_invalid_invalid_sequence)
            / float(denom),
            "decode_length_mean": length_sum / float(denom),
            "decode_length_min": 0.0 if length_min == float("inf") else length_min,
            "decode_length_max": length_max,
        }
        if l1_reward_count > 0:
            metrics["spectrum_l1_mean"] = float(-l1_reward_sum) / float(l1_reward_count)
        return reward_mean, metrics

    def _simulate_and_score_both(
        self,
        materials: torch.Tensor,
        thicknesses: torch.Tensor,
        rta_targets: torch.Tensor,
        device: torch.device,
    ) -> RewardScores:
        materials_np = materials.detach().cpu().numpy().astype(np.int64)
        thicknesses_np = thicknesses.detach().cpu().numpy().astype(np.float64)
        rta_np = rta_targets.detach().cpu().numpy().astype(np.float64)
        materials_np, thicknesses_np = self._prepend_start_token_if_missing(
            materials_np, thicknesses_np
        )
        n_funcs, d_lists = preprocess_model_outputs_for_tmm(
            materials_np,
            thicknesses_np,
            start_of_structure_idx=self._start_of_structure_idx,
            end_of_structure_idx=self._end_of_structure_idx,
            padding_idx=self._padding_idx,
            indices_to_alias=self._indices_to_alias,
            refractive_indices_by_alias=self._refractive_indices_by_alias,
        )
        sim_rta = compute_rta_norm(
            n_funcs=n_funcs,
            d_lists=d_lists,
            wavelengths_um=self._wavelengths_um,
            device="cuda" if device.type == "cuda" else "cpu",
            tmm_backend=self._tmm_backend,
        )
        return score_simulated_spectra(
            target_rta=rta_np,
            simulated_rta=sim_rta,
            non_finite_reward=min(0.0, self._invalid_penalty),
            reward_mode=self._reward_mode,
            l1_weight=self._reward_l1_weight,
            shape_weight=self._reward_shape_weight,
            band_weight=self._reward_band_weight,
        )

    def _prepend_start_token_if_missing(
        self, materials: NDArray[np.int64], thicknesses: NDArray[np.float64]
    ) -> Tuple[NDArray[np.int64], NDArray[np.float64]]:
        if materials.shape != thicknesses.shape:
            raise ValueError("materials and thicknesses must have matching shapes.")
        if materials.ndim != 2:
            raise ValueError("materials and thicknesses must be 2D arrays.")
        if materials.shape[1] == 0:
            raise ValueError("materials and thicknesses must have sequence_length > 0.")

        has_start = materials[:, 0] == self._start_of_structure_idx
        if has_start.all():
            return materials, thicknesses
        if (~has_start).all():
            start_tokens = np.full(
                (materials.shape[0], 1), self._start_of_structure_idx, dtype=np.int64
            )
            thickness_prefix = np.zeros((thicknesses.shape[0], 1), dtype=np.float64)
            return (
                np.concatenate([start_tokens, materials], axis=1),
                np.concatenate([thickness_prefix, thicknesses], axis=1),
            )

        batch_size, sequence_length = materials.shape
        new_materials = np.full(
            (batch_size, sequence_length + 1), self._padding_idx, dtype=np.int64
        )
        new_thicknesses = np.zeros((batch_size, sequence_length + 1), dtype=np.float64)

        new_materials[has_start, :sequence_length] = materials[has_start]
        new_thicknesses[has_start, :sequence_length] = thicknesses[has_start]

        missing_start = ~has_start
        new_materials[missing_start, 0] = self._start_of_structure_idx
        new_materials[missing_start, 1:] = materials[missing_start]
        new_thicknesses[missing_start, 1:] = thicknesses[missing_start]
        return new_materials, new_thicknesses

    @staticmethod
    def _resolve_model_device(model: torch.nn.Module) -> torch.device:
        try:
            return next(model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

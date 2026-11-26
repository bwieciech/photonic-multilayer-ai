from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as torch_functional
from numpy.typing import NDArray
from tensordict import TensorDict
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
class GRPOTrainingStats:
    policy_loss: float
    entropy: float
    kl_ref: float
    approx_kl: float
    clip_fraction: float
    num_optimizer_steps: int


@dataclass(frozen=True)
class GroupRolloutStats:
    rewards: torch.Tensor
    validity_rate: float
    finished_rate: float
    group_reward_std_mean: float
    degenerate_group_fraction: float
    best_reward_mean: float
    median_reward_mean: float
    spectrum_l1_mean: Optional[float]


@dataclass(frozen=True)
class PolicyStatistics:
    log_prob_joint: torch.Tensor
    entropy_state: torch.Tensor


class GRPOInverseDesignerTrainingWrapper(AbstractInverseDesignerTrainingWrapper):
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
        group_size: int = 8,
        beta: float = 0.1,
        clip_eps: float = 0.2,
        epochs_per_iter: int = 4,
        entropy_coef: float = 0.01,
        max_grad_norm: Optional[float] = 1.0,
        min_eos_step: int = 3,
        invalid_penalty: float = 0.0,
        unfinished_penalty: float = 0.0,
        minibatch_size: Optional[int] = None,
        max_eval_batches: Optional[int] = None,
        normalization_epsilon: float = 1e-8,
        normalized_thickness_epsilon: float = 1e-6,
        group_reward_epsilon: float = 1e-8,
        reward_mode: str = "l1",
        reward_l1_weight: float = 1.0,
        reward_shape_weight: float = 0.5,
        reward_band_weight: float = 0.5,
        tmm_backend: str = "vectorized",
    ) -> None:
        if reference_model is None:
            raise ValueError("reference_model must not be None.")
        if t_min_um <= 0:
            raise ValueError("t_min_um must be > 0.")
        if t_max_um <= t_min_um:
            raise ValueError("t_max_um must be > t_min_um.")
        if max_steps <= 0:
            raise ValueError("max_steps must be > 0.")
        if group_size < 2:
            raise ValueError("group_size must be >= 2.")
        if beta < 0:
            raise ValueError("beta must be >= 0.")
        if clip_eps <= 0:
            raise ValueError("clip_eps must be > 0.")
        if epochs_per_iter <= 0:
            raise ValueError("epochs_per_iter must be > 0.")
        if entropy_coef < 0:
            raise ValueError("entropy_coef must be >= 0.")
        if min_eos_step < 0:
            raise ValueError("min_eos_step must be >= 0.")
        if minibatch_size is not None and minibatch_size <= 0:
            raise ValueError("minibatch_size must be > 0 when provided.")
        if max_eval_batches is not None and max_eval_batches <= 0:
            raise ValueError("max_eval_batches must be > 0 when provided.")
        if normalization_epsilon <= 0:
            raise ValueError("normalization_epsilon must be > 0.")
        if normalized_thickness_epsilon <= 0:
            raise ValueError("normalized_thickness_epsilon must be > 0.")
        if group_reward_epsilon <= 0:
            raise ValueError("group_reward_epsilon must be > 0.")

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
        self._group_size = int(group_size)
        self._beta = float(beta)
        self._clip_eps = float(clip_eps)
        self._epochs_per_iter = int(epochs_per_iter)
        self._entropy_coef = float(entropy_coef)
        self._max_grad_norm = max_grad_norm
        self._min_eos_step = int(min_eos_step)
        self._invalid_penalty = float(invalid_penalty)
        self._unfinished_penalty = float(unfinished_penalty)
        self._minibatch_size = minibatch_size
        self._max_eval_batches = max_eval_batches
        self._normalization_epsilon = float(normalization_epsilon)
        self._normalized_thickness_epsilon = float(normalized_thickness_epsilon)
        self._group_reward_epsilon = float(group_reward_epsilon)
        if reward_mode not in {"l1", "shape_aware", "band_contrast"}:
            raise ValueError(
                "reward_mode must be 'l1', 'shape_aware', or 'band_contrast'."
            )
        validate_tmm_backend(tmm_backend)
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
        rollout, rollout_stats = self._collect_grouped_rollout(
            model=model, rta_targets=rta_targets
        )
        model.train()
        grpo_stats = self._grpo_update(model=model, rollout=rollout)

        batch_size = int(rta_targets.shape[0])
        active_steps = float(rollout["mask_active"].sum().detach().item())
        loss_value = float(
            (
                grpo_stats.policy_loss
                + self._beta * grpo_stats.kl_ref
                - self._entropy_coef * grpo_stats.entropy
            )
        )
        metrics: Dict[str, float] = {
            "training_reward": float(rollout_stats.rewards.detach().mean().item()),
            "rollout_validity_rate": float(rollout_stats.validity_rate),
            "rollout_finished_rate": float(rollout_stats.finished_rate),
            "group_reward_std_mean": float(rollout_stats.group_reward_std_mean),
            "degenerate_group_fraction": float(rollout_stats.degenerate_group_fraction),
            "best_reward_mean": float(rollout_stats.best_reward_mean),
            "median_reward_mean": float(rollout_stats.median_reward_mean),
            "policy_loss": float(grpo_stats.policy_loss),
            "kl_ref": float(grpo_stats.kl_ref),
            "entropy": float(grpo_stats.entropy),
            "approx_kl": float(grpo_stats.approx_kl),
            "clip_fraction": float(grpo_stats.clip_fraction),
            "active_steps": float(active_steps),
            "num_optimizer_steps": float(grpo_stats.num_optimizer_steps),
            "batch_step": float(global_step),
            "optimizer_step": float(self._optimizer_step),
        }
        if rollout_stats.spectrum_l1_mean is not None:
            metrics["rollout_spectrum_l1_mean"] = float(rollout_stats.spectrum_l1_mean)

        return TrainingStepOutput(
            loss=loss_value,
            metrics=metrics,
            num_examples=batch_size,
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
                epoch_index=epoch_index, num_steps=0, num_examples=0, metrics={}
            )

        total_active_steps = sum(
            float(o.metrics.get("active_steps", float(o.num_examples)))
            for o in step_outputs
        )
        total_active_steps = max(1.0, float(total_active_steps))

        def weighted_average(key: str, weight_key: Optional[str] = None) -> float:
            if weight_key is None:
                numerator = sum(
                    float(o.metrics.get(key, 0.0)) * float(o.num_examples)
                    for o in step_outputs
                )
                return numerator / float(total_examples)

            numerator = sum(
                float(o.metrics.get(key, 0.0))
                * float(o.metrics.get(weight_key, float(o.num_examples)))
                for o in step_outputs
            )
            return numerator / total_active_steps

        optimizer_steps_total = sum(
            int(o.metrics.get("num_optimizer_steps", 0.0)) for o in step_outputs
        )

        metrics: Dict[str, float] = {
            "training_reward": weighted_average("training_reward"),
            "rollout_validity_rate": weighted_average("rollout_validity_rate"),
            "rollout_finished_rate": weighted_average("rollout_finished_rate"),
            "group_reward_std_mean": weighted_average("group_reward_std_mean"),
            "degenerate_group_fraction": weighted_average("degenerate_group_fraction"),
            "best_reward_mean": weighted_average("best_reward_mean"),
            "median_reward_mean": weighted_average("median_reward_mean"),
            "policy_loss": weighted_average("policy_loss"),
            "kl_ref": weighted_average("kl_ref", "active_steps"),
            "entropy": weighted_average("entropy", "active_steps"),
            "approx_kl": weighted_average("approx_kl", "active_steps"),
            "clip_fraction": weighted_average("clip_fraction", "active_steps"),
            "optimizer_steps_total": float(optimizer_steps_total),
            "optimizer_step": float(self._optimizer_step),
        }
        if any("rollout_spectrum_l1_mean" in o.metrics for o in step_outputs):
            metrics["rollout_spectrum_l1_mean"] = weighted_average(
                "rollout_spectrum_l1_mean"
            )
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
            model=model,
            dataloader=dataloader,
            greedy=True,
            full_split=(split.lower() == "test"),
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
            "group_size": int(self._group_size),
            "beta": float(self._beta),
            "clip_eps": float(self._clip_eps),
            "epochs_per_iter": int(self._epochs_per_iter),
            "entropy_coef": float(self._entropy_coef),
            "max_grad_norm": self._max_grad_norm,
            "min_eos_step": int(self._min_eos_step),
            "invalid_penalty": float(self._invalid_penalty),
            "unfinished_penalty": float(self._unfinished_penalty),
            "minibatch_size": self._minibatch_size,
            "max_eval_batches": self._max_eval_batches,
            "normalization_epsilon": float(self._normalization_epsilon),
            "normalized_thickness_epsilon": float(self._normalized_thickness_epsilon),
            "group_reward_epsilon": float(self._group_reward_epsilon),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if "optimizer" in state:
            self._optimizer.load_state_dict(state["optimizer"])
        self._optimizer_step = int(state.get("optimizer_step", 0))
        if "reference_model_state_dict" in state:
            self._reference_model.load_state_dict(state["reference_model_state_dict"])

    def _grpo_update(
        self, model: AbstractInverseDesigner, rollout: TensorDict
    ) -> GRPOTrainingStats:
        device = self._resolve_model_device(model)
        rollout = rollout.to(device)
        rta_targets = torch.as_tensor(rollout["rta_targets"], dtype=torch.float32)
        action_materials = torch.as_tensor(
            rollout["action_materials"], dtype=torch.long
        )
        action_thicknesses_state = torch.as_tensor(
            rollout["action_thicknesses_state"], dtype=torch.float32
        )
        mask_active = torch.as_tensor(rollout["mask_active"], dtype=torch.bool)
        log_prob_old = torch.as_tensor(rollout["log_prob_old"], dtype=torch.float32)
        advantages = torch.as_tensor(rollout["advantages"], dtype=torch.float32)

        if int(mask_active.sum().item()) == 0:
            return GRPOTrainingStats(
                policy_loss=float("nan"),
                entropy=float("nan"),
                kl_ref=float("nan"),
                approx_kl=float("nan"),
                clip_fraction=float("nan"),
                num_optimizer_steps=0,
            )

        batch_size = int(rta_targets.shape[0])
        minibatch_size = self._minibatch_size or batch_size

        policy_loss_sum = 0.0
        policy_weight_sum = 0.0
        entropy_sum = 0.0
        kl_ref_sum = 0.0
        approx_kl_sum = 0.0
        clip_fraction_sum = 0.0
        step_weight_sum = 0.0
        num_optimizer_steps = 0

        for _update_epoch in range(self._epochs_per_iter):
            permutation = torch.randperm(batch_size, device=device)
            for start in range(0, batch_size, minibatch_size):
                indices = permutation[start : start + minibatch_size]
                (
                    log_prob_new,
                    entropy_state,
                    joint_kl_ref,
                ) = self._compute_policy_statistics_and_reference_kl(
                    model=model,
                    rta_targets=rta_targets[indices],
                    action_materials=action_materials[indices],
                    action_thicknesses_state=action_thicknesses_state[indices],
                    mask_active=mask_active[indices],
                )
                loss_output = self._compute_grpo_losses(
                    log_prob_new=log_prob_new,
                    log_prob_old=log_prob_old[indices],
                    advantages=advantages[indices],
                    entropy_state=entropy_state,
                    joint_kl_ref=joint_kl_ref,
                    mask_active=mask_active[indices],
                )

                self._optimizer.zero_grad(set_to_none=True)
                loss_output["loss"].backward()
                if self._max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), max_norm=float(self._max_grad_norm)
                    )
                self._optimizer.step()
                self._optimizer_step += 1
                num_optimizer_steps += 1

                minibatch_trajectories = float(indices.shape[0])
                active_steps = float(mask_active[indices].sum().item())
                policy_loss_sum += (
                    float(loss_output["policy_loss"].detach().item())
                    * minibatch_trajectories
                )
                policy_weight_sum += minibatch_trajectories

                entropy_sum += (
                    float(loss_output["entropy"].detach().item()) * active_steps
                )
                kl_ref_sum += (
                    float(loss_output["kl_ref"].detach().item()) * active_steps
                )
                approx_kl_sum += (
                    float(loss_output["approx_kl"].detach().item()) * active_steps
                )
                clip_fraction_sum += (
                    float(loss_output["clip_fraction"].detach().item()) * active_steps
                )
                step_weight_sum += active_steps

        step_weight_sum = max(step_weight_sum, 1.0)
        policy_weight_sum = max(policy_weight_sum, 1.0)
        return GRPOTrainingStats(
            policy_loss=policy_loss_sum / policy_weight_sum,
            entropy=entropy_sum / step_weight_sum,
            kl_ref=kl_ref_sum / step_weight_sum,
            approx_kl=approx_kl_sum / step_weight_sum,
            clip_fraction=clip_fraction_sum / step_weight_sum,
            num_optimizer_steps=num_optimizer_steps,
        )

    def _collect_grouped_rollout(
        self, model: AbstractInverseDesigner, rta_targets: torch.Tensor
    ) -> Tuple[TensorDict, GroupRolloutStats]:
        device = self._resolve_model_device(model)
        model.eval()

        with torch.no_grad():
            decode_output = model.decode(
                rta_targets=rta_targets,
                greedy=False,
                max_steps=self._max_steps,
                num_samples=self._group_size,
            )

        action_materials_group = decode_output.materials
        thicknesses_physical_group = decode_output.thicknesses
        thicknesses_state_group = decode_output.thicknesses_state
        mask_active_group = action_materials_group != self._padding_idx

        finished_mask_group = (
            action_materials_group == self._end_of_structure_idx
        ).any(dim=-1)
        valid_mask_group = decode_output.is_valid.sum(dim=-1) > 0

        batch_size = int(rta_targets.shape[0])
        total_trajectories = batch_size * self._group_size
        action_materials = action_materials_group.reshape(
            total_trajectories, action_materials_group.shape[-1]
        )
        thicknesses_physical = thicknesses_physical_group.reshape(
            total_trajectories, thicknesses_physical_group.shape[-1]
        )
        thicknesses_state = thicknesses_state_group.reshape(
            total_trajectories, thicknesses_state_group.shape[-1]
        )
        mask_active = mask_active_group.reshape(
            total_trajectories, mask_active_group.shape[-1]
        )
        finished_mask = finished_mask_group.reshape(total_trajectories)
        valid_mask = valid_mask_group.reshape(total_trajectories)

        rta_targets_expanded = rta_targets.unsqueeze(1).expand(
            batch_size, self._group_size, *rta_targets.shape[1:]
        )
        rta_targets_expanded = rta_targets_expanded.reshape(
            total_trajectories, *rta_targets.shape[1:]
        )

        rewards, spectrum_l1_mean, validity_rate = self._compute_terminal_rewards(
            rta_targets=rta_targets_expanded,
            action_materials=action_materials,
            thicknesses_physical=thicknesses_physical,
            finished_mask=finished_mask,
            valid_mask=valid_mask,
            device=device,
        )
        rewards_group = rewards.reshape(batch_size, self._group_size)
        normalized_rewards_group, group_stds = self._normalize_group_rewards(
            rewards_group
        )
        advantages_per_traj = normalized_rewards_group.reshape(total_trajectories)
        advantages = (
            advantages_per_traj.unsqueeze(1).expand_as(action_materials).clone()
        )
        advantages = torch.where(mask_active, advantages, torch.zeros_like(advantages))

        with torch.no_grad():
            policy_stats_old = self._compute_policy_statistics(
                model=model,
                rta_targets=rta_targets_expanded,
                action_materials=action_materials,
                action_thicknesses_state=thicknesses_state,
                mask_active=mask_active,
            )

        rollout = TensorDict(
            {
                "rta_targets": rta_targets_expanded.detach(),
                "action_materials": action_materials.detach(),
                "action_thicknesses_state": thicknesses_state.detach(),
                "mask_active": mask_active.detach(),
                "log_prob_old": policy_stats_old.log_prob_joint.detach(),
                "advantages": advantages.detach(),
            },
            batch_size=[int(total_trajectories)],
        ).to(device)

        degenerate_groups = float((group_stds <= 0).float().mean().item())
        best_reward_mean = float(rewards_group.max(dim=1).values.mean().item())
        median_reward_mean = float(rewards_group.median(dim=1).values.mean().item())

        rollout_stats = GroupRolloutStats(
            rewards=rewards.detach(),
            validity_rate=validity_rate,
            finished_rate=float(finished_mask.float().mean().item()),
            group_reward_std_mean=float(group_stds.mean().item()),
            degenerate_group_fraction=degenerate_groups,
            best_reward_mean=best_reward_mean,
            median_reward_mean=median_reward_mean,
            spectrum_l1_mean=spectrum_l1_mean,
        )
        return rollout, rollout_stats

    def _compute_terminal_rewards(
        self,
        rta_targets: torch.Tensor,
        action_materials: torch.Tensor,
        thicknesses_physical: torch.Tensor,
        finished_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        device: torch.device,
    ) -> Tuple[torch.Tensor, Optional[float], float]:
        batch_size = int(rta_targets.shape[0])
        rewards = torch.zeros((batch_size,), dtype=torch.float32, device=device)
        if self._invalid_penalty != 0.0:
            invalid_penalty = torch.full_like(rewards, self._invalid_penalty)
            rewards = torch.where(
                ~valid_mask, torch.minimum(rewards, invalid_penalty), rewards
            )
        if self._unfinished_penalty != 0.0:
            unfinished_penalty = torch.full_like(rewards, self._unfinished_penalty)
            rewards = torch.where(
                ~finished_mask, torch.minimum(rewards, unfinished_penalty), rewards
            )

        ready_mask = finished_mask & valid_mask
        spectrum_l1_mean = None
        if bool(ready_mask.any().item()):
            indices = torch.where(ready_mask)[0]
            reward_scores = self._simulate_and_score_both(
                materials=action_materials[indices],
                thicknesses=thicknesses_physical[indices],
                rta_targets=rta_targets[indices],
                device=device,
            )
            rewards[indices] = reward_scores.configured_rewards.to(
                device=device, dtype=torch.float32
            )
            finite_l1_rewards = reward_scores.finite_l1_rewards()
            if finite_l1_rewards.numel() > 0:
                spectrum_l1_mean = float(-finite_l1_rewards.mean().item())
            valid_mask = valid_mask.clone()
            valid_mask[indices[~reward_scores.is_finite.to(device=device)]] = False

        return rewards, spectrum_l1_mean, float(valid_mask.float().mean().item())

    def _normalize_group_rewards(
        self, rewards: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if rewards.ndim != 2:
            raise ValueError("rewards must be a 2D tensor of shape (batch, group).")
        group_mean = rewards.mean(dim=1, keepdim=True)
        centered = rewards - group_mean
        group_std = torch.sqrt(torch.mean(centered**2, dim=1, keepdim=True))
        normalized = centered / (group_std + self._group_reward_epsilon)
        return normalized, group_std.squeeze(1)

    def _compute_policy_statistics(
        self,
        model: AbstractInverseDesigner,
        rta_targets: torch.Tensor,
        action_materials: torch.Tensor,
        action_thicknesses_state: torch.Tensor,
        mask_active: torch.Tensor,
    ) -> PolicyStatistics:
        batch_size, max_steps = action_materials.shape
        current_materials, current_thicknesses = self._build_current_state(
            action_materials=action_materials,
            action_thicknesses_state=action_thicknesses_state,
        )
        num_tokens = self._end_of_structure_idx + 1
        action_mask = self._build_action_mask(
            current_materials=current_materials,
            num_tokens=num_tokens,
            dtype=torch.float32,
        )
        step_output = model.forward(
            rta_targets=rta_targets,
            current_materials=current_materials,
            current_thicknesses=current_thicknesses,
            action_mask=action_mask,
        )
        return self._compute_log_prob_and_entropy_from_step_output(
            step_output=step_output,
            action_materials=action_materials,
            action_thicknesses_state=action_thicknesses_state,
            mask_active=mask_active,
            action_mask=action_mask,
        )

    def _compute_policy_statistics_and_reference_kl(
        self,
        model: AbstractInverseDesigner,
        rta_targets: torch.Tensor,
        action_materials: torch.Tensor,
        action_thicknesses_state: torch.Tensor,
        mask_active: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, max_steps = action_materials.shape
        current_materials, current_thicknesses = self._build_current_state(
            action_materials=action_materials,
            action_thicknesses_state=action_thicknesses_state,
        )
        num_tokens = self._end_of_structure_idx + 1
        action_mask = self._build_action_mask(
            current_materials=current_materials,
            num_tokens=num_tokens,
            dtype=torch.float32,
        )

        step_output = model.forward(
            rta_targets=rta_targets,
            current_materials=current_materials,
            current_thicknesses=current_thicknesses,
            action_mask=action_mask,
        )
        with torch.no_grad():
            ref_output = self._reference_model.forward(
                rta_targets=rta_targets,
                current_materials=current_materials,
                current_thicknesses=current_thicknesses,
                action_mask=action_mask,
            )
        policy_stats = self._compute_log_prob_and_entropy_from_step_output(
            step_output=step_output,
            action_materials=action_materials,
            action_thicknesses_state=action_thicknesses_state,
            mask_active=mask_active,
            action_mask=action_mask,
        )
        joint_kl_ref = self._compute_joint_kl_to_reference(
            material_logits_theta=step_output.material_logits,
            thickness_mu_theta=step_output.thickness_mu,
            thickness_kappa_theta=step_output.thickness_kappa,
            material_logits_ref=ref_output.material_logits,
            thickness_mu_ref=ref_output.thickness_mu,
            thickness_kappa_ref=ref_output.thickness_kappa,
            action_mask=action_mask.to(dtype=step_output.material_logits.dtype),
        )
        joint_kl_ref = torch.where(
            mask_active, joint_kl_ref, torch.zeros_like(joint_kl_ref)
        )
        return policy_stats.log_prob_joint, policy_stats.entropy_state, joint_kl_ref

    def _compute_log_prob_and_entropy_from_step_output(
        self,
        step_output: Any,
        action_materials: torch.Tensor,
        action_thicknesses_state: torch.Tensor,
        mask_active: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> PolicyStatistics:
        material_logits = step_output.material_logits
        max_steps = int(action_materials.shape[1])
        material_logits = material_logits.masked_fill(
            action_mask.to(dtype=material_logits.dtype) == 0, -torch.inf
        )
        log_probs = torch_functional.log_softmax(material_logits, dim=-1)
        probs = torch.exp(log_probs)
        entropy_mat = torch.distributions.Categorical(logits=material_logits).entropy()

        action_materials_safe = torch.where(
            mask_active,
            action_materials,
            torch.full_like(action_materials, self._air_material_idx),
        )
        log_prob_mat = log_probs.gather(
            -1, action_materials_safe.unsqueeze(-1)
        ).squeeze(-1)
        log_prob_mat = torch.where(
            mask_active, log_prob_mat, torch.zeros_like(log_prob_mat)
        )

        thickness_mask = self._build_thickness_state_mask(
            action_materials=action_materials_safe,
            mask_active=mask_active,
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
            device=material_logits.device,
            dtype=material_logits.dtype,
        )
        log_prob_thick = torch.where(
            thickness_mask, log_prob_thick, torch.zeros_like(log_prob_thick)
        )

        alpha_all = step_output.thickness_mu * step_output.thickness_kappa
        beta_all = (1.0 - step_output.thickness_mu) * step_output.thickness_kappa
        thickness_entropy = self._compute_beta_entropy(alpha_all, beta_all)
        thickness_token_mask = self._build_thickness_token_mask(
            seq_len=max_steps,
            num_tokens=int(material_logits.shape[-1]),
            device=material_logits.device,
            dtype=material_logits.dtype,
        )
        expected_thick_entropy = torch.sum(
            probs * thickness_entropy * thickness_token_mask, dim=-1
        )
        entropy_state = entropy_mat + expected_thick_entropy
        entropy_state = torch.where(
            mask_active, entropy_state, torch.zeros_like(entropy_state)
        )

        log_prob_joint = log_prob_mat + log_prob_thick
        log_prob_joint = torch.where(
            mask_active, log_prob_joint, torch.zeros_like(log_prob_joint)
        )
        return PolicyStatistics(
            log_prob_joint=log_prob_joint, entropy_state=entropy_state
        )

    def _compute_grpo_losses(
        self,
        log_prob_new: torch.Tensor,
        log_prob_old: torch.Tensor,
        advantages: torch.Tensor,
        entropy_state: torch.Tensor,
        joint_kl_ref: torch.Tensor,
        mask_active: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        # Always do ratio math in fp32 to avoid AMP overflow at exp(20).
        log_ratio = torch.clamp(
            (log_prob_new - log_prob_old).to(dtype=torch.float32),
            min=-20.0,
            max=20.0,
        )
        ratio = torch.exp(log_ratio)
        clipped_ratio = torch.clamp(ratio, 1.0 - self._clip_eps, 1.0 + self._clip_eps)
        surrogate_unclipped = ratio * advantages
        surrogate_clipped = clipped_ratio * advantages
        surrogate = torch.minimum(surrogate_unclipped, surrogate_clipped)
        policy_objective = self._trajectory_mean(surrogate, mask_active)
        policy_loss = -policy_objective

        entropy_mean = self._masked_mean(entropy_state, mask_active)
        kl_ref_mean = self._masked_mean(joint_kl_ref, mask_active)
        approx_kl = self._masked_mean(log_prob_old - log_prob_new, mask_active)
        clip_fraction = self._masked_mean(
            (torch.abs(ratio - 1.0) > self._clip_eps).float(), mask_active
        )
        loss = (
            policy_loss + self._beta * kl_ref_mean - self._entropy_coef * entropy_mean
        )
        return {
            "loss": loss,
            "policy_loss": policy_loss,
            "entropy": entropy_mean,
            "kl_ref": kl_ref_mean,
            "approx_kl": approx_kl,
            "clip_fraction": clip_fraction,
        }

    def _trajectory_mean(
        self, values: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        mask_float = mask.to(dtype=values.dtype)
        lengths = torch.sum(mask_float, dim=1)
        lengths = torch.where(lengths > 0, lengths, torch.ones_like(lengths))
        per_trajectory = torch.sum(values * mask_float, dim=1) / lengths
        return per_trajectory.mean()

    def _compute_joint_kl_to_reference(
        self,
        material_logits_theta: torch.Tensor,
        thickness_mu_theta: torch.Tensor,
        thickness_kappa_theta: torch.Tensor,
        material_logits_ref: torch.Tensor,
        thickness_mu_ref: torch.Tensor,
        thickness_kappa_ref: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> torch.Tensor:
        masked_theta = material_logits_theta.masked_fill(action_mask == 0, -torch.inf)
        masked_ref = material_logits_ref.masked_fill(action_mask == 0, -torch.inf)
        log_probs_theta = torch_functional.log_softmax(masked_theta, dim=-1)
        log_probs_ref = torch_functional.log_softmax(masked_ref, dim=-1)
        probs_theta = torch.exp(log_probs_theta)

        action_mask_bool = action_mask.to(dtype=torch.bool)
        log_probs_theta = torch.where(
            action_mask_bool, log_probs_theta, torch.zeros_like(log_probs_theta)
        )
        log_probs_ref = torch.where(
            action_mask_bool, log_probs_ref, torch.zeros_like(log_probs_ref)
        )
        probs_theta = torch.where(
            action_mask_bool, probs_theta, torch.zeros_like(probs_theta)
        )

        kl_mat = torch.sum(probs_theta * (log_probs_theta - log_probs_ref), dim=-1)

        alpha_theta = thickness_mu_theta * thickness_kappa_theta
        beta_theta = (1.0 - thickness_mu_theta) * thickness_kappa_theta
        alpha_ref = thickness_mu_ref * thickness_kappa_ref
        beta_ref = (1.0 - thickness_mu_ref) * thickness_kappa_ref
        beta_kl = self._compute_beta_kl(
            alpha_theta=alpha_theta,
            beta_theta=beta_theta,
            alpha_ref=alpha_ref,
            beta_ref=beta_ref,
        )
        thickness_token_mask = self._build_thickness_token_mask(
            seq_len=int(material_logits_theta.shape[1]),
            num_tokens=int(material_logits_theta.shape[-1]),
            device=material_logits_theta.device,
            dtype=material_logits_theta.dtype,
        )
        expected_beta_kl = torch.sum(
            probs_theta * beta_kl * thickness_token_mask, dim=-1
        )
        return kl_mat + expected_beta_kl

    @staticmethod
    def _compute_beta_kl(
        alpha_theta: torch.Tensor,
        beta_theta: torch.Tensor,
        alpha_ref: torch.Tensor,
        beta_ref: torch.Tensor,
    ) -> torch.Tensor:
        log_beta_theta = (
            torch.lgamma(alpha_theta)
            + torch.lgamma(beta_theta)
            - torch.lgamma(alpha_theta + beta_theta)
        )
        log_beta_ref = (
            torch.lgamma(alpha_ref)
            + torch.lgamma(beta_ref)
            - torch.lgamma(alpha_ref + beta_ref)
        )
        return (
            (log_beta_ref - log_beta_theta)
            + (alpha_theta - alpha_ref)
            * (torch.digamma(alpha_theta) - torch.digamma(alpha_theta + beta_theta))
            + (beta_theta - beta_ref)
            * (torch.digamma(beta_theta) - torch.digamma(alpha_theta + beta_theta))
        )

    def _evaluate_rewards(
        self,
        model: AbstractInverseDesigner,
        dataloader: DataLoader,
        greedy: bool,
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
                    greedy=greedy,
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

    def _simulate_and_score(
        self,
        materials: torch.Tensor,
        thicknesses: torch.Tensor,
        rta_targets: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        return self._simulate_and_score_both(
            materials=materials,
            thicknesses=thicknesses,
            rta_targets=rta_targets,
            device=device,
        ).configured_rewards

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

    def _build_action_mask(
        self,
        current_materials: torch.Tensor,
        num_tokens: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        return build_inverse_designer_action_mask(
            current_materials=current_materials,
            num_tokens=num_tokens,
            padding_idx=self._padding_idx,
            start_of_structure_idx=self._start_of_structure_idx,
            end_of_structure_idx=self._end_of_structure_idx,
            air_material_idx=self._air_material_idx,
            min_eos_step=self._min_eos_step,
            dtype=dtype,
        )

    def _build_thickness_state_mask(
        self, action_materials: torch.Tensor, mask_active: torch.Tensor
    ) -> torch.Tensor:
        batch_size, seq_len = action_materials.shape
        if seq_len == 0:
            return torch.zeros_like(action_materials, dtype=torch.bool)
        step_positions = (
            torch.arange(seq_len, device=action_materials.device)
            .unsqueeze(0)
            .expand(batch_size, seq_len)
        )
        mask = mask_active.clone()
        mask &= step_positions > 0
        mask &= action_materials != self._end_of_structure_idx
        mask &= action_materials != self._padding_idx
        mask &= action_materials != self._start_of_structure_idx
        return mask

    def _build_thickness_token_mask(
        self,
        seq_len: int,
        num_tokens: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        token_mask = torch.ones((num_tokens,), device=device, dtype=dtype)
        token_mask[self._padding_idx] = 0
        token_mask[self._start_of_structure_idx] = 0
        token_mask[self._end_of_structure_idx] = 0
        mask = token_mask.view(1, 1, -1).expand(1, seq_len, num_tokens).clone()
        if seq_len > 0:
            mask[:, 0, :] = 0
        return mask

    def _build_current_state(
        self,
        action_materials: torch.Tensor,
        action_thicknesses_state: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, _max_steps = action_materials.shape
        current_materials = torch.cat(
            [
                torch.full(
                    (batch_size, 1),
                    self._start_of_structure_idx,
                    device=action_materials.device,
                    dtype=torch.long,
                ),
                action_materials[:, :-1],
            ],
            dim=1,
        )
        current_thicknesses = torch.cat(
            [
                torch.full(
                    (batch_size, 1),
                    fill_value=self._boundary_thickness_um,
                    device=action_thicknesses_state.device,
                    dtype=action_thicknesses_state.dtype,
                ),
                action_thicknesses_state[:, :-1],
            ],
            dim=1,
        )
        return current_materials, current_thicknesses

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

    def _masked_mean(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask_float = mask.to(dtype=values.dtype)
        denom = torch.sum(mask_float)
        denom = torch.where(denom > 0, denom, torch.ones_like(denom))
        return torch.sum(values * mask_float) / denom

    def _beta_log_prob_physical(
        self,
        thickness: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        thickness_min = torch.tensor(self._t_min_um, device=device, dtype=dtype)
        thickness_max = torch.tensor(self._t_max_um, device=device, dtype=dtype)
        thickness_range = thickness_max - thickness_min
        normalized = (thickness.to(dtype=dtype) - thickness_min) / thickness_range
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

    @staticmethod
    def _compute_beta_entropy(alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        log_beta = torch.lgamma(alpha) + torch.lgamma(beta) - torch.lgamma(alpha + beta)
        return (
            log_beta
            - (alpha - 1.0) * torch.digamma(alpha)
            - (beta - 1.0) * torch.digamma(beta)
            + (alpha + beta - 2.0) * torch.digamma(alpha + beta)
        )

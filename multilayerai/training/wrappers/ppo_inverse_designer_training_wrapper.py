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
class PPOTrainingStats:
    policy_loss: float
    value_loss: float
    entropy: float
    approx_kl: float
    clip_fraction: float
    num_optimizer_steps: int


@dataclass(frozen=True)
class RolloutStats:
    rewards: torch.Tensor
    validity_rate: float
    finished_rate: float
    spectrum_l1_mean: Optional[float]


@dataclass(frozen=True)
class PolicyStatistics:
    log_prob_joint: torch.Tensor
    entropy_state: torch.Tensor
    values: torch.Tensor


class PPOInverseDesignerTrainingWrapper(AbstractInverseDesignerTrainingWrapper):
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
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
        clip_eps: float = 0.2,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        epochs_per_iter: int = 4,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        target_kl: float = 0.05,
        max_grad_norm: Optional[float] = 1.0,
        min_eos_step: int = 3,
        invalid_penalty: float = 0.0,
        unfinished_penalty: float = 0.0,
        minibatch_size: Optional[int] = None,
        max_eval_batches: Optional[int] = None,
        normalization_epsilon: float = 1e-8,
        normalized_thickness_epsilon: float = 1e-6,
        reward_mode: str = "l1",
        reward_l1_weight: float = 1.0,
        reward_shape_weight: float = 0.5,
        reward_band_weight: float = 0.5,
        tmm_backend: str = "vectorized",
    ) -> None:
        if t_min_um <= 0:
            raise ValueError("t_min_um must be > 0.")
        if t_max_um <= t_min_um:
            raise ValueError("t_max_um must be > t_min_um.")
        if max_steps <= 0:
            raise ValueError("max_steps must be > 0.")
        if clip_eps <= 0:
            raise ValueError("clip_eps must be > 0.")
        if gamma < 0 or gamma > 1:
            raise ValueError("gamma must be in [0, 1].")
        if gae_lambda < 0 or gae_lambda > 1:
            raise ValueError("gae_lambda must be in [0, 1].")
        if epochs_per_iter <= 0:
            raise ValueError("epochs_per_iter must be > 0.")
        if entropy_coef < 0:
            raise ValueError("entropy_coef must be >= 0.")
        if value_coef < 0:
            raise ValueError("value_coef must be >= 0.")
        if target_kl <= 0:
            raise ValueError("target_kl must be > 0.")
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

        self._optimizer = optimizer
        self._optimizer_step = 0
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
        self._clip_eps = float(clip_eps)
        self._gamma = float(gamma)
        self._gae_lambda = float(gae_lambda)
        self._epochs_per_iter = int(epochs_per_iter)
        self._entropy_coef = float(entropy_coef)
        self._value_coef = float(value_coef)
        self._target_kl = float(target_kl)
        self._max_grad_norm = max_grad_norm
        self._min_eos_step = int(min_eos_step)
        self._invalid_penalty = float(invalid_penalty)
        self._unfinished_penalty = float(unfinished_penalty)
        self._minibatch_size = minibatch_size
        self._max_eval_batches = max_eval_batches
        self._normalization_epsilon = float(normalization_epsilon)
        self._normalized_thickness_epsilon = float(normalized_thickness_epsilon)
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
        """
        PPO "step" = one dataloader batch:
          1) collect rollout for the batch's targets (decode + TMM reward)
          2) run PPO updates over that rollout (may be multiple optimizer steps)

        We log both:
          - batch_step (= global_step): for checkpointing / epoch progress
          - optimizer_step: cumulative optimizer updates for PPO debugging
        """
        if batch is None:
            raise ValueError("batch must not be None for training.")

        device = self._resolve_model_device(model)
        rta_targets = self._extract_rta_targets(batch=batch, device=device)
        rollout, rollout_stats = self._collect_rollout(
            model=model, rta_targets=rta_targets
        )
        model.train()
        ppo_stats = self._ppo_update(model=model, rollout=rollout)

        batch_size = int(rta_targets.shape[0])
        active_steps = float(rollout["mask_active"].sum().detach().item())

        loss_value = float(
            (
                ppo_stats.policy_loss
                + self._value_coef * ppo_stats.value_loss
                - self._entropy_coef * ppo_stats.entropy
            )
        )
        metrics: Dict[str, float] = {
            "training_reward": float(rollout_stats.rewards.detach().mean().item()),
            "rollout_validity_rate": float(rollout_stats.validity_rate),
            "rollout_finished_rate": float(rollout_stats.finished_rate),
            "policy_loss": float(ppo_stats.policy_loss),
            "value_loss": float(ppo_stats.value_loss),
            "entropy": float(ppo_stats.entropy),
            "approx_kl": float(ppo_stats.approx_kl),
            "clip_fraction": float(ppo_stats.clip_fraction),
            "active_steps": float(active_steps),
            "num_optimizer_steps": float(ppo_stats.num_optimizer_steps),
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
                denominator = float(total_examples)
                return numerator / denominator

            numerator = sum(
                float(o.metrics.get(key, 0.0))
                * float(o.metrics.get(weight_key, float(o.num_examples)))
                for o in step_outputs
            )
            denominator = total_active_steps
            return numerator / denominator

        optimizer_steps_total = sum(
            int(o.metrics.get("num_optimizer_steps", 0.0)) for o in step_outputs
        )

        metrics: Dict[str, float] = {
            "training_reward": weighted_average("training_reward"),
            "rollout_validity_rate": weighted_average("rollout_validity_rate"),
            "rollout_finished_rate": weighted_average("rollout_finished_rate"),
            "policy_loss": weighted_average("policy_loss", "active_steps"),
            "value_loss": weighted_average("value_loss", "active_steps"),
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
            "t_min_um": float(self._t_min_um),
            "t_max_um": float(self._t_max_um),
            "padding_idx": int(self._padding_idx),
            "start_of_structure_idx": int(self._start_of_structure_idx),
            "end_of_structure_idx": int(self._end_of_structure_idx),
            "air_material_idx": int(self._air_material_idx),
            "max_steps": int(self._max_steps),
            "clip_eps": float(self._clip_eps),
            "gamma": float(self._gamma),
            "gae_lambda": float(self._gae_lambda),
            "epochs_per_iter": int(self._epochs_per_iter),
            "entropy_coef": float(self._entropy_coef),
            "value_coef": float(self._value_coef),
            "target_kl": float(self._target_kl),
            "max_grad_norm": self._max_grad_norm,
            "min_eos_step": int(self._min_eos_step),
            "invalid_penalty": float(self._invalid_penalty),
            "unfinished_penalty": float(self._unfinished_penalty),
            "minibatch_size": self._minibatch_size,
            "max_eval_batches": self._max_eval_batches,
            "normalization_epsilon": float(self._normalization_epsilon),
            "normalized_thickness_epsilon": float(self._normalized_thickness_epsilon),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if "optimizer" in state:
            self._optimizer.load_state_dict(state["optimizer"])
        self._optimizer_step = int(state.get("optimizer_step", 0))

    def _ppo_update(
        self, model: AbstractInverseDesigner, rollout: TensorDict
    ) -> PPOTrainingStats:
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
        returns = torch.as_tensor(rollout["returns"], dtype=torch.float32)
        advantages = torch.as_tensor(rollout["advantages"], dtype=torch.float32)
        if int(mask_active.sum().item()) == 0:
            return PPOTrainingStats(
                policy_loss=float("nan"),
                value_loss=float("nan"),
                entropy=float("nan"),
                approx_kl=float("nan"),
                clip_fraction=float("nan"),
                num_optimizer_steps=0,
            )

        batch_size = int(rta_targets.shape[0])
        minibatch_size = self._minibatch_size or batch_size
        policy_loss_sum = 0.0
        value_loss_sum = 0.0
        entropy_sum = 0.0
        approx_kl_sum = 0.0
        clip_fraction_sum = 0.0
        weight_sum = 0.0
        num_optimizer_steps = 0

        for update_epoch in range(self._epochs_per_iter):
            permutation = torch.randperm(batch_size, device=device)
            for start in range(0, batch_size, minibatch_size):
                if (
                    num_optimizer_steps > 0
                    and weight_sum > 0
                    and (approx_kl_sum / weight_sum) > self._target_kl
                ):
                    break

                indices = permutation[start : start + minibatch_size]
                policy_stats = self._compute_policy_statistics(
                    model=model,
                    rta_targets=rta_targets[indices],
                    action_materials=action_materials[indices],
                    action_thicknesses_state=action_thicknesses_state[indices],
                    mask_active=mask_active[indices],
                )
                loss_output = self._compute_ppo_losses(
                    log_prob_new=policy_stats.log_prob_joint,
                    log_prob_old=log_prob_old[indices],
                    values_new=policy_stats.values,
                    returns=returns[indices],
                    advantages=advantages[indices],
                    entropy_state=policy_stats.entropy_state,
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

                active_steps = float(mask_active[indices].sum().item())
                policy_loss_sum += (
                    float(loss_output["policy_loss"].detach().item()) * active_steps
                )
                value_loss_sum += (
                    float(loss_output["value_loss"].detach().item()) * active_steps
                )
                entropy_sum += (
                    float(loss_output["entropy"].detach().item()) * active_steps
                )
                approx_kl_sum += (
                    float(loss_output["approx_kl"].detach().item()) * active_steps
                )
                clip_fraction_sum += (
                    float(loss_output["clip_fraction"].detach().item()) * active_steps
                )
                weight_sum += active_steps

            if (
                num_optimizer_steps > 0
                and weight_sum > 0
                and (approx_kl_sum / weight_sum) > self._target_kl
            ):
                break

        return PPOTrainingStats(
            policy_loss=policy_loss_sum / weight_sum,
            value_loss=value_loss_sum / weight_sum,
            entropy=entropy_sum / weight_sum,
            approx_kl=approx_kl_sum / weight_sum,
            clip_fraction=clip_fraction_sum / weight_sum,
            num_optimizer_steps=num_optimizer_steps,
        )

    def _collect_rollout(
        self, model: AbstractInverseDesigner, rta_targets: torch.Tensor
    ) -> Tuple[TensorDict, RolloutStats]:
        device = self._resolve_model_device(model)
        model.eval()

        with torch.no_grad():
            decode_output = model.decode(
                rta_targets=rta_targets,
                greedy=False,
                max_steps=self._max_steps,
                num_samples=1,
            )

        action_materials = decode_output.materials[:, 0, :]
        thicknesses_physical = decode_output.thicknesses[:, 0, :]
        thicknesses_state = decode_output.thicknesses_state[:, 0, :]
        mask_active = action_materials != self._padding_idx

        finished_mask = (action_materials == self._end_of_structure_idx).any(dim=-1)
        valid_mask = decode_output.is_valid[:, 0, :].sum(dim=-1) > 0

        rewards, rollout_stats = self._compute_terminal_rewards(
            rta_targets=rta_targets,
            action_materials=action_materials,
            thicknesses_physical=thicknesses_physical,
            finished_mask=finished_mask,
            valid_mask=valid_mask,
            device=device,
        )

        with torch.no_grad():
            policy_stats_old = self._compute_policy_statistics(
                model=model,
                rta_targets=rta_targets,
                action_materials=action_materials,
                action_thicknesses_state=thicknesses_state,
                mask_active=mask_active,
            )
            returns, advantages = self._compute_returns_and_advantages(
                rewards=rewards,
                values=policy_stats_old.values,
                mask_active=mask_active,
            )

        rollout = TensorDict(
            {
                "rta_targets": rta_targets.detach(),
                "action_materials": action_materials.detach(),
                "action_thicknesses_state": thicknesses_state.detach(),
                "mask_active": mask_active.detach(),
                "log_prob_old": policy_stats_old.log_prob_joint.detach(),
                "returns": returns.detach(),
                "advantages": advantages.detach(),
            },
            batch_size=[int(rta_targets.shape[0])],
        ).to(device)
        return rollout, rollout_stats

    def _compute_returns_and_advantages(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        mask_active: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, max_steps = mask_active.shape
        rewards = rewards.reshape(batch_size)
        lengths = mask_active.sum(dim=1).long().clamp(min=1)
        last_indices = (lengths - 1).clamp(min=0)

        step_positions = torch.arange(max_steps, device=mask_active.device).unsqueeze(0)
        exponent = (last_indices.unsqueeze(1) - step_positions).clamp(min=0).float()
        returns = (self._gamma**exponent) * rewards.unsqueeze(1)
        returns = torch.where(mask_active, returns, torch.zeros_like(returns))

        reward_steps = torch.zeros_like(returns)
        reward_steps.scatter_(1, last_indices.unsqueeze(1), rewards.unsqueeze(1))
        advantages = self._compute_gae_advantages(
            rewards=reward_steps,
            values=values,
            mask_active=mask_active,
        )
        advantages = self._normalize_advantages(advantages, mask_active)
        return returns, advantages

    def _compute_gae_advantages(
        self, rewards: torch.Tensor, values: torch.Tensor, mask_active: torch.Tensor
    ) -> torch.Tensor:
        batch_size, max_steps = rewards.shape
        advantages = torch.zeros_like(rewards)
        next_adv = rewards.new_zeros((batch_size,))
        zeros = rewards.new_zeros((batch_size,))

        for step in range(max_steps - 1, -1, -1):
            mask_t = mask_active[:, step]
            if step == max_steps - 1:
                next_value = zeros
                next_nonterminal = zeros
            else:
                next_value = values[:, step + 1]
                next_nonterminal = mask_active[:, step + 1].to(dtype=rewards.dtype)

            delta = (
                rewards[:, step]
                + self._gamma * next_value * next_nonterminal
                - values[:, step]
            )
            next_adv = (
                delta + self._gamma * self._gae_lambda * next_nonterminal * next_adv
            )
            next_adv = torch.where(mask_t > 0, next_adv, zeros)
            advantages[:, step] = next_adv
        return advantages

    def _normalize_advantages(
        self, advantages: torch.Tensor, mask_active: torch.Tensor
    ) -> torch.Tensor:
        valid_adv = advantages[mask_active]
        if valid_adv.numel() == 0:
            return torch.zeros_like(advantages)
        mean = valid_adv.mean()
        std = valid_adv.std(unbiased=False)
        std = torch.where(std > 0, std, torch.ones_like(std))
        normalized = (advantages - mean) / (std + self._normalization_epsilon)
        return torch.where(mask_active, normalized, torch.zeros_like(normalized))

    def _compute_policy_statistics(
        self,
        model: AbstractInverseDesigner,
        rta_targets: torch.Tensor,
        action_materials: torch.Tensor,
        action_thicknesses_state: torch.Tensor,
        mask_active: torch.Tensor,
    ) -> PolicyStatistics:
        batch_size, max_steps = action_materials.shape
        num_tokens = self._end_of_structure_idx + 1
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

        material_logits = step_output.material_logits
        values = step_output.value.squeeze(-1)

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
        values = torch.where(mask_active, values, torch.zeros_like(values))

        return PolicyStatistics(
            log_prob_joint=log_prob_joint,
            entropy_state=entropy_state,
            values=values,
        )

    def _compute_ppo_losses(
        self,
        log_prob_new: torch.Tensor,
        log_prob_old: torch.Tensor,
        values_new: torch.Tensor,
        returns: torch.Tensor,
        advantages: torch.Tensor,
        entropy_state: torch.Tensor,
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
        policy_objective = self._masked_mean(surrogate, mask_active)
        policy_loss = -policy_objective

        value_error = values_new - returns
        value_loss = 0.5 * self._masked_mean(value_error**2, mask_active)
        entropy_mean = self._masked_mean(entropy_state, mask_active)

        approx_kl = self._masked_mean(log_prob_old - log_prob_new, mask_active)
        clip_fraction = self._masked_mean(
            (torch.abs(ratio - 1.0) > self._clip_eps).float(), mask_active
        )

        loss = (
            policy_loss
            + self._value_coef * value_loss
            - self._entropy_coef * entropy_mean
        )
        return {
            "loss": loss,
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "entropy": entropy_mean,
            "approx_kl": approx_kl,
            "clip_fraction": clip_fraction,
        }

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

    def _compute_terminal_rewards(
        self,
        rta_targets: torch.Tensor,
        action_materials: torch.Tensor,
        thicknesses_physical: torch.Tensor,
        finished_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        device: torch.device,
    ) -> Tuple[torch.Tensor, RolloutStats]:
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

        validity_rate = float(valid_mask.float().mean().item())
        finished_rate = float(finished_mask.float().mean().item())
        return rewards, RolloutStats(
            rewards=rewards.detach(),
            validity_rate=validity_rate,
            finished_rate=finished_rate,
            spectrum_l1_mean=spectrum_l1_mean,
        )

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

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as torch_functional
from numpy.typing import NDArray
from torch.utils.data import DataLoader

from multilayerai.model.abstract_inverse_designer import AbstractInverseDesigner
from multilayerai.model.transformer.decode_cache import PositionDecoder
from multilayerai.model.transformer.transformer_inverse_designer import (
    TransformerInverseDesigner,
)
from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
    AbstractInverseDesignerTrainingWrapper,
    EvaluationOutput,
    TrainingEpochOutput,
    TrainingStepOutput,
)
from multilayerai.tmm_vectorized.differentiable_tmm import validate_tmm_backend
from multilayerai.utils.tmm import (
    compute_l1_reward,
    compute_rta_norm,
    finite_spectrum_mask,
    preprocess_model_outputs_for_tmm,
)


@dataclass(frozen=True)
class SFTLossOutput:
    loss: torch.Tensor
    material_loss: torch.Tensor
    thickness_loss: torch.Tensor
    num_valid_tokens: int
    num_thickness_tokens: int
    material_accuracy: float


class SFTInverseDesignerTrainingWrapper(AbstractInverseDesignerTrainingWrapper):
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
        thickness_loss_weight: float = 1.0,
        max_grad_norm: Optional[float] = 1.0,
        min_eos_step: int = 3,
        invalid_penalty: float = 0.0,
        unfinished_penalty: float = 0.0,
        max_eval_batches: Optional[int] = None,
        tmm_backend: str = "vectorized",
    ) -> None:
        if t_min_um <= 0:
            raise ValueError("t_min_um must be > 0.")
        if t_max_um <= t_min_um:
            raise ValueError("t_max_um must be > t_min_um.")
        if thickness_loss_weight < 0:
            raise ValueError("thickness_loss_weight must be >= 0.")
        if max_steps <= 0:
            raise ValueError("max_steps must be > 0.")
        if min_eos_step < 0:
            raise ValueError("min_eos_step must be >= 0.")
        if max_eval_batches is not None and max_eval_batches <= 0:
            raise ValueError("max_eval_batches must be > 0 when provided.")
        validate_tmm_backend(tmm_backend)

        self._optimizer = optimizer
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
        self._thickness_loss_weight = float(thickness_loss_weight)
        self._max_grad_norm = max_grad_norm
        self._min_eos_step = int(min_eos_step)
        self._invalid_penalty = float(invalid_penalty)
        self._unfinished_penalty = float(unfinished_penalty)
        self._max_eval_batches = max_eval_batches
        self._tmm_backend = str(tmm_backend)

    def train_step(
        self,
        model: AbstractInverseDesigner,
        batch: Optional[Any],
        global_step: int,
        epoch_index: int,
    ) -> TrainingStepOutput:
        if batch is None:
            raise ValueError("batch must not be None.")

        model.train()
        device = self._resolve_model_device(model)
        materials, thicknesses, rta_targets = self._parse_batch(batch, device)

        self._optimizer.zero_grad(set_to_none=True)
        loss_output = self._compute_sft_loss(
            model=model,
            rta_targets=rta_targets,
            materials=materials,
            thicknesses=thicknesses,
        )
        loss_output.loss.backward()
        if self._max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=float(self._max_grad_norm)
            )
        self._optimizer.step()

        batch_size = int(materials.shape[0])
        metrics = {
            "loss_material": float(loss_output.material_loss.detach().item()),
            "loss_thickness": float(loss_output.thickness_loss.detach().item()),
            "num_valid_tokens": float(loss_output.num_valid_tokens),
            "num_thickness_tokens": float(loss_output.num_thickness_tokens),
            "material_accuracy": float(loss_output.material_accuracy),
        }
        return TrainingStepOutput(
            loss=float(loss_output.loss.detach().item()),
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
        weighted_metric_sums: Dict[str, float] = {}
        weighted_loss_sum = 0.0
        total_examples = 0
        num_steps = 0
        global_step = 0

        for batch in dataloader:
            step_output = self.train_step(
                model=model,
                batch=batch,
                global_step=global_step,
                epoch_index=epoch_index,
            )
            num_steps += 1
            global_step += 1

            total_examples += step_output.num_examples
            weighted_loss_sum += step_output.loss * step_output.num_examples
            for key, value in step_output.metrics.items():
                weighted_metric_sums[key] = weighted_metric_sums.get(key, 0.0) + (
                    float(value) * step_output.num_examples
                )

        mean_loss = weighted_loss_sum / max(total_examples, 1)
        metrics = {
            key: value / max(total_examples, 1)
            for key, value in weighted_metric_sums.items()
        }
        metrics["loss"] = mean_loss
        return TrainingEpochOutput(
            epoch_index=epoch_index,
            num_steps=num_steps,
            num_examples=total_examples,
            metrics=metrics,
        )

    def evaluate(
        self,
        model: AbstractInverseDesigner,
        dataloader: DataLoader,
        split: str = "validation",
    ) -> EvaluationOutput:
        model.eval()
        device = self._resolve_model_device(model)

        total_tokens = 0
        weighted_loss_sum = 0.0
        weighted_metric_sums: Dict[str, float] = {}

        with torch.no_grad():
            for batch_index, batch in enumerate(dataloader):
                if (
                    split.lower() != "test"
                    and self._max_eval_batches is not None
                    and batch_index >= self._max_eval_batches
                ):
                    break
                materials, thicknesses, rta_targets = self._parse_batch(batch, device)
                loss_output = self._compute_sft_loss(
                    model=model,
                    rta_targets=rta_targets,
                    materials=materials,
                    thicknesses=thicknesses,
                )
                num_tokens = loss_output.num_valid_tokens
                total_tokens += num_tokens
                weighted_loss_sum += (
                    float(loss_output.loss.detach().item()) * num_tokens
                )
                weighted_metric_sums["loss_material"] = (
                    weighted_metric_sums.get("loss_material", 0.0)
                    + float(loss_output.material_loss.detach().item()) * num_tokens
                )
                weighted_metric_sums["loss_thickness"] = (
                    weighted_metric_sums.get("loss_thickness", 0.0)
                    + float(loss_output.thickness_loss.detach().item()) * num_tokens
                )
                weighted_metric_sums["material_accuracy"] = (
                    weighted_metric_sums.get("material_accuracy", 0.0)
                    + float(loss_output.material_accuracy) * num_tokens
                )

        mean_loss = weighted_loss_sum / max(total_tokens, 1)
        metrics = {
            key: value / max(total_tokens, 1)
            for key, value in weighted_metric_sums.items()
        }

        validation_reward, reward_metrics = self._evaluate_with_tmm(
            model=model,
            dataloader=dataloader,
            device=device,
            full_split=(split.lower() == "test"),
        )
        metrics.update(reward_metrics)

        return EvaluationOutput(
            split=split,
            loss=mean_loss,
            validation_reward=validation_reward,
            metrics=metrics,
        )

    def state_dict(self) -> Mapping[str, Any]:
        return {
            "optimizer": self._optimizer.state_dict(),
            "thickness_loss_weight": float(self._thickness_loss_weight),
            "max_grad_norm": self._max_grad_norm,
            "t_min_um": float(self._t_min_um),
            "t_max_um": float(self._t_max_um),
            "padding_idx": int(self._padding_idx),
            "start_of_structure_idx": int(self._start_of_structure_idx),
            "end_of_structure_idx": int(self._end_of_structure_idx),
            "air_material_idx": int(self._air_material_idx),
            "max_steps": int(self._max_steps),
            "min_eos_step": int(self._min_eos_step),
            "invalid_penalty": float(self._invalid_penalty),
            "unfinished_penalty": float(self._unfinished_penalty),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._optimizer.load_state_dict(state["optimizer"])

    @staticmethod
    def _resolve_model_device(model: torch.nn.Module) -> torch.device:
        try:
            return next(model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def _parse_batch(
        self, batch: Any, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if isinstance(batch, (tuple, list)) and len(batch) == 4:
            materials, thicknesses, _num_layers, rta = batch
        elif isinstance(batch, Mapping):
            required_keys = {"materials", "thicknesses", "target_rta"}
            if not required_keys.issubset(set(batch.keys())):
                raise TypeError(
                    "Unsupported batch format. SFT requires FULL-mode batches with "
                    "materials, thicknesses, and target_rta."
                )
            materials = batch["materials"]
            thicknesses = batch["thicknesses"]
            rta = batch["target_rta"]
        else:
            raise TypeError(
                "Unsupported batch format. Expected (materials, thicknesses, num_layers, rta) tuple or mapping."
            )

        materials_tensor = torch.as_tensor(materials, dtype=torch.long, device=device)
        thicknesses_tensor = torch.as_tensor(
            thicknesses, dtype=torch.float32, device=device
        )
        rta_tensor = torch.as_tensor(rta, dtype=torch.float32, device=device)
        return materials_tensor, thicknesses_tensor, rta_tensor

    def _compute_sft_loss(
        self,
        model: AbstractInverseDesigner,
        rta_targets: torch.Tensor,
        materials: torch.Tensor,
        thicknesses: torch.Tensor,
    ) -> SFTLossOutput:
        current_materials = materials[:, :-1]
        current_thicknesses = thicknesses[:, :-1]
        target_materials = materials[:, 1:]
        target_thicknesses = thicknesses[:, 1:]
        (
            current_thicknesses,
            target_thicknesses,
        ) = self._sanitize_teacher_forcing_thicknesses(
            current_materials=current_materials,
            current_thicknesses=current_thicknesses,
            target_materials=target_materials,
            target_thicknesses=target_thicknesses,
        )

        batch_size, seq_len = current_materials.shape
        action_mask = self._build_action_mask(
            model, current_materials, dtype=torch.bool
        )
        self._validate_teacher_forcing_targets(
            target_materials, action_mask, model.thin_film_mask, model.substrate_mask
        )
        with torch.no_grad():
            self._fill_dual_role_thicknesses(
                model, rta_targets, current_materials, current_thicknesses, action_mask
            )
        step_output = model(
            rta_targets=rta_targets,
            current_materials=current_materials,
            current_thicknesses=current_thicknesses,
            action_mask=action_mask,
        )
        material_logits = step_output.material_logits

        masked_logits = material_logits.masked_fill(~action_mask, float("-inf"))
        material_nll = torch_functional.cross_entropy(
            masked_logits.reshape(-1, masked_logits.shape[-1]),
            target_materials.reshape(-1),
            reduction="none",
            ignore_index=self._padding_idx,
        ).reshape(batch_size, seq_len)

        valid_token_mask = target_materials != self._padding_idx
        num_valid_tokens = int(valid_token_mask.sum().item())
        denom = float(max(num_valid_tokens, 1))

        material_loss = material_nll[valid_token_mask].mean()
        with torch.no_grad():
            predicted = torch.argmax(masked_logits, dim=-1)
            correct = (predicted == target_materials) & valid_token_mask
            material_accuracy = float(correct.sum().item()) / denom

        thickness_mu = step_output.thickness_mu.gather(
            -1, target_materials.unsqueeze(-1)
        ).squeeze(-1)
        thickness_kappa = step_output.thickness_kappa.gather(
            -1, target_materials.unsqueeze(-1)
        ).squeeze(-1)

        thickness_mask = self._build_thickness_mask(target_materials)
        num_thickness_tokens = int(thickness_mask.sum().item())

        thickness_nll = self._beta_nll_physical(
            thickness=target_thicknesses,
            thickness_mu=thickness_mu,
            thickness_kappa=thickness_kappa,
            device=material_logits.device,
            dtype=material_logits.dtype,
        )
        thickness_nll_masked = torch.where(
            thickness_mask, thickness_nll, torch.zeros_like(thickness_nll)
        )
        thickness_loss = torch.sum(thickness_nll_masked) / denom

        loss = material_loss + self._thickness_loss_weight * thickness_loss

        return SFTLossOutput(
            loss=loss,
            material_loss=material_loss,
            thickness_loss=thickness_loss,
            num_valid_tokens=num_valid_tokens,
            num_thickness_tokens=num_thickness_tokens,
            material_accuracy=material_accuracy,
        )

    def _validate_teacher_forcing_targets(
        self,
        target_materials: torch.Tensor,
        action_mask: torch.Tensor,
        thin_film_mask: Optional[torch.Tensor],
        substrate_mask: Optional[torch.Tensor],
    ) -> None:
        allowed = action_mask.gather(-1, target_materials.unsqueeze(-1)).squeeze(-1)
        invalid = ~allowed & (target_materials != self._padding_idx)
        if not invalid.any():
            return

        row, step = invalid.nonzero()[0].tolist()
        tokens = target_materials[row].tolist()
        for position, token in enumerate(tokens[1:], start=1):
            if token in (self._end_of_structure_idx, self._padding_idx):
                break
            is_substrate = (
                position + 1 < len(tokens)
                and tokens[position + 1] == self._end_of_structure_idx
            )
            role_mask = substrate_mask if is_substrate else thin_film_mask
            if (role_mask is not None and not role_mask[token]) or (
                not is_substrate and token == self._air_material_idx
            ):
                role = "substrate" if is_substrate else "thin film"
                alias = self._indices_to_alias.get(token, token)
                raise ValueError(
                    f"SFT batch row {row}, action {position}: material {alias!r} "
                    f"is not allowed as a {role}."
                )
        raise ValueError(
            f"SFT batch row {row}, action {step}: token {tokens[step]} "
            "is outside the inverse model's allowed actions."
        )

    def _sanitize_teacher_forcing_thicknesses(
        self,
        current_materials: torch.Tensor,
        current_thicknesses: torch.Tensor,
        target_materials: torch.Tensor,
        target_thicknesses: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        boundary_thickness = torch.tensor(
            self._boundary_thickness_um,
            device=current_thicknesses.device,
            dtype=current_thicknesses.dtype,
        )
        current_is_special = (
            (current_materials == self._padding_idx)
            | (current_materials == self._start_of_structure_idx)
            | (current_materials == self._end_of_structure_idx)
        )
        target_is_special = (
            (target_materials == self._padding_idx)
            | (target_materials == self._start_of_structure_idx)
            | (target_materials == self._end_of_structure_idx)
        )
        # Semi-infinite media in the dataset carry a zero thickness placeholder.
        current_thicknesses = torch.where(
            current_is_special
            | (current_materials == self._air_material_idx)
            | (current_thicknesses <= 0)
            | ~current_thicknesses.isfinite(),
            boundary_thickness,
            current_thicknesses,
        )
        target_thicknesses = torch.where(
            target_is_special, boundary_thickness, target_thicknesses
        )
        target_thicknesses = torch.where(
            target_materials == self._air_material_idx,
            boundary_thickness,
            target_thicknesses,
        )
        next_tokens = torch.full_like(target_materials, self._padding_idx)
        next_tokens[:, :-1] = target_materials[:, 1:]
        target_thicknesses = torch.where(
            next_tokens == self._end_of_structure_idx,
            boundary_thickness,
            target_thicknesses,
        )
        return current_thicknesses, target_thicknesses

    def _fill_dual_role_thicknesses(
        self,
        model: AbstractInverseDesigner,
        rta_targets: torch.Tensor,
        current_materials: torch.Tensor,
        current_thicknesses: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> None:
        if model.thin_film_mask is None:
            non_film_tokens = current_materials.new_tensor(
                [
                    self._air_material_idx,
                    self._padding_idx,
                    self._start_of_structure_idx,
                    self._end_of_structure_idx,
                ]
            )
            dual_role_positions = ~torch.isin(current_materials, non_film_tokens)
        else:
            dual_role_positions = model.thin_film_mask[current_materials]
        if model.substrate_mask is not None:
            dual_role_positions &= model.substrate_mask[current_materials]

        # Match the decoder's float32 bounds before subtraction. A one-ULP
        # difference can grow as predictions feed into consecutive layers.
        minimum_um, maximum_um = current_thicknesses.new_tensor(
            [self._t_min_um, self._t_max_um], dtype=torch.float32
        )
        thickness_range_um = maximum_um - minimum_um
        positions = dual_role_positions.any(dim=0).nonzero().flatten().tolist()
        if not positions:
            return
        if (
            isinstance(model, TransformerInverseDesigner)
            and model.supports_position_decoding()
        ):
            self._fill_position_thicknesses(
                model,
                rta_targets,
                current_materials,
                current_thicknesses,
                dual_role_positions,
                positions,
                minimum_um,
                thickness_range_um,
            )
            return
        # A later prediction must see the thickness fed back for each earlier layer.
        for position in positions:
            rows = dual_role_positions[:, position].nonzero().flatten()
            prefix_output = model(
                rta_targets=rta_targets[rows],
                current_materials=current_materials[rows, :position],
                current_thicknesses=current_thicknesses[rows, :position],
                action_mask=action_mask[rows, :position],
            )
            material = current_materials[rows, position, None]
            normalized_mean = (
                prefix_output.thickness_mu[:, -1].gather(1, material).squeeze(1)
            )
            predicted_thickness_um = minimum_um + normalized_mean * thickness_range_um
            current_thicknesses[rows, position] = predicted_thickness_um.to(
                current_thicknesses.dtype
            )

    @staticmethod
    def _fill_position_thicknesses(
        model: TransformerInverseDesigner,
        targets: torch.Tensor,
        materials: torch.Tensor,
        thicknesses: torch.Tensor,
        dual_role: torch.Tensor,
        positions: Sequence[int],
        minimum: torch.Tensor,
        span: torch.Tensor,
    ) -> None:
        decoder = PositionDecoder(model, targets, positions[-1])
        # Only the cached path needs to advance through gaps between shared roles.
        steps = range(1, positions[-1] + 1) if model.kv_cache else positions
        for position in steps:
            hidden = decoder.hidden(materials[:, :position], thicknesses[:, :position])
            if position not in positions:
                continue
            predicted = model.thickness_output_head(hidden).view(
                -1, model.num_tokens, 2
            )
            means, _ = model._map_thickness_head_outputs(predicted)
            material = materials[:, position, None]
            thickness = minimum + means.gather(1, material).squeeze(1) * span
            thicknesses[:, position] = torch.where(
                dual_role[:, position],
                thickness.to(thicknesses.dtype),
                thicknesses[:, position],
            )

    def _build_thickness_mask(self, target_materials: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = target_materials.shape
        if seq_len == 0:
            return torch.zeros_like(target_materials, dtype=torch.bool)
        step_positions = (
            torch.arange(seq_len, device=target_materials.device)
            .unsqueeze(0)
            .expand(batch_size, seq_len)
        )
        next_tokens = torch.full_like(target_materials, self._padding_idx)
        next_tokens[:, :-1] = target_materials[:, 1:]

        mask = target_materials != self._padding_idx
        mask &= step_positions > 0
        mask &= target_materials != self._start_of_structure_idx
        mask &= target_materials != self._end_of_structure_idx
        return mask

    def _beta_nll_physical(
        self,
        thickness: torch.Tensor,
        thickness_mu: torch.Tensor,
        thickness_kappa: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        thickness_min = torch.tensor(self._t_min_um, device=device, dtype=dtype)
        thickness_max = torch.tensor(self._t_max_um, device=device, dtype=dtype)
        thickness_range = thickness_max - thickness_min
        normalized_thickness = (thickness.to(dtype) - thickness_min) / thickness_range
        eps = torch.tensor(1e-6, device=device, dtype=dtype)
        normalized_thickness = torch.clamp(normalized_thickness, min=eps, max=1.0 - eps)
        alpha = thickness_mu.to(dtype) * thickness_kappa.to(dtype)
        beta = (1.0 - thickness_mu.to(dtype)) * thickness_kappa.to(dtype)

        log_beta = torch.lgamma(alpha) + torch.lgamma(beta) - torch.lgamma(alpha + beta)
        log_prob_u = (
            (alpha - 1.0) * torch.log(normalized_thickness)
            + (beta - 1.0) * torch.log1p(-normalized_thickness)
            - log_beta
        )
        log_prob_physical = log_prob_u - torch.log(thickness_range)
        return -log_prob_physical

    def _evaluate_with_tmm(
        self,
        model: AbstractInverseDesigner,
        dataloader: DataLoader,
        device: torch.device,
        full_split: bool = False,
    ) -> Tuple[Optional[float], Dict[str, float]]:
        penalty_sum = 0.0
        finite_reward_sum = 0.0
        finite_count = 0
        num_examples = 0
        num_finished = 0
        num_valid = 0
        num_invalid_missing_air_start = 0
        num_invalid_unfinished = 0
        num_invalid_invalid_sequence = 0
        length_sum = 0.0
        length_min = float("inf")
        length_max = 0.0
        include_penalties_in_mean = (self._invalid_penalty != 0.0) or (
            self._unfinished_penalty != 0.0
        )

        with torch.no_grad():
            for batch_index, batch in enumerate(dataloader):
                if (
                    not full_split
                    and self._max_eval_batches is not None
                    and batch_index >= self._max_eval_batches
                ):
                    break
                _materials, _thicknesses, rta_targets = self._parse_batch(batch, device)
                batch_size = int(rta_targets.shape[0])
                num_examples += batch_size

                decode_output = self._decode(
                    model=model,
                    rta_targets=rta_targets,
                    greedy=True,
                    num_samples=1,
                )

                materials_decoded = decode_output.materials[:, 0, :]
                thicknesses_decoded = decode_output.thicknesses[:, 0, :]
                finished_mask = (materials_decoded == self._end_of_structure_idx).any(
                    dim=-1
                )
                valid_mask = decode_output.is_valid[:, 0, :].sum(dim=-1) > 0

                num_finished += int(finished_mask.sum().item())
                num_valid += int(valid_mask.sum().item())

                missing_air_start_mask = (
                    materials_decoded[:, 0] != self._air_material_idx
                )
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

                lengths = (materials_decoded != self._padding_idx).sum(dim=-1)
                length_sum += float(lengths.sum().item())
                length_min = min(length_min, float(lengths.min().item()))
                length_max = max(length_max, float(lengths.max().item()))

                ready_mask = finished_mask & valid_mask
                if include_penalties_in_mean:
                    # Unfinished and invalid can overlap; each design receives
                    # the more severe of its applicable fallback penalties.
                    fallback = torch.minimum(
                        (~valid_mask) * self._invalid_penalty,
                        unfinished_mask * self._unfinished_penalty,
                    )
                    penalty_sum += fallback.sum().item()

                if not ready_mask.any():
                    continue

                indices = torch.where(ready_mask)[0]
                materials_ready = materials_decoded[indices]
                thicknesses_ready = thicknesses_decoded[indices]
                rta_ready = rta_targets[indices]

                materials_np = materials_ready.detach().cpu().numpy().astype(np.int64)
                thicknesses_np = (
                    thicknesses_ready.detach().cpu().numpy().astype(np.float64)
                )
                rta_np = rta_ready.detach().cpu().numpy().astype(np.float64)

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
                is_finite = finite_spectrum_mask(sim_rta)
                num_nonfinite = int(np.count_nonzero(~is_finite))
                num_valid -= num_nonfinite
                penalty_sum += num_nonfinite * min(0.0, self._invalid_penalty)
                if np.any(is_finite):
                    batch_rewards = compute_l1_reward(
                        rta_np[is_finite], sim_rta[is_finite]
                    )
                    finite_reward_sum += float(np.sum(batch_rewards, dtype=np.float64))
                    finite_count += len(batch_rewards)

        reward_count = num_examples if include_penalties_in_mean else finite_count
        reward_mean = (
            (finite_reward_sum + penalty_sum) / reward_count if reward_count else None
        )
        denom = max(num_examples, 1)
        invalid_count = (
            num_invalid_missing_air_start
            + num_invalid_unfinished
            + num_invalid_invalid_sequence
        )
        decode_metrics = {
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
        metrics = {
            "validity_rate": float(num_valid) / max(num_examples, 1),
            "finished_rate": float(num_finished) / max(num_examples, 1),
            **decode_metrics,
        }
        if finite_count:
            metrics["spectrum_l1_mean"] = -finite_reward_sum / finite_count
        return reward_mean, metrics

    def _prepend_start_token_if_missing(
        self, materials: NDArray[np.int64], thicknesses: NDArray[np.float64]
    ) -> Tuple[NDArray[np.int64], NDArray[np.float64]]:
        if materials.shape != thicknesses.shape:
            raise ValueError("materials and thicknesses must have matching shapes.")
        if materials.ndim != 2:
            raise ValueError("materials and thicknesses must be 2D arrays.")

        if np.all(materials[:, 0] == self._start_of_structure_idx):
            return materials, thicknesses

        start_tokens = np.full(
            (materials.shape[0], 1), self._start_of_structure_idx, dtype=np.int64
        )
        thickness_prefix = np.zeros((thicknesses.shape[0], 1), dtype=np.float64)
        return (
            np.concatenate([start_tokens, materials], axis=1),
            np.concatenate([thickness_prefix, thicknesses], axis=1),
        )

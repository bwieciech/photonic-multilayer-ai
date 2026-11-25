import json
import logging
import math
import os
import tempfile
from dataclasses import asdict
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch
from torch.utils.data import DataLoader

from multilayerai.scripts.train_transformer_inverse_designer import (
    CHECKPOINT_FILENAME,
    VALIDATION_REWARD_SEMANTICS,
    get_rng_state,
    seed_random_generators,
)
from multilayerai.training.per_target.candidates import evaluate_decoded_candidates
from multilayerai.training.per_target.configuration import (
    PerTargetFineTuningConfiguration,
)
from multilayerai.training.per_target.policy_diagnostics import (
    compute_policy_diagnostics,
)
from multilayerai.training.per_target.runtime import (
    FineTuningRuntime,
    load_fine_tuning_runtime,
)
from multilayerai.training.per_target.stopping import CollapseGuard

MATERIAL_TEMPERATURE_CYCLE: Tuple[float, ...] = (0.7, 1.0, 1.3)


def material_temperature_for_iteration(iteration: int) -> float:
    if iteration < 0:
        raise ValueError("iteration must be >= 0.")
    return MATERIAL_TEMPERATURE_CYCLE[iteration % len(MATERIAL_TEMPERATURE_CYCLE)]


def run_per_target_fine_tuning(
    configuration: PerTargetFineTuningConfiguration,
    logger: logging.Logger,
) -> Tuple[str, ...]:
    output_paths = []
    for target_index in configuration.target_indices:
        seed_random_generators(configuration.seed)
        output_paths.append(
            _run_single_target(
                configuration=configuration,
                target_index=target_index,
                logger=logger,
            )
        )
    return tuple(output_paths)


def _run_single_target(
    configuration: PerTargetFineTuningConfiguration,
    target_index: int,
    logger: logging.Logger,
) -> str:
    target_name = f"target_{target_index}"
    if configuration.target_split != "train":
        target_name = f"{configuration.target_split}_{target_name}"
    runtime = load_fine_tuning_runtime(
        configuration=configuration,
        target_index=target_index,
    )
    dataloader = DataLoader(
        runtime.target_dataset,
        batch_size=len(runtime.target_dataset),
        shuffle=False,
        num_workers=0,
    )
    batch = next(iter(dataloader))
    collapse_guard = CollapseGuard()
    trajectory: List[Dict[str, Any]] = []
    status = "max_iterations"
    output_path = os.path.join(
        configuration.output_dir, f"{target_name}__{configuration.method}.json"
    )
    resolved_configuration = _build_resolved_configuration(
        configuration=configuration,
        target_name=target_name,
        runtime=runtime,
    )

    for iteration in range(configuration.max_iterations):
        material_temperature = material_temperature_for_iteration(iteration)
        runtime.model.set_material_temperature(material_temperature)
        training_output = runtime.wrapper.train_step(
            model=runtime.model,
            batch=batch,
            global_step=iteration,
            epoch_index=iteration,
        )
        decode_output = runtime.model.get_last_decode_output()
        candidate_evaluation = evaluate_decoded_candidates(
            decode_output=decode_output,
            target_rta=runtime.target_rta,
            target_dataset=runtime.target_dataset,
            training_configuration=runtime.training_configuration,
            refractive_indices_by_alias=runtime.refractive_indices_by_alias,
            device=configuration.device,
        )
        policy_diagnostics = compute_policy_diagnostics(
            model=runtime.model,
            reference_model=runtime.reference_model,
            decode_output=decode_output,
            target_rta=torch.as_tensor(runtime.target_rta, dtype=torch.float32),
            target_dataset=runtime.target_dataset,
            t_min_um=runtime.training_configuration.t_min_um,
            t_max_um=runtime.training_configuration.t_max_um,
        )
        collapsed = collapse_guard.update(
            candidate_evaluation.unique_structure_fraction
        )
        iteration_metrics = {
            "iteration": iteration,
            "material_temperature": material_temperature,
            "configured_reward_mean": candidate_evaluation.configured_reward_mean,
            "configured_reward_max": candidate_evaluation.configured_reward_max,
            "unshaped_l1_best": candidate_evaluation.unshaped_l1_best,
            "policy_entropy": policy_diagnostics.policy_entropy,
            "reference_kl": policy_diagnostics.reference_kl,
            "unique_structure_fraction": (
                candidate_evaluation.unique_structure_fraction
            ),
            "number_of_valid_structures": (
                candidate_evaluation.number_of_valid_structures
            ),
            "sample_count": candidate_evaluation.sample_count,
            "loss": _finite_float_or_none(training_output.loss),
            "wrapper_metrics": _sanitize_metrics(training_output.metrics),
        }
        trajectory.append(iteration_metrics)
        logger.info(
            "Target=%s method=%s iteration=%d metrics=%s",
            target_name,
            configuration.method,
            iteration,
            iteration_metrics,
        )
        if collapsed:
            status = "collapsed"
        _write_output(
            output_path=output_path,
            target_name=target_name,
            method=configuration.method,
            status="running",
            trajectory=trajectory,
            resolved_configuration=resolved_configuration,
        )
        if collapsed:
            break

    if configuration.save_checkpoint:
        _save_fine_tuned_checkpoint(
            output_dir=configuration.output_dir,
            target_name=target_name,
            method=configuration.method,
            runtime=runtime,
            status=status,
            iterations_completed=len(trajectory),
            resolved_configuration=resolved_configuration,
        )
    _write_output(
        output_path=output_path,
        target_name=target_name,
        method=configuration.method,
        status=status,
        trajectory=trajectory,
        resolved_configuration=resolved_configuration,
    )
    return output_path


def _build_resolved_configuration(
    configuration: PerTargetFineTuningConfiguration,
    target_name: str,
    runtime: FineTuningRuntime,
) -> Dict[str, Any]:
    return {
        **asdict(configuration),
        "target_name": target_name,
        "source_checkpoint_path": runtime.source_checkpoint_path,
        "effective_training_configuration": asdict(runtime.training_configuration),
        "material_temperature_cycle": list(MATERIAL_TEMPERATURE_CYCLE),
        "thickness_sampling": (
            "The inherited bounded Beta distribution is sampled without "
            "temperature scaling."
        ),
        "reference_material_temperature": 1.0,
        "normalization_source": "source checkpoint model_state_dict",
        "kl_beta_mapping": {
            "dpo": "dpo_beta",
            "grpo": "grpo_beta",
            "ppo": (
                "not applied; PPO retains ppo_target_kl and its clipped "
                "old-policy surrogate"
            ),
        },
    }


def _sanitize_metrics(metrics: Mapping[str, float]) -> Dict[str, Optional[float]]:
    return {str(key): _finite_float_or_none(value) for key, value in metrics.items()}


def _finite_float_or_none(value: float) -> Optional[float]:
    numeric_value = float(value)
    if not math.isfinite(numeric_value):
        return None
    return numeric_value


def _write_output(
    output_path: str,
    target_name: str,
    method: str,
    status: str,
    trajectory: List[Dict[str, Any]],
    resolved_configuration: Dict[str, Any],
) -> None:
    payload = {
        "target_name": target_name,
        "method": method,
        "status": status,
        "iterations_completed": len(trajectory),
        "trajectory": trajectory,
        "resolved_configuration": resolved_configuration,
    }
    output_directory = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(output_directory, exist_ok=True)
    file_descriptor, temporary_path = tempfile.mkstemp(
        prefix=".finetune-", suffix=".json", dir=output_directory
    )
    try:
        with os.fdopen(file_descriptor, "w") as file:
            json.dump(payload, file, indent=2, allow_nan=False)
        os.replace(temporary_path, output_path)
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)


def _save_fine_tuned_checkpoint(
    output_dir: str,
    target_name: str,
    method: str,
    runtime: FineTuningRuntime,
    status: str,
    iterations_completed: int,
    resolved_configuration: Dict[str, Any],
) -> str:
    checkpoint_directory = os.path.join(output_dir, f"{target_name}__{method}")
    os.makedirs(checkpoint_directory, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_directory, CHECKPOINT_FILENAME)
    wrapper_state = runtime.wrapper.state_dict()
    optimizer_state = None
    if isinstance(wrapper_state, Mapping) and "optimizer" in wrapper_state:
        optimizer_state = wrapper_state["optimizer"]
    checkpoint_payload = {
        "model_state_dict": runtime.model.state_dict(),
        "reference_model_state_dict": runtime.reference_model.state_dict(),
        "wrapper_state_dict": wrapper_state,
        "optimizer_state_dict": optimizer_state,
        "configuration": asdict(runtime.training_configuration),
        "epoch": max(0, iterations_completed - 1),
        "global_step": iterations_completed,
        "steps_per_epoch": 1,
        "shuffle_seed_version": 1,
        "rng_state": get_rng_state(),
        "best_validation_reward": None,
        "validation_reward_semantics": VALIDATION_REWARD_SEMANTICS,
        "dataset_metadata": runtime.dataset_metadata,
        "source_checkpoint_path": runtime.source_checkpoint_path,
        "resolved_configuration": resolved_configuration,
        "status": status,
        "iterations_completed": iterations_completed,
    }
    file_descriptor, temporary_path = tempfile.mkstemp(
        prefix=".checkpoint-", suffix=".pth", dir=checkpoint_directory
    )
    os.close(file_descriptor)
    try:
        torch.save(checkpoint_payload, temporary_path)
        with open(temporary_path, "rb") as checkpoint_file:
            os.fsync(checkpoint_file.fileno())
        os.replace(temporary_path, checkpoint_path)
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)
    return checkpoint_path

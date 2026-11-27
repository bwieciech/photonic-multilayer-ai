import copy
import json
import logging
import math
import os
import random
import shutil
import uuid
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Dict, Mapping, Optional, Tuple, Callable

import numpy as np
import torch
import tqdm
from torch.utils.data import DataLoader

from multilayerai.configuration.transformer_inverse_designer_training_configuration import (
    TransformerInverseDesignerTrainingConfiguration,
)
from multilayerai.dataset import DatasetType, RTADataset, RTADatasetMode
from multilayerai.evaluation.spectrum_overlap import inherited_datasets
from multilayerai.evaluation.inverse_test import evaluate_selected_checkpoint
from multilayerai.model.transformer.transformer_inverse_designer import (
    TransformerInverseDesigner,
)
from multilayerai.training.per_target.metadata import (
    build_dataset_metadata,
    load_checkpoint_dataset_metadata,
    validate_dataset_metadata,
)
from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
    AbstractInverseDesignerTrainingWrapper,
    EvaluationOutput,
    TrainingEpochOutput,
    TrainingStepOutput,
)
from multilayerai.training.wrappers.ppo_inverse_designer_training_wrapper import (
    PPOInverseDesignerTrainingWrapper,
)
from multilayerai.training.wrappers.grpo_inverse_designer_training_wrapper import (
    GRPOInverseDesignerTrainingWrapper,
)
from multilayerai.training.wrappers.dpo_inverse_designer_training_wrapper import (
    DPOInverseDesignerTrainingWrapper,
)
from multilayerai.training.wrappers.sft_inverse_designer_training_wrapper import (
    SFTInverseDesignerTrainingWrapper,
)
from multilayerai.utils.atomic import atomic_output_path
from multilayerai.utils.checkpoint_loading import (
    load_checkpoint_file,
    normalize_state_dict_keys as _normalize_state_dict_keys,
)
from multilayerai.utils.logging import create_logger
from multilayerai.utils.refractiveindex_info import RefractiveIndexInfoCsvParser

CHECKPOINT_FILENAME = "checkpoint.pth"
BEST_CHECKPOINT_FILENAME = "best_checkpoint.pth"
METRICS_FILENAME = "metrics.json"
VALIDATION_REWARD_SEMANTICS = "configured_reward_with_fallbacks_per_example_v2"


def assert_required_config_fields_present(
    config: TransformerInverseDesignerTrainingConfiguration,
) -> None:
    required = {
        "dataset_path": config.dataset_path,
        "refractive_indices_dir": config.refractive_indices_dir,
        "output_path": config.output_path,
    }
    missing = [
        key
        for key, value in required.items()
        if value is None or (isinstance(value, str) and len(value) == 0)
    ]
    if missing:
        raise ValueError(f"Missing required config fields: {', '.join(missing)}")


def load_configuration(
    config_path: str,
) -> TransformerInverseDesignerTrainingConfiguration:
    with open(config_path, "r") as file:
        config = TransformerInverseDesignerTrainingConfiguration.from_dict(
            json.load(file)
        )
    config.validate()
    return config


def load_checkpoint(checkpoint_dir: str, device: torch.device) -> Mapping[str, Any]:
    checkpoint_path = os.path.join(checkpoint_dir, CHECKPOINT_FILENAME)
    if not os.path.isfile(checkpoint_path):
        raise ValueError(f"Missing {CHECKPOINT_FILENAME} in {checkpoint_dir}")
    return load_checkpoint_file(checkpoint_path, map_location=device)


def _float_isclose(a: float, b: float) -> bool:
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-12)


def extract_checkpoint_configuration_or_raise(
    checkpoint: Mapping[str, Any],
) -> Mapping[str, Any]:
    configuration = checkpoint.get("configuration")
    if not isinstance(configuration, Mapping):
        raise ValueError(
            "Invalid checkpoint format: configuration is missing or not a mapping."
        )
    return configuration


def is_non_empty_string(value: Optional[str]) -> bool:
    return value is not None and len(value) > 0


def write_json(path: str, payload: Any) -> None:
    with atomic_output_path(path) as temporary, open(temporary, "w") as file:
        json.dump(payload, file, indent=2)


def append_metrics(metrics_path: str, entry: Dict[str, Any]) -> None:
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as file:
            payload = json.load(file)
    else:
        payload = {"entries": []}
    payload["entries"].append(entry)
    write_json(metrics_path, payload)


def seed_random_generators(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))


def get_rng_state() -> Dict[str, Any]:
    bit_generator, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    state: Dict[str, Any] = {
        "python": random.getstate(),
        # Plain integers keep checkpoints loadable with torch.load(weights_only=True).
        "numpy": (
            str(bit_generator),
            keys.tolist(),
            int(position),
            int(has_gauss),
            float(cached_gaussian),
        ),
        "torch_cpu": torch.random.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: Mapping[str, Any]) -> None:
    missing_keys = [key for key in ("python", "numpy", "torch_cpu") if key not in state]
    if len(missing_keys) > 0:
        raise ValueError(f"rng_state is missing required keys: {missing_keys}")

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])

    torch_cpu_state = state["torch_cpu"]
    if isinstance(torch_cpu_state, torch.Tensor):
        torch_cpu_state = torch_cpu_state.detach().cpu()
    if not isinstance(torch_cpu_state, torch.Tensor):
        raise ValueError("rng_state['torch_cpu'] must be a torch.Tensor.")
    if torch_cpu_state.dtype != torch.uint8:
        raise ValueError("rng_state['torch_cpu'] must be a torch.uint8 tensor.")
    torch.random.set_rng_state(torch_cpu_state)

    if torch.cuda.is_available() and "torch_cuda" in state:
        torch_cuda_state = state["torch_cuda"]
        if not isinstance(torch_cuda_state, (list, tuple)):
            raise ValueError("rng_state['torch_cuda'] must be a list or tuple.")
        device_count = int(torch.cuda.device_count())
        if len(torch_cuda_state) != device_count:
            raise ValueError(
                "rng_state['torch_cuda'] length mismatch: "
                f"checkpoint={len(torch_cuda_state)}, current_device_count={device_count}."
            )
        torch_cuda_state = [
            value.detach().cpu() if isinstance(value, torch.Tensor) else value
            for value in torch_cuda_state
        ]
        if any(not isinstance(value, torch.Tensor) for value in torch_cuda_state):
            raise ValueError("rng_state['torch_cuda'] must contain only torch.Tensors.")
        if any(value.dtype != torch.uint8 for value in torch_cuda_state):
            raise ValueError("rng_state['torch_cuda'] tensors must be torch.uint8.")
        torch.cuda.set_rng_state_all(torch_cuda_state)


def resolve_num_workers(cache_data: bool, configured_workers: int) -> int:
    if configured_workers > 0:
        return configured_workers
    if cache_data:
        return 0
    return 0


def build_dataloaders(
    train_dataset: RTADataset,
    validation_dataset: RTADataset,
    config: TransformerInverseDesignerTrainingConfiguration,
    epoch_index: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader]:
    num_workers = resolve_num_workers(
        cache_data=config.cache_data, configured_workers=config.num_workers
    )
    generator = None
    if epoch_index is not None:
        generator = torch.Generator()
        generator.manual_seed(int(config.seed) + int(epoch_index))
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.train_batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=config.eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, validation_loader


def build_wrapper(
    config: TransformerInverseDesignerTrainingConfiguration,
    model: TransformerInverseDesigner,
    train_dataset: RTADataset,
    refractive_indices_by_alias: Dict[str, Callable[[float], complex]],
    reference_model: Optional[TransformerInverseDesigner] = None,
) -> AbstractInverseDesignerTrainingWrapper:
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    if config.training_method == "sft":
        return SFTInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            indices_to_alias=train_dataset.indices_to_materials,
            refractive_indices_by_alias=refractive_indices_by_alias,
            wavelengths_um=train_dataset.wavelengths_um,
            t_min_um=config.t_min_um,
            t_max_um=config.t_max_um,
            padding_idx=train_dataset.padding_idx,
            start_of_structure_idx=train_dataset.start_of_structure_idx,
            end_of_structure_idx=train_dataset.end_of_structure_idx,
            air_material_idx=train_dataset.materials_to_indices["Air"],
            max_steps=config.max_seq_len,
            thickness_loss_weight=config.sft_thickness_loss_weight,
            max_grad_norm=config.max_grad_norm,
            invalid_penalty=config.invalid_penalty,
            unfinished_penalty=config.unfinished_penalty,
            max_eval_batches=config.max_eval_batches,
            tmm_backend=config.tmm_backend,
        )
    if config.training_method == "ppo":
        return PPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            indices_to_alias=train_dataset.indices_to_materials,
            refractive_indices_by_alias=refractive_indices_by_alias,
            wavelengths_um=train_dataset.wavelengths_um,
            t_min_um=config.t_min_um,
            t_max_um=config.t_max_um,
            padding_idx=train_dataset.padding_idx,
            start_of_structure_idx=train_dataset.start_of_structure_idx,
            end_of_structure_idx=train_dataset.end_of_structure_idx,
            air_material_idx=train_dataset.materials_to_indices["Air"],
            max_steps=config.max_seq_len,
            clip_eps=config.ppo_clip_eps,
            gamma=config.ppo_gamma,
            gae_lambda=config.ppo_lambda,
            epochs_per_iter=config.ppo_epochs_per_iter,
            entropy_coef=config.ppo_entropy_coef,
            value_coef=config.ppo_value_coef,
            target_kl=config.ppo_target_kl,
            max_grad_norm=config.max_grad_norm,
            invalid_penalty=config.invalid_penalty,
            unfinished_penalty=config.unfinished_penalty,
            reward_mode=config.reward_mode,
            reward_l1_weight=config.reward_l1_weight,
            reward_shape_weight=config.reward_shape_weight,
            reward_band_weight=config.reward_band_weight,
            max_eval_batches=config.max_eval_batches,
            tmm_backend=config.tmm_backend,
        )
    if config.training_method == "grpo":
        if reference_model is None:
            reference_model = copy.deepcopy(model).eval()
        return GRPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=reference_model,
            indices_to_alias=train_dataset.indices_to_materials,
            refractive_indices_by_alias=refractive_indices_by_alias,
            wavelengths_um=train_dataset.wavelengths_um,
            t_min_um=config.t_min_um,
            t_max_um=config.t_max_um,
            padding_idx=train_dataset.padding_idx,
            start_of_structure_idx=train_dataset.start_of_structure_idx,
            end_of_structure_idx=train_dataset.end_of_structure_idx,
            air_material_idx=train_dataset.materials_to_indices["Air"],
            max_steps=config.max_seq_len,
            group_size=config.grpo_group_size,
            beta=config.grpo_beta,
            clip_eps=config.ppo_clip_eps,
            epochs_per_iter=config.grpo_epochs_per_iter,
            entropy_coef=config.ppo_entropy_coef,
            max_grad_norm=config.max_grad_norm,
            invalid_penalty=config.invalid_penalty,
            unfinished_penalty=config.unfinished_penalty,
            reward_mode=config.reward_mode,
            reward_l1_weight=config.reward_l1_weight,
            reward_shape_weight=config.reward_shape_weight,
            reward_band_weight=config.reward_band_weight,
            max_eval_batches=config.max_eval_batches,
            tmm_backend=config.tmm_backend,
        )
    if config.training_method == "dpo":
        if reference_model is None:
            reference_model = copy.deepcopy(model).eval()
        return DPOInverseDesignerTrainingWrapper(
            optimizer=optimizer,
            reference_model=reference_model,
            indices_to_alias=train_dataset.indices_to_materials,
            refractive_indices_by_alias=refractive_indices_by_alias,
            wavelengths_um=train_dataset.wavelengths_um,
            t_min_um=config.t_min_um,
            t_max_um=config.t_max_um,
            padding_idx=train_dataset.padding_idx,
            start_of_structure_idx=train_dataset.start_of_structure_idx,
            end_of_structure_idx=train_dataset.end_of_structure_idx,
            air_material_idx=train_dataset.materials_to_indices["Air"],
            max_steps=config.max_seq_len,
            beta=config.dpo_beta,
            num_candidates=config.dpo_num_candidates,
            epochs_per_iter=config.dpo_epochs_per_iter,
            max_grad_norm=config.max_grad_norm,
            invalid_penalty=config.invalid_penalty,
            unfinished_penalty=config.unfinished_penalty,
            reward_mode=config.reward_mode,
            reward_l1_weight=config.reward_l1_weight,
            reward_shape_weight=config.reward_shape_weight,
            reward_band_weight=config.reward_band_weight,
            max_eval_batches=config.max_eval_batches,
            tmm_backend=config.tmm_backend,
        )
    raise NotImplementedError(
        f"Training method {config.training_method} is not implemented yet."
    )


def should_save_checkpoint(global_step: int, checkpoint_interval_steps: int) -> bool:
    if checkpoint_interval_steps <= 0:
        return False
    return global_step > 0 and (global_step % checkpoint_interval_steps == 0)


def save_checkpoint(
    output_dir: str,
    model: torch.nn.Module,
    wrapper: AbstractInverseDesignerTrainingWrapper,
    configuration: TransformerInverseDesignerTrainingConfiguration,
    epoch_index: int,
    global_step: int,
    steps_per_epoch: int,
    best_validation_reward: Optional[float],
    filename: str,
    dataset_metadata: Optional[Dict[str, Any]] = None,
    batches_completed_in_epoch: Optional[int] = None,
    epoch_totals: Optional["_EpochTotals"] = None,
) -> str:
    checkpoint_path = os.path.join(output_dir, filename)
    optimizer_state_dict = None
    wrapper_state = wrapper.state_dict()
    if isinstance(wrapper_state, Mapping) and "optimizer" in wrapper_state:
        optimizer_state_dict = wrapper_state["optimizer"]
    with atomic_output_path(checkpoint_path) as temporary:
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "wrapper_state_dict": wrapper_state,
                "optimizer_state_dict": optimizer_state_dict,
                "configuration": asdict(configuration),
                **(
                    {"dataset_metadata": dataset_metadata}
                    if dataset_metadata is not None
                    else {}
                ),
                "epoch": int(epoch_index),
                "global_step": int(global_step),
                "steps_per_epoch": int(steps_per_epoch),
                **(
                    {"batches_completed_in_epoch": batches_completed_in_epoch}
                    if batches_completed_in_epoch is not None
                    else {}
                ),
                **(
                    {"epoch_totals": asdict(epoch_totals)}
                    if epoch_totals is not None
                    else {}
                ),
                "shuffle_seed_version": 1,
                "rng_state": get_rng_state(),
                "best_validation_reward": best_validation_reward,
                "validation_reward_semantics": VALIDATION_REWARD_SEMANTICS,
            },
            temporary,
        )
    return checkpoint_path


def copy_resumed_best_checkpoint(
    resume_checkpoint_dir: str,
    run_dir: str,
    best_validation_reward: float,
    last_validated_epoch: int,
    logger: logging.Logger,
) -> None:
    # The resumed run keeps the source run's best reward, so its best checkpoint
    # must start as the source's best model rather than its own first epoch.
    source_path = os.path.join(resume_checkpoint_dir, BEST_CHECKPOINT_FILENAME)
    if not os.path.isfile(source_path):
        logger.warning(
            "%s has no %s; this run writes one only after beating the restored "
            "best validation reward %s.",
            resume_checkpoint_dir,
            BEST_CHECKPOINT_FILENAME,
            best_validation_reward,
        )
        return
    destination = os.path.join(run_dir, BEST_CHECKPOINT_FILENAME)
    with open(source_path, "rb") as source:
        best = load_checkpoint_file(source, map_location="cpu")
        epoch = best.get("epoch")
        if (
            type(epoch) is not int
            or not 0 <= epoch <= last_validated_epoch
            or best.get("best_validation_reward") != best_validation_reward
        ):
            logger.warning(
                "Skipping %s because it does not match the committed validation selection.",
                source_path,
            )
            return
        del best
        source.seek(0)
        with (
            atomic_output_path(destination) as temporary,
            open(temporary, "wb") as output,
        ):
            shutil.copyfileobj(source, output)


def resolve_resumed_best_validation_reward(
    checkpoint: Mapping[str, Any],
    configuration: TransformerInverseDesignerTrainingConfiguration,
) -> Optional[float]:
    best_validation_reward = checkpoint.get("best_validation_reward")
    if best_validation_reward is None:
        return None
    semantics = checkpoint.get("validation_reward_semantics")
    legacy_shaped_dpo_metric = (
        configuration.training_method == "dpo"
        and configuration.reward_mode != "l1"
        and semantics
        not in ("configured_reward_with_fallbacks_v1", VALIDATION_REWARD_SEMANTICS)
    )
    # Earlier penalized SFT checkpoints averaged per-batch means. The batch
    # sizes behind an inherited best score cannot be reconstructed reliably.
    legacy_sft_batch_mean = (
        configuration.training_method == "sft"
        and (
            configuration.invalid_penalty != 0 or configuration.unfinished_penalty != 0
        )
        and semantics != VALIDATION_REWARD_SEMANTICS
    )
    if legacy_shaped_dpo_metric or legacy_sft_batch_mean:
        return None
    reward = float(best_validation_reward)
    return reward if math.isfinite(reward) else None


def apply_resume_overrides(
    checkpoint_config: TransformerInverseDesignerTrainingConfiguration,
    runtime_config: TransformerInverseDesignerTrainingConfiguration,
) -> Tuple[TransformerInverseDesignerTrainingConfiguration, Dict[str, Any]]:
    output_path = runtime_config.output_path
    if output_path is None or len(output_path) == 0:
        output_path = checkpoint_config.output_path

    overrides = {
        "num_epochs": int(runtime_config.num_epochs),
        "evaluate_test_on_finish": runtime_config.evaluate_test_on_finish,
        "checkpoint_interval_epochs": float(runtime_config.checkpoint_interval_epochs),
        "resume_checkpoint_dir": runtime_config.resume_checkpoint_dir,
        "load_checkpoint_dir": None,
        "train_batch_size": int(runtime_config.train_batch_size),
        "eval_batch_size": int(runtime_config.eval_batch_size),
        "num_workers": int(runtime_config.num_workers),
        "cache_data": bool(runtime_config.cache_data),
        "output_path": output_path,
    }
    effective_config = replace(
        checkpoint_config,
        num_epochs=overrides["num_epochs"],
        evaluate_test_on_finish=overrides["evaluate_test_on_finish"],
        checkpoint_interval_epochs=overrides["checkpoint_interval_epochs"],
        resume_checkpoint_dir=overrides["resume_checkpoint_dir"],
        load_checkpoint_dir=overrides["load_checkpoint_dir"],
        train_batch_size=overrides["train_batch_size"],
        eval_batch_size=overrides["eval_batch_size"],
        num_workers=overrides["num_workers"],
        cache_data=overrides["cache_data"],
        output_path=overrides["output_path"],
    )
    return effective_config, dict(overrides)


def assert_shared_parameters_match_for_load(
    checkpoint: Mapping[str, Any],
    checkpoint_config: TransformerInverseDesignerTrainingConfiguration,
    runtime_config: TransformerInverseDesignerTrainingConfiguration,
) -> None:
    for field_name in ("t_min_um", "t_max_um", "max_seq_len"):
        checkpoint_config_value = float(getattr(checkpoint_config, field_name))
        runtime_value = float(getattr(runtime_config, field_name))
        if not _float_isclose(checkpoint_config_value, runtime_value):
            raise ValueError(
                f"Shared parameter mismatch for {field_name}: "
                f"checkpoint_config={checkpoint_config_value}, current={runtime_value}."
            )

    model_state_dict = checkpoint.get("model_state_dict")
    if isinstance(model_state_dict, Mapping):
        normalized_model_state_dict = _normalize_state_dict_keys(model_state_dict)
        for field_name in ("t_min_um", "t_max_um"):
            if field_name in normalized_model_state_dict:
                state_dict_value = float(
                    torch.as_tensor(
                        normalized_model_state_dict[field_name], dtype=torch.float32
                    )
                    .detach()
                    .cpu()
                    .item()
                )
                runtime_value = float(
                    torch.as_tensor(
                        getattr(runtime_config, field_name), dtype=torch.float32
                    )
                    .detach()
                    .cpu()
                    .item()
                )
                if not _float_isclose(state_dict_value, runtime_value):
                    raise ValueError(
                        f"Shared parameter mismatch for {field_name}: "
                        f"checkpoint_state_dict={state_dict_value}, "
                        f"current={runtime_value}."
                    )


def apply_load_checkpoint_overrides(
    checkpoint: Mapping[str, Any],
    checkpoint_config: TransformerInverseDesignerTrainingConfiguration,
    runtime_config: TransformerInverseDesignerTrainingConfiguration,
) -> Tuple[TransformerInverseDesignerTrainingConfiguration, Dict[str, Any]]:
    assert_shared_parameters_match_for_load(
        checkpoint=checkpoint,
        checkpoint_config=checkpoint_config,
        runtime_config=runtime_config,
    )
    overrides = {
        "seed": int(runtime_config.seed),
        "cache_data": bool(runtime_config.cache_data),
        "train_batch_size": int(runtime_config.train_batch_size),
        "eval_batch_size": int(runtime_config.eval_batch_size),
        "num_epochs": int(runtime_config.num_epochs),
        "num_workers": int(runtime_config.num_workers),
        "training_method": runtime_config.training_method,
        "learning_rate": float(runtime_config.learning_rate),
        "weight_decay": float(runtime_config.weight_decay),
        "max_grad_norm": float(runtime_config.max_grad_norm),
        "invalid_penalty": float(runtime_config.invalid_penalty),
        "unfinished_penalty": float(runtime_config.unfinished_penalty),
        "sft_thickness_loss_weight": float(runtime_config.sft_thickness_loss_weight),
        "ppo_clip_eps": float(runtime_config.ppo_clip_eps),
        "ppo_gamma": float(runtime_config.ppo_gamma),
        "ppo_lambda": float(runtime_config.ppo_lambda),
        "ppo_epochs_per_iter": int(runtime_config.ppo_epochs_per_iter),
        "grpo_epochs_per_iter": int(runtime_config.grpo_epochs_per_iter),
        "ppo_entropy_coef": float(runtime_config.ppo_entropy_coef),
        "ppo_value_coef": float(runtime_config.ppo_value_coef),
        "ppo_target_kl": float(runtime_config.ppo_target_kl),
        "grpo_group_size": int(runtime_config.grpo_group_size),
        "grpo_beta": float(runtime_config.grpo_beta),
        "dpo_beta": float(runtime_config.dpo_beta),
        "dpo_num_candidates": int(runtime_config.dpo_num_candidates),
        "dpo_epochs_per_iter": int(runtime_config.dpo_epochs_per_iter),
        "reward_mode": runtime_config.reward_mode,
        "reward_l1_weight": float(runtime_config.reward_l1_weight),
        "reward_shape_weight": float(runtime_config.reward_shape_weight),
        "reward_band_weight": float(runtime_config.reward_band_weight),
        "max_eval_batches": runtime_config.max_eval_batches,
        "evaluate_test_on_finish": runtime_config.evaluate_test_on_finish,
        "tmm_backend": runtime_config.tmm_backend,
        "load_checkpoint_dir": runtime_config.load_checkpoint_dir,
        "resume_checkpoint_dir": None,
        "checkpoint_interval_epochs": float(runtime_config.checkpoint_interval_epochs),
        "dataset_path": runtime_config.dataset_path,
        "refractive_indices_dir": runtime_config.refractive_indices_dir,
        "output_path": runtime_config.output_path,
    }
    effective_config = replace(
        checkpoint_config,
        seed=overrides["seed"],
        cache_data=overrides["cache_data"],
        train_batch_size=overrides["train_batch_size"],
        eval_batch_size=overrides["eval_batch_size"],
        num_epochs=overrides["num_epochs"],
        num_workers=overrides["num_workers"],
        training_method=overrides["training_method"],
        learning_rate=overrides["learning_rate"],
        weight_decay=overrides["weight_decay"],
        max_grad_norm=overrides["max_grad_norm"],
        invalid_penalty=overrides["invalid_penalty"],
        unfinished_penalty=overrides["unfinished_penalty"],
        sft_thickness_loss_weight=overrides["sft_thickness_loss_weight"],
        ppo_clip_eps=overrides["ppo_clip_eps"],
        ppo_gamma=overrides["ppo_gamma"],
        ppo_lambda=overrides["ppo_lambda"],
        ppo_epochs_per_iter=overrides["ppo_epochs_per_iter"],
        grpo_epochs_per_iter=overrides["grpo_epochs_per_iter"],
        ppo_entropy_coef=overrides["ppo_entropy_coef"],
        ppo_value_coef=overrides["ppo_value_coef"],
        ppo_target_kl=overrides["ppo_target_kl"],
        grpo_group_size=overrides["grpo_group_size"],
        grpo_beta=overrides["grpo_beta"],
        dpo_beta=overrides["dpo_beta"],
        dpo_num_candidates=overrides["dpo_num_candidates"],
        dpo_epochs_per_iter=overrides["dpo_epochs_per_iter"],
        reward_mode=overrides["reward_mode"],
        reward_l1_weight=overrides["reward_l1_weight"],
        reward_shape_weight=overrides["reward_shape_weight"],
        reward_band_weight=overrides["reward_band_weight"],
        max_eval_batches=overrides["max_eval_batches"],
        evaluate_test_on_finish=overrides["evaluate_test_on_finish"],
        tmm_backend=overrides["tmm_backend"],
        load_checkpoint_dir=overrides["load_checkpoint_dir"],
        resume_checkpoint_dir=overrides["resume_checkpoint_dir"],
        checkpoint_interval_epochs=overrides["checkpoint_interval_epochs"],
        dataset_path=overrides["dataset_path"],
        refractive_indices_dir=overrides["refractive_indices_dir"],
        output_path=overrides["output_path"],
    )
    return effective_config, dict(overrides)


def extract_checkpoint_normalization_stats_or_raise(
    checkpoint: Mapping[str, Any],
) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
    model_state_dict = checkpoint.get("model_state_dict")
    if not isinstance(model_state_dict, Mapping):
        raise ValueError(
            "Invalid checkpoint format: model_state_dict is missing or not a mapping."
        )
    normalized_model_state_dict = _normalize_state_dict_keys(model_state_dict)
    required_keys = ("rta_mean", "rta_std", "thickness_mean", "thickness_std")
    missing_keys = [
        key for key in required_keys if key not in normalized_model_state_dict
    ]
    if len(missing_keys) > 0:
        raise ValueError(
            "Cannot load checkpoint without resume: checkpoint is missing "
            f"normalization stats keys: {missing_keys}."
        )
    rta_mean = (
        torch.as_tensor(normalized_model_state_dict["rta_mean"], dtype=torch.float32)
        .detach()
        .cpu()
    )
    rta_std = (
        torch.as_tensor(normalized_model_state_dict["rta_std"], dtype=torch.float32)
        .detach()
        .cpu()
    )
    if rta_mean.ndim != 1 or int(rta_mean.numel()) != 3:
        raise ValueError(
            f"Invalid checkpoint: rta_mean must be shape (3,), got {tuple(rta_mean.shape)}."
        )
    if rta_std.ndim != 1 or int(rta_std.numel()) != 3:
        raise ValueError(
            f"Invalid checkpoint: rta_std must be shape (3,), got {tuple(rta_std.shape)}."
        )
    if not bool(torch.isfinite(rta_mean).all()):
        raise ValueError("Invalid checkpoint: rta_mean contains non-finite values.")
    if not bool(torch.isfinite(rta_std).all()):
        raise ValueError("Invalid checkpoint: rta_std contains non-finite values.")
    if not bool((rta_std > 0).all()):
        raise ValueError("Invalid checkpoint: rta_std must be strictly positive.")

    thickness_mean_tensor = (
        torch.as_tensor(
            normalized_model_state_dict["thickness_mean"], dtype=torch.float32
        )
        .detach()
        .cpu()
    )
    thickness_std_tensor = (
        torch.as_tensor(
            normalized_model_state_dict["thickness_std"], dtype=torch.float32
        )
        .detach()
        .cpu()
    )
    if int(thickness_mean_tensor.numel()) != 1:
        raise ValueError("Invalid checkpoint: thickness_mean must be a scalar.")
    if int(thickness_std_tensor.numel()) != 1:
        raise ValueError("Invalid checkpoint: thickness_std must be a scalar.")
    thickness_mean = float(thickness_mean_tensor.item())
    thickness_std = float(thickness_std_tensor.item())
    if not math.isfinite(thickness_mean):
        raise ValueError("Invalid checkpoint: thickness_mean is non-finite.")
    if not math.isfinite(thickness_std) or thickness_std <= 0:
        raise ValueError("Invalid checkpoint: thickness_std must be finite and > 0.")
    return (
        rta_mean,
        rta_std,
        thickness_mean,
        thickness_std,
    )


def log_epoch_outputs(
    metrics_path: str,
    logger: logging.Logger,
    epoch_index: int,
    global_step: int,
    train_metrics: Mapping[str, float],
    evaluation_output: EvaluationOutput,
) -> None:
    entry = {
        "epoch": int(epoch_index),
        "global_step": int(global_step),
        "train": dict(train_metrics),
        "validation": {
            "loss": evaluation_output.loss,
            "validation_reward": evaluation_output.validation_reward,
            "metrics": evaluation_output.metrics,
        },
    }
    append_metrics(metrics_path, entry)
    logger.info("Train metrics: %s", train_metrics)
    logger.info("Validation: %s", entry["validation"])


@dataclass
class _EpochTotals:
    """Incremental epoch metrics, saved with a mid-epoch checkpoint."""

    num_steps: int = 0
    num_examples: int = 0
    num_skipped_steps: int = 0
    weighted_sums: Dict[str, float] = field(default_factory=dict)

    def add(self, output: TrainingStepOutput) -> None:
        self.num_steps += 1
        self.num_examples += output.num_examples
        self.num_skipped_steps += int(output.metrics.get("dpo_skipped", 0.0) >= 0.5)
        self.weighted_sums["loss"] = self.weighted_sums.get("loss", 0.0) + (
            output.loss * output.num_examples
        )
        for key, value in output.metrics.items():
            if key not in {"batch_step", "optimizer_step", "dpo_skipped"}:
                self.weighted_sums[key] = self.weighted_sums.get(key, 0.0) + (
                    float(value) * output.num_examples
                )

    def result(self) -> TrainingEpochOutput:
        metrics = {
            key: value / max(self.num_examples, 1)
            for key, value in self.weighted_sums.items()
        }
        if self.num_steps:
            metrics["dpo_skipped_steps"] = float(self.num_skipped_steps)
            metrics["dpo_skipped_frac"] = self.num_skipped_steps / self.num_steps
        return TrainingEpochOutput(
            epoch_index=-1,
            num_steps=self.num_steps,
            num_examples=self.num_examples,
            metrics=metrics,
        )


def aggregate_step_outputs(
    step_outputs: list[TrainingStepOutput],
) -> TrainingEpochOutput:
    totals = _EpochTotals()
    for output in step_outputs:
        totals.add(output)
    return totals.result()


def sanitize_epoch_metrics(metrics: Mapping[str, float]) -> Dict[str, float]:
    excluded_metric_keys = {"batch_step", "optimizer_step"}
    return {
        str(key): float(value)
        for key, value in dict(metrics).items()
        if key not in excluded_metric_keys
    }


def compute_steps_per_epoch(num_examples: int, batch_size: int) -> int:
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0.")
    if num_examples <= 0:
        return 0
    return int((int(num_examples) + int(batch_size) - 1) // int(batch_size))


def train_model(
    config: TransformerInverseDesignerTrainingConfiguration,
    config_path: str,
    logger: logging.Logger,
) -> str:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runtime_config = config
    is_resuming = is_non_empty_string(config.resume_checkpoint_dir)
    is_loading_checkpoint = is_non_empty_string(config.load_checkpoint_dir)
    if is_resuming and is_loading_checkpoint:
        raise ValueError(
            "resume_checkpoint_dir and load_checkpoint_dir are mutually exclusive."
        )
    checkpoint = None
    checkpoint_epoch: int
    checkpoint_config: TransformerInverseDesignerTrainingConfiguration
    global_step = 0
    best_validation_reward = None
    resume_overrides: Optional[Dict[str, Any]] = None
    load_checkpoint_overrides: Optional[Dict[str, Any]] = None
    if is_resuming:
        resume_checkpoint_dir = str(config.resume_checkpoint_dir)
        checkpoint = load_checkpoint(resume_checkpoint_dir, device=device)
        specialist_settings = checkpoint.get("resolved_configuration")
        if (
            isinstance(specialist_settings, Mapping)
            and "target_name" in specialist_settings
        ):
            raise ValueError(
                "A per-target checkpoint cannot resume full-dataset training. "
                "Use load_checkpoint_dir to initialize a new training run from its weights."
            )
        checkpoint_configuration = extract_checkpoint_configuration_or_raise(checkpoint)
        checkpoint_config = (
            TransformerInverseDesignerTrainingConfiguration.from_saved_dict(
                checkpoint_configuration
            )
        )
        assert_required_config_fields_present(checkpoint_config)
        config, resume_overrides = apply_resume_overrides(
            checkpoint_config=checkpoint_config, runtime_config=runtime_config
        )
        checkpoint_epoch = int(checkpoint["epoch"])
        global_step = int(checkpoint.get("global_step", 0))
        best_validation_reward = resolve_resumed_best_validation_reward(
            checkpoint=checkpoint,
            configuration=config,
        )
    elif is_loading_checkpoint:
        load_checkpoint_dir = str(config.load_checkpoint_dir)
        checkpoint = load_checkpoint(load_checkpoint_dir, device=device)
        checkpoint_configuration = extract_checkpoint_configuration_or_raise(checkpoint)
        checkpoint_config = (
            TransformerInverseDesignerTrainingConfiguration.from_saved_dict(
                checkpoint_configuration
            )
        )
        assert_required_config_fields_present(checkpoint_config)
        config, load_checkpoint_overrides = apply_load_checkpoint_overrides(
            checkpoint=checkpoint,
            checkpoint_config=checkpoint_config,
            runtime_config=runtime_config,
        )

    assert_required_config_fields_present(config)
    run_dir = os.path.join(str(config.output_path), uuid.uuid4().hex)
    os.makedirs(run_dir, exist_ok=True)
    write_json(os.path.join(run_dir, "configuration.json"), asdict(config))
    if resume_overrides is not None:
        write_json(os.path.join(run_dir, "resume_overrides.json"), resume_overrides)
    if load_checkpoint_overrides is not None:
        write_json(
            os.path.join(run_dir, "load_checkpoint_overrides.json"),
            load_checkpoint_overrides,
        )
    if is_loading_checkpoint:
        write_json(
            os.path.join(run_dir, "load_checkpoint_source.json"),
            {"load_checkpoint_dir": str(runtime_config.load_checkpoint_dir)},
        )

    seed_random_generators(config.seed)
    pending_rng_state: Optional[Mapping[str, Any]] = None
    if is_resuming and checkpoint is not None:
        rng_state = checkpoint.get("rng_state")
        if isinstance(rng_state, Mapping):
            pending_rng_state = rng_state
        elif rng_state is not None:
            logger.warning("Skipping invalid rng_state value in checkpoint.")

    logger.info("Using configuration from %s", config_path)
    logger.info("Run directory: %s", run_dir)
    if resume_overrides is not None:
        logger.info("Resume overrides: %s", resume_overrides)
    if load_checkpoint_overrides is not None:
        logger.info("Load-checkpoint overrides: %s", load_checkpoint_overrides)

    dataset_mode_by_training_method = {
        "sft": RTADatasetMode.FULL,
        "ppo": RTADatasetMode.TARGETS,
        "grpo": RTADatasetMode.TARGETS,
        "dpo": RTADatasetMode.TARGETS,
    }
    if config.training_method not in dataset_mode_by_training_method:
        raise ValueError(f"Unknown training_method: {config.training_method}")
    dataset_mode = dataset_mode_by_training_method[config.training_method]
    train_dataset = RTADataset(
        str(config.dataset_path),
        cache_data=config.cache_data,
        dataset_type=DatasetType.TRAIN,
        mode=dataset_mode,
    )
    validation_dataset = RTADataset(
        str(config.dataset_path),
        cache_data=config.cache_data,
        dataset_type=DatasetType.VALIDATION,
        mode=dataset_mode,
    )

    dataset_metadata = build_dataset_metadata(train_dataset)
    dataset_path = os.path.realpath(str(config.dataset_path))
    dataset_id = train_dataset.dataset_id
    if validation_dataset.dataset_id != dataset_id:
        train_dataset.close()
        validation_dataset.close()
        raise ValueError(
            "The VALIDATION dataset identity differs from the training dataset."
        )
    dataset_metadata.update(dataset_path=dataset_path, dataset_id=dataset_id)
    if checkpoint is not None:
        source_path = str(checkpoint_config.dataset_path)
        if "dataset_metadata" in checkpoint or os.path.isfile(source_path):
            expected_metadata = load_checkpoint_dataset_metadata(
                checkpoint, source_path
            )
            validate_dataset_metadata(dataset_metadata, expected_metadata)
            if (
                is_resuming
                and expected_metadata.get("dataset_id", dataset_id) != dataset_id
            ):
                raise ValueError(
                    "The resume dataset identity differs from the checkpoint."
                )
        else:
            logger.warning(
                "The source dataset is unavailable for this legacy checkpoint. Verify the material indices and wavelength grid before comparing runs."
            )
        dataset_metadata["upstream_datasets"] = inherited_datasets(
            checkpoint, source_path, dataset_path, dataset_id
        )
    if dataset_mode == RTADatasetMode.FULL:
        required_steps = int(train_dataset.max_layers) + 3
        if config.max_seq_len < required_steps:
            raise ValueError(
                f"config.max_seq_len={int(config.max_seq_len)} is too small for training: "
                f"dataset max_layers={int(train_dataset.max_layers)} requires at least "
                f"{required_steps} (max_layers + 3) steps."
            )

    if is_loading_checkpoint:
        assert checkpoint is not None
        rta_mean, rta_std, thickness_mean, thickness_std = (
            extract_checkpoint_normalization_stats_or_raise(checkpoint)
        )
    else:
        stats = train_dataset.compute_normalization_stats()
        rta_mean = stats.rta_mean
        rta_std = stats.rta_std
        thickness_mean = stats.thickness_mean
        thickness_std = stats.thickness_std

    refractive_indices_by_alias = (
        RefractiveIndexInfoCsvParser.build_refractive_index_map(
            str(config.refractive_indices_dir)
        )
    )
    refractive_indices_by_alias["Air"] = lambda wl: 1.00027

    model = TransformerInverseDesigner(
        num_tokens=train_dataset.num_tokens,
        embedding_size=config.embedding_size,
        padding_token_idx=train_dataset.padding_idx,
        start_of_structure_token_idx=train_dataset.start_of_structure_idx,
        end_of_structure_idx=train_dataset.end_of_structure_idx,
        air_material_idx=train_dataset.materials_to_indices["Air"],
        decoder_num_heads=config.decoder_num_heads,
        decoder_ff_hidden_dim=config.decoder_ff_hidden_dim,
        num_decoder_blocks=config.num_decoder_blocks,
        num_wavelengths=train_dataset.num_wavelengths,
        position_embedding_type=config.position_embedding_type,
        is_fanformer=config.is_fanformer,
        fan_p_ratio=config.fan_p_ratio,
        rta_mean=rta_mean,
        rta_std=rta_std,
        thickness_mean=thickness_mean,
        thickness_std=thickness_std,
        t_min_um=config.t_min_um,
        t_max_um=config.t_max_um,
        max_seq_len=config.max_seq_len,
        activation=config.activation,
        use_layer_norm=config.use_layer_norm,
        transformer_norm_style=config.transformer_norm_style,
        num_encoder_blocks=config.num_encoder_blocks,
        encoder_num_heads=config.encoder_num_heads,
        encoder_ff_hidden_dim=config.encoder_ff_hidden_dim,
    ).to(device)

    if checkpoint is not None:
        model_state_dict = checkpoint.get("model_state_dict")
        if not isinstance(model_state_dict, Mapping):
            raise ValueError(
                "Invalid checkpoint format: model_state_dict is missing or not a mapping."
            )
        model.load_state_dict(_normalize_state_dict_keys(model_state_dict))

    wrapper = build_wrapper(
        config=config,
        model=model,
        train_dataset=train_dataset,
        refractive_indices_by_alias=refractive_indices_by_alias,
    )
    if is_resuming and checkpoint is not None:
        wrapper_state_dict = checkpoint.get("wrapper_state_dict")
        if not isinstance(wrapper_state_dict, Mapping):
            raise ValueError(
                "Invalid checkpoint format: wrapper_state_dict is missing or not a mapping."
            )
        if "optimizer" not in wrapper_state_dict:
            optimizer_state_dict = checkpoint.get("optimizer_state_dict")
            if (
                isinstance(optimizer_state_dict, Mapping)
                and "state" in optimizer_state_dict
                and "param_groups" in optimizer_state_dict
            ):
                wrapper_state_dict = dict(wrapper_state_dict)
                wrapper_state_dict["optimizer"] = optimizer_state_dict
            else:
                raise ValueError(
                    "Cannot resume training: checkpoint is missing saved optimizer state."
                )
        wrapper.load_state_dict(wrapper_state_dict)

    metrics_path = os.path.join(run_dir, METRICS_FILENAME)

    skip_batches = 0
    starting_epoch = 0
    expected_steps_per_epoch: Optional[int] = None
    if is_resuming and checkpoint is not None:
        starting_epoch = checkpoint_epoch + 1
        checkpoint_steps_per_epoch = checkpoint.get("steps_per_epoch")
        if (
            not isinstance(checkpoint_steps_per_epoch, int)
            or checkpoint_steps_per_epoch <= 0
        ):
            checkpoint_steps_per_epoch = compute_steps_per_epoch(
                num_examples=len(train_dataset),
                batch_size=checkpoint_config.train_batch_size,
            )
        if "batches_completed_in_epoch" in checkpoint:
            completed = checkpoint["batches_completed_in_epoch"]
            if (
                type(completed) is not int
                or not 0 <= completed <= checkpoint_steps_per_epoch
            ):
                raise ValueError("Invalid batches_completed_in_epoch in checkpoint.")
            if completed < checkpoint_steps_per_epoch:
                starting_epoch = checkpoint_epoch
                skip_batches = completed
        elif checkpoint_steps_per_epoch:
            # Older checkpoints only recorded a global step.
            skip_batches = global_step % checkpoint_steps_per_epoch
        if skip_batches:
            starting_epoch = checkpoint_epoch
            if checkpoint.get("shuffle_seed_version") != 1:
                logger.warning(
                    "Legacy checkpoint without deterministic shuffle support detected. "
                    "Restarting the epoch from the beginning."
                )
                skip_batches = 0
            else:
                if config.train_batch_size != checkpoint_config.train_batch_size:
                    raise ValueError(
                        "Cannot resume mid-epoch with different train_batch_size. "
                        f"checkpoint train_batch_size={checkpoint_config.train_batch_size}, "
                        f"resume train_batch_size={config.train_batch_size}."
                    )
                expected_steps_per_epoch = checkpoint_steps_per_epoch

    finalize_resumed_test = (
        starting_epoch == config.num_epochs
        and is_resuming
        and config.evaluate_test_on_finish
        and DatasetType.TEST in RTADataset.available_splits(dataset_path)
    )
    if (
        is_resuming
        and best_validation_reward is not None
        and (starting_epoch < config.num_epochs or finalize_resumed_test)
    ):
        copy_resumed_best_checkpoint(
            resume_checkpoint_dir=str(runtime_config.resume_checkpoint_dir),
            run_dir=run_dir,
            best_validation_reward=best_validation_reward,
            last_validated_epoch=starting_epoch - 1,
            logger=logger,
        )

    if starting_epoch >= config.num_epochs:
        train_dataset.close()
        validation_dataset.close()
        logger.warning(
            "No epochs to run: starting_epoch=%d is >= num_epochs=%d.",
            starting_epoch,
            config.num_epochs,
        )
        if finalize_resumed_test:
            source_dir = str(runtime_config.resume_checkpoint_dir)
            for filename in (
                CHECKPOINT_FILENAME,
                METRICS_FILENAME,
            ):
                source = os.path.join(source_dir, filename)
                if os.path.isfile(source):
                    with atomic_output_path(
                        os.path.join(run_dir, filename)
                    ) as temporary:
                        shutil.copyfile(source, temporary)
            if best_validation_reward is not None:
                evaluate_selected_checkpoint(
                    config,
                    model,
                    wrapper,
                    dataset_mode,
                    dataset_metadata,
                    run_dir,
                    logger,
                    previous_run=source_dir,
                )
        return run_dir

    for epoch_index in range(starting_epoch, config.num_epochs):
        logger.info("Epoch %s/%s", epoch_index + 1, config.num_epochs)

        train_loader, validation_loader = build_dataloaders(
            train_dataset=train_dataset,
            validation_dataset=validation_dataset,
            config=config,
            epoch_index=epoch_index,
        )
        steps_per_epoch = len(train_loader)
        if (
            expected_steps_per_epoch is not None
            and epoch_index == starting_epoch
            and steps_per_epoch != expected_steps_per_epoch
        ):
            raise ValueError(
                "Cannot resume mid-epoch: steps_per_epoch mismatch. "
                f"checkpoint steps_per_epoch={expected_steps_per_epoch}, "
                f"current steps_per_epoch={steps_per_epoch}. "
                "This usually means the dataset length or batch sizing changed."
            )
        checkpoint_interval_steps = max(
            1, int(round(config.checkpoint_interval_epochs * steps_per_epoch))
        )

        epoch_totals = _EpochTotals()
        if skip_batches and checkpoint is not None and "epoch_totals" in checkpoint:
            epoch_totals = _EpochTotals(**checkpoint["epoch_totals"])
        for batch_index, batch in enumerate(tqdm.tqdm(train_loader)):
            if batch_index < skip_batches:
                continue
            if pending_rng_state is not None:
                try:
                    set_rng_state(pending_rng_state)
                except (ValueError, TypeError, RuntimeError) as exception:
                    logger.warning(
                        "Skipping invalid rng_state in checkpoint: %s", exception
                    )
                pending_rng_state = None
            step_output = wrapper.train_step(
                model=model,
                batch=batch,
                global_step=global_step,
                epoch_index=epoch_index,
            )
            epoch_totals.add(step_output)
            global_step += 1

            # Publish the final batch together with validation and best-model
            # state, so a restart cannot skip validation at an epoch boundary.
            if batch_index + 1 < steps_per_epoch and should_save_checkpoint(
                global_step, checkpoint_interval_steps
            ):
                save_checkpoint(
                    output_dir=run_dir,
                    model=model,
                    wrapper=wrapper,
                    configuration=config,
                    epoch_index=epoch_index,
                    global_step=global_step,
                    steps_per_epoch=steps_per_epoch,
                    best_validation_reward=best_validation_reward,
                    filename=CHECKPOINT_FILENAME,
                    dataset_metadata=dataset_metadata,
                    batches_completed_in_epoch=batch_index + 1,
                    epoch_totals=epoch_totals,
                )
        skip_batches = 0

        epoch_output = epoch_totals.result()
        train_metrics = sanitize_epoch_metrics(epoch_output.metrics)

        evaluation_output: EvaluationOutput = wrapper.evaluate(
            model=model,
            dataloader=validation_loader,
            split="validation",
        )
        evaluation_reward = evaluation_output.validation_reward
        best_checkpoint_path = os.path.join(run_dir, BEST_CHECKPOINT_FILENAME)
        improved = (
            evaluation_reward is not None
            and math.isfinite(evaluation_reward)
            and (
                best_validation_reward is None
                or evaluation_reward > best_validation_reward
            )
        )
        if improved:
            best_validation_reward = float(evaluation_reward)
        if improved or (
            best_validation_reward is None and not os.path.exists(best_checkpoint_path)
        ):
            save_checkpoint(
                output_dir=run_dir,
                model=model,
                wrapper=wrapper,
                configuration=config,
                epoch_index=epoch_index,
                global_step=global_step,
                steps_per_epoch=steps_per_epoch,
                batches_completed_in_epoch=steps_per_epoch,
                best_validation_reward=best_validation_reward,
                filename=BEST_CHECKPOINT_FILENAME,
                dataset_metadata=dataset_metadata,
            )

        save_checkpoint(
            output_dir=run_dir,
            model=model,
            wrapper=wrapper,
            configuration=config,
            epoch_index=epoch_index,
            global_step=global_step,
            steps_per_epoch=steps_per_epoch,
            batches_completed_in_epoch=steps_per_epoch,
            best_validation_reward=best_validation_reward,
            filename=CHECKPOINT_FILENAME,
            dataset_metadata=dataset_metadata,
        )

        log_epoch_outputs(
            metrics_path=metrics_path,
            logger=logger,
            epoch_index=epoch_index,
            global_step=global_step,
            train_metrics=train_metrics,
            evaluation_output=evaluation_output,
        )

    logger.info("Training finished. Best validation_reward: %s", best_validation_reward)
    train_dataset.close()
    validation_dataset.close()
    evaluate_selected_checkpoint(
        config,
        model,
        wrapper,
        dataset_mode,
        dataset_metadata,
        run_dir,
        logger,
        previous_run=str(runtime_config.resume_checkpoint_dir) if is_resuming else None,
    )
    return run_dir


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config-path", required=True)
    args = parser.parse_args()

    config_path = str(args.config_path)
    config = load_configuration(config_path)
    logger = create_logger(level=logging.INFO)
    _ = train_model(config=config, config_path=config_path, logger=logger)


if __name__ == "__main__":
    main()

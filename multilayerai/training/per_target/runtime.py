import copy
import os
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, Mapping

import torch
from numpy.typing import NDArray

from multilayerai.configuration.transformer_inverse_designer_training_configuration import (
    TransformerInverseDesignerTrainingConfiguration,
)
from multilayerai.dataset import DatasetType, RTADataset, RTADatasetMode
from multilayerai.scripts.train_transformer_inverse_designer import (
    BEST_CHECKPOINT_FILENAME,
    CHECKPOINT_FILENAME,
    _normalize_state_dict_keys,
    build_wrapper,
    extract_checkpoint_configuration_or_raise,
    extract_checkpoint_normalization_stats_or_raise,
)
from multilayerai.training.per_target.configuration import (
    PerTargetFineTuningConfiguration,
)
from multilayerai.training.per_target.dataset import SingleTargetDataset
from multilayerai.training.per_target.metadata import (
    build_dataset_metadata,
    load_checkpoint_dataset_metadata,
    validate_dataset_metadata,
)
from multilayerai.training.per_target.temperature_policy import (
    TemperatureControlledTransformerInverseDesigner,
)
from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
    AbstractInverseDesignerTrainingWrapper,
)
from multilayerai.utils.checkpoint_loading import load_checkpoint_file
from multilayerai.utils.refractiveindex_info import RefractiveIndexInfoCsvParser


@dataclass(frozen=True)
class FineTuningRuntime:
    model: TemperatureControlledTransformerInverseDesigner
    reference_model: TemperatureControlledTransformerInverseDesigner
    wrapper: AbstractInverseDesignerTrainingWrapper
    target_dataset: SingleTargetDataset
    training_configuration: TransformerInverseDesignerTrainingConfiguration
    refractive_indices_by_alias: Dict[str, Callable[[float], complex]]
    source_checkpoint_path: str
    target_rta: NDArray[float]
    dataset_metadata: Dict[str, Any]


def resolve_source_checkpoint_path(run_dir: str) -> str:
    for filename in (BEST_CHECKPOINT_FILENAME, CHECKPOINT_FILENAME):
        checkpoint_path = os.path.join(run_dir, filename)
        if os.path.isfile(checkpoint_path):
            return checkpoint_path
    raise ValueError(
        f"No {BEST_CHECKPOINT_FILENAME} or {CHECKPOINT_FILENAME} found in {run_dir}."
    )


def resolve_refractive_indices_dir(configured_path: str, run_dir: str) -> str:
    candidates = [
        configured_path,
        os.path.join(run_dir, "refractive_indices"),
    ]
    for candidate in candidates:
        if len(candidate) > 0 and os.path.isdir(candidate):
            return candidate
    raise ValueError(
        "Unable to resolve refractive-index data from the checkpoint configuration or "
        "run directory."
    )


def build_fine_tuning_training_configuration(
    source_configuration: TransformerInverseDesignerTrainingConfiguration,
    configuration: PerTargetFineTuningConfiguration,
    refractive_indices_dir: str,
) -> TransformerInverseDesignerTrainingConfiguration:
    overrides: Dict[str, Any] = {
        "dataset_path": configuration.dataset_path,
        "refractive_indices_dir": refractive_indices_dir,
        "output_path": configuration.output_dir,
        "seed": configuration.seed,
        "cache_data": False,
        "train_batch_size": configuration.group_size,
        "eval_batch_size": configuration.group_size,
        "num_epochs": configuration.max_iterations,
        "training_method": configuration.method,
        "learning_rate": configuration.learning_rate,
        "reward_mode": configuration.reward_mode,
        "grpo_group_size": configuration.group_size,
        "dpo_num_candidates": configuration.group_size,
        "grpo_beta": configuration.kl_beta,
        "dpo_beta": configuration.kl_beta,
        "load_checkpoint_dir": None,
        "resume_checkpoint_dir": None,
    }
    fine_tuning_configuration = replace(source_configuration, **overrides)
    fine_tuning_configuration.validate()
    return fine_tuning_configuration


def build_temperature_controlled_model(
    configuration: TransformerInverseDesignerTrainingConfiguration,
    target_dataset: SingleTargetDataset,
    checkpoint: Mapping[str, Any],
) -> TemperatureControlledTransformerInverseDesigner:
    rta_mean, rta_std = extract_checkpoint_normalization_stats_or_raise(checkpoint)
    thin_film_indices, substrate_indices = configuration.resolve_material_role_indices(
        target_dataset.materials_to_indices
    )
    model = TemperatureControlledTransformerInverseDesigner(
        num_tokens=target_dataset.num_tokens,
        embedding_size=configuration.embedding_size,
        padding_token_idx=target_dataset.padding_idx,
        start_of_structure_token_idx=target_dataset.start_of_structure_idx,
        end_of_structure_idx=target_dataset.end_of_structure_idx,
        air_material_idx=target_dataset.materials_to_indices["Air"],
        decoder_num_heads=configuration.decoder_num_heads,
        decoder_ff_hidden_dim=configuration.decoder_ff_hidden_dim,
        num_decoder_blocks=configuration.num_decoder_blocks,
        num_wavelengths=target_dataset.num_wavelengths,
        position_embedding_type=configuration.position_embedding_type,
        kv_cache=configuration.kv_cache,
        is_fanformer=configuration.is_fanformer,
        fan_p_ratio=configuration.fan_p_ratio,
        rta_mean=rta_mean,
        rta_std=rta_std,
        num_thickness_frequencies=configuration.num_thickness_frequencies,
        t_min_um=configuration.t_min_um,
        t_max_um=configuration.t_max_um,
        max_seq_len=configuration.max_seq_len,
        activation=configuration.activation,
        use_layer_norm=configuration.use_layer_norm,
        transformer_norm_style=configuration.transformer_norm_style,
        num_encoder_blocks=configuration.num_encoder_blocks,
        encoder_num_heads=configuration.encoder_num_heads,
        encoder_ff_hidden_dim=configuration.encoder_ff_hidden_dim,
        thin_film_indices=thin_film_indices,
        substrate_indices=substrate_indices,
    )
    model_state_dict = checkpoint["model_state_dict"]
    model.load_state_dict(_normalize_state_dict_keys(model_state_dict))
    return model


def load_fine_tuning_runtime(
    configuration: PerTargetFineTuningConfiguration,
    target_index: int,
) -> FineTuningRuntime:
    source_checkpoint_path = resolve_source_checkpoint_path(configuration.run_dir)
    device = torch.device(configuration.device)
    checkpoint = load_checkpoint_file(source_checkpoint_path, map_location="cpu")
    checkpoint_configuration = extract_checkpoint_configuration_or_raise(checkpoint)
    source_configuration = TransformerInverseDesignerTrainingConfiguration.from_dict(
        checkpoint_configuration
    )
    configured_refractive_indices_dir = (
        source_configuration.refractive_indices_dir or ""
    )
    refractive_indices_dir = resolve_refractive_indices_dir(
        configured_path=configured_refractive_indices_dir,
        run_dir=configuration.run_dir,
    )
    training_configuration = build_fine_tuning_training_configuration(
        source_configuration=source_configuration,
        configuration=configuration,
        refractive_indices_dir=refractive_indices_dir,
    )

    number_of_rows = configuration.group_size if configuration.method == "ppo" else 1
    with RTADataset(
        configuration.dataset_path,
        cache_data=False,
        dataset_type=DatasetType[configuration.target_split.upper()],
        mode=RTADatasetMode.TARGETS,
    ) as metadata_dataset:
        dataset_metadata = build_dataset_metadata(metadata_dataset)
        checkpoint_dataset_metadata = load_checkpoint_dataset_metadata(
            checkpoint=checkpoint,
            source_dataset_path=source_configuration.dataset_path,
        )
        validate_dataset_metadata(
            current_metadata=dataset_metadata,
            expected_metadata=checkpoint_dataset_metadata,
        )
        if not 0 <= target_index < len(metadata_dataset):
            raise ValueError(
                f"Target index {target_index} is outside the {configuration.target_split} "
                f"split ({len(metadata_dataset)} rows)."
            )
        target_rta = metadata_dataset[target_index].target_rta
        target_dataset = SingleTargetDataset(
            metadata_dataset=metadata_dataset,
            target_rta=target_rta,
            number_of_rows=number_of_rows,
        )

    model = build_temperature_controlled_model(
        configuration=training_configuration,
        target_dataset=target_dataset,
        checkpoint=checkpoint,
    )
    del checkpoint
    model = model.to(device)
    reference_model = copy.deepcopy(model).eval()
    for parameter in reference_model.parameters():
        parameter.requires_grad_(False)

    refractive_indices_by_alias = (
        RefractiveIndexInfoCsvParser.build_refractive_index_map(refractive_indices_dir)
    )
    refractive_indices_by_alias["Air"] = lambda wavelength_um: 1.00027
    missing_refractive_indices = sorted(
        set(target_dataset.materials_to_indices) - set(refractive_indices_by_alias)
    )
    if len(missing_refractive_indices) > 0:
        raise ValueError(
            "Missing refractive-index functions for material aliases: "
            f"{missing_refractive_indices}."
        )
    wrapper = build_wrapper(
        config=training_configuration,
        model=model,
        train_dataset=target_dataset,
        refractive_indices_by_alias=refractive_indices_by_alias,
        reference_model=reference_model,
    )
    return FineTuningRuntime(
        model=model,
        reference_model=reference_model,
        wrapper=wrapper,
        target_dataset=target_dataset,
        training_configuration=training_configuration,
        refractive_indices_by_alias=refractive_indices_by_alias,
        source_checkpoint_path=source_checkpoint_path,
        target_rta=target_rta,
        dataset_metadata=dataset_metadata,
    )

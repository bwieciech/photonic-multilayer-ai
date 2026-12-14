import json
import os
import warnings
from dataclasses import replace
from typing import Any, Mapping, Optional

import torch

from multilayerai.configuration.transformer_inverse_designer_training_configuration import (
    TransformerInverseDesignerTrainingConfiguration,
)
from multilayerai.dataset import RTADataset
from multilayerai.model.transformer.transformer_inverse_designer import (
    TransformerInverseDesigner,
)
from multilayerai.training.per_target.metadata import (
    build_dataset_metadata,
    load_checkpoint_dataset_metadata,
    validate_dataset_metadata,
)
from multilayerai.training.wrappers.ppo_inverse_designer_training_wrapper import (
    PPOInverseDesignerTrainingWrapper,
)
from multilayerai.utils.checkpoint_loading import (
    load_checkpoint_file,
    normalize_state_dict_keys,
)
from multilayerai.utils.refractiveindex_info import RefractiveIndexInfoCsvParser


def load_run_configuration(
    run_dir: str,
    checkpoint_filename: Optional[str] = None,
) -> TransformerInverseDesignerTrainingConfiguration:
    configuration_path = os.path.join(run_dir, "configuration.json")
    if os.path.isfile(configuration_path):
        with open(configuration_path) as file:
            return TransformerInverseDesignerTrainingConfiguration.from_dict(
                json.load(file)
            )
    candidates = (
        (checkpoint_filename,)
        if checkpoint_filename
        else ("best_checkpoint.pth", "checkpoint.pth")
    )
    for filename in candidates:
        checkpoint_path = os.path.join(run_dir, filename)
        if os.path.isfile(checkpoint_path):
            checkpoint = load_checkpoint_file(checkpoint_path, map_location="cpu")
            if "configuration" not in checkpoint:
                raise ValueError(f"Missing configuration in {checkpoint_path}.")
            return TransformerInverseDesignerTrainingConfiguration.from_dict(
                checkpoint["configuration"]
            )
    raise FileNotFoundError(
        f"Could not find a configuration or checkpoint in {run_dir}."
    )


def build_model_from_checkpoint(
    config: TransformerInverseDesignerTrainingConfiguration,
    dataset: RTADataset,
    checkpoint_path: str,
    device: torch.device,
    checkpoint: Optional[Mapping[str, Any]] = None,
) -> TransformerInverseDesigner:
    if checkpoint is None:
        checkpoint = load_checkpoint_file(checkpoint_path, map_location=device)
    return build_model_from_state(config, dataset, device, checkpoint)


def checkpoint_dataset_path(
    config: TransformerInverseDesignerTrainingConfiguration,
    checkpoint: Mapping[str, Any],
) -> str:
    saved = checkpoint.get("configuration") or {}
    return str(saved.get("dataset_path") or config.dataset_path)


def build_model_from_state(
    config: TransformerInverseDesignerTrainingConfiguration,
    dataset: RTADataset,
    device: torch.device,
    checkpoint: Mapping[str, Any],
) -> TransformerInverseDesigner:
    source_path = checkpoint_dataset_path(config, checkpoint)
    if "dataset_metadata" in checkpoint or os.path.isfile(source_path):
        expected = load_checkpoint_dataset_metadata(checkpoint, source_path)
        validate_dataset_metadata(build_dataset_metadata(dataset), expected)
    else:
        warnings.warn(
            "Cannot verify material indices and wavelength grid: this legacy checkpoint "
            "has no dataset metadata and its source dataset is unavailable.",
            RuntimeWarning,
            stacklevel=2,
        )
    saved = checkpoint.get("configuration")
    if saved is not None:
        config = replace(
            config,
            thin_film_materials=saved.get("thin_film_materials"),
            substrate_materials=saved.get("substrate_materials"),
        )
    thin_film_indices, substrate_indices = config.resolve_material_role_indices(
        dataset.materials_to_indices
    )
    model = TransformerInverseDesigner(
        num_tokens=dataset.num_tokens,
        embedding_size=config.embedding_size,
        padding_token_idx=dataset.padding_idx,
        start_of_structure_token_idx=dataset.start_of_structure_idx,
        end_of_structure_idx=dataset.end_of_structure_idx,
        air_material_idx=dataset.materials_to_indices["Air"],
        decoder_num_heads=config.decoder_num_heads,
        decoder_ff_hidden_dim=config.decoder_ff_hidden_dim,
        num_decoder_blocks=config.num_decoder_blocks,
        num_wavelengths=dataset.num_wavelengths,
        position_embedding_type=config.position_embedding_type,
        kv_cache=config.kv_cache,
        is_fanformer=config.is_fanformer,
        fan_p_ratio=config.fan_p_ratio,
        rta_mean=torch.zeros(3),
        rta_std=torch.ones(3),
        num_thickness_frequencies=config.num_thickness_frequencies,
        t_min_um=config.t_min_um,
        t_max_um=config.t_max_um,
        max_seq_len=config.max_seq_len,
        activation=config.activation,
        use_layer_norm=config.use_layer_norm,
        transformer_norm_style=config.transformer_norm_style,
        num_encoder_blocks=config.num_encoder_blocks,
        encoder_num_heads=config.encoder_num_heads,
        encoder_ff_hidden_dim=config.encoder_ff_hidden_dim,
        thin_film_indices=thin_film_indices,
        substrate_indices=substrate_indices,
    ).to(device)
    model.load_state_dict(normalize_state_dict_keys(checkpoint["model_state_dict"]))
    model.eval()
    return model


def build_evaluation_wrapper(
    config: TransformerInverseDesignerTrainingConfiguration,
    model: TransformerInverseDesigner,
    dataset: RTADataset,
    max_eval_batches: int,
) -> PPOInverseDesignerTrainingWrapper:
    refractive_indices_by_alias = (
        RefractiveIndexInfoCsvParser.build_refractive_index_map(
            str(config.refractive_indices_dir)
        )
    )
    refractive_indices_by_alias["Air"] = lambda wl: 1.00027
    dummy_optimizer = torch.optim.Adam(model.parameters(), lr=1e-8)
    return PPOInverseDesignerTrainingWrapper(
        optimizer=dummy_optimizer,
        indices_to_alias=dataset.indices_to_materials,
        refractive_indices_by_alias=refractive_indices_by_alias,
        wavelengths_um=dataset.wavelengths_um,
        t_min_um=config.t_min_um,
        t_max_um=config.t_max_um,
        padding_idx=dataset.padding_idx,
        start_of_structure_idx=dataset.start_of_structure_idx,
        end_of_structure_idx=dataset.end_of_structure_idx,
        air_material_idx=dataset.materials_to_indices["Air"],
        max_steps=config.max_seq_len,
        invalid_penalty=config.invalid_penalty,
        unfinished_penalty=config.unfinished_penalty,
        max_eval_batches=max_eval_batches if max_eval_batches > 0 else None,
        tmm_backend="vectorized",
    )

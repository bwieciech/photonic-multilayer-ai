import os
from dataclasses import asdict

import numpy as np
import torch

from multilayerai.configuration.transformer_inverse_designer_training_configuration import (
    TransformerInverseDesignerTrainingConfiguration,
)
from multilayerai.dataset import DatasetType, RTADataset, RTADatasetMode
from multilayerai.model.transformer.transformer_inverse_designer import (
    TransformerInverseDesigner,
)
from multilayerai.scripts.train_transformer_inverse_designer import (
    CHECKPOINT_FILENAME,
)
from tests.multilayerai.testutils.asset_paths import get_test_asset_paths


def build_tiny_source_checkpoint(run_dir: str) -> str:
    dataset_path, refractive_indices_dir = get_test_asset_paths()
    configuration = TransformerInverseDesignerTrainingConfiguration(
        dataset_path=dataset_path,
        refractive_indices_dir=refractive_indices_dir,
        output_path=run_dir,
        cache_data=False,
        train_batch_size=4,
        eval_batch_size=4,
        num_epochs=1,
        num_workers=0,
        embedding_size=8,
        decoder_ff_hidden_dim=16,
        decoder_num_heads=2,
        num_decoder_blocks=1,
        max_seq_len=7,
        activation="relu",
        num_thickness_frequencies=3,
        use_layer_norm=True,
        transformer_norm_style="post",
        is_fanformer=False,
        num_encoder_blocks=0,
        encoder_num_heads=None,
        encoder_ff_hidden_dim=None,
        t_min_um=0.01,
        t_max_um=0.5,
        training_method="sft",
        learning_rate=1e-3,
        weight_decay=0.0,
        max_grad_norm=1.0,
        invalid_penalty=-1.0,
        unfinished_penalty=-1.0,
        ppo_epochs_per_iter=1,
        grpo_epochs_per_iter=1,
        dpo_epochs_per_iter=1,
        checkpoint_interval_epochs=1.0,
    )
    with RTADataset(
        dataset_path,
        cache_data=False,
        dataset_type=DatasetType.TRAIN,
        mode=RTADatasetMode.TARGETS,
    ) as dataset:
        model = TransformerInverseDesigner(
            num_tokens=dataset.num_tokens,
            embedding_size=configuration.embedding_size,
            padding_token_idx=dataset.padding_idx,
            start_of_structure_token_idx=dataset.start_of_structure_idx,
            end_of_structure_idx=dataset.end_of_structure_idx,
            air_material_idx=dataset.materials_to_indices["Air"],
            decoder_num_heads=configuration.decoder_num_heads,
            decoder_ff_hidden_dim=configuration.decoder_ff_hidden_dim,
            num_decoder_blocks=configuration.num_decoder_blocks,
            num_wavelengths=dataset.num_wavelengths,
            is_fanformer=False,
            rta_mean=np.zeros(3, dtype=np.float32),
            rta_std=np.ones(3, dtype=np.float32),
            num_thickness_frequencies=configuration.num_thickness_frequencies,
            t_min_um=configuration.t_min_um,
            t_max_um=configuration.t_max_um,
            max_seq_len=configuration.max_seq_len,
            activation=configuration.activation,
            use_layer_norm=configuration.use_layer_norm,
            transformer_norm_style=configuration.transformer_norm_style,
            num_encoder_blocks=0,
            encoder_num_heads=None,
            encoder_ff_hidden_dim=None,
        )
        with torch.no_grad():
            model.material_output_head[2].b[dataset.end_of_structure_idx] = 4.0

    checkpoint_path = os.path.join(run_dir, CHECKPOINT_FILENAME)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "configuration": asdict(configuration),
            "epoch": 0,
            "global_step": 0,
        },
        checkpoint_path,
    )
    return checkpoint_path

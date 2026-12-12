import argparse
import json
import os
import uuid
from collections import defaultdict
from dataclasses import asdict, replace
from typing import Any, Optional, List, Dict, Union

import torch
import tqdm
from numpy.typing import NDArray
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from multilayerai.configuration.transformer_rta_predictor_training_configuration import (
    TransformerRTAPredictorTrainingConfiguration,
)
from multilayerai.dataset import RTADataset, DatasetType
from multilayerai.evaluation.predictor_evaluation import (
    BEST_CHECKPOINT_FILENAME,
    evaluate_predictor_mse,
    evaluate_selected_predictor,
    mse_loss,
)
from multilayerai.training.predictor_selection import PredictorSelection
from multilayerai.model.transformer.transformer_rta_predictor import (
    DEFAULT_MAX_SEQ_LEN,
    TransformerRTAPredictor,
)
from multilayerai.training.per_target.metadata import (
    build_dataset_metadata,
    load_checkpoint_dataset_metadata,
    validate_dataset_metadata,
)
from multilayerai.utils.atomic import atomic_output_path

CHECKPOINT_FILENAME = "checkpoint.pth"
METRICS_FILENAME = "metrics.json"


def train_model(
    model: TransformerRTAPredictor,
    train_dataset: RTADataset,
    val_dataset: RTADataset,
    output_path: str,
    num_epochs: int,
    batch_size: int,
    validation_batch_size: int,
    optimizer: Optimizer,
    completed_epoch: int,
    early_stopping_epochs_threshold: int,
    training_losses: Dict[int, Union[List[float], List[NDArray[float]]]],
    validation_losses: Dict[int, Union[List[float], List[NDArray[float]]]],
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    configuration: Optional[TransformerRTAPredictorTrainingConfiguration] = None,
    early_stopping_state: Optional[dict] = None,
    selected_checkpoint: Optional[dict] = None,
) -> None:
    model = model.to(device)
    training_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    training_validation_loader = DataLoader(
        train_dataset,
        batch_size=validation_batch_size,
        shuffle=False,
        num_workers=0,
    )
    validation_loader = DataLoader(
        val_dataset,
        batch_size=validation_batch_size,
        shuffle=False,
        num_workers=0,
    )

    dataset_metadata = build_dataset_metadata(train_dataset)
    dataset_id = train_dataset.dataset_id
    if val_dataset.dataset_id != dataset_id:
        raise ValueError(
            "The VALIDATION dataset identity differs from the training dataset."
        )
    selection = PredictorSelection.restore(
        model, early_stopping_state, selected_checkpoint, completed_epoch
    )
    min_delta = (
        configuration.early_stopping_min_delta if configuration is not None else 0.0
    )
    no_improvement_epochs = (
        0 if early_stopping_state is None else early_stopping_state["stale_epochs"]
    )
    final_epoch = (
        completed_epoch
        if no_improvement_epochs > early_stopping_epochs_threshold
        else num_epochs
    )
    epoch = completed_epoch
    for epoch in range(completed_epoch + 1, final_epoch + 1):
        model.train()
        for batch_index, (materials, thicknesses, num_layers, rta) in enumerate(
            tqdm.tqdm(training_loader, desc=f"Epoch {epoch}/{num_epochs} - Training...")
        ):
            materials, thicknesses, rta = (
                materials.to(device),
                thicknesses.to(device),
                rta.to(device),
            )

            optimizer.zero_grad()
            rta_pred = model(materials, thicknesses)
            loss = mse_loss(rta_pred, rta, model.n_instances)
            if torch.any(loss.detach() > 100):
                debug_dir = os.path.join(output_path, "debug", uuid.uuid4().hex)
                os.makedirs(debug_dir, exist_ok=True)

                torch.save(
                    model.state_dict(),
                    os.path.join(debug_dir, "model_state_dict.pt"),
                )
                torch.save(
                    optimizer.state_dict(),
                    os.path.join(debug_dir, "optimizer_state_dict.pt"),
                )

                torch.save(
                    {
                        "materials": materials.detach().cpu(),
                        "thicknesses": thicknesses.detach().cpu(),
                        "num_layers": (
                            num_layers
                            if not isinstance(num_layers, torch.Tensor)
                            else num_layers.detach().cpu()
                        ),
                        "rta": rta.detach().cpu(),
                        "rta_pred": rta_pred.detach().cpu(),
                        "loss": loss.detach().cpu(),
                    },
                    os.path.join(debug_dir, "batch.pt"),
                )

                with open(os.path.join(debug_dir, "metadata.json"), "w") as f:
                    json.dump(
                        {
                            "epoch": epoch,
                            "batch_index": batch_index,
                            "loss_max": float(loss.detach().max().item()),
                            "loss_mean": float(loss.detach().mean().item()),
                            "device": device,
                        },
                        f,
                        indent=2,
                    )

                raise RuntimeError(
                    f"Encountered loss > 100. Debug artifacts written to {debug_dir}"
                )
            loss.sum().backward()
            optimizer.step()

        # Validation
        model.eval()
        val_loss = validate(
            validation_loader,
            model,
            validation_losses,
            epoch,
            num_epochs,
            "Validation",
            device,
        )

        train_loss = validate(
            training_validation_loader,
            model,
            training_losses,
            epoch,
            num_epochs,
            "Training",
            device,
        )

        header = f"========== Epoch {epoch}/{num_epochs} =========="
        print(header)
        print(f"Training loss(es): {train_loss}")
        print(f"Validation loss(es): {val_loss}")
        print("=" * len(header))

        if selection.update(model, val_loss, epoch, min_delta=min_delta):
            no_improvement_epochs = 0
        else:
            no_improvement_epochs += 1
        save_predictor_progress(
            output_path,
            model,
            optimizer,
            epoch,
            selection,
            no_improvement_epochs,
            dataset_metadata,
            dataset_id,
            configuration,
            training_losses,
            validation_losses,
        )
        if no_improvement_epochs > early_stopping_epochs_threshold:
            threshold = f" greater than {min_delta}" if min_delta else ""
            print(
                f"No validation loss improvement{threshold} for {no_improvement_epochs} epochs."
            )
            break

    if completed_epoch and epoch == completed_epoch:
        save_predictor_progress(
            output_path,
            model,
            optimizer,
            epoch,
            selection,
            no_improvement_epochs,
            dataset_metadata,
            dataset_id,
            configuration,
            training_losses,
            validation_losses,
        )
    if selection.complete:
        selected_payload = {
            **selection.checkpoint(),
            "dataset_id": dataset_id,
            "dataset_metadata": dataset_metadata,
        }
        if configuration is not None:
            selected_payload["configuration"] = asdict(configuration)
        with atomic_output_path(
            os.path.join(output_path, BEST_CHECKPOINT_FILENAME)
        ) as path:
            torch.save(selected_payload, path)
    if configuration is not None:
        evaluate_selected_predictor(
            model, selection, configuration, dataset_id, output_path, device
        )


def save_predictor_progress(
    output_path: str,
    model: TransformerRTAPredictor,
    optimizer: Optimizer,
    epoch: int,
    selection: PredictorSelection,
    stale_epochs: int,
    dataset_metadata: dict,
    dataset_id: str,
    configuration: TransformerRTAPredictorTrainingConfiguration | None,
    training_losses: dict,
    validation_losses: dict,
) -> None:
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "dataset_id": dataset_id,
        "dataset_metadata": dataset_metadata,
        "early_stopping": {
            "best_validation_loss": selection.validation_losses.tolist(),
            "patience_reference_loss": selection.patience_reference_losses.tolist(),
            "stale_epochs": stale_epochs,
        },
        "validation_selection": selection.checkpoint(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if configuration is not None:
        payload["configuration"] = asdict(configuration)
    # The resume checkpoint atomically commits both latest and selected weights.
    save_metrics(output_path, training_losses, validation_losses)
    with atomic_output_path(os.path.join(output_path, CHECKPOINT_FILENAME)) as path:
        torch.save(payload, path)


def validate(
    loader: DataLoader,
    model: TransformerRTAPredictor,
    losses_history: Dict[int, Union[List[float], List[NDArray[float]]]],
    epoch: int,
    num_epochs: int,
    dataset_tag: str,
    device: str,
) -> Union[float, NDArray[float]]:
    return evaluate_predictor_mse(
        loader,
        model,
        device,
        f"Epoch {epoch}/{num_epochs} - Evaluation - {dataset_tag} Dataset",
        losses_history[epoch],
    )


def save_metrics(
    output_path: str,
    training_losses: Dict[int, Union[List[float], List[NDArray[float]]]],
    validation_losses: Dict[int, Union[List[float], List[NDArray[float]]]],
) -> None:
    with (
        atomic_output_path(os.path.join(output_path, METRICS_FILENAME)) as path,
        open(path, "w") as f,
    ):
        json.dump(
            {
                "training_losses": training_losses,
                "validation_losses": validation_losses,
            },
            f,
        )


def validate_resume_configuration(
    checkpoint: Dict[str, Any],
    resume_dir: str,
    config: TransformerRTAPredictorTrainingConfiguration,
    dataset: RTADataset,
    *,
    inherit_activation: bool = False,
    inherit_position_embedding_type: bool = False,
) -> TransformerRTAPredictorTrainingConfiguration:
    saved = checkpoint.get("configuration")
    if saved is None:
        # Older checkpoints kept their configuration only in the run directory.
        with open(os.path.join(resume_dir, "configuration.json")) as file:
            saved = json.load(file)
    previous = TransformerRTAPredictorTrainingConfiguration.from_saved_dict(saved)
    if inherit_activation:
        config = replace(config, activation=previous.activation)
    if inherit_position_embedding_type:
        config = replace(
            config, position_embedding_type=previous.position_embedding_type
        )
    for field in (
        "embedding_size",
        "ff_hidden_dim",
        "num_heads",
        "num_encoder_blocks",
        "position_embedding_type",
        "activation",
        "use_layer_norm",
        "transformer_norm_style",
        "is_fanformer",
        "fan_p_ratio",
    ):
        original, requested = getattr(previous, field), getattr(config, field)
        if field == "num_encoder_blocks":
            original = original if isinstance(original, int) else list(original)
            requested = requested if isinstance(requested, int) else list(requested)
        if original != requested:
            raise ValueError(
                f"Checkpoint architecture mismatch for {field}: {original!r} != {requested!r}."
            )
    validate_dataset_metadata(
        build_dataset_metadata(dataset),
        load_checkpoint_dataset_metadata(checkpoint, previous.dataset_path),
    )
    return config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a forward model to predict R/T/A spectra from multilayer structures."
    )
    parser.add_argument(
        "--config-path",
        required=True,
        help="Path to a predictor training configuration JSON file.",
    )
    parser.add_argument(
        "--trust-legacy-checkpoint",
        action="store_true",
        help="Allow loading a trusted older predictor checkpoint containing pickled Python objects.",
    )
    args = parser.parse_args()
    with open(args.config_path) as f:
        settings = json.load(f)
    model_training_config = TransformerRTAPredictorTrainingConfiguration(**settings)

    with (
        RTADataset(
            model_training_config.dataset_path,
            cache_data=model_training_config.cache_data,
            dataset_type=DatasetType.TRAIN,
        ) as train_dataset,
        RTADataset(
            model_training_config.dataset_path,
            cache_data=model_training_config.cache_data,
            dataset_type=DatasetType.VALIDATION,
        ) as val_dataset,
    ):
        train_configured_predictor(
            model_training_config,
            train_dataset,
            val_dataset,
            trust_legacy_checkpoint=args.trust_legacy_checkpoint,
            inherit_activation="activation" not in settings,
            inherit_position_embedding_type="position_embedding_type" not in settings,
        )


def train_configured_predictor(
    model_training_config: TransformerRTAPredictorTrainingConfiguration,
    train_dataset: RTADataset,
    val_dataset: RTADataset,
    *,
    trust_legacy_checkpoint: bool,
    inherit_activation: bool,
    inherit_position_embedding_type: bool = False,
) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Sequences include the start, incident medium, substrate and end tokens.
    required_positions = train_dataset.max_layers + 4
    capacity = max(DEFAULT_MAX_SEQ_LEN, required_positions)
    resume_dir = model_training_config.resume_checkpoint_dir
    checkpoint = None
    if resume_dir is not None:
        checkpoint = torch.load(
            os.path.join(resume_dir, CHECKPOINT_FILENAME),
            map_location=device,
            weights_only=not trust_legacy_checkpoint,
        )
        if "model_state_dict" in checkpoint:
            model_state = checkpoint["model_state_dict"]
        else:
            model_state = checkpoint["model"].state_dict()
        model_training_config = validate_resume_configuration(
            checkpoint,
            resume_dir,
            model_training_config,
            train_dataset,
            inherit_activation=inherit_activation,
            inherit_position_embedding_type=inherit_position_embedding_type,
        )
        if model_training_config.position_embedding_type != "rope":
            table_key = (
                "positional_embedder.W"
                if model_training_config.position_embedding_type == "learned_absolute"
                else "positional_embedder._encoding"
            )
            capacity = model_state[table_key].shape[-2]
            if capacity < required_positions:
                raise ValueError(
                    f"Checkpoint positional capacity {capacity} cannot accommodate "
                    f"dataset sequences of length {required_positions}."
                )
        if checkpoint.get("dataset_id") not in (None, train_dataset.dataset_id):
            raise ValueError(
                "Cannot resume forward training with a different dataset identity."
            )

    model = TransformerRTAPredictor(
        num_tokens=train_dataset.num_tokens,
        max_seq_len=capacity,
        embedding_size=model_training_config.embedding_size,
        padding_token_idx=train_dataset.padding_idx,
        num_heads=model_training_config.num_heads,
        ff_hidden_dim=model_training_config.ff_hidden_dim,
        num_encoder_blocks=model_training_config.num_encoder_blocks,
        num_wavelengths=len(train_dataset.wavelengths_um),
        position_embedding_type=model_training_config.position_embedding_type,
        is_fanformer=model_training_config.is_fanformer,
        fan_p_ratio=model_training_config.fan_p_ratio,
        activation=model_training_config.activation,
        use_layer_norm=model_training_config.use_layer_norm,
        transformer_norm_style=model_training_config.transformer_norm_style,
    )
    model = model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=model_training_config.learning_rate,
        weight_decay=model_training_config.weight_decay,
    )
    completed_epoch = 0
    training_losses = defaultdict(list)
    validation_losses = defaultdict(list)

    if checkpoint is not None:
        model.load_state_dict(model_state)
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        else:
            optimizer.load_state_dict(checkpoint["optimizer"].state_dict())
        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        for group in optimizer.param_groups:
            group["lr"] = model_training_config.learning_rate
            group["weight_decay"] = model_training_config.weight_decay
        completed_epoch = checkpoint["epoch"]
        with open(
            os.path.join(model_training_config.resume_checkpoint_dir, METRICS_FILENAME)
        ) as f:
            metrics = json.load(f)
        training_losses.update(
            {
                int(k): v
                for k, v in metrics["training_losses"].items()
                if int(k) <= completed_epoch
            }
        )
        validation_losses.update(
            {
                int(k): v
                for k, v in metrics["validation_losses"].items()
                if int(k) <= completed_epoch
            }
        )

    output_path = os.path.join(model_training_config.output_path, uuid.uuid4().hex)
    os.makedirs(output_path, exist_ok=True)
    with open(os.path.join(output_path, "configuration.json"), "w") as f:
        json.dump(model_training_config.__dict__, f)

    train_model(
        model,
        train_dataset,
        val_dataset,
        output_path=output_path,
        num_epochs=model_training_config.num_epochs,
        batch_size=model_training_config.batch_size,
        validation_batch_size=model_training_config.validation_batch_size,
        optimizer=optimizer,
        completed_epoch=completed_epoch,
        training_losses=training_losses,
        validation_losses=validation_losses,
        early_stopping_epochs_threshold=model_training_config.early_stopping_epochs_threshold,
        device=device,
        configuration=model_training_config,
        early_stopping_state=(
            checkpoint.get("early_stopping") if checkpoint is not None else None
        ),
        selected_checkpoint=(
            checkpoint.get("validation_selection") if checkpoint is not None else None
        ),
    )


if __name__ == "__main__":
    main()

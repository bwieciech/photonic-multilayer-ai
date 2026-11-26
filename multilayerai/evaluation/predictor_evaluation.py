import json
import os
from typing import Any

import numpy as np
import torch
import tqdm
from numpy.typing import NDArray
from torch import Tensor
from torch.utils.data import DataLoader

from multilayerai.configuration.transformer_rta_predictor_training_configuration import (
    TransformerRTAPredictorTrainingConfiguration,
)
from multilayerai.dataset import DatasetType, RTADataset
from multilayerai.model.transformer.transformer_rta_predictor import (
    TransformerRTAPredictor,
)
from multilayerai.training.predictor_selection import PredictorSelection
from multilayerai.utils.atomic import atomic_output_path


BEST_CHECKPOINT_FILENAME = "best_checkpoint.pth"
TEST_METRICS_FILENAME = "test_metrics.json"


def mse_loss(y_pred: Tensor, y_true: Tensor, n_instances: int | None) -> Tensor:
    if n_instances is None:
        return torch.mean((y_true - y_pred) ** 2)
    return torch.mean((y_true - y_pred.permute(1, 0, 2, 3)) ** 2, dim=(1, 2, 3))


def evaluate_predictor_mse(
    loader: DataLoader,
    model: TransformerRTAPredictor,
    device: str,
    description: str,
    batch_losses: list | None = None,
) -> float | NDArray[np.floating]:
    total_loss = 0.0 if model.n_instances is None else np.zeros(model.n_instances)
    with torch.no_grad():
        for materials, thicknesses, _, rta in tqdm.tqdm(loader, desc=description):
            prediction = model(materials.to(device), thicknesses.to(device))
            loss = mse_loss(prediction, rta.to(device), model.n_instances).cpu()
            if batch_losses is not None:
                batch_losses.append(loss.tolist())
            values = loss.item() if model.n_instances is None else loss.numpy()
            total_loss += values * materials.size(0)
    return total_loss / len(loader.dataset)


def evaluate_selected_predictor(
    model: TransformerRTAPredictor,
    selection: PredictorSelection,
    configuration: TransformerRTAPredictorTrainingConfiguration,
    dataset_id: str,
    output_path: str,
    device: str,
) -> None:
    if not configuration.evaluate_test_on_finish:
        return
    dataset_path = configuration.dataset_path
    if DatasetType.TEST not in RTADataset.available_splits(dataset_path):
        print("Skipping final evaluation because the dataset has no TEST split.")
        return
    if not selection.complete:
        print(
            "Skipping final TEST evaluation because validation-selected weights are unavailable."
        )
        return
    with RTADataset(
        dataset_path, cache_data=False, dataset_type=DatasetType.TEST
    ) as dataset:
        if dataset.dataset_id != dataset_id:
            raise ValueError(
                "The TEST dataset identity differs from the training dataset."
            )
        if not len(dataset):
            print("Skipping final evaluation because the TEST split is empty.")
            return
        report = {
            "split": DatasetType.TEST.name,
            "dataset_path": dataset_path,
            "dataset_id": dataset_id,
            "num_rows": len(dataset),
            "checkpoint": BEST_CHECKPOINT_FILENAME,
            "checkpoint_id": selection.checkpoint_id,
            "selected_epochs": selection.epochs.tolist(),
            "first_selection_epoch": selection.first_epoch,
            "validation_mse": selection.validation_losses.tolist(),
        }
        metrics = previous_test_metrics(configuration.resume_checkpoint_dir, report)
        if metrics is None:
            model.load_state_dict(selection.weights)
            model.eval()
            loader = DataLoader(
                dataset, batch_size=configuration.validation_batch_size, shuffle=False
            )
            loss = evaluate_predictor_mse(
                loader, model, device, "Evaluation - TEST Dataset"
            )
            metrics = {"mse": np.asarray(loss).tolist()}
        report["metrics"] = metrics
    with atomic_output_path(
        os.path.join(output_path, TEST_METRICS_FILENAME)
    ) as temporary:
        with open(temporary, "w") as writer:
            json.dump(report, writer, indent=2, allow_nan=False)


def previous_test_metrics(
    resume_dir: str | None, expected: dict[str, Any]
) -> dict[str, Any] | None:
    if resume_dir is None:
        return None
    try:
        with open(os.path.join(resume_dir, TEST_METRICS_FILENAME)) as reader:
            previous = json.load(reader)
    except FileNotFoundError:
        return None
    if all(previous.get(key) == value for key, value in expected.items()):
        return previous.get("metrics")
    return None

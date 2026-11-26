import hashlib
import json
import logging
import math
import os
from typing import Any

import torch
from torch.utils.data import DataLoader

from multilayerai.configuration.transformer_inverse_designer_training_configuration import (
    TransformerInverseDesignerTrainingConfiguration,
)
from multilayerai.dataset import DatasetType, RTADataset, RTADatasetMode
from multilayerai.evaluation.spectrum_overlap import audit_upstream_overlap
from multilayerai.model.abstract_inverse_designer import AbstractInverseDesigner
from multilayerai.training.wrappers.abstract_inverse_designer_training_wrapper import (
    AbstractInverseDesignerTrainingWrapper,
)
from multilayerai.utils.atomic import atomic_output_path
from multilayerai.utils.checkpoint_loading import (
    load_checkpoint_file,
    normalize_state_dict_keys,
)


def previous_test_report(
    previous_run: str | None, checkpoint_hash: str, dataset_id: str
) -> dict[str, Any]:
    if previous_run is None:
        return {}
    try:
        with open(os.path.join(previous_run, "test_metrics.json")) as file:
            report = json.load(file)
    except FileNotFoundError:
        return {}
    if (
        report.get("checkpoint_sha256") == checkpoint_hash
        and report.get("dataset_id") == dataset_id
    ):
        return report
    return {}


def evaluate_selected_checkpoint(
    config: TransformerInverseDesignerTrainingConfiguration,
    model: AbstractInverseDesigner,
    wrapper: AbstractInverseDesignerTrainingWrapper,
    mode: RTADatasetMode,
    metadata: dict[str, Any],
    run_dir: str,
    logger: logging.Logger,
    previous_run: str | None = None,
) -> None:
    if not config.evaluate_test_on_finish:
        return
    path = metadata["dataset_path"]
    if DatasetType.TEST not in RTADataset.available_splits(path):
        logger.info("Skipping final evaluation because the dataset has no TEST split.")
        return
    checkpoint_path = os.path.join(run_dir, "best_checkpoint.pth")
    with RTADataset(
        path, cache_data=False, dataset_type=DatasetType.TEST, mode=mode
    ) as dataset:
        if dataset.dataset_id != metadata["dataset_id"]:
            raise ValueError(
                "The TEST dataset identity differs from the training dataset."
            )
        if not len(dataset):
            logger.info("Skipping final evaluation because TEST is empty.")
            return
        if not os.path.isfile(checkpoint_path):
            logger.warning(
                "Final TEST evaluation requires the missing best_checkpoint.pth."
            )
            return
        with open(checkpoint_path, "rb") as file:
            fingerprint = hashlib.file_digest(file, "sha256").hexdigest()
        report = previous_test_report(previous_run, fingerprint, metadata["dataset_id"])
        if not report:
            checkpoint = load_checkpoint_file(checkpoint_path, map_location="cpu")
            reward = checkpoint["best_validation_reward"]
            if reward is None or not math.isfinite(reward):
                logger.warning(
                    "Skipping TEST because no finite validation reward selected a checkpoint."
                )
                return
            model.load_state_dict(
                normalize_state_dict_keys(checkpoint["model_state_dict"])
            )
            selected_epoch = checkpoint["epoch"]
            del checkpoint
            model.eval()
            loader = DataLoader(
                dataset, batch_size=config.eval_batch_size, shuffle=False
            )
            with torch.no_grad():
                result = wrapper.evaluate(model=model, dataloader=loader, split="test")
            report = dict(
                split="TEST",
                num_rows=len(dataset),
                epoch=selected_epoch,
                best_validation_reward=reward,
                test_reward=result.validation_reward,
                loss=result.loss,
                metrics=result.metrics,
                checkpoint_sha256=fingerprint,
                dataset_id=metadata["dataset_id"],
                training_method=config.training_method,
                reward_mode=config.reward_mode,
                tmm_backend=config.tmm_backend,
            )
        upstream = metadata.get("upstream_datasets", {})
        audited = {
            item["dataset_path"]: item["dataset_id"]
            for item in report.get("upstream_overlap", [])
            if item["status"] in ("clear", "overlap_found")
        }
        if "upstream_overlap" not in report or audited != upstream:
            report["upstream_overlap"] = audit_upstream_overlap(
                path, upstream, expected_test_id=metadata["dataset_id"]
            )
        report.update(dataset_path=path, checkpoint="best_checkpoint.pth")
        with atomic_output_path(
            os.path.join(run_dir, "test_metrics.json")
        ) as temporary:
            with open(temporary, "w") as file:
                json.dump(report, file, indent=2, allow_nan=False)
        logger.info(
            "Final TEST result covers %d rows using checkpoint epoch %d.",
            len(dataset),
            report["epoch"],
        )

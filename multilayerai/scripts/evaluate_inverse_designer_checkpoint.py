import argparse
import json
import os
from typing import Any, Dict

import torch
from torch.utils.data import DataLoader

from multilayerai.utils.atomic import atomic_output_path
from multilayerai.dataset import DatasetType, RTADataset, RTADatasetMode
from multilayerai.evaluation.spectrum_overlap import (
    audit_upstream_overlap,
    inherited_datasets,
)
from multilayerai.utils.checkpoint_loading import load_checkpoint_file
from multilayerai.evaluation.checkpoint_evaluation import (
    build_evaluation_wrapper,
    build_model_from_state,
    checkpoint_dataset_path,
    load_run_configuration,
)


def evaluate_checkpoint(
    run_dir: str,
    dataset_path: str,
    split: str,
    checkpoint_filename: str,
    batch_size: int,
    max_batches: int,
    decode: str,
    seed: int,
) -> Dict[str, Any]:
    if max_batches < 0:
        raise ValueError("max_batches must be non-negative.")
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = load_run_configuration(run_dir, checkpoint_filename)
    with RTADataset(
        dataset_path,
        cache_data=False,
        dataset_type=DatasetType[split],
        mode=RTADatasetMode.TARGETS,
    ) as dataset:
        if not len(dataset):
            raise ValueError(f"Cannot evaluate an empty {split} split.")
        checkpoint_path = os.path.join(run_dir, checkpoint_filename)
        checkpoint = load_checkpoint_file(checkpoint_path, map_location="cpu")
        model = build_model_from_state(config, dataset, device, checkpoint)
        wrapper = build_evaluation_wrapper(config, model, dataset, max_batches)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        with torch.no_grad():
            validation_reward, metrics = wrapper._evaluate_rewards(
                model=model, dataloader=dataloader, greedy=(decode == "greedy")
            )
        split_metrics = {"validation_reward": validation_reward}
        if split == "TEST":
            identity = dataset.dataset_id
            references = inherited_datasets(
                checkpoint,
                checkpoint_dataset_path(config, checkpoint),
                os.path.realpath(dataset_path),
                identity,
            )
            split_metrics = {
                "dataset_id": identity,
                "epoch": checkpoint.get("epoch"),
                "upstream_overlap": audit_upstream_overlap(
                    dataset_path, references, expected_test_id=identity
                ),
                "test_reward": validation_reward,
            }
    return {
        "run_dir": run_dir,
        "checkpoint": checkpoint_filename,
        "dataset_path": dataset_path,
        "split": split,
        "decode": decode,
        "kv_cache": model.uses_kv_cache(),
        "seed": seed,
        "training_method": config.training_method,
        "is_fanformer": config.is_fanformer,
        "position_embedding_type": config.position_embedding_type,
        "tmm_backend_trained_with": config.tmm_backend,
        "reward_mode_trained_with": config.reward_mode,
        "evaluation_tmm_backend": "vectorized",
        "evaluation_reward_mode": "l1",
        "embedding_size": config.embedding_size,
        "num_decoder_blocks": config.num_decoder_blocks,
        "num_encoder_blocks": config.num_encoder_blocks,
        "learning_rate": config.learning_rate,
        "num_rows": int(metrics["num_examples"]),
        "reward": validation_reward,
        **split_metrics,
        "metrics": {key: float(value) for key, value in metrics.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Re-evaluate a trained inverse-designer checkpoint on a dataset "
            "split with greedy or stochastic decoding and TMM re-simulation."
        )
    )
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--dataset-path", type=str, required=True)
    parser.add_argument(
        "--split", choices=[split.name for split in DatasetType], default="VALIDATION"
    )
    parser.add_argument(
        "--checkpoint-filename", type=str, default="best_checkpoint.pth"
    )
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument(
        "--max-batches",
        type=int,
        default=0,
        help="0 evaluates the entire split.",
    )
    parser.add_argument("--decode", choices=["greedy", "stochastic"], default="greedy")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    payload = evaluate_checkpoint(
        run_dir=args.run_dir,
        dataset_path=args.dataset_path,
        split=args.split,
        checkpoint_filename=args.checkpoint_filename,
        batch_size=args.batch_size,
        max_batches=args.max_batches,
        decode=args.decode,
        seed=args.seed,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with atomic_output_path(args.output) as temporary, open(temporary, "w") as file:
        json.dump(payload, file, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()

import argparse
import json
import os
from typing import Any, Dict

import torch
from torch.utils.data import DataLoader

from multilayerai.utils.atomic import atomic_output_path
from multilayerai.dataset import DatasetType, RTADataset, RTADatasetMode
from multilayerai.evaluation.checkpoint_evaluation import (
    build_evaluation_wrapper,
    build_model_from_checkpoint,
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
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = load_run_configuration(run_dir, checkpoint_filename)
    with RTADataset(
        dataset_path,
        False,
        DatasetType[split],
        mode=RTADatasetMode.TARGETS,
    ) as dataset:
        checkpoint_path = os.path.join(run_dir, checkpoint_filename)
        model = build_model_from_checkpoint(config, dataset, checkpoint_path, device)
        wrapper = build_evaluation_wrapper(config, model, dataset, max_batches)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        with torch.no_grad():
            validation_reward, metrics = wrapper._evaluate_rewards(
                model=model, dataloader=dataloader, greedy=(decode == "greedy")
            )
    return {
        "run_dir": run_dir,
        "checkpoint": checkpoint_filename,
        "dataset_path": dataset_path,
        "split": split,
        "decode": decode,
        "seed": seed,
        "training_method": config.training_method,
        "is_fan": config.is_fan,
        "tmm_backend_trained_with": config.tmm_backend,
        "reward_mode_trained_with": config.reward_mode,
        "evaluation_tmm_backend": "vectorized",
        "evaluation_reward_mode": "l1",
        "embedding_size": config.embedding_size,
        "num_decoder_blocks": config.num_decoder_blocks,
        "num_encoder_blocks": config.num_encoder_blocks,
        "learning_rate": config.learning_rate,
        "validation_reward": validation_reward,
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
        "--split", choices=["TRAIN", "VALIDATION"], default="VALIDATION"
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

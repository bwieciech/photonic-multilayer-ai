import argparse
import logging
import sys
from typing import List, Optional, Tuple

from multilayerai.training.per_target.configuration import (
    FINE_TUNING_METHODS,
    REWARD_MODES,
    PerTargetFineTuningConfiguration,
    resolve_device,
    resolve_learning_rate,
)
from multilayerai.training.per_target.runner import run_per_target_fine_tuning
from multilayerai.utils.logging import create_logger


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune a checkpoint on selected HDF5 target spectra using "
            "DPO, PPO, or GRPO. --kl-beta maps to dpo_beta for DPO and "
            "grpo_beta for GRPO; PPO retains its configured ppo_target_kl. "
            "Material-logit temperature cycles through 0.7, 1.0, and 1.3, "
            "while thicknesses keep the inherited bounded Beta sampler."
        )
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--method", required=True, choices=FINE_TUNING_METHODS)
    parser.add_argument(
        "--target-index",
        type=int,
        action="append",
        required=True,
        help="Zero-based row in the selected dataset split. Repeat to tune each target independently.",
    )
    parser.add_argument(
        "--target-split", choices=("train", "validation"), default="train"
    )
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--kl-beta", type=float, default=0.05)
    parser.add_argument("--max-iterations", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reward-mode", choices=REWARD_MODES, default="l1")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--save-checkpoint", action="store_true")
    return parser


def parse_configuration(
    arguments: Optional[List[str]] = None,
) -> PerTargetFineTuningConfiguration:
    namespace = build_argument_parser().parse_args(arguments)
    return PerTargetFineTuningConfiguration(
        run_dir=str(namespace.run_dir),
        method=namespace.method,
        target_indices=tuple(namespace.target_index),
        target_split=namespace.target_split,
        dataset_path=str(namespace.dataset_path),
        output_dir=str(namespace.output_dir),
        group_size=int(namespace.group_size),
        learning_rate=resolve_learning_rate(
            method=namespace.method, learning_rate=namespace.learning_rate
        ),
        kl_beta=float(namespace.kl_beta),
        max_iterations=int(namespace.max_iterations),
        seed=int(namespace.seed),
        reward_mode=namespace.reward_mode,
        device=resolve_device(namespace.device),
        save_checkpoint=bool(namespace.save_checkpoint),
    )


def main(arguments: Optional[List[str]] = None) -> Tuple[str, ...]:
    configuration = parse_configuration(arguments)
    logger = create_logger(level=logging.INFO, stream=sys.stdout)
    output_paths = run_per_target_fine_tuning(
        configuration=configuration,
        logger=logger,
    )
    for output_path in output_paths:
        logger.info("Wrote %s", output_path)
    return output_paths


def cli() -> None:
    main()


if __name__ == "__main__":
    cli()

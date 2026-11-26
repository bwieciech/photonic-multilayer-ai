import argparse
import os
import subprocess
import sys

from multilayerai.evaluation.experiment_runs import pick_run_id
from multilayerai.dataset.dataset_type import DatasetType


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, OverflowError):
        return False
    except PermissionError:
        return True
    return True


def experiment_is_training(logs_dir: str, name: str) -> bool:
    pid_path = os.path.join(logs_dir, f"{name}.pid")
    try:
        with open(pid_path, "r") as file:
            content = file.read().strip()
    except FileNotFoundError:
        return False
    return content.isascii() and content.isdecimal() and pid_alive(int(content))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the best checkpoint of every experiment under a runs "
            "root on a dataset split. Each evaluation runs in a subprocess so "
            "GPU memory is fully released between checkpoints."
        )
    )
    parser.add_argument("--runs-root", type=str, required=True)
    parser.add_argument("--dataset-path", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument(
        "--split", choices=[split.name for split in DatasetType], default="VALIDATION"
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        help="Defaults to all TEST batches or 64 batches for other splits.",
    )
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--decode", choices=["greedy", "stochastic"], default="greedy")
    parser.add_argument("--name-filter", type=str, default="")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip an experiment when its output JSON already exists.",
    )
    parser.add_argument("--skip-active", action="store_true")
    parser.add_argument("--logs-dir", type=str, default=None)
    args = parser.parse_args()
    if args.skip_active and args.logs_dir is None:
        parser.error("--skip-active requires --logs-dir to locate training PID files")

    os.makedirs(args.output_dir, exist_ok=True)
    for name in sorted(os.listdir(args.runs_root)):
        experiment_dir = os.path.join(args.runs_root, name)
        if not os.path.isdir(experiment_dir):
            continue
        if args.name_filter and args.name_filter not in name:
            continue
        suffix = "" if args.split == "VALIDATION" else f".{args.split.lower()}"
        output_path = os.path.join(args.output_dir, f"{name}{suffix}.json")
        if args.skip_existing and os.path.isfile(output_path):
            continue
        if (
            args.skip_active
            and args.logs_dir is not None
            and experiment_is_training(args.logs_dir, name)
        ):
            print(f"skip {name}: still training", flush=True)
            continue
        run_id = pick_run_id(experiment_dir)
        if run_id is None:
            print(f"skip {name}: no finished run with checkpoint", flush=True)
            continue
        print(f"evaluating {name} ({run_id[:8]})", flush=True)
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "multilayerai.scripts.evaluate_inverse_designer_checkpoint",
                "--run-dir",
                os.path.join(experiment_dir, run_id),
                "--dataset-path",
                args.dataset_path,
                "--split",
                args.split,
                "--batch-size",
                str(args.batch_size),
                "--max-batches",
                str(
                    args.max_batches
                    if args.max_batches is not None
                    else (0 if args.split == "TEST" else 64)
                ),
                "--decode",
                args.decode,
                "--output",
                output_path,
            ],
            stdout=subprocess.DEVNULL,
        )


if __name__ == "__main__":  # pragma: no cover
    main()

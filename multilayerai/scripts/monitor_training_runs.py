import argparse
import os

from multilayerai.evaluation.experiment_runs import (
    convergence_status,
    load_metrics_entries,
)


def summarize_experiment(name: str, experiment_dir: str, patience: int) -> str:
    run_ids = [
        entry
        for entry in sorted(os.listdir(experiment_dir))
        if os.path.isdir(os.path.join(experiment_dir, entry))
    ]
    lines = []
    for run_id in run_ids:
        run_dir = os.path.join(experiment_dir, run_id)
        entries = load_metrics_entries(run_dir)
        evaluated = [
            (entry["epoch"], float(reward))
            for entry in entries
            if (reward := entry.get("validation", {}).get("validation_reward"))
            is not None
        ]
        rewards = [reward for _, reward in evaluated]
        latest = (
            entries[-1].get("validation", {}).get("validation_reward")
            if entries
            else None
        )
        best = max(rewards) if rewards else None
        status = convergence_status(
            rewards, patience, epochs=[epoch for epoch, _ in evaluated]
        )
        latest_epoch = entries[-1]["epoch"] if entries else -1
        latest_text = f"{latest:.4f}" if latest is not None else "n/a"
        best_text = f"{best:.4f}" if best is not None else "n/a"
        lines.append(
            f"{name} [{run_id[:8]}] epochs={latest_epoch + 1} "
            f"last_reward={latest_text} best={best_text} :: {status}"
        )
    if len(lines) == 0:
        lines.append(f"{name} :: no run directories yet")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Print a one-line status per training run under a runs root."
    )
    parser.add_argument("--runs-root", type=str, required=True)
    parser.add_argument("--patience", type=int, default=3)
    args = parser.parse_args()

    experiment_names = sorted(
        entry
        for entry in os.listdir(args.runs_root)
        if os.path.isdir(os.path.join(args.runs_root, entry))
    )
    for name in experiment_names:
        print(
            summarize_experiment(
                name, os.path.join(args.runs_root, name), args.patience
            )
        )


if __name__ == "__main__":  # pragma: no cover
    main()

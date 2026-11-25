import json
import os
from typing import Any, Dict, List, Optional


def load_metrics_entries(run_dir: str) -> List[Dict[str, Any]]:
    metrics_path = os.path.join(run_dir, "metrics.json")
    if not os.path.isfile(metrics_path):
        return []
    with open(metrics_path, "r") as file:
        return json.load(file).get("entries", [])


def extract_validation_rewards(entries: List[Dict[str, Any]]) -> List[float]:
    rewards = []
    for entry in entries:
        reward = entry.get("validation", {}).get("validation_reward")
        if reward is not None:
            rewards.append(float(reward))
    return rewards


def _run_best_reward(run_dir: str, checkpoint_filename: str) -> Optional[float]:
    checkpoint_path = os.path.join(run_dir, checkpoint_filename)
    # A resumed run can copy a best checkpoint from before its metrics log starts.
    if (
        checkpoint_filename == "best_checkpoint.pth"
        and os.path.isfile(os.path.join(run_dir, "resume_overrides.json"))
        and os.path.isfile(checkpoint_path)
    ):
        from multilayerai.utils.checkpoint_loading import load_checkpoint_file

        recorded = load_checkpoint_file(checkpoint_path, map_location="cpu").get(
            "best_validation_reward"
        )
        if recorded is not None:
            return float(recorded)
    return max(extract_validation_rewards(load_metrics_entries(run_dir)), default=None)


def best_validation_reward(experiment_dir: str) -> Optional[float]:
    best: Optional[float] = None
    for run_id in sorted(os.listdir(experiment_dir)):
        run_dir = os.path.join(experiment_dir, run_id)
        if not os.path.isdir(run_dir):
            continue
        score = _run_best_reward(run_dir, "best_checkpoint.pth")
        if score is not None and (best is None or score > best):
            best = score
    return best


def pick_run_id(
    experiment_dir: str, checkpoint_filename: str = "best_checkpoint.pth"
) -> Optional[str]:
    best = None
    best_reward = None
    for run_id in sorted(os.listdir(experiment_dir)):
        run_dir = os.path.join(experiment_dir, run_id)
        if not os.path.isdir(run_dir):
            continue
        if not os.path.isfile(os.path.join(run_dir, checkpoint_filename)):
            continue
        run_best = _run_best_reward(run_dir, checkpoint_filename)
        if run_best is None:
            continue
        if best_reward is None or run_best > best_reward:
            best_reward = run_best
            best = run_id
    return best


def epochs_since_best(rewards: List[float]) -> Optional[int]:
    if len(rewards) == 0:
        return None
    best_index = max(range(len(rewards)), key=lambda index: rewards[index])
    return len(rewards) - 1 - best_index


def should_stop(rewards: List[float], patience: int, min_epochs: int) -> Optional[str]:
    if len(rewards) < min_epochs:
        return None
    stale_epochs = epochs_since_best(rewards)
    if stale_epochs is not None and stale_epochs >= patience:
        best_index = len(rewards) - 1 - stale_epochs
        return (
            f"converged: best epoch {best_index}, "
            f"{stale_epochs} evals without improvement"
        )
    return None


def convergence_status(
    rewards: List[float], patience: int, epochs: Optional[List[int]] = None
) -> str:
    if len(rewards) == 0:
        return "no-eval-yet"
    stale_epochs = epochs_since_best(rewards)
    best_index = len(rewards) - 1 - stale_epochs
    if stale_epochs >= patience:
        return f"CONVERGED (no improvement for {stale_epochs} evals)"
    if len(rewards) >= 3 and rewards[-1] < rewards[0] and rewards[-1] < -0.9:
        return "DIVERGING?"
    best_epoch = epochs[best_index] if epochs is not None else best_index
    return f"improving/active (best@{best_epoch}, {stale_epochs} since best)"

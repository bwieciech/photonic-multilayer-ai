import math
from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import torch

FineTuningMethod = Literal["dpo", "ppo", "grpo"]
RewardMode = Literal["l1", "shape_aware", "band_contrast"]

FINE_TUNING_METHODS: Tuple[str, ...] = ("dpo", "ppo", "grpo")
REWARD_MODES: Tuple[str, ...] = ("l1", "shape_aware", "band_contrast")


@dataclass(frozen=True)
class PerTargetFineTuningConfiguration:
    run_dir: str
    method: FineTuningMethod
    target_indices: Tuple[int, ...]
    dataset_path: str
    output_dir: str
    group_size: int
    learning_rate: float
    kl_beta: float
    max_iterations: int
    seed: int
    reward_mode: RewardMode
    device: str
    save_checkpoint: bool
    target_split: Literal["train", "validation"] = "train"

    def __post_init__(self) -> None:
        if len(self.run_dir) == 0:
            raise ValueError("run_dir must not be empty.")
        if self.method not in FINE_TUNING_METHODS:
            raise ValueError(f"method must be one of {FINE_TUNING_METHODS}.")
        if not self.target_indices:
            raise ValueError("target_indices must not be empty.")
        if any(type(index) is not int or index < 0 for index in self.target_indices):
            raise ValueError("target_indices must contain nonnegative integers.")
        if len(set(self.target_indices)) != len(self.target_indices):
            raise ValueError("target_indices must be unique.")
        if self.target_split not in {"train", "validation"}:
            raise ValueError("target_split must be 'train' or 'validation'.")
        if len(self.dataset_path) == 0:
            raise ValueError("dataset_path must not be empty.")
        if len(self.output_dir) == 0:
            raise ValueError("output_dir must not be empty.")
        if self.group_size < 2:
            raise ValueError("group_size must be >= 2.")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be finite and > 0.")
        if not math.isfinite(self.kl_beta) or self.kl_beta <= 0.0:
            raise ValueError("kl_beta must be finite and > 0.")
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be > 0.")
        if self.seed < 0:
            raise ValueError("seed must be >= 0.")
        if self.reward_mode not in REWARD_MODES:
            raise ValueError(f"reward_mode must be one of {REWARD_MODES}.")
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("device must resolve to 'cpu' or 'cuda'.")


def resolve_learning_rate(method: str, learning_rate: Optional[float]) -> float:
    if method not in FINE_TUNING_METHODS:
        raise ValueError(f"method must be one of {FINE_TUNING_METHODS}.")
    if learning_rate is not None:
        if not math.isfinite(learning_rate) or learning_rate <= 0.0:
            raise ValueError("learning_rate must be finite and > 0.")
        return float(learning_rate)
    if method == "dpo":
        return 1e-5
    return 1e-4


def resolve_device(device: Optional[str]) -> str:
    if device is None or device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device not in {"cpu", "cuda"}:
        raise ValueError("device must be 'auto', 'cpu', or 'cuda'.")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available.")
    return device

import numpy as np
import torch
from numpy.typing import NDArray

from multilayerai.training.reward_scores import RewardScores
from multilayerai.utils.tmm import (
    compute_l1_reward,
    compute_reward,
    finite_spectrum_mask,
)


def score_simulated_spectra(
    target_rta: NDArray[float],
    simulated_rta: NDArray[float],
    non_finite_reward: float,
    reward_mode: str,
    l1_weight: float,
    shape_weight: float,
    band_weight: float,
) -> RewardScores:
    target_array = np.asarray(target_rta, dtype=np.float64)
    simulated_array = np.asarray(simulated_rta, dtype=np.float64)
    # Deep opaque stacks can overflow the transfer-matrix product; a NaN reward
    # would poison the whole policy update, so such rows score like invalid ones.
    is_finite = finite_spectrum_mask(simulated_array)
    configured_rewards = np.full(is_finite.shape, non_finite_reward, dtype=np.float64)
    l1_rewards = np.full(is_finite.shape, np.nan, dtype=np.float64)
    if np.any(is_finite):
        configured_rewards[is_finite] = compute_reward(
            target_array[is_finite],
            simulated_array[is_finite],
            reward_mode=reward_mode,
            l1_weight=l1_weight,
            shape_weight=shape_weight,
            band_weight=band_weight,
        )
        l1_rewards[is_finite] = compute_l1_reward(
            target_array[is_finite], simulated_array[is_finite]
        )
    return RewardScores(
        configured_rewards=torch.as_tensor(configured_rewards, dtype=torch.float32),
        l1_rewards=torch.as_tensor(l1_rewards, dtype=torch.float32),
        is_finite=torch.as_tensor(is_finite, dtype=torch.bool),
        batch_size=[int(is_finite.shape[0])],
    )

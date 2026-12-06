import numpy as np
from numpy.typing import NDArray


def pairwise_mean_absolute_differences(
    queries: NDArray[np.floating], others: NDArray[np.floating]
) -> NDArray[np.float64]:
    queries = queries.reshape(len(queries), 1, -1).astype(np.float64)
    others = others.reshape(1, len(others), -1).astype(np.float64)
    return np.abs(queries - others).mean(axis=2)

import numpy as np
from numpy.typing import NDArray


def cosine_similarity(v1: NDArray[float], v2: NDArray[float]) -> float:
    if np.linalg.norm(v1) == 0 or np.linalg.norm(v2) == 0:
        return 0.0
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))


def normalize(v: NDArray[float]) -> NDArray[float]:
    norm = np.linalg.norm(v)
    if norm == 0:
        return v
    return v / norm

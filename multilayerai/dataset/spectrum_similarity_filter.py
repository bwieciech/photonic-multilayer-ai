import math
from numbers import Real

import faiss
import numpy as np
from numpy.typing import NDArray

COMPARISON_BLOCK_SIZE = 512


def validate_min_mean_absolute_difference(threshold: float) -> None:
    if (
        not isinstance(threshold, Real)
        or isinstance(threshold, bool)
        or not 0 <= threshold <= 1
    ):
        raise ValueError("min_mean_absolute_difference must be a number in [0, 1].")


def raw_spectrum_vectors(spectra: NDArray[np.floating]) -> NDArray[np.float32]:
    return np.asarray(spectra, dtype=np.float32).reshape(
        len(spectra), math.prod(spectra.shape[1:])
    )


def _finite_vectors(spectra: NDArray[np.floating]) -> NDArray[np.float32]:
    vectors = raw_spectrum_vectors(spectra)
    if not np.isfinite(vectors).all():
        raise ValueError("Spectrum similarity requires finite R/T/A values.")
    return vectors


class SpectrumSimilarityFilter:
    def __init__(self, num_values: int, threshold: float) -> None:
        validate_min_mean_absolute_difference(threshold)
        self.index = faiss.IndexFlat(num_values, faiss.METRIC_L1)
        self.threshold = float(threshold)
        # FAISS reports summed absolute differences, so the cutoff on the mean
        # scales with the row length.
        self._cutoff = self.threshold * num_values
        # Summing num_values float32 differences rounds the total by a relative
        # error below num_values * epsilon; the factor of 4 leaves headroom.
        self._margin = 4 * num_values * float(np.finfo(np.float32).eps) * self._cutoff

    def add_references(self, spectra: NDArray[np.floating]) -> None:
        self.index.add(_finite_vectors(spectra))

    def matches(self, spectra: NDArray[np.floating]) -> NDArray[np.bool_]:
        return self._matches(_finite_vectors(spectra))

    def _matches(self, vectors: NDArray[np.float32]) -> NDArray[np.bool_]:
        if not self.index.ntotal or not len(vectors) or self.threshold == 0:
            return np.zeros(len(vectors), dtype=bool)
        distances = self.index.search(vectors, 1)[0][:, 0].astype(np.float64)
        matched = distances < self._cutoff
        uncertain = np.abs(distances - self._cutoff) <= self._margin
        for row in np.flatnonzero(uncertain):
            matched[row] = self._has_closer_reference(vectors[row])
        return matched

    def _has_closer_reference(self, vector: NDArray[np.float32]) -> bool:
        # Near the cutoff, roundoff can also change which reference FAISS ranks first.
        count = 1
        while True:
            count = min(2 * count, self.index.ntotal)
            distances, neighbors = self.index.search(vector[None, :], count)
            candidates = neighbors[0][distances[0] <= self._cutoff + self._margin]
            references = self.index.reconstruct_batch(candidates)
            if any(self._is_closer(vector, reference) for reference in references):
                return True
            if len(candidates) < count or count == self.index.ntotal:
                return False

    def _is_closer(
        self, first: NDArray[np.float32], second: NDArray[np.float32]
    ) -> bool:
        # fsum rounds the exact total once, so its sign is correct even at an exact tie.
        high = np.maximum(first, second).astype(np.float64)
        low = np.minimum(first, second).astype(np.float64)
        cutoff = np.full(len(high), self.threshold)
        return math.fsum(np.concatenate((high, -low, -cutoff)).tolist()) < 0

    def _within_batch_matches(self, vectors: NDArray[np.float32]) -> NDArray[np.bool_]:
        if self.threshold == 0:
            return np.zeros((len(vectors), len(vectors)), dtype=bool)
        distances = faiss.pairwise_distances(
            vectors, vectors, metric=faiss.METRIC_L1
        ).astype(np.float64)
        matches = distances < self._cutoff
        uncertain = np.triu(np.abs(distances - self._cutoff) <= self._margin, k=1)
        for row, column in zip(*np.nonzero(uncertain)):
            matches[row, column] = self._is_closer(vectors[row], vectors[column])
        return matches

    def accept_group(self, spectra: NDArray[np.floating]) -> bool:
        vectors = _finite_vectors(spectra)
        if self._matches(vectors).any():
            return False
        if np.triu(self._within_batch_matches(vectors), k=1).any():
            return False
        self.index.add(vectors)
        return True

    def accept(self, spectra: NDArray[np.floating]) -> NDArray[np.bool_]:
        accepted = np.zeros(len(spectra), dtype=bool)
        for start in range(0, len(spectra), COMPARISON_BLOCK_SIZE):
            block = slice(start, start + COMPARISON_BLOCK_SIZE)
            vectors = _finite_vectors(spectra[block])
            positions = np.flatnonzero(~self._matches(vectors))
            similar = self._within_batch_matches(vectors[positions])
            keep = np.ones(len(positions), dtype=bool)
            for row in range(len(positions)):
                if keep[row]:
                    keep[row + 1 :] &= ~similar[row, row + 1 :]
            if keep.any():
                self.index.add(vectors[positions[keep]])
                accepted[start + positions[keep]] = True
        return accepted

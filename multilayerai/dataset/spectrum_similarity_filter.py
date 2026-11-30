import math
from numbers import Real

import faiss
import numpy as np
from numpy.typing import NDArray

from multilayerai.dataset.raw_spectrum_store import RawSpectrumStore
from multilayerai.utils.math import without_float32_subnormals


COMPARISON_BLOCK_SIZE = 512


def raw_spectrum_vectors(spectra: NDArray[np.floating]) -> NDArray[np.float32]:
    return np.asarray(spectra, dtype=np.float32).reshape(
        len(spectra), math.prod(spectra.shape[1:])
    )


def normalize_spectra(spectra: NDArray[np.floating]) -> NDArray[np.float32]:
    raw = raw_spectrum_vectors(spectra)
    if not np.isfinite(raw).all():
        raise ValueError("Spectrum similarity requires finite R/T/A values.")
    squared_norms = np.einsum("ij,ij->i", raw, raw, dtype=np.float64)
    norms = np.sqrt(squared_norms)[:, None]
    vectors = np.divide(raw, norms, out=np.zeros_like(raw), where=norms != 0)
    # Subnormal components slow FAISS inner products. Refinement uses the raw spectra.
    return without_float32_subnormals(vectors)


def _integer_coordinates(vector: NDArray[np.float32]) -> list[int]:
    # Float denominators are powers of two. A common scale preserves every angle exactly.
    ratios = [float(value).as_integer_ratio() for value in vector]
    scale = max(denominator for _, denominator in ratios)
    return [numerator * (scale // denominator) for numerator, denominator in ratios]


class SpectrumSimilarityFilter:
    def __init__(self, index: faiss.IndexFlatIP, threshold: float) -> None:
        if (
            not isinstance(threshold, Real)
            or isinstance(threshold, bool)
            or not -1 <= threshold <= 1
        ):
            raise ValueError("closest_neighbor_threshold must be between -1 and 1.")
        self.index = index
        self.threshold = float(threshold)
        self._raw = RawSpectrumStore(index)
        # A normalized float32 dot product accumulates rounding error over d terms.
        self._score_margin = float(4 * index.d * np.finfo(np.float32).eps)

    def close(self) -> None:
        self._raw.close()

    def add_references(self, spectra: NDArray[np.floating]) -> None:
        raw = raw_spectrum_vectors(spectra)
        self._raw.append(raw, normalize_spectra(raw))

    def matches(self, spectra: NDArray[np.floating]) -> NDArray[np.bool_]:
        raw = raw_spectrum_vectors(spectra)
        return self._matches(normalize_spectra(raw), raw)

    def matches_normalized(self, vectors: NDArray[np.float32]) -> NDArray[np.bool_]:
        return self._matches(without_float32_subnormals(vectors), vectors)

    def _matches(
        self, vectors: NDArray[np.float32], raw: NDArray[np.float32]
    ) -> NDArray[np.bool_]:
        matched = np.zeros(len(vectors), dtype=bool)
        if not self.index.ntotal or not len(vectors) or self.threshold == 1:
            return matched
        scores, nearest = self.index.search(vectors, 1)
        scores = scores[:, 0].astype(np.float64)
        matched = scores > self.threshold + self._score_margin
        uncertain = np.abs(scores - self.threshold) <= self._score_margin
        lower = np.nextafter(
            np.float32(self.threshold - self._score_margin), np.float32(-np.inf)
        )
        for row in np.flatnonzero(uncertain):
            neighbor = self._raw.nearest(int(nearest[row, 0]))
            if self._refine_scores(raw[row], neighbor)[0]:
                matched[row] = True
                continue
            # Near a tie, roundoff can also change which neighbor FAISS ranks first.
            _, _, indices = self.index.range_search(
                vectors[row : row + 1], float(lower)
            )
            for start in range(0, len(indices), COMPARISON_BLOCK_SIZE):
                neighbors = self._raw.gather(
                    indices[start : start + COMPARISON_BLOCK_SIZE]
                )
                if self._refine_scores(raw[row], neighbors).any():
                    matched[row] = True
                    break
        return matched

    def _refine_scores(
        self, vector: NDArray[np.float32], neighbors: NDArray[np.float32]
    ) -> NDArray[np.bool_]:
        query = vector.astype(np.float64)
        others = neighbors.astype(np.float64)
        denominators = np.linalg.norm(query) * np.linalg.norm(others, axis=1)
        nonzero = denominators != 0
        scores = np.divide(
            others @ query, denominators, out=np.zeros(len(others)), where=nonzero
        )
        matches = scores > self.threshold
        # Even float64 can round an exact cosine tie to the wrong side of a strict cutoff.
        tolerance = 4 * self.index.d * np.finfo(np.float64).eps
        uncertain = nonzero & (np.abs(scores - self.threshold) <= tolerance)
        if uncertain.any():
            query_coordinates = _integer_coordinates(vector)
            query_norm_squared = sum(value * value for value in query_coordinates)
            numerator, denominator = self.threshold.as_integer_ratio()
            for row in np.flatnonzero(uncertain):
                candidate = _integer_coordinates(neighbors[row])
                dot = sum(a * b for a, b in zip(query_coordinates, candidate))
                if (dot < 0) != (numerator < 0):
                    matches[row] = dot >= 0
                    continue
                difference = (dot * denominator) ** 2 - (
                    numerator**2
                    * query_norm_squared
                    * sum(value * value for value in candidate)
                )
                matches[row] = difference < 0 if dot < 0 else difference > 0
        return matches

    def _within_batch_matches(
        self, vectors: NDArray[np.float32], raw: NDArray[np.float32]
    ) -> NDArray[np.bool_]:
        if self.threshold == 1:
            return np.zeros((len(vectors), len(vectors)), dtype=bool)
        scores = (vectors @ vectors.T).astype(np.float64)
        matches = scores > self.threshold + self._score_margin
        uncertain = np.triu(np.abs(scores - self.threshold) <= self._score_margin, k=1)
        for row in np.flatnonzero(uncertain.any(axis=1)):
            matches[row, uncertain[row]] = self._refine_scores(
                raw[row], raw[uncertain[row]]
            )
        return matches

    def accept_group(self, spectra: NDArray[np.floating]) -> bool:
        raw = raw_spectrum_vectors(spectra)
        vectors = normalize_spectra(raw)
        if self._matches(vectors, raw).any():
            return False
        if np.triu(self._within_batch_matches(vectors, raw), k=1).any():
            return False
        self._raw.append(raw, vectors)
        return True

    def accept(self, spectra: NDArray[np.floating]) -> NDArray[np.bool_]:
        accepted = np.zeros(len(spectra), dtype=bool)
        for start in range(0, len(spectra), COMPARISON_BLOCK_SIZE):
            block = slice(start, start + COMPARISON_BLOCK_SIZE)
            raw = raw_spectrum_vectors(spectra[block])
            vectors = normalize_spectra(raw)
            positions = np.flatnonzero(~self._matches(vectors, raw))
            candidates = vectors[positions]
            similar = self._within_batch_matches(candidates, raw[positions])
            keep = np.ones(len(positions), dtype=bool)
            for row in range(len(positions)):
                if keep[row]:
                    keep[row + 1 :] &= ~similar[row, row + 1 :]
            if keep.any():
                self._raw.append(raw[positions[keep]], candidates[keep])
                accepted[start + positions[keep]] = True
        return accepted

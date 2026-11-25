from typing import Optional

import faiss
import numpy as np
from numpy.typing import NDArray


# Bound the pairwise score matrix independently of the size of a simulation batch.
COMPARISON_BLOCK_SIZE = 512


class SpectrumSimilarityFilter:
    def __init__(
        self, index: faiss.IndexFlatIP, threshold: float, max_neighbors: Optional[int]
    ) -> None:
        if max_neighbors is None or max_neighbors < 0:
            raise ValueError(
                "max_num_neighbors_above_threshold must be a non-negative integer "
                "when closest_neighbor_threshold is set."
            )
        self.index = index
        self.threshold = threshold
        self.max_neighbors = max_neighbors

    def accept(self, spectra: NDArray[np.floating]) -> NDArray[np.bool_]:
        accepted = np.zeros(len(spectra), dtype=bool)
        for start in range(0, len(spectra), COMPARISON_BLOCK_SIZE):
            block = slice(start, start + COMPARISON_BLOCK_SIZE)
            rows = spectra[block]
            vectors = rows.reshape(len(rows), self.index.d).astype(np.float32)
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            np.divide(vectors, norms, out=vectors, where=norms != 0)
            if self.index.ntotal + len(vectors) - 1 <= self.max_neighbors:
                self.index.add(vectors)
                accepted[block] = True
            else:
                accepted[block] = self._accept_block(vectors)
        return accepted

    def _accept_block(self, vectors: NDArray[np.float32]) -> NDArray[np.bool_]:
        if self.index.ntotal:
            search_size = min(self.index.ntotal, self.max_neighbors + 1)
            scores, _ = self.index.search(vectors, search_size)
            counts = np.count_nonzero(scores > self.threshold, axis=1)
        else:
            counts = np.full(len(vectors), 0)

        accepted = counts <= self.max_neighbors
        positions = np.flatnonzero(accepted)
        if len(positions):
            candidates = vectors[positions]
            counts = counts[positions]
            similar = (candidates @ candidates.T) > self.threshold
            # A rejected spectrum never consumes a later candidate's allowance.
            for row, position in enumerate(positions):
                accepted[position] = counts[row] <= self.max_neighbors
                if accepted[position]:
                    counts[row + 1 :] += similar[row, row + 1 :]
            self.index.add(vectors[accepted])
        return accepted

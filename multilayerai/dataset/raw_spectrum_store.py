from tempfile import TemporaryFile
from weakref import finalize

import faiss
import numpy as np
from numpy.typing import NDArray

from multilayerai.utils.math import without_float32_subnormals


class RawSpectrumStore:
    def __init__(self, index: faiss.IndexFlatIP) -> None:
        self.index = index
        self.start = index.ntotal
        self.count = 0
        self.file = TemporaryFile()
        self._close_file = finalize(self, self.file.close)
        self.view: np.memmap | None = None

    def close(self) -> None:
        self.view = None
        self._close_file()

    def append(self, raw: NDArray[np.float32], vectors: NDArray[np.float32]) -> None:
        if self.start + self.count != self.index.ntotal:
            raise ValueError(
                "Cannot append after the supplied spectrum index was independently modified."
            )
        self.view = None
        self.file.seek(self.count * self.index.d * raw.dtype.itemsize)
        self.file.write(np.ascontiguousarray(raw).data)
        self.index.add(without_float32_subnormals(vectors))
        self.count += len(raw)

    def _stored(self, indices: NDArray[np.int64]) -> NDArray[np.float32]:
        if self.view is None:
            self.file.flush()
            self.view = np.memmap(
                self.file, dtype=np.float32, mode="r", shape=(self.count, self.index.d)
            )
        return self.view[indices - self.start]

    def nearest(self, index: int) -> NDArray[np.float32]:
        if self.start <= index < self.start + self.count:
            return self._stored(np.array([index], dtype=np.int64))
        return self.index.reconstruct(index)[None, :]

    def gather(self, indices: NDArray[np.int64]) -> NDArray[np.float32]:
        stored = (indices >= self.start) & (indices < self.start + self.count)
        if stored.all():
            return self._stored(indices)
        if not stored.any():
            return self.index.reconstruct_batch(indices)
        rows = np.empty((len(indices), self.index.d), dtype=np.float32)
        rows[stored] = self._stored(indices[stored])
        rows[~stored] = self.index.reconstruct_batch(indices[~stored])
        return rows

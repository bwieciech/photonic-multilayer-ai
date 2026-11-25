import copy
from typing import Dict

import numpy as np
from numpy.typing import NDArray
from torch.utils.data import Dataset

from multilayerai.dataset import RTADataset, RTATargetSample


class SingleTargetDataset(Dataset):
    def __init__(
        self,
        metadata_dataset: RTADataset,
        target_rta: NDArray[float],
        number_of_rows: int,
    ) -> None:
        target_array = np.asarray(target_rta, dtype=np.float32)
        expected_shape = (metadata_dataset.num_wavelengths, 3)
        if target_array.shape != expected_shape:
            raise ValueError(
                f"target_rta must have shape {expected_shape}. "
                f"Received {target_array.shape}."
            )
        if not np.all(np.isfinite(target_array)):
            raise ValueError("target_rta must contain only finite values.")
        if number_of_rows <= 0:
            raise ValueError("number_of_rows must be > 0.")

        self._target_rta = target_array.copy()
        self._number_of_rows = int(number_of_rows)
        self._wavelengths_um = np.asarray(
            metadata_dataset.wavelengths_um, dtype=float
        ).copy()
        self._materials_to_indices = metadata_dataset.materials_to_indices
        self._indices_to_materials = metadata_dataset.indices_to_materials
        self._padding_idx = int(metadata_dataset.padding_idx)
        self._start_of_structure_idx = int(metadata_dataset.start_of_structure_idx)
        self._end_of_structure_idx = int(metadata_dataset.end_of_structure_idx)
        self._max_layers = int(metadata_dataset.max_layers)

    def __getitem__(self, index: int) -> RTATargetSample:
        if index < 0 or index >= self._number_of_rows:
            raise IndexError(index)
        return RTATargetSample(target_rta=self._target_rta.copy())

    def __len__(self) -> int:
        return self._number_of_rows

    @property
    def wavelengths_um(self) -> NDArray[float]:
        return self._wavelengths_um.copy()

    @property
    def num_wavelengths(self) -> int:
        return int(self._wavelengths_um.shape[0])

    @property
    def num_tokens(self) -> int:
        return len(self._materials_to_indices) + 3

    @property
    def padding_idx(self) -> int:
        return self._padding_idx

    @property
    def start_of_structure_idx(self) -> int:
        return self._start_of_structure_idx

    @property
    def end_of_structure_idx(self) -> int:
        return self._end_of_structure_idx

    @property
    def max_layers(self) -> int:
        return self._max_layers

    @property
    def materials_to_indices(self) -> Dict[str, int]:
        return copy.deepcopy(self._materials_to_indices)

    @property
    def indices_to_materials(self) -> Dict[int, str]:
        return copy.deepcopy(self._indices_to_materials)

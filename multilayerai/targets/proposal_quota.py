from collections.abc import Iterator

import numpy as np
from numpy.typing import NDArray

from multilayerai.dataset.dataset_type import DatasetType
from multilayerai.dataset.spectrum_similarity_filter import SpectrumSimilarityFilter
from multilayerai.targets.center_wavelength_holdout import CenterWavelengthHoldout
from multilayerai.targets.metadata_schema import FamilyId
from multilayerai.targets.target_families import TargetParams


class TargetProposalQuota:
    def __init__(
        self,
        requested: int,
        split: DatasetType,
        family: FamilyId,
        similarity_filter: SpectrumSimilarityFilter | None,
        max_consecutive_rejected_batches: int | None,
        center_wavelength_holdout: CenterWavelengthHoldout | None,
    ):
        self.requested = requested
        self.split = split
        self.family = family
        self.similarity_filter = similarity_filter
        self.max_consecutive_rejected_batches = max_consecutive_rejected_batches
        self.center_wavelength_holdout = center_wavelength_holdout
        self.accepted = 0

    def batches(self, batch_size: int) -> Iterator[range]:
        attempted = 0
        empty_batches = 0
        while self.accepted < self.requested:
            previous = self.accepted
            count = min(batch_size, self.requested - previous)
            yield range(attempted, attempted + count)
            attempted += count
            empty_batches = empty_batches + 1 if self.accepted == previous else 0
            if (
                self.max_consecutive_rejected_batches is not None
                and empty_batches >= self.max_consecutive_rejected_batches
            ):
                raise RuntimeError(
                    f"No {self.family.name} proposals accepted in {empty_batches} "
                    f"consecutive batches for {self.split.name}: requested {self.requested}, "
                    f"accepted {self.accepted}, attempted {attempted}."
                )

    def admits(self, params: TargetParams) -> bool:
        return (
            self.center_wavelength_holdout is None
            or self.center_wavelength_holdout.admits_target(
                self.split, self.family, params
            )
        )

    def accept_batch(self, spectra: NDArray[np.float32]) -> NDArray[np.bool_]:
        if self.similarity_filter is None:
            self.accepted += len(spectra)
            return np.ones(len(spectra), dtype=bool)
        mask = self.similarity_filter.accept(spectra)
        self.accepted += int(mask.sum())
        return mask

    def accept_group(self, *spectra: NDArray[np.float32]) -> bool:
        if (
            self.similarity_filter is not None
            and not self.similarity_filter.accept_group(np.stack(spectra))
        ):
            return False
        self.accepted += 1
        return True

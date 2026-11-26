from contextlib import closing
import json
import os
from collections.abc import Iterator, Mapping
from typing import Any

import faiss
import h5py
import numpy as np
from numpy.typing import NDArray

from multilayerai.dataset.dataset_type import DatasetType
from multilayerai.dataset.spectrum_similarity_filter import (
    SpectrumSimilarityFilter,
    raw_spectrum_vectors,
)
from multilayerai.dataset.split_metadata import (
    dataset_identity,
    open_identified_dataset,
)


def inherited_datasets(
    checkpoint: Mapping[str, Any],
    source_path: str,
    current_path: str,
    current_id: str,
) -> dict[str, str | None]:
    metadata = checkpoint.get("dataset_metadata", {})
    references = dict(metadata.get("upstream_datasets", {}))
    source_path = os.path.realpath(metadata.get("dataset_path", source_path))
    source_id = metadata.get("dataset_id")
    if source_id is None and os.path.isfile(source_path):
        source_id = (
            current_id if source_path == current_path else dataset_identity(source_path)
        )
    if source_id != current_id:
        references[source_path] = source_id
    return references


def spectrum_blocks(
    reader: h5py.File, split: DatasetType
) -> Iterator[NDArray[np.float32]]:
    group = reader[split.name]
    spectrum_shape = (len(reader.attrs["wavelengths_um"]), 3)
    count = 0
    for layer in group.values():
        for chunk in layer.values():
            rows = int(chunk.attrs["num_rows"])
            spectra = chunk["RTA"]
            if spectra.shape[1:] != spectrum_shape:
                raise ValueError(
                    f"Invalid RTA shape in {chunk.name}; expected rows of shape {spectrum_shape}."
                )
            if not 0 <= rows <= len(spectra):
                raise ValueError(f"Invalid row count in {chunk.name}.")
            for start in range(0, rows, 512):
                yield raw_spectrum_vectors(spectra[start : min(start + 512, rows)])
            count += rows
    if count != int(group.attrs["num_rows"]):
        raise ValueError(f"Split row count mismatch in {group.name}.")


def recorded_threshold(reader: h5py.File) -> float | None:
    config = json.loads(reader.attrs.get("generator_config_json", "{}"))
    return config.get("closest_neighbor_threshold")


def audit_upstream_overlap(
    test_path: str,
    upstream_datasets: Mapping[str, str | None],
    *,
    expected_test_id: str | None = None,
) -> list[dict[str, Any]]:
    reports = []
    with open_identified_dataset(test_path) as (test, test_id):
        if expected_test_id is not None and test_id != expected_test_id:
            raise ValueError("The TEST dataset changed before its overlap audit.")
        grid = np.asarray(test.attrs["wavelengths_um"])
        for source_path, expected_id in upstream_datasets.items():
            report = {"dataset_path": source_path, "dataset_id": expected_id}
            reports.append(report)
            if not os.path.isfile(source_path):
                report["status"] = "source_unavailable"
                continue
            with open_identified_dataset(source_path) as (source, source_id):
                if expected_id is not None and source_id != expected_id:
                    report["status"] = "source_identity_changed"
                    continue
                source_grid = np.asarray(source.attrs["wavelengths_um"])
                # Derived target files can record a float64 parent grid at float32 precision.
                if {source_grid.dtype, grid.dtype} == {
                    np.dtype("float32"),
                    np.dtype("float64"),
                }:
                    same_grid = np.array_equal(
                        source_grid.astype(np.float32), grid.astype(np.float32)
                    )
                else:
                    same_grid = np.array_equal(source_grid, grid)
                if not same_grid:
                    raise ValueError(
                        f"Upstream wavelength grid mismatch in {source_path}."
                    )
                threshold = recorded_threshold(test)
                if threshold is None:
                    threshold = recorded_threshold(source)
                if threshold is None:
                    report["status"] = "threshold_unspecified"
                    continue
                index = faiss.IndexFlatIP(3 * len(grid))
                with closing(SpectrumSimilarityFilter(index, threshold)) as similarity:
                    for split in (DatasetType.TRAIN, DatasetType.VALIDATION):
                        for spectra in spectrum_blocks(source, split):
                            similarity.add_references(spectra)
                    matching_rows = 0
                    audited_rows = 0
                    for spectra in spectrum_blocks(test, DatasetType.TEST):
                        matching_rows += int(similarity.matches(spectra).sum())
                        audited_rows += len(spectra)
                report.update(
                    status="overlap_found" if matching_rows else "clear",
                    closest_neighbor_threshold=threshold,
                    matching_test_rows=matching_rows,
                    audited_test_rows=audited_rows,
                    reference_rows=index.ntotal,
                )
    return reports

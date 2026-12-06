import argparse
import json
import os
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import h5py
import numpy as np
from numpy.typing import NDArray

from multilayerai.dataset.dataset_type import DatasetType
from multilayerai.dataset.split_metadata import dataset_identity
from multilayerai.dataset.spectrum_similarity_filter import SpectrumSimilarityFilter
from multilayerai.targets.proposal_quota import TargetProposalQuota
from multilayerai.utils.atomic import atomic_output_path
from multilayerai.targets.center_wavelength_holdout import (
    CENTER_WAVELENGTH_UM_BY_FAMILY,
    REACHABILITY_PROBE_DRAWS,
    CenterWavelengthHoldout,
)
from multilayerai.targets.generation_configuration import (
    DEFAULT_HARD_EDGE_FRACTION,
    DEFAULT_MAX_CHUNK_SIZE,
    SplitFamilyCounts,
    StandaloneDatasetMetadata,
    TargetDatasetGenerationConfig,
    TargetFamilyCounts,
)
from multilayerai.targets.generation_metadata import (
    SourceDatasetMetadata,
    read_source_dataset_metadata,
    resolve_dataset_metadata,
)
from multilayerai.targets.hdf5_writer import (
    create_targets_dataset_file,
    write_targets_chunk,
)
from multilayerai.targets.metadata_schema import (
    FamilyId,
    KNOWN_METADATA_DTYPES_BY_COLUMN,
    Origin,
    PAIR_ID_NONE,
    Variant,
)
from multilayerai.targets.motif_sim_family import F0MotifSimulatedFamily
from multilayerai.targets.parameter_bounds import (
    MAXIMUM_BAND_END_WAVELENGTH_UM,
    TargetParameterBounds,
)
from multilayerai.targets.retention_sampler import (
    RetentionSamplingResult,
    sample_retention_targets,
)
from multilayerai.targets.rendered_motifs import F7RenderedMotifFamily
from multilayerai.targets.target_families import (
    F5_CORNER_SNAP_PROBABILITY,
    F5_SUBMODE_PROBABILITY,
    F6_CORNER_SNAP_PROBABILITY,
    F6NarrowPeakFamily,
    HARD_VARIANT,
    SMOOTH_VARIANT,
    TargetFamily,
    TargetParams,
    build_boxy_target_family_library,
    validate_target_rta,
)

MAX_F0_BATCH_SIZE: int = 1024
MAX_F7_BATCH_SIZE: int = 1024
BOXY_UNPAIRED_SPAWN_KEY: int = 1
BOXY_FAMILY_NAMES_AND_IDS: Tuple[Tuple[str, FamilyId], ...] = (
    ("F1", FamilyId.F1),
    ("F2", FamilyId.F2),
    ("F3", FamilyId.F3),
    ("F4a", FamilyId.F4A),
    ("F4b", FamilyId.F4B),
    ("F5", FamilyId.F5),
)

FLOAT_METADATA_COLUMNS: Tuple[str, ...] = tuple(
    sorted(
        [
            key
            for key, value in KNOWN_METADATA_DTYPES_BY_COLUMN.items()
            if np.dtype(value) == np.dtype(np.float32)
        ]
    )
)
REQUIRED_METADATA_COLUMNS: Tuple[str, ...] = (
    "origin",
    "family_id",
    "variant",
    "pair_id",
    "retention_source_dataset_type",
    "retention_source_index",
)


class PairIdGenerator:
    def __init__(self):
        self.next_pair_id_by_split_and_family: Dict[
            Tuple[DatasetType, FamilyId], int
        ] = {}

    def next(self, dataset_type: DatasetType, family_id: FamilyId) -> int:
        key = (dataset_type, family_id)
        if key not in self.next_pair_id_by_split_and_family:
            self.next_pair_id_by_split_and_family[key] = 0
        pair_id = int(self.next_pair_id_by_split_and_family[key])
        self.next_pair_id_by_split_and_family[key] = pair_id + 1
        return pair_id


class TargetsChunkWriter:
    def __init__(
        self,
        file: h5py.File,
        dataset_type: DatasetType,
        max_chunk_size: int,
        similarity_filter: Optional[SpectrumSimilarityFilter] = None,
        max_consecutive_rejected_batches: Optional[int] = None,
        center_wavelength_holdout: Optional[CenterWavelengthHoldout] = None,
    ):
        self.similarity_filter = similarity_filter
        self.max_consecutive_rejected_batches = max_consecutive_rejected_batches
        self.center_wavelength_holdout = center_wavelength_holdout
        self.file = file
        self.dataset_type = dataset_type
        self.max_chunk_size = int(max_chunk_size)
        self.chunk_idx = 0
        self.target_rows: List[NDArray[np.float32]] = []
        self.metadata_rows: Dict[str, List[Any]] = {
            key: [] for key in KNOWN_METADATA_DTYPES_BY_COLUMN
        }

    def add_row(
        self,
        target_rta: NDArray[np.float32],
        metadata_row: Mapping[str, Any],
    ) -> None:
        self.target_rows.append(np.asarray(target_rta, dtype=np.float32))
        for column_name in self.metadata_rows:
            self.metadata_rows[column_name].append(metadata_row[column_name])
        if len(self.target_rows) >= self.max_chunk_size:
            self.flush()

    def flush(self) -> None:
        if len(self.target_rows) == 0:
            return
        target_rta = np.stack(self.target_rows, axis=0).astype(np.float32, copy=False)
        metadata = {
            column_name: np.asarray(
                values, dtype=KNOWN_METADATA_DTYPES_BY_COLUMN[column_name]
            )
            for column_name, values in self.metadata_rows.items()
        }
        write_targets_chunk(
            file=self.file,
            dataset_type=self.dataset_type,
            chunk_idx=self.chunk_idx,
            target_rta=target_rta,
            metadata=metadata,
        )
        self.chunk_idx += 1
        self.target_rows = []
        self.metadata_rows = {key: [] for key in KNOWN_METADATA_DTYPES_BY_COLUMN}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-path", required=True)
    return parser.parse_args(argv)


def load_generation_config(config_path: str) -> TargetDatasetGenerationConfig:
    with open(config_path, "r") as reader:
        raw_config = json.load(reader)
    return TargetDatasetGenerationConfig.from_dict(raw_config)


def generate_target_dataset(config: TargetDatasetGenerationConfig) -> str:
    config.validate()
    source_id = (
        dataset_identity(config.input_dataset_path)
        if config.input_dataset_path is not None
        else None
    )
    dataset_metadata = resolve_dataset_metadata(config)
    family_counts = config.family_counts
    f0_family = build_f0_family(config)
    boxy_families = build_boxy_target_family_library(
        parameter_bounds=config.family_parameter_bounds
    )
    f6_family = F6NarrowPeakFamily(parameter_bounds=config.family_parameter_bounds.f6)
    f7_family = build_f7_family(config)
    require_reachable_holdout_regions(
        config,
        [
            *(
                (family_name, family_id, boxy_families[family_name])
                for family_name, family_id in BOXY_FAMILY_NAMES_AND_IDS
            ),
            ("F6", FamilyId.F6, f6_family),
            ("F7", FamilyId.F7, f7_family),
        ],
    )
    similarity_filter = None
    if config.min_mean_absolute_difference is not None:
        similarity_filter = SpectrumSimilarityFilter(
            len(dataset_metadata.wavelengths_um) * 3,
            config.min_mean_absolute_difference,
        )

    output_dir = os.path.dirname(config.output_dataset_path)
    if len(output_dir) > 0:
        os.makedirs(output_dir, exist_ok=True)

    generator_config_payload = build_generator_config_payload(
        config=config,
        family_counts=family_counts,
    )

    with (
        atomic_output_path(config.output_dataset_path) as temporary_path,
        h5py.File(temporary_path, "w") as writer,
    ):
        retention_results = sample_configured_retention_targets(
            config, similarity_filter
        )
        create_targets_dataset_file(
            file=writer,
            wavelengths_um=dataset_metadata.wavelengths_um,
            materials_to_indices=dataset_metadata.materials_to_indices,
            max_layers=dataset_metadata.max_layers,
            generator_config=generator_config_payload,
        )

        if config.input_dataset_path is not None:
            if dataset_identity(config.input_dataset_path) != source_id:
                raise ValueError(
                    "The source dataset changed during retention sampling."
                )
            writer.attrs["source_dataset_id"] = source_id
        pair_id_generator = PairIdGenerator()
        for split, counts in family_counts.by_split().items():
            generate_split_rows(
                config=config,
                dataset_metadata=dataset_metadata,
                family_counts=counts,
                dataset_type=split,
                f0_family=f0_family,
                boxy_families=boxy_families,
                f6_family=f6_family,
                f7_family=f7_family,
                retention_result=retention_results.get(split),
                pair_id_generator=pair_id_generator,
                file=writer,
                similarity_filter=similarity_filter,
            )

        validate_output_counts(
            writer,
            {
                split: counts.total_rows
                for split, counts in family_counts.by_split().items()
            },
        )

    return config.output_dataset_path


def require_reachable_holdout_regions(
    config: TargetDatasetGenerationConfig,
    families: Sequence[Tuple[str, FamilyId, Optional[TargetFamily]]],
) -> None:
    holdout = config.center_wavelength_holdout
    if holdout is None:
        return
    for family_name, family_id, family in families:
        requested_splits = {
            split
            for split, counts in config.family_counts.by_split().items()
            if counts.to_dict()[family_name] > 0
        }
        if (
            family_id not in CENTER_WAVELENGTH_UM_BY_FAMILY
            or len(requested_splits) == 0
        ):
            continue
        # An unreachable region would otherwise reject proposals forever.
        reachable_splits = holdout.reachable_splits(
            family_id,
            family.sample_params,
            np.random.default_rng([int(config.seed), int(family_id.value)]),
        )
        unreachable = sorted(
            split.name for split in requested_splits - reachable_splits
        )
        if len(unreachable) > 0:
            raise ValueError(
                f"center_wavelength_holdout leaves no {family_name} targets for "
                f"{unreachable}: none of {REACHABILITY_PROBE_DRAWS} sampled center "
                "wavelengths fell in the region of those splits."
            )


def build_f0_family(
    config: TargetDatasetGenerationConfig,
) -> Optional[F0MotifSimulatedFamily]:
    if config.family_counts.total_f0_rows == 0:
        return None
    return F0MotifSimulatedFamily(
        refractive_indices_dir=config.refractive_indices_dir,
        device=config.resolved_tmm_device,
        parameter_bounds=config.family_parameter_bounds.f0,
    )


def build_f7_family(
    config: TargetDatasetGenerationConfig,
) -> Optional[F7RenderedMotifFamily]:
    if config.family_counts.total_f7_rows == 0:
        return None
    return F7RenderedMotifFamily(
        refractive_indices_dir=config.refractive_indices_dir,
        device=config.resolved_tmm_device,
        parameter_bounds=config.family_parameter_bounds.f7,
    )


def sample_configured_retention_targets(
    config: TargetDatasetGenerationConfig,
    similarity_filter: Optional[SpectrumSimilarityFilter] = None,
) -> Dict[DatasetType, RetentionSamplingResult]:
    if config.family_counts.total_retention_rows == 0:
        return {}
    if config.input_dataset_path is None:
        raise RuntimeError("Retention source path was not validated.")
    retention_sampling_seed = derive_split_seed(config.seed, DatasetType.TRAIN, 97)
    return sample_retention_targets(
        input_dataset_path=config.input_dataset_path,
        train_num_rows=config.family_counts.train.retention_rows,
        validation_num_rows=config.family_counts.validation.retention_rows,
        seed=retention_sampling_seed,
        test_num_rows=config.family_counts.test.retention_rows,
        similarity_filter=similarity_filter,
    )


def generate_split_rows(
    config: TargetDatasetGenerationConfig,
    dataset_metadata: SourceDatasetMetadata,
    family_counts: SplitFamilyCounts,
    dataset_type: DatasetType,
    f0_family: Optional[F0MotifSimulatedFamily],
    boxy_families: Dict[str, TargetFamily],
    f6_family: F6NarrowPeakFamily,
    f7_family: Optional[F7RenderedMotifFamily],
    retention_result: Optional[RetentionSamplingResult],
    pair_id_generator: PairIdGenerator,
    file: h5py.File,
    similarity_filter: Optional[SpectrumSimilarityFilter] = None,
) -> None:
    chunk_writer = TargetsChunkWriter(
        file=file,
        dataset_type=dataset_type,
        max_chunk_size=config.max_chunk_size,
        similarity_filter=similarity_filter,
        max_consecutive_rejected_batches=config.max_consecutive_rejected_batches,
        center_wavelength_holdout=config.center_wavelength_holdout,
    )
    add_f0_rows_for_split(
        config=config,
        dataset_metadata=dataset_metadata,
        family_counts=family_counts,
        dataset_type=dataset_type,
        f0_family=f0_family,
        chunk_writer=chunk_writer,
    )
    add_boxy_rows_for_split(
        config=config,
        dataset_metadata=dataset_metadata,
        family_counts=family_counts,
        dataset_type=dataset_type,
        boxy_families=boxy_families,
        pair_id_generator=pair_id_generator,
        chunk_writer=chunk_writer,
    )
    add_f6_rows_for_split(
        config=config,
        dataset_metadata=dataset_metadata,
        family_counts=family_counts,
        dataset_type=dataset_type,
        f6_family=f6_family,
        chunk_writer=chunk_writer,
    )
    add_f7_rows_for_split(
        config=config,
        dataset_metadata=dataset_metadata,
        family_counts=family_counts,
        dataset_type=dataset_type,
        f7_family=f7_family,
        chunk_writer=chunk_writer,
    )
    add_retention_rows_for_split(
        dataset_metadata=dataset_metadata,
        family_counts=family_counts,
        dataset_type=dataset_type,
        retention_result=retention_result,
        chunk_writer=chunk_writer,
    )
    chunk_writer.flush()


def add_f0_rows_for_split(
    config: TargetDatasetGenerationConfig,
    dataset_metadata: SourceDatasetMetadata,
    family_counts: SplitFamilyCounts,
    dataset_type: DatasetType,
    f0_family: Optional[F0MotifSimulatedFamily],
    chunk_writer: TargetsChunkWriter,
) -> None:
    if family_counts.f0_rows == 0:
        return
    if f0_family is None:
        raise RuntimeError("F0 family was not initialized.")
    generate_f0_rows(
        f0_family=f0_family,
        num_rows=family_counts.f0_rows,
        dataset_type=dataset_type,
        seed=config.seed,
        wavelengths_um=dataset_metadata.wavelengths_um,
        strict_thickness_max_um=config.strict_thickness_max_um,
        chunk_writer=chunk_writer,
    )


def add_boxy_rows_for_split(
    config: TargetDatasetGenerationConfig,
    dataset_metadata: SourceDatasetMetadata,
    family_counts: SplitFamilyCounts,
    dataset_type: DatasetType,
    boxy_families: Dict[str, TargetFamily],
    pair_id_generator: PairIdGenerator,
    chunk_writer: TargetsChunkWriter,
) -> None:
    row_counts = (
        family_counts.f1_rows,
        family_counts.f2_rows,
        family_counts.f3_rows,
        family_counts.f4a_rows,
        family_counts.f4b_rows,
        family_counts.f5_rows,
    )
    for (family_name, family_id), num_rows in zip(
        BOXY_FAMILY_NAMES_AND_IDS, row_counts, strict=True
    ):
        generate_boxy_family_rows(
            family=boxy_families[family_name],
            family_id=family_id,
            num_rows=num_rows,
            hard_edge_fraction=config.hard_edge_fraction,
            dataset_type=dataset_type,
            seed=config.seed,
            wavelengths_um=dataset_metadata.wavelengths_um,
            pair_id_generator=pair_id_generator,
            chunk_writer=chunk_writer,
        )


def add_f6_rows_for_split(
    config: TargetDatasetGenerationConfig,
    dataset_metadata: SourceDatasetMetadata,
    family_counts: SplitFamilyCounts,
    dataset_type: DatasetType,
    f6_family: F6NarrowPeakFamily,
    chunk_writer: TargetsChunkWriter,
) -> None:
    generate_smooth_family_rows(
        family=f6_family,
        family_id=FamilyId.F6,
        num_rows=family_counts.f6_rows,
        dataset_type=dataset_type,
        seed=config.seed,
        wavelengths_um=dataset_metadata.wavelengths_um,
        chunk_writer=chunk_writer,
    )


def add_f7_rows_for_split(
    config: TargetDatasetGenerationConfig,
    dataset_metadata: SourceDatasetMetadata,
    family_counts: SplitFamilyCounts,
    dataset_type: DatasetType,
    f7_family: Optional[F7RenderedMotifFamily],
    chunk_writer: TargetsChunkWriter,
) -> None:
    if family_counts.f7_rows == 0:
        return
    if f7_family is None:
        raise RuntimeError("F7 family was not initialized.")
    generate_f7_rows(
        f7_family=f7_family,
        num_rows=family_counts.f7_rows,
        dataset_type=dataset_type,
        seed=config.seed,
        wavelengths_um=dataset_metadata.wavelengths_um,
        chunk_writer=chunk_writer,
    )


def add_retention_rows_for_split(
    dataset_metadata: SourceDatasetMetadata,
    family_counts: SplitFamilyCounts,
    dataset_type: DatasetType,
    retention_result: Optional[RetentionSamplingResult],
    chunk_writer: TargetsChunkWriter,
) -> None:
    if family_counts.retention_rows == 0:
        return
    if retention_result is None:
        raise RuntimeError("Retention rows were not sampled.")
    add_retention_rows(
        retention_result=retention_result,
        dataset_type=dataset_type,
        wavelengths_um=dataset_metadata.wavelengths_um,
        chunk_writer=chunk_writer,
    )


def build_proposal_quota(
    num_rows: int,
    dataset_type: DatasetType,
    family_id: FamilyId,
    chunk_writer: TargetsChunkWriter,
) -> TargetProposalQuota:
    return TargetProposalQuota(
        num_rows,
        dataset_type,
        family_id,
        chunk_writer.similarity_filter,
        chunk_writer.max_consecutive_rejected_batches,
        chunk_writer.center_wavelength_holdout,
    )


def generate_f0_rows(
    f0_family: F0MotifSimulatedFamily,
    num_rows: int,
    dataset_type: DatasetType,
    seed: int,
    wavelengths_um: NDArray[np.float32],
    strict_thickness_max_um: Optional[float],
    chunk_writer: TargetsChunkWriter,
) -> None:
    batch_size = resolve_f0_batch_size(max_chunk_size=chunk_writer.max_chunk_size)
    quota = build_proposal_quota(num_rows, dataset_type, FamilyId.F0, chunk_writer)
    for candidates in quota.batches(batch_size):
        sampled_params_batch: List[TargetParams] = []
        for unpaired_index in candidates:
            rng = build_unpaired_rng(
                seed=seed,
                dataset_type=dataset_type,
                family_id=FamilyId.F0,
                unpaired_index=unpaired_index,
            )
            params = f0_family.sample_params(rng)
            if strict_thickness_max_um is not None:
                params = clip_f0_params(
                    params=params,
                    strict_thickness_max_um=strict_thickness_max_um,
                )
            sampled_params_batch.append(params)

        target_rta_batch = f0_family.render_batch(
            wavelengths_um=wavelengths_um,
            params_batch=sampled_params_batch,
            variant=SMOOTH_VARIANT,
            w=None,
        )
        if int(target_rta_batch.shape[0]) != len(sampled_params_batch):
            raise RuntimeError(
                "Unexpected batch size mismatch while generating F0 rows. "
                f"params_batch_size={len(sampled_params_batch)}, "
                f"target_batch_rows={target_rta_batch.shape[0]}."
            )
        accepted = quota.accept_batch(target_rta_batch)
        for params, target_rta, keep in zip(
            sampled_params_batch, target_rta_batch, accepted, strict=True
        ):
            if not keep:
                continue
            validate_generated_target(
                target_rta=target_rta,
                expected_wavelength_points=int(wavelengths_um.shape[0]),
            )
            metadata_row = build_synthetic_metadata_row(
                family_id=FamilyId.F0,
                variant=Variant.SMOOTH,
                pair_id=PAIR_ID_NONE,
                params=params,
                edge_width_um=None,
            )
            chunk_writer.add_row(target_rta=target_rta, metadata_row=metadata_row)


def generate_smooth_family_rows(
    family: TargetFamily,
    family_id: FamilyId,
    num_rows: int,
    dataset_type: DatasetType,
    seed: int,
    wavelengths_um: NDArray[np.float32],
    chunk_writer: TargetsChunkWriter,
) -> None:
    quota = build_proposal_quota(num_rows, dataset_type, family_id, chunk_writer)
    for candidate in quota.batches(1):
        unpaired_index = candidate.start
        rng = build_unpaired_rng(
            seed=seed,
            dataset_type=dataset_type,
            family_id=family_id,
            unpaired_index=unpaired_index,
        )
        params = family.sample_params(rng)
        if not quota.admits(params):
            continue
        target_rta = family.render(
            wavelengths_um=wavelengths_um,
            params=params,
            variant=SMOOTH_VARIANT,
            w=None,
        )
        validate_generated_target(
            target_rta=target_rta,
            expected_wavelength_points=int(wavelengths_um.shape[0]),
        )
        if not quota.accept_group(target_rta):
            continue
        metadata_row = build_synthetic_metadata_row(
            family_id=family_id,
            variant=Variant.SMOOTH,
            pair_id=PAIR_ID_NONE,
            params=params,
            edge_width_um=None,
        )
        chunk_writer.add_row(target_rta=target_rta, metadata_row=metadata_row)


def generate_f7_rows(
    f7_family: F7RenderedMotifFamily,
    num_rows: int,
    dataset_type: DatasetType,
    seed: int,
    wavelengths_um: NDArray[np.float32],
    chunk_writer: TargetsChunkWriter,
) -> None:
    batch_size = resolve_f7_batch_size(max_chunk_size=chunk_writer.max_chunk_size)
    quota = build_proposal_quota(num_rows, dataset_type, FamilyId.F7, chunk_writer)
    for candidates in quota.batches(batch_size):
        proposed_params_batch = [
            f7_family.sample_params(
                build_unpaired_rng(
                    seed=seed,
                    dataset_type=dataset_type,
                    family_id=FamilyId.F7,
                    unpaired_index=unpaired_index,
                )
            )
            for unpaired_index in candidates
        ]
        sampled_params_batch = [
            params for params in proposed_params_batch if quota.admits(params)
        ]
        if len(sampled_params_batch) == 0:
            continue
        target_rta_batch = f7_family.render_batch(
            wavelengths_um=wavelengths_um,
            params_batch=sampled_params_batch,
            variant=SMOOTH_VARIANT,
            w=None,
        )
        if int(target_rta_batch.shape[0]) != len(sampled_params_batch):
            raise RuntimeError(
                "Unexpected batch size mismatch while generating F7 rows. "
                f"params_batch_size={len(sampled_params_batch)}, "
                f"target_batch_rows={target_rta_batch.shape[0]}."
            )
        accepted = quota.accept_batch(target_rta_batch)
        for params, target_rta, keep in zip(
            sampled_params_batch, target_rta_batch, accepted, strict=True
        ):
            if not keep:
                continue
            validate_generated_target(
                target_rta=target_rta,
                expected_wavelength_points=int(wavelengths_um.shape[0]),
            )
            metadata_row = build_synthetic_metadata_row(
                family_id=FamilyId.F7,
                variant=Variant.SMOOTH,
                pair_id=PAIR_ID_NONE,
                params=params,
                edge_width_um=None,
            )
            chunk_writer.add_row(target_rta=target_rta, metadata_row=metadata_row)


def generate_boxy_family_rows(
    family: TargetFamily,
    family_id: FamilyId,
    num_rows: int,
    hard_edge_fraction: float,
    dataset_type: DatasetType,
    seed: int,
    wavelengths_um: NDArray[np.float32],
    pair_id_generator: PairIdGenerator,
    chunk_writer: TargetsChunkWriter,
) -> None:
    num_hard_rows = compute_num_hard_rows(
        num_rows=num_rows,
        hard_edge_fraction=hard_edge_fraction,
    )
    num_pairs = num_hard_rows
    num_smooth_unpaired = num_rows - 2 * num_hard_rows

    add_unpaired_smooth_rows(
        family=family,
        family_id=family_id,
        num_rows=num_smooth_unpaired,
        dataset_type=dataset_type,
        seed=seed,
        wavelengths_um=wavelengths_um,
        chunk_writer=chunk_writer,
    )
    add_paired_rows(
        family=family,
        family_id=family_id,
        num_pairs=num_pairs,
        dataset_type=dataset_type,
        seed=seed,
        wavelengths_um=wavelengths_um,
        pair_id_generator=pair_id_generator,
        params_sampler=family.sample_params,
        edge_width_sampler=family.sample_edge_width_um,
        chunk_writer=chunk_writer,
    )


def add_unpaired_smooth_rows(
    family: TargetFamily,
    family_id: FamilyId,
    num_rows: int,
    dataset_type: DatasetType,
    seed: int,
    wavelengths_um: NDArray[np.float32],
    chunk_writer: TargetsChunkWriter,
) -> None:
    quota = build_proposal_quota(num_rows, dataset_type, family_id, chunk_writer)
    for candidate in quota.batches(1):
        unpaired_index = candidate.start
        rng = build_boxy_unpaired_rng(
            seed=seed,
            dataset_type=dataset_type,
            family_id=family_id,
            unpaired_index=unpaired_index,
        )
        params = family.sample_params(rng)
        if not quota.admits(params):
            continue
        edge_width_um = float(family.sample_edge_width_um(rng))
        target_rta = family.render(
            wavelengths_um=wavelengths_um,
            params=params,
            variant=SMOOTH_VARIANT,
            w=edge_width_um,
        )
        validate_generated_target(
            target_rta=target_rta,
            expected_wavelength_points=int(wavelengths_um.shape[0]),
        )
        if not quota.accept_group(target_rta):
            continue
        metadata_row = build_synthetic_metadata_row(
            family_id=family_id,
            variant=Variant.SMOOTH,
            pair_id=PAIR_ID_NONE,
            params=params,
            edge_width_um=edge_width_um,
        )
        chunk_writer.add_row(target_rta=target_rta, metadata_row=metadata_row)


def add_paired_rows(
    family: TargetFamily,
    family_id: FamilyId,
    num_pairs: int,
    dataset_type: DatasetType,
    seed: int,
    wavelengths_um: NDArray[np.float32],
    pair_id_generator: PairIdGenerator,
    params_sampler: Callable[[np.random.Generator], TargetParams],
    edge_width_sampler: Callable[[np.random.Generator], float],
    chunk_writer: TargetsChunkWriter,
) -> None:
    quota = build_proposal_quota(num_pairs, dataset_type, family_id, chunk_writer)
    for _ in quota.batches(1):
        pair_id = pair_id_generator.next(dataset_type=dataset_type, family_id=family_id)
        rng = build_pair_rng(
            seed=seed,
            dataset_type=dataset_type,
            family_id=family_id,
            pair_id=pair_id,
        )
        params = params_sampler(rng)
        if not quota.admits(params):
            continue
        edge_width_um = float(edge_width_sampler(rng))

        hard_target_rta = family.render(
            wavelengths_um=wavelengths_um,
            params=params,
            variant=HARD_VARIANT,
            w=None,
        )
        smooth_target_rta = family.render(
            wavelengths_um=wavelengths_um,
            params=params,
            variant=SMOOTH_VARIANT,
            w=edge_width_um,
        )
        validate_generated_target(
            target_rta=hard_target_rta,
            expected_wavelength_points=int(wavelengths_um.shape[0]),
        )
        validate_generated_target(
            target_rta=smooth_target_rta,
            expected_wavelength_points=int(wavelengths_um.shape[0]),
        )

        if not quota.accept_group(hard_target_rta, smooth_target_rta):
            continue
        hard_metadata_row = build_synthetic_metadata_row(
            family_id=family_id,
            variant=Variant.HARD,
            pair_id=pair_id,
            params=params,
            edge_width_um=None,
        )
        smooth_metadata_row = build_synthetic_metadata_row(
            family_id=family_id,
            variant=Variant.SMOOTH,
            pair_id=pair_id,
            params=params,
            edge_width_um=edge_width_um,
        )
        chunk_writer.add_row(target_rta=hard_target_rta, metadata_row=hard_metadata_row)
        chunk_writer.add_row(
            target_rta=smooth_target_rta,
            metadata_row=smooth_metadata_row,
        )


def add_retention_rows(
    retention_result: RetentionSamplingResult,
    dataset_type: DatasetType,
    wavelengths_um: NDArray[np.float32],
    chunk_writer: TargetsChunkWriter,
) -> None:
    num_rows = int(retention_result.target_rta.shape[0])
    for row_idx in range(num_rows):
        source_dataset_type = int(
            retention_result.metadata["retention_source_dataset_type"][row_idx]
        )
        source_index = int(retention_result.metadata["retention_source_index"][row_idx])
        if source_dataset_type != int(dataset_type.value):
            raise ValueError(
                "Retention metadata split mismatch. "
                f"expected={dataset_type.value}, observed={source_dataset_type}."
            )

        target_rta = retention_result.target_rta[row_idx].astype(np.float32, copy=False)
        validate_generated_target(
            target_rta=target_rta,
            expected_wavelength_points=int(wavelengths_um.shape[0]),
        )
        metadata_row = build_retention_metadata_row(
            retention_source_dataset_type=source_dataset_type,
            retention_source_index=source_index,
        )
        chunk_writer.add_row(target_rta=target_rta, metadata_row=metadata_row)


def clip_f0_params(
    params: TargetParams,
    strict_thickness_max_um: float,
) -> TargetParams:
    clipped = dict(params)
    for key in ("ge_top_um", "ag_ultrathin_um", "ge_mid_um", "ag_back_um"):
        if key in clipped:
            clipped[key] = float(min(float(clipped[key]), strict_thickness_max_um))
    return clipped


def compute_num_hard_rows(num_rows: int, hard_edge_fraction: float) -> int:
    rounded_num_hard_rows = int(round(hard_edge_fraction * num_rows))
    max_num_hard_rows = num_rows // 2
    return max(0, min(rounded_num_hard_rows, max_num_hard_rows))


def resolve_f0_batch_size(max_chunk_size: int) -> int:
    if max_chunk_size < 1:
        raise ValueError(
            "max_chunk_size must be >= 1. " f"Received max_chunk_size={max_chunk_size}."
        )
    return min(int(max_chunk_size), MAX_F0_BATCH_SIZE)


def resolve_f7_batch_size(max_chunk_size: int) -> int:
    if max_chunk_size < 1:
        raise ValueError(
            "max_chunk_size must be >= 1. " f"Received max_chunk_size={max_chunk_size}."
        )
    return min(int(max_chunk_size), MAX_F7_BATCH_SIZE)


def build_unpaired_rng(
    seed: int,
    dataset_type: DatasetType,
    family_id: FamilyId,
    unpaired_index: int,
) -> np.random.Generator:
    seed_sequence = np.random.SeedSequence(
        [int(seed), int(dataset_type.value), int(family_id.value), int(unpaired_index)]
    )
    return np.random.default_rng(seed_sequence)


def build_boxy_unpaired_rng(
    seed: int,
    dataset_type: DatasetType,
    family_id: FamilyId,
    unpaired_index: int,
) -> np.random.Generator:
    # Boxy pairs seed from the same coordinates, so without the spawn key the
    # unpaired smooth row i would replay the smooth member of pair i.
    seed_sequence = np.random.SeedSequence(
        [int(seed), int(dataset_type.value), int(family_id.value), int(unpaired_index)],
        spawn_key=(BOXY_UNPAIRED_SPAWN_KEY,),
    )
    return np.random.default_rng(seed_sequence)


def build_pair_rng(
    seed: int,
    dataset_type: DatasetType,
    family_id: FamilyId,
    pair_id: int,
) -> np.random.Generator:
    seed_sequence = np.random.SeedSequence(
        [int(seed), int(dataset_type.value), int(family_id.value), int(pair_id)]
    )
    return np.random.default_rng(seed_sequence)


def derive_split_seed(seed: int, dataset_type: DatasetType, salt: int) -> int:
    seed_sequence = np.random.SeedSequence(
        [int(seed), int(dataset_type.value), int(salt)]
    )
    return int(seed_sequence.generate_state(1)[0])


def build_synthetic_metadata_row(
    family_id: FamilyId,
    variant: Variant,
    pair_id: int,
    params: TargetParams,
    edge_width_um: Optional[float],
) -> Dict[str, Any]:
    metadata_row = build_base_metadata_row(
        origin=Origin.SYNTHETIC,
        family_id=family_id,
        variant=variant,
        pair_id=pair_id,
        retention_source_dataset_type=-1,
        retention_source_index=-1,
    )
    for key in FLOAT_METADATA_COLUMNS:
        if key in params:
            metadata_row[key] = float(params[key])
    if edge_width_um is not None:
        metadata_row["w"] = float(edge_width_um)
    return metadata_row


def build_retention_metadata_row(
    retention_source_dataset_type: int,
    retention_source_index: int,
) -> Dict[str, Any]:
    return build_base_metadata_row(
        origin=Origin.RETENTION,
        family_id=FamilyId.NONE,
        variant=Variant.SMOOTH,
        pair_id=PAIR_ID_NONE,
        retention_source_dataset_type=retention_source_dataset_type,
        retention_source_index=retention_source_index,
    )


def build_base_metadata_row(
    origin: Origin,
    family_id: FamilyId,
    variant: Variant,
    pair_id: int,
    retention_source_dataset_type: int,
    retention_source_index: int,
) -> Dict[str, Any]:
    metadata_row: Dict[str, Any] = {
        "origin": int(origin.value),
        "family_id": int(family_id.value),
        "variant": int(variant.value),
        "pair_id": int(pair_id),
        "retention_source_dataset_type": int(retention_source_dataset_type),
        "retention_source_index": int(retention_source_index),
    }
    for column_name in FLOAT_METADATA_COLUMNS:
        metadata_row[column_name] = np.nan
    for column_name in REQUIRED_METADATA_COLUMNS:
        if column_name not in metadata_row:
            raise RuntimeError(
                f"Missing required metadata column while building row: {column_name}."
            )
    return metadata_row


def validate_generated_target(
    target_rta: NDArray[np.float32],
    expected_wavelength_points: int,
) -> None:
    if target_rta.shape != (expected_wavelength_points, 3):
        raise ValueError(
            "Generated target_rta has invalid shape. "
            f"Expected ({expected_wavelength_points}, 3), "
            f"received {target_rta.shape}."
        )
    validate_target_rta(target_rta=target_rta)


def build_generator_config_payload(
    config: TargetDatasetGenerationConfig,
    family_counts: TargetFamilyCounts,
) -> Dict[str, Any]:
    return {
        "seed": int(config.seed),
        "split_sizes": {
            split.name: counts.total_rows
            for split, counts in family_counts.by_split().items()
        },
        "min_mean_absolute_difference": (
            None
            if config.min_mean_absolute_difference is None
            else float(config.min_mean_absolute_difference)
        ),
        "center_wavelength_holdout": (
            None
            if config.center_wavelength_holdout is None
            else config.center_wavelength_holdout.to_dict()
        ),
        "per_family_allocations": family_counts.to_dict(),
        "parameter_bounds": build_parameter_bounds_payload(
            parameter_bounds=config.family_parameter_bounds
        ),
        "metadata_mode": (
            "source_dataset" if config.input_dataset_path is not None else "standalone"
        ),
        "hard_edge_fraction": float(config.hard_edge_fraction),
        "strict_thickness_max_um": (
            None
            if config.strict_thickness_max_um is None
            else float(config.strict_thickness_max_um)
        ),
        "tmm_device": config.resolved_tmm_device,
        "max_chunk_size": int(config.max_chunk_size),
    }


def build_parameter_bounds_payload(
    parameter_bounds: TargetParameterBounds = TargetParameterBounds(),
) -> Dict[str, Any]:
    parameter_bounds.validate()
    resolved_bounds = parameter_bounds.to_dict()
    return {
        "edge_width_um": resolved_bounds["edge_width_um"],
        "F0": {
            "ge_top_um": {
                "distribution": "normal_clipped",
                "mean": F0MotifSimulatedFamily.CANONICAL_GE_TOP_UM,
                "std": F0MotifSimulatedFamily.GE_TOP_STANDARD_DEVIATION_UM,
                **resolved_bounds["F0"]["ge_top_um"],
            },
            "ag_ultrathin_um": {
                "distribution": "normal_clipped",
                "mean": F0MotifSimulatedFamily.CANONICAL_AG_ULTRATHIN_UM,
                "std": F0MotifSimulatedFamily.AG_ULTRATHIN_STANDARD_DEVIATION_UM,
                **resolved_bounds["F0"]["ag_ultrathin_um"],
            },
            "ge_mid_um": {
                "distribution": "normal_clipped",
                "mean": F0MotifSimulatedFamily.CANONICAL_GE_MID_UM,
                "std": F0MotifSimulatedFamily.GE_MID_STANDARD_DEVIATION_UM,
                **resolved_bounds["F0"]["ge_mid_um"],
            },
            "ag_back_um": {
                "distribution": "normal_clipped",
                "mean": F0MotifSimulatedFamily.CANONICAL_AG_BACK_UM,
                "std": F0MotifSimulatedFamily.AG_BACK_STANDARD_DEVIATION_UM,
                **resolved_bounds["F0"]["ag_back_um"],
            },
        },
        "F1": resolved_bounds["F1"],
        "F2": resolved_bounds["F2"],
        "F3": {
            **resolved_bounds["F3"],
            "lambda2": {"max": MAXIMUM_BAND_END_WAVELENGTH_UM},
        },
        "F4a": {
            **resolved_bounds["F4a"],
            "lambda2": {"max": MAXIMUM_BAND_END_WAVELENGTH_UM},
        },
        "F4b": {
            **resolved_bounds["F4b"],
            "lambda2_a": {"max": MAXIMUM_BAND_END_WAVELENGTH_UM},
            "lambda2_b": {"max": MAXIMUM_BAND_END_WAVELENGTH_UM},
        },
        "F5": {
            **resolved_bounds["F5"],
            "lambda2": {"max": MAXIMUM_BAND_END_WAVELENGTH_UM},
            "submode_probability": F5_SUBMODE_PROBABILITY,
            "corner_snap_probability": F5_CORNER_SNAP_PROBABILITY,
        },
        "F6": {
            **resolved_bounds["F6"],
            "corner_snap_probability": F6_CORNER_SNAP_PROBABILITY,
        },
        "F7": resolved_bounds["F7"],
    }


def validate_output_counts(
    writer: h5py.File,
    expected_rows: Dict[DatasetType, int],
) -> None:
    for split, expected in expected_rows.items():
        observed = int(writer[split.name].attrs["num_rows"])
        if observed != expected:
            raise ValueError(
                f"Written {split.name} row count mismatch. expected={expected}, observed={observed}."
            )
    observed = int(writer.attrs["num_rows"])
    expected = sum(expected_rows.values())
    if observed != expected:
        raise ValueError(
            f"Written total row count mismatch. expected={expected}, observed={observed}."
        )


def main(argv: Optional[Sequence[str]] = None) -> str:
    args = parse_args(argv)
    config = load_generation_config(config_path=str(args.config_path))
    return generate_target_dataset(config=config)


def cli() -> None:
    print(main())


if __name__ == "__main__":
    cli()

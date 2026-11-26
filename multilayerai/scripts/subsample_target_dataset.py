import argparse
import json
import uuid
import os
from tempfile import TemporaryDirectory
from typing import Dict, List

import h5py
import numpy as np
from numpy.typing import NDArray

from multilayerai.dataset.dataset_type import DatasetType
from multilayerai.dataset.split_metadata import file_splits, open_identified_dataset
from multilayerai.schema.hdf5_keys import NUM_LAYERS_NONE_GROUP_KEY

DEFAULT_OUTPUT_CHUNK_ROWS = 16384


def gather_split_rows(
    split_group: h5py.Group, selected_indices: NDArray[np.int64]
) -> Dict[str, NDArray]:
    chunk_keys = sorted(
        split_group[NUM_LAYERS_NONE_GROUP_KEY].keys(),
        key=lambda key: int(key.split("=")[1]),
    )
    chunk_sizes = [
        int(split_group[NUM_LAYERS_NONE_GROUP_KEY][key].attrs["num_rows"])
        for key in chunk_keys
    ]
    chunk_offsets = np.concatenate(([0], np.cumsum(chunk_sizes)))
    if chunk_offsets[-1] != split_group.attrs["num_rows"]:
        raise ValueError(f"{split_group.name} row count differs from its chunk counts.")

    gathered: Dict[str, List[NDArray]] = {}
    for chunk_position, chunk_key in enumerate(chunk_keys):
        low, high = chunk_offsets[chunk_position], chunk_offsets[chunk_position + 1]
        local = selected_indices[
            (selected_indices >= low) & (selected_indices < high)
        ] - int(low)
        if local.size == 0:
            continue
        chunk = split_group[NUM_LAYERS_NONE_GROUP_KEY][chunk_key]
        gathered.setdefault("RTA", []).append(chunk["RTA"][:][local])
        gathered.setdefault("dataset_type", []).append(chunk["dataset_type"][:][local])
        for column in chunk["metadata"]:
            gathered.setdefault(f"metadata/{column}", []).append(
                chunk["metadata"][column][:][local]
            )
    return {key: np.concatenate(parts) for key, parts in gathered.items()}


def write_split(
    destination: h5py.File,
    split_name: str,
    columns: Dict[str, NDArray],
    source_split_attrs: Dict[str, object],
    output_chunk_rows: int,
) -> None:
    total_rows = len(columns["RTA"]) if columns else 0
    split_group = destination.create_group(split_name)
    layers_group = split_group.create_group(NUM_LAYERS_NONE_GROUP_KEY)
    num_chunks = (total_rows + output_chunk_rows - 1) // output_chunk_rows
    for chunk_index in range(num_chunks):
        low = chunk_index * output_chunk_rows
        high = min(total_rows, low + output_chunk_rows)
        chunk_group = layers_group.create_group(f"chunk_idx={chunk_index}")
        chunk_group.create_dataset("RTA", data=columns["RTA"][low:high])
        chunk_group.create_dataset(
            "dataset_type", data=columns["dataset_type"][low:high]
        )
        metadata_group = chunk_group.create_group("metadata")
        for key, values in columns.items():
            if key.startswith("metadata/"):
                metadata_group.create_dataset(
                    key.split("/", 1)[1], data=values[low:high]
                )
        chunk_group.attrs["num_rows"] = high - low
    for attribute_name, attribute_value in source_split_attrs.items():
        if attribute_name != "num_rows":
            split_group.attrs[attribute_name] = attribute_value
    split_group.attrs["num_rows"] = total_rows


def subsample_split(
    source: h5py.File,
    destination: h5py.File,
    split_name: str,
    num_rows: int,
    rng: np.random.Generator,
    output_chunk_rows: int,
    shuffle_rows: bool = False,
) -> int:
    if split_name == DatasetType.TEST.name and split_name not in source:
        if num_rows:
            raise ValueError(f"Requested {num_rows} rows from missing TEST split.")
        write_split(destination, split_name, {}, {}, output_chunk_rows)
        return 0
    source_split = source[split_name]
    total_source_rows = int(source_split.attrs["num_rows"])
    if not 0 <= num_rows <= total_source_rows:
        raise ValueError(
            f"Requested {num_rows} rows but split {split_name} has {total_source_rows}."
        )
    selected = np.sort(
        rng.choice(total_source_rows, size=num_rows, replace=False)
    ).astype(np.int64)
    columns = gather_split_rows(source_split, selected)
    if shuffle_rows:
        # Source chunks are family-blocked; a sorted row subsample preserves
        # that order, so prefix-based evaluation subsets would measure a
        # single family. Shuffling restores a representative mix.
        permutation = rng.permutation(num_rows)
        columns = {key: values[permutation] for key, values in columns.items()}
    write_split(
        destination, split_name, columns, dict(source_split.attrs), output_chunk_rows
    )
    return num_rows


def subsample_target_dataset(
    source_path: str,
    output_path: str,
    train_rows: int,
    validation_rows: int,
    seed: int,
    output_chunk_rows: int = DEFAULT_OUTPUT_CHUNK_ROWS,
    shuffle_rows: bool = False,
    test_rows: int | None = None,
) -> None:
    if output_chunk_rows <= 0:
        raise ValueError("output_chunk_rows must be positive.")
    output_path = os.path.realpath(output_path)
    if os.path.exists(output_path) and os.path.samefile(source_path, output_path):
        raise ValueError("The source and output must be different files.")
    rng = np.random.default_rng(seed)
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temp_dir:
        temp_path = os.path.join(temp_dir, "subset.hdf5")
        with (
            open_identified_dataset(source_path) as (source, source_id),
            h5py.File(temp_path, "w") as output,
        ):
            splits = file_splits(source)
            for name, value in source.attrs.items():
                if name != "num_rows":
                    output.attrs[name] = value
            output.attrs["subsample_source_dataset_id"] = source_id
            output.attrs["dataset_id"] = uuid.uuid4().hex
            output.attrs["dataset_type_to_index"] = json.dumps(
                {split.name: split.value for split in DatasetType}
            )
            if test_rows is None:
                test_rows = (
                    int(source["TEST"].attrs["num_rows"])
                    if DatasetType.TEST in splits
                    else 0
                )
            for split, count in (
                ("TRAIN", train_rows),
                ("VALIDATION", validation_rows),
                ("TEST", test_rows),
            ):
                subsample_split(
                    source, output, split, count, rng, output_chunk_rows, shuffle_rows
                )
            output.attrs["num_rows"] = train_rows + validation_rows + test_rows
        os.replace(temp_path, output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create a row-level random subsample of a target-only HDF5 dataset, "
            "preserving the schema and per-row metadata. Row-level sampling keeps "
            "the target-family mix intact even when source chunks are "
            "family-blocky."
        )
    )
    parser.add_argument("--source", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--train-rows", type=int, required=True)
    parser.add_argument("--validation-rows", type=int, required=True)
    parser.add_argument(
        "--test-rows", type=int, help="Defaults to the entire source TEST split."
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output-chunk-rows", type=int, default=DEFAULT_OUTPUT_CHUNK_ROWS
    )
    parser.add_argument("--shuffle-rows", action="store_true")
    args = parser.parse_args()

    subsample_target_dataset(
        source_path=args.source,
        output_path=args.output,
        train_rows=args.train_rows,
        validation_rows=args.validation_rows,
        seed=args.seed,
        test_rows=args.test_rows,
        output_chunk_rows=args.output_chunk_rows,
        shuffle_rows=args.shuffle_rows,
    )
    print(
        f"Wrote {args.output}: TRAIN={args.train_rows} rows, "
        f"VALIDATION={args.validation_rows} rows, TEST={args.test_rows if args.test_rows is not None else 'all'}"
    )


if __name__ == "__main__":  # pragma: no cover
    main()

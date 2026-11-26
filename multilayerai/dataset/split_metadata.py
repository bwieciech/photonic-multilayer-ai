import hashlib
import json
import mmap
from collections.abc import Iterator
from contextlib import contextmanager

import h5py

from multilayerai.dataset.dataset_type import DatasetType


def file_splits(reader: h5py.File) -> tuple[DatasetType, ...]:
    declared = json.loads(reader.attrs.get("dataset_type_to_index", "{}"))
    splits = []
    for split in DatasetType:
        if split.name in reader:
            splits.append(split)
        elif split != DatasetType.TEST or split.name in declared:
            raise ValueError(f"Missing split {split.name} in dataset.")
    return tuple(splits)


def legacy_dataset_identity(image: mmap.mmap) -> str:
    return "sha256:" + hashlib.sha256(image).hexdigest()


@contextmanager
def open_identified_dataset(path: str) -> Iterator[tuple[h5py.File, str]]:
    with open(path, "rb") as data:
        with h5py.File(data, "r") as reader:
            if "dataset_id" in reader.attrs:
                identity = str(reader.attrs["dataset_id"])
            else:
                with mmap.mmap(data.fileno(), 0, access=mmap.ACCESS_READ) as image:
                    identity = legacy_dataset_identity(image)
            yield reader, identity


def dataset_identity(path: str) -> str:
    with open_identified_dataset(path) as (_, identity):
        return identity

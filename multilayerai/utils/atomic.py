"""Publish complete experiment artifacts from the destination filesystem."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from tempfile import TemporaryDirectory


@contextmanager
def atomic_output_path(path: str, *, overwrite: bool = True) -> Iterator[str]:
    """Publish the temporary file on successful exit; discard it on failure."""
    destination = os.path.realpath(path)
    with TemporaryDirectory(dir=os.path.dirname(destination)) as directory:
        temporary = os.path.join(directory, os.path.basename(destination))
        yield temporary
        if overwrite:
            os.replace(temporary, destination)
        else:
            os.link(temporary, destination)

import json
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py

REPOSITORY_ROOT = str(Path(__file__).resolve().parents[3])
_TEST_ASSETS = Path(REPOSITORY_ROOT) / "tests" / "assets"
TEST_DATASET_PATH = str(_TEST_ASSETS / "dataset.hdf5")


@cache
def _mock_materials() -> TemporaryDirectory:
    """Give each index in the dataset vocabulary a distinct synthetic dispersion."""
    directory = TemporaryDirectory(prefix="multilayerai-test-materials-")
    n_table, k_table = (
        (_TEST_ASSETS / "mock_material.csv").read_text().strip().split("\n\n")
    )
    with h5py.File(TEST_DATASET_PATH) as dataset:
        material_ids = json.loads(dataset.attrs["materials_to_indices"])
    for alias, index in material_ids.items():
        if alias == "Air":
            continue
        path = Path(directory.name) / f"{alias}_mock.csv"
        # These factors give the solver a mix of lossless and absorbing layers.
        # They are unrelated to the optical properties of the material aliases.
        with path.open("w") as file:
            for table, factor in ((n_table, 1 + index / 12), (k_table, index % 4)):
                header, *rows = table.splitlines()
                file.write(f"{header}\n")
                for row in rows:
                    wavelength, value = row.split(",")
                    file.write(f"{wavelength},{float(value) * factor}\n")
                file.write("\n")
    return directory


def get_test_asset_paths() -> tuple[str, str]:
    return TEST_DATASET_PATH, _mock_materials().name

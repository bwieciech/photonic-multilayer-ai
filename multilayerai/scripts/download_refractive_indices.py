"""Fetch the reference optical constants from refractiveindex.info."""

import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

BASE_URL = "https://refractiveindex.info/tmp/database/"
# Each path identifies the material and experimental data source. SHA-256
# pins the CSV used in the simulations, including formula-derived samples.
SOURCES = {
    "data-nk/main/Ag/Yang.csv": "367fc0cdc50e7214356465d5008eecbb408b69751187484fe33def2040805003",
    "data-nk/main/Al/Rakic.csv": "aacc904e5224c120c81137c6dcbf28d25ef95f1ce0c6dc5ba7ae195bb1b7ea02",
    "data-nk/main/Al2O3/Kischkat.csv": "01246a189b8a0924457b35dec00f1912632798aaa0ed7a7306d551d46c35dfb4",
    "data-nk/main/AlN/Kischkat.csv": "b8ff5f45ce2376ef82011332018d14ead582dcd148363baa067fb3f00f33e21c",
    "data-nk/main/Au/Olmon-ev.csv": "1821148ddbbe1c9fcf8cfb329cb35ebb091ed6688c403494517831e84e65647b",
    "data-nk/main/Ge/Burnett.csv": "ee8f4c9922c37a17bd4062ad9fa3cdc1703a9ddae76f2a93906796af69f006c8",
    "data-nk/main/HfO2/Franta.csv": "e5c72bb7e3b9735cfd7d8864b1cc19f8803fc1ce8e7ccbcc940a3fe506dce814",
    "data-nk/main/MgF2/Franta.csv": "2fe8cb7bb696906ee9d4a1aa4bc4139d2be877d9b2f5579d0505957b76001b4e",
    "data-nk/main/Si/Shkondin.csv": "34d6c0b372d4a9cb97f4c603e2ecfc42bc889eb61601a4073abe6955114265da",
    "data-nk/main/Si3N4/Kischkat.csv": "7b4a756e4fe64453b20779e18ce1ef5d28b15f23c641638f957e0979e1c2f7f6",
    "data-nk/main/SiO2/Kischkat.csv": "878f3e4e38fe12300d9d08c1fe652a2ce84fdda8510d68d231623ce8967c6aa3",
    "data-nk/main/Ta2O5/Franta.csv": "0aeaf0d9ada0ad12c775534ba0c94873a8a4d39400d0b9f3f4778cee9ad24805",
    "data-nk/main/TiN/Beliaev-ALD.csv": "74a1a04e7578070a09941782460cf7ada7f259f81499b87ba82689dfaa8cd30e",
    "data-nk/main/TiO2/Kischkat.csv": "fb9934cb791da103cf7cb75e29a1eebc79d830ea9b42372a680d4fb7d47206f4",
    "data-nk/main/ZnSe/Querry.csv": "3d02770df2986027a8347f98948f7e44bde313b723e84556d12724fabe267377",
    "data/glass/optical/LZOS%20K108/nk/Bassarab.csv": "aea2849ec274f887ce2216e19572ab884a04eb286e192b49b043f32e217e91c8",
}


def download_indices(destination: Path) -> None:
    """Populate a directory with verified CSVs. A retry reuses matching files."""
    destination.mkdir(parents=True, exist_ok=True)
    for source, checksum in SOURCES.items():
        material, filename = source.replace("/nk/", "/").split("/")[-2:]
        path = destination / f"{material}_{filename}"
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
                raise ValueError(
                    f"Existing {path} differs from the reference data. "
                    "Move it aside or choose another directory."
                )
            continue
        url = BASE_URL + source
        with urlopen(url, timeout=30) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError(f"Checksum mismatch for {url}. Check the upstream data.")
        with NamedTemporaryFile(dir=destination, delete=False) as tmp:
            temp_path = Path(tmp.name)
            try:
                tmp.write(data)
                tmp.close()
                temp_path.replace(path)
            finally:
                temp_path.unlink(missing_ok=True)
        print(f"Downloaded {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/refractive_indices"),
        help="destination for material CSV files (default: %(default)s)",
    )
    args = parser.parse_args()
    try:
        download_indices(args.output_dir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Could not prepare optical constants: {exc}\n")
    print(f"Verified {len(SOURCES)} optical-constant files in {args.output_dir}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Dict, Tuple


def make_minimal_refractive_index_dir(
    aliases_to_nk: Dict[str, Tuple[float, float]],
    wl_min_um: float = 3.0,
    wl_max_um: float = 14.0,
) -> tempfile.TemporaryDirectory:
    tmp_dir = tempfile.TemporaryDirectory()
    root = Path(tmp_dir.name)
    for alias, (refractive_index_n, refractive_index_k) in aliases_to_nk.items():
        csv_path = root / f"{alias}_fixture.csv"
        csv_path.write_text(
            f"wl,n\n"
            f"{wl_min_um},{refractive_index_n}\n"
            f"{wl_max_um},{refractive_index_n}\n\n"
            f"wl,k\n"
            f"{wl_min_um},{refractive_index_k}\n"
            f"{wl_max_um},{refractive_index_k}\n"
        )
    return tmp_dir

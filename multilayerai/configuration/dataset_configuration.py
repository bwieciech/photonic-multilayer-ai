from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional


@dataclass
class MaterialConfiguration:
    alias: str
    refractive_index_function: Callable[[float], complex]
    has_absorbing_properties: bool
    thickness_um_lo: float
    thickness_um_hi: float


@dataclass
class DatasetConfiguration:
    refractive_indices_dir: str
    output_dir: str
    max_chunk_size: int = 2**14
    num_materials_lo: int = 2
    num_materials_hi: int = 5
    num_layers_lo: int = 2
    num_layers_hi: int = 20
    wavelength_um_lo: float = 3
    wavelength_um_hi: float = 14
    wavelength_points: int = 10 * (wavelength_um_hi - wavelength_um_lo) + 1
    num_training_structures: int = 10_000
    num_validation_structures: int = 1_000
    num_test_structures: int = 0
    min_mean_absolute_difference: Optional[float] = 0.05
    max_consecutive_rejected_batches: Optional[int] = None
    random_seed: Optional[int] = 123
    layer_counts_by_split: Optional[Dict[str, Dict[str, int]]] = None
    thin_film_materials: Optional[List[str]] = None
    substrate_materials: Optional[List[str]] = None

    @classmethod
    def from_dict(cls, settings: Dict[str, Any]) -> "DatasetConfiguration":
        return cls(**settings)


def validate_max_consecutive_rejected_batches(limit: Optional[int]) -> None:
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError(
            "max_consecutive_rejected_batches must be a positive integer or null."
        )

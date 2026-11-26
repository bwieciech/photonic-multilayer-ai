from typing import Any, BinaryIO, Dict, List, Mapping, Union

import numpy as np
import torch
from numpy.core.multiarray import _reconstruct

# Checkpoints written before the NumPy RNG state was stored as plain integers keep
# it as a uint32 ndarray. Allowing only the array reconstructors keeps them
# loadable while weights_only=True still rejects every other pickled object.
LEGACY_NUMPY_RNG_STATE_GLOBALS: List[Any] = [
    _reconstruct,
    np.ndarray,
    np.dtype,
    type(np.dtype(np.uint32)),
]


def load_checkpoint_file(
    checkpoint_path: str | BinaryIO, map_location: Union[str, torch.device]
) -> Dict[str, Any]:
    with torch.serialization.safe_globals(LEGACY_NUMPY_RNG_STATE_GLOBALS):
        checkpoint = torch.load(
            checkpoint_path, map_location=map_location, weights_only=True
        )
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Invalid checkpoint payload type: {type(checkpoint)}")
    return checkpoint


def normalize_state_dict_keys(state_dict: Mapping[str, Any]) -> Dict[str, Any]:
    items = [(str(key), value) for key, value in state_dict.items()]
    keys = [key for key, _ in items]
    all_module = all(key.startswith("module.") for key in keys)

    if not all_module:
        key_set = set(keys)
        for key in keys:
            if key.startswith("module."):
                stripped_key = key[len("module.") :]
                if stripped_key in key_set:
                    raise ValueError(
                        "Invalid checkpoint state_dict: mixed 'module.' prefix "
                        f"collision: found both '{key}' and '{stripped_key}'."
                    )

    normalized: Dict[str, Any] = {}
    for key, value in items:
        normalized_key = key[len("module.") :] if all_module else key
        if normalized_key in normalized:
            raise ValueError(
                "Invalid checkpoint state_dict: key collision while normalizing: "
                f"{normalized_key}"
            )
        normalized[normalized_key] = value
    return normalized

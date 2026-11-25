from typing import Any, Dict, List, Union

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
    checkpoint_path: str, map_location: Union[str, torch.device]
) -> Dict[str, Any]:
    with torch.serialization.safe_globals(LEGACY_NUMPY_RNG_STATE_GLOBALS):
        checkpoint = torch.load(
            checkpoint_path, map_location=map_location, weights_only=True
        )
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Invalid checkpoint payload type: {type(checkpoint)}")
    return checkpoint

from typing import Any, Optional, Sequence, Callable, Dict, Tuple, List

import numpy as np
from numpy.typing import NDArray


def pad_with(
    arr: NDArray[Any], l_element: Optional[Any] = None, r_element: Optional[Any] = None
) -> NDArray[Any]:
    if arr.ndim == 1:
        return np.concatenate(([l_element], arr, [r_element]))
    if l_element is not None:
        if isinstance(l_element, np.ndarray):
            assert l_element.ndim == 2 and l_element.shape[0] == arr.shape[0]
            l_element_column = l_element
        else:
            l_element_column = np.full((arr.shape[0], 1), l_element)
        arr = np.hstack((l_element_column, arr))
    if r_element is not None:
        if isinstance(r_element, np.ndarray):
            assert r_element.ndim == 2 and r_element.shape[0] == arr.shape[0]
            r_element_column = r_element
        else:
            r_element_column = np.full((arr.shape[0], 1), r_element)
        arr = np.hstack((arr, r_element_column))
    return arr


def preprocess_differing_length_sequences_for_tmm(
    alias_sequences: Sequence[Sequence[str]],
    thickness_sequences: Sequence[Sequence[float]],
    refractive_indices_by_alias: Dict[str, Callable[[float], complex]],
) -> Tuple[NDArray[object], NDArray[float]]:
    assert len(alias_sequences) == len(thickness_sequences)
    num_sequences = len(alias_sequences)
    max_length = max(len(seq) for seq in alias_sequences)

    refractive_index_functions: List[List[Callable[[float], complex]]] = []
    thickness_lists: List[List[float]] = []
    for idx in range(num_sequences):
        aliases = list(alias_sequences[idx])
        thicknesses = list(thickness_sequences[idx])
        # Insert padding just BEFORE the final boundary layer (the semi-infinite substrate)
        # to preserve the last infinite thickness. First entry is semi-infinite Air,
        # last entry is the semi-infinite substrate (last predicted material).
        while len(aliases) < max_length:
            if len(aliases) == 0:
                raise ValueError("alias_sequences must not contain empty sequences.")
            # We insert a *zero-thickness* layer just before the final substrate to equalize lengths.
            # A zero-thickness layer is an identity transform in standard TMM, so the chosen material
            # alias has no physical effect. We intentionally duplicate the final alias (substrate)
            # rather than `aliases[-2]` to avoid edge cases when there is no interior layer and to
            # keep the boundary material at the end unambiguous.
            insert_alias = aliases[-1]
            aliases.insert(-1, insert_alias)
            thicknesses.insert(-1, 0.0)
        refractive_index_functions.append(
            [refractive_indices_by_alias[alias] for alias in aliases]
        )
        thickness_lists.append(thicknesses)

    return np.array(refractive_index_functions, dtype=object), np.array(
        thickness_lists, dtype=float
    )

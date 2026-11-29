from typing import Iterable, List, Optional, Sequence


def resolve_material_aliases(
    configured: Optional[Sequence[str]], available: Iterable[str], *, field: str
) -> List[str]:
    available = list(available)
    if configured is None:
        if field == "thin_film_materials":
            return [alias for alias in available if alias != "Air"]
        return available

    if not isinstance(configured, (list, tuple)) or not configured:
        raise ValueError(f"{field} must be a non-empty list of material aliases.")
    if any(not isinstance(alias, str) or not alias.strip() for alias in configured):
        raise ValueError(f"{field} must contain non-empty material alias strings.")
    selected = set(configured)
    if len(selected) != len(configured):
        raise ValueError(f"{field} contains duplicate material aliases.")
    if field == "thin_film_materials" and "Air" in selected:
        raise ValueError("thin_film_materials cannot include Air.")
    missing = sorted(selected.difference(available))
    if missing:
        raise ValueError(f"{field} contains unknown material aliases: {missing}.")
    return [alias for alias in available if alias in selected]

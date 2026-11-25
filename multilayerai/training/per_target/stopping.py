class CollapseGuard:
    def __init__(
        self, minimum_unique_fraction: float = 0.25, consecutive_iterations: int = 3
    ) -> None:
        if minimum_unique_fraction <= 0.0 or minimum_unique_fraction > 1.0:
            raise ValueError("minimum_unique_fraction must be in (0, 1].")
        if consecutive_iterations <= 0:
            raise ValueError("consecutive_iterations must be > 0.")
        self._minimum_unique_fraction = float(minimum_unique_fraction)
        self._consecutive_iterations = int(consecutive_iterations)
        self._low_diversity_iterations = 0

    def update(self, unique_fraction: float) -> bool:
        if unique_fraction < 0.0 or unique_fraction > 1.0:
            raise ValueError("unique_fraction must be in [0, 1].")
        if unique_fraction < self._minimum_unique_fraction:
            self._low_diversity_iterations += 1
        else:
            self._low_diversity_iterations = 0
        return self._low_diversity_iterations >= self._consecutive_iterations

    @property
    def low_diversity_iterations(self) -> int:
        return self._low_diversity_iterations

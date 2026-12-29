"""Backend interface for fixed-memory exponential kernel updates."""

from typing import Protocol

from streamhawkes.types import FloatArray


class KernelBackend(Protocol):
    name: str

    def step_inplace(
        self,
        r_state: FloatArray,
        mu: FloatArray,
        alpha: FloatArray,
        beta: FloatArray,
        dt: float,
        dim: int,
        weight: float,
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Advance R and return pre-jump intensity, post-jump intensity and integral."""
        ...

    def evaluate_intensity(
        self, r_state: FloatArray, mu: FloatArray, alpha: FloatArray, beta: FloatArray, dt: float
    ) -> FloatArray:
        """Evaluate intensity dt into the future without mutating R."""
        ...

    def compensator_over_interval(
        self, r_state: FloatArray, mu: FloatArray, alpha: FloatArray, beta: FloatArray, dt: float
    ) -> FloatArray:
        """Integrate intensity over the next dt time units without mutating R."""
        ...

    def decompose_excitation(self, r_state: FloatArray, alpha: FloatArray) -> FloatArray:
        """Return the excitation matrix indexed by target, then source."""
        ...

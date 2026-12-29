"""Events, validated model parameters and per-event diagnostics."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Event:
    """An observation in one dimension, optionally carrying a positive mark."""

    timestamp: float
    dim: int = 0
    weight: float = 1.0
    event_id: str | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.timestamp):
            raise ValueError("timestamp must be finite")
        if (
            isinstance(self.dim, bool)
            or not isinstance(self.dim, (int, np.integer))
            or self.dim < 0
        ):
            raise ValueError("dim must be a non-negative integer")
        if not math.isfinite(self.weight) or self.weight <= 0:
            raise ValueError("weight must be finite and positive")
        # Normalize NumPy scalar inputs so elapsed times use float64 precision.
        object.__setattr__(self, "timestamp", float(self.timestamp))
        object.__setattr__(self, "weight", float(self.weight))
        object.__setattr__(self, "dim", int(self.dim))


@dataclass(frozen=True)
class HawkesParams:
    """alpha[i, j, m] excites target i from source j at decay rate beta[j, m]."""

    mu: FloatArray
    alpha: FloatArray
    beta: FloatArray

    def __post_init__(self) -> None:
        for name in ("mu", "alpha", "beta"):
            array = np.array(getattr(self, name), dtype=np.float64, order="C", copy=True)
            if not np.isfinite(array).all():
                raise ValueError(f"{name} must be finite")
            if name == "alpha":
                if np.any(array < 0):
                    raise ValueError("alpha must be non-negative")
            elif np.any(array <= 0):
                raise ValueError(f"{name} must be strictly positive")
            array.setflags(write=False)
            object.__setattr__(self, name, array)

        if self.mu.ndim != 1 or self.mu.size == 0:
            raise ValueError("mu must have shape (D,) with D > 0")
        if self.beta.ndim != 2 or self.beta.shape[0] != self.n_dims or self.beta.shape[1] == 0:
            raise ValueError("beta must have shape (D, M) with M > 0")
        if self.alpha.shape != (self.n_dims, self.n_dims, self.n_kernels):
            raise ValueError("alpha must have shape (D, D, M)")

    @classmethod
    def from_arrays(cls, mu: ArrayLike, alpha: ArrayLike, beta: ArrayLike) -> "HawkesParams":
        """Allow shared decay rates and a matrix of single-kernel amplitudes."""
        baseline = np.asarray(mu, dtype=np.float64)
        rates = np.asarray(beta, dtype=np.float64)
        amplitudes = np.asarray(alpha, dtype=np.float64)
        if rates.ndim == 1:
            rates = np.broadcast_to(rates, (baseline.size, rates.size))
        if amplitudes.ndim == 2:
            amplitudes = amplitudes[:, :, None]
        return cls(baseline, amplitudes, rates)

    @classmethod
    def univariate(
        cls, mu: float, alpha: float | Sequence[float], beta: float | Sequence[float]
    ) -> "HawkesParams":
        """Construct a one-dimensional model with one or more exponential kernels."""
        return cls.from_arrays([mu], np.atleast_1d(alpha)[None, None, :], np.atleast_1d(beta))

    @property
    def n_dims(self) -> int:
        return int(self.mu.shape[0])

    @property
    def n_kernels(self) -> int:
        return int(self.beta.shape[1])

    def branching_matrix(self) -> FloatArray:
        matrix: FloatArray = (self.alpha / self.beta).sum(axis=2)
        return matrix

    def spectral_radius(self) -> float:
        return float(np.max(np.abs(np.linalg.eigvals(self.branching_matrix()))))

    def is_stationary(self, tol: float = 1e-12) -> bool:
        return self.spectral_radius() < 1.0 - tol

    def stationary_intensity(self) -> FloatArray:
        if not self.is_stationary(tol=0.0):
            raise ValueError("Stationarity requires a spectral radius below 1")
        return np.asarray(
            np.linalg.solve(np.eye(self.n_dims) - self.branching_matrix(), self.mu),
            dtype=np.float64,
        )


@dataclass(frozen=True, slots=True)
class IntensitySnapshot:
    """Diagnostics at a single event, in input order even when timestamps tie."""

    timestamp: float
    dim: int
    weight: float
    dt: float
    intensity_before: FloatArray
    intensity_after: FloatArray
    compensator_increment: FloatArray
    time_rescaled_residual: float | None
    pooled_residual: float | None

"""NumPy kernels. Cost depends on model size, independent of history length."""

import math

import numpy as np

from streamhawkes.types import FloatArray


def _exponent(beta: FloatArray, dt: float) -> FloatArray:
    if not math.isfinite(dt) or dt < 0:
        raise ValueError("dt must be finite and non-negative")
    # An overflowing positive beta * dt gives exactly zero decay in float64.
    with np.errstate(over="ignore", under="ignore"):
        return -beta * dt


def batch_factors(
    beta: FloatArray, times: FloatArray, last_time: float | None
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Precompute one ordered chunk. Online refits preserve the decay bank."""
    with np.errstate(over="ignore", under="ignore"):
        dt: FloatArray = np.diff(times, prepend=times[0] if last_time is None else last_time)
        if not np.isfinite(dt).all() or np.any(dt < 0):
            raise ValueError("dt must be finite and non-negative")
        gaps = dt[:, None, None]
        exponent = -beta * gaps
        decays: FloatArray = np.exp(exponent)
        factors: FloatArray = np.where(gaps == 0.0, 0.0, -np.expm1(exponent) / beta)
    return dt, decays, factors


def _intensity(r_state: FloatArray, mu: FloatArray, alpha: FloatArray) -> FloatArray:
    excitation: FloatArray = np.einsum("ijm,jm->i", alpha, r_state)
    return mu + excitation


def _integral(
    r_state: FloatArray,
    mu: FloatArray,
    alpha: FloatArray,
    beta: FloatArray,
    dt: float,
    exponent: FloatArray,
) -> FloatArray:
    if dt == 0:
        return np.zeros_like(mu)
    # Saturated decay may produce subnormal (but valid) integrated kernel mass.
    with np.errstate(under="ignore"):
        factors = -np.expm1(exponent) / beta
        integrated: FloatArray = np.einsum("ijm,jm->i", alpha, r_state * factors)
    baseline: FloatArray = mu * dt
    return baseline + integrated


class NumpyBackend:
    name = "numpy"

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
        exponent = _exponent(beta, dt)
        increment = _integral(r_state, mu, alpha, beta, dt, exponent)
        with np.errstate(under="ignore"):
            r_state *= np.exp(exponent)
        before = _intensity(r_state, mu, alpha)
        r_state[dim] += weight
        after = before + weight * alpha[:, dim, :].sum(axis=1)
        return before, after, increment

    def evaluate_intensity(
        self, r_state: FloatArray, mu: FloatArray, alpha: FloatArray, beta: FloatArray, dt: float
    ) -> FloatArray:
        with np.errstate(under="ignore"):
            decayed = r_state * np.exp(_exponent(beta, dt))
        return _intensity(decayed, mu, alpha)

    def compensator_over_interval(
        self, r_state: FloatArray, mu: FloatArray, alpha: FloatArray, beta: FloatArray, dt: float
    ) -> FloatArray:
        return _integral(r_state, mu, alpha, beta, dt, _exponent(beta, dt))

    def decompose_excitation(self, r_state: FloatArray, alpha: FloatArray) -> FloatArray:
        matrix: FloatArray = np.einsum("ijm,jm->ij", alpha, r_state)
        return matrix

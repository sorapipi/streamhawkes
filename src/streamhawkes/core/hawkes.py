"""Recursive multivariate Hawkes likelihood and residuals."""

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from streamhawkes.backends import KernelBackend, get_backend
from streamhawkes.types import Event, FloatArray, HawkesParams, IntensitySnapshot


class HawkesEngine:
    """Track exponential tails in O(D M) state, independent of the number of events."""

    def __init__(
        self,
        params: HawkesParams,
        start_time: float | None = None,
        backend: str | KernelBackend = "numpy",
    ) -> None:
        self.params = params
        self.backend = get_backend(backend) if isinstance(backend, str) else backend
        self.reset(start_time)

    def update_params(self, params: HawkesParams) -> None:
        """Use new rates from the current clock onward, preserving all past integrals."""
        if (
            params.n_dims != self.params.n_dims
            or params.n_kernels != self.params.n_kernels
            or not np.array_equal(params.beta, self.params.beta)
        ):
            raise ValueError("Cannot change dimensions or beta with live kernel state")
        self.params = params

    def reset(self, start_time: float | None = None) -> None:
        """Begin a fresh observation window with no excitation."""
        if start_time is not None and not math.isfinite(start_time):
            raise ValueError("start_time must be finite")
        self.last_time = start_time
        self.r_state = np.zeros_like(self.params.beta)
        self.cum_compensator_since_dim_event = np.zeros_like(self.params.mu)
        self.has_dim_reference: NDArray[np.bool_] = np.full(
            self.params.n_dims, start_time is not None, dtype=bool
        )
        self.total_compensator = np.zeros_like(self.params.mu)
        self.sum_log_intensity = 0.0
        self.event_count = 0

    def _elapsed(self, timestamp: float) -> float:
        if not math.isfinite(timestamp):
            raise ValueError("timestamp must be finite")
        if self.last_time is None:
            return 0.0
        if timestamp < self.last_time:
            raise ValueError("Timestamps must be non-decreasing")
        return timestamp - self.last_time

    def step(self, event: Event) -> IntensitySnapshot:
        """Process one event. Ties are resolved in arrival order."""
        p = self.params
        d = event.dim
        if not 0 <= d < p.n_dims:
            raise ValueError("Event dimension out of range")
        dt = self._elapsed(event.timestamp)
        before, after, increment = self.backend.step_inplace(
            self.r_state, p.mu, p.alpha, p.beta, dt, d, event.weight
        )
        self.total_compensator += increment
        self.cum_compensator_since_dim_event += increment
        pooled = None if self.last_time is None else float(increment.sum())
        residual = (
            float(self.cum_compensator_since_dim_event[d]) if self.has_dim_reference[d] else None
        )
        self.has_dim_reference[d] = True
        self.cum_compensator_since_dim_event[d] = 0.0

        self.sum_log_intensity += event.weight * math.log(float(before[d]))
        self.last_time = event.timestamp
        self.event_count += 1
        return IntensitySnapshot(
            event.timestamp, d, event.weight, dt, before, after, increment, residual, pooled
        )

    def intensity_at(self, timestamp: float) -> FloatArray:
        """Query the current or future intensity assuming no intervening events."""
        dt = self._elapsed(timestamp)
        p = self.params
        if self.event_count == 0:
            return np.copy(p.mu)
        return self.backend.evaluate_intensity(self.r_state, p.mu, p.alpha, p.beta, dt)

    def decompose_at(self, timestamp: float | None = None) -> tuple[FloatArray, FloatArray]:
        """Return baseline and target-by-source excitation without advancing the clock."""
        dt = 0.0 if timestamp is None else self._elapsed(timestamp)
        with np.errstate(over="ignore", under="ignore"):
            state = self.r_state * np.exp(-self.params.beta * dt)
        return self.params.mu.copy(), self.backend.decompose_excitation(state, self.params.alpha)

    def log_likelihood(self, end_time: float | None = None) -> float:
        """Include the optional event-free tail without changing accumulated integrals."""
        dt = 0.0 if end_time is None else self._elapsed(end_time)
        p = self.params
        total = self.total_compensator
        if dt > 0:
            total = total + self.backend.compensator_over_interval(
                self.r_state, p.mu, p.alpha, p.beta, dt
            )
        return self.sum_log_intensity - math.fsum(total)

    def snapshot_state(self) -> dict[str, Any]:
        """Copy all mutable state for continuation with the same model parameters."""
        return {
            "last_time": self.last_time,
            "r_state": self.r_state.copy(),
            "cum_compensator_since_dim_event": self.cum_compensator_since_dim_event.copy(),
            "has_dim_reference": self.has_dim_reference.copy(),
            "total_compensator": self.total_compensator.copy(),
            "sum_log_intensity": self.sum_log_intensity,
            "event_count": self.event_count,
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        """Restore a snapshot, validating it before replacing any live state."""
        last = state["last_time"]
        count = state["event_count"]
        log_sum = float(state["sum_log_intensity"])
        if last is not None and not math.isfinite(last):
            raise ValueError("Invalid last_time")
        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or count < 0
            or (count > 0 and last is None)
        ):
            raise ValueError("Invalid event_count")
        if not math.isfinite(log_sum):
            raise ValueError("Invalid sum_log_intensity")

        def read_array(key: str, shape: tuple[int, ...]) -> FloatArray:
            array = np.array(state[key], dtype=np.float64, copy=True, order="C")
            if array.shape != shape or not np.isfinite(array).all() or np.any(array < 0):
                raise ValueError(f"Invalid {key}")
            return array

        shape = self.params.mu.shape
        tails = read_array("r_state", self.params.beta.shape)
        cumulative = read_array("cum_compensator_since_dim_event", shape)
        total = read_array("total_compensator", shape)
        flags = state["has_dim_reference"]
        if isinstance(flags, list) and not all(isinstance(x, (bool, np.bool_)) for x in flags):
            raise ValueError("Invalid has_dim_reference")
        references: NDArray[np.bool_] = np.array(flags, copy=True)
        if references.shape != shape or references.dtype != np.bool_:
            raise ValueError("Invalid has_dim_reference")

        self.last_time = last
        self.event_count = count
        self.sum_log_intensity = log_sum
        self.r_state = tails
        self.cum_compensator_since_dim_event = cumulative
        self.total_compensator = total
        self.has_dim_reference = references

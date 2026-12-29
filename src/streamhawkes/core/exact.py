"""Quadratic reference calculations using explicit contributions from past events."""

import math
from collections.abc import Sequence

import numpy as np

from streamhawkes.types import Event, FloatArray, HawkesParams, IntensitySnapshot


def _interval(
    params: HawkesParams,
    history: Sequence[Event],
    left: float,
    right: float,
) -> tuple[FloatArray, FloatArray]:
    """Evaluate intensity just before the next jump and integrate from left to right."""
    dt = right - left
    if not history:
        return params.mu.copy(), params.mu * dt

    sources = [e.dim for e in history]
    times = np.array([e.timestamp for e in history], dtype=np.float64)[:, None]
    weights = np.array([e.weight for e in history], dtype=np.float64)[:, None]
    amplitudes = params.alpha[:, sources, :]
    rates = params.beta[sources]
    with np.errstate(over="ignore", under="ignore"):
        at_right = weights * np.exp(-rates * (right - times))
        at_left = weights * np.exp(-rates * (left - times))
        area = at_left * (-np.expm1(-rates * dt) / rates)
    # Keep event and basis axes separate until every individual tail is evaluated.
    with np.errstate(under="ignore"):
        before = params.mu + (amplitudes * at_right).sum(axis=(1, 2))
        increment = params.mu * dt + (amplitudes * area).sum(axis=(1, 2))
    return before, increment


def exact_evaluate_stream(
    params: HawkesParams, events: Sequence[Event], start_time: float | None = None
) -> list[IntensitySnapshot]:
    """Evaluate all prefixes directly, including earlier events tied at the same time."""
    if start_time is not None and not math.isfinite(start_time):
        raise ValueError("start_time must be finite")
    results: list[IntensitySnapshot] = []
    previous = start_time
    # First interval to include in the next residual for each dimension.
    references: dict[int, int] = (
        dict.fromkeys(range(params.n_dims), 0) if previous is not None else {}
    )
    for n, event in enumerate(events):
        t, d, w = event.timestamp, event.dim, event.weight
        if not 0 <= d < params.n_dims:
            raise ValueError("Event dimension out of range")
        left = t if previous is None else previous
        if t < left:
            raise ValueError("Timestamps must be non-decreasing")
        before, increment = _interval(params, events[:n], left, t)
        after = before + (w * params.alpha[:, d, :]).sum(axis=1)
        pooled = None if previous is None else float(increment.sum())
        residual = None
        if d in references:
            intervals = [s.compensator_increment[d] for s in results[references[d] :]]
            intervals.append(increment[d])
            residual = math.fsum(intervals)
        references[d] = n + 1
        results.append(
            IntensitySnapshot(t, d, w, t - left, before, after, increment, residual, pooled)
        )
        previous = t
    return results


def exact_log_likelihood(
    params: HawkesParams,
    events: Sequence[Event],
    start_time: float | None = None,
    end_time: float | None = None,
) -> float:
    """Evaluate the weighted log likelihood without a recursive kernel state."""
    snapshots = exact_evaluate_stream(params, events, start_time)
    total = np.zeros_like(params.mu)
    log_sum = 0.0
    for s in snapshots:
        log_sum += s.weight * math.log(float(s.intensity_before[s.dim]))
        total += s.compensator_increment
    last = events[-1].timestamp if events else start_time
    if end_time is not None:
        if not math.isfinite(end_time) or (last is not None and end_time < last):
            raise ValueError("end_time must be finite and cannot precede the last observation")
        if last is not None and end_time > last:
            _, tail = _interval(params, events, last, end_time)
            total += tail
    return log_sum - math.fsum(total)

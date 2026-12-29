"""Ogata thinning for non-negative mixtures of exponential kernels."""

import math

import numpy as np

from streamhawkes.types import Event, HawkesParams


def simulate_hawkes(
    params: HawkesParams,
    *,
    end_time: float | None = None,
    max_events: int | None = None,
    start_time: float = 0.0,
    seed: int | None = None,
) -> list[Event]:
    """Simulate from empty history until the first supplied stopping condition."""
    if end_time is None and max_events is None:
        raise ValueError("Specify end_time or max_events")
    if not math.isfinite(start_time):
        raise ValueError("start_time must be finite")
    if end_time is not None and (not math.isfinite(end_time) or end_time <= start_time):
        raise ValueError("end_time must be finite and greater than start_time")
    if max_events is not None and (
        isinstance(max_events, bool)
        or not isinstance(max_events, (int, np.integer))
        or max_events < 1
    ):
        raise ValueError("max_events must be a positive integer")

    rng = np.random.default_rng(seed)
    events: list[Event] = []
    state = np.zeros_like(params.beta)
    t = start_time
    bound = float(params.mu.sum())
    jump_sizes = params.alpha.sum(axis=(0, 2))
    while max_events is None or len(events) < max_events:
        # Between jumps all kernels decrease, so the last intensity bounds the next one.
        candidate = t + float(rng.exponential(1.0 / bound))
        if end_time is not None and candidate > end_time:
            break
        if candidate <= t or not math.isfinite(candidate):
            raise FloatingPointError("Candidate time cannot advance at float64 precision")
        with np.errstate(over="ignore", under="ignore"):
            state *= np.exp(-params.beta * (candidate - t))
        t = candidate
        intensity = params.mu + np.einsum("ijm,jm->i", params.alpha, state)
        total = float(intensity.sum())
        u = rng.uniform(0.0, bound)
        bound = total
        if u <= total:
            dim = int(rng.choice(params.n_dims, p=intensity / total))
            events.append(Event(t, dim))
            state[dim] += 1.0
            bound += float(jump_sizes[dim])
    return events

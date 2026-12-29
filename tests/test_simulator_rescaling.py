"""Distributional checks on seeded, stationary simulations."""

import numpy as np
import pytest
from scipy.stats import kstest

from streamhawkes import HawkesEngine, HawkesParams, simulate_hawkes

UNIVARIATE = HawkesParams.univariate(0.7, [0.18, 0.48], [0.6, 3.0])
MULTIVARIATE = HawkesParams.from_arrays(
    [0.5, 0.65, 0.45],
    [
        [[0.10, 0.22], [0.04, 0.08], [0.08, 0.16]],
        [[0.07, 0.12], [0.13, 0.24], [0.03, 0.15]],
        [[0.03, 0.17], [0.09, 0.16], [0.11, 0.29]],
    ],
    [[0.7, 2.5], [0.8, 3.0], [0.9, 3.5]],
)


def test_reproducibility_and_stopping():
    events = simulate_hawkes(MULTIVARIATE, max_events=100, start_time=-2, seed=42)
    assert len(events) == 100
    assert events == simulate_hawkes(MULTIVARIATE, max_events=100, start_time=-2, seed=42)
    assert np.all(np.diff([-2, *(e.timestamp for e in events)]) > 0)
    end = (events[39].timestamp + events[40].timestamp) / 2
    assert simulate_hawkes(MULTIVARIATE, end_time=end, start_time=-2, seed=42) == events[:40]
    assert (
        simulate_hawkes(MULTIVARIATE, end_time=end, start_time=-2, max_events=10, seed=42)
        == events[:10]
    )


def test_invalid_limits():
    for kwargs in (
        {},
        {"max_events": 0},
        {"max_events": -1},
        {"max_events": 2.5},
        {"end_time": 1, "start_time": 1},
        {"end_time": -1},
        {"end_time": np.inf},
        {"max_events": 1, "start_time": np.nan},
    ):
        with pytest.raises(ValueError):
            simulate_hawkes(UNIVARIATE, **kwargs)


@pytest.mark.parametrize(
    ("params", "seed"), [(UNIVARIATE, 123), (MULTIVARIATE, 456)], ids=["univariate", "multivariate"]
)
def test_time_rescaling(params, seed):
    assert params.is_stationary()
    engine = HawkesEngine(params, start_time=0.0)
    events = simulate_hawkes(params, max_events=2500, seed=seed)
    assert len(events) == 2500
    pooled = []
    by_dim = [[] for _ in range(params.n_dims)]
    for event in events:
        snapshot = engine.step(event)
        assert snapshot.pooled_residual is not None
        assert snapshot.time_rescaled_residual is not None
        pooled.append(snapshot.pooled_residual)
        by_dim[event.dim].append(snapshot.time_rescaled_residual)

    for residuals in [pooled, *by_dim]:
        assert len(residuals) > 500
        assert kstest(residuals, "expon").pvalue > 0.01
        assert abs(np.mean(residuals) - 1.0) < 0.1

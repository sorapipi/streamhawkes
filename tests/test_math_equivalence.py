"""Cross-check the streaming state against direct event-by-event integration."""

import math

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from streamhawkes import (
    Event,
    HawkesEngine,
    HawkesParams,
    exact_evaluate_stream,
    exact_log_likelihood,
)
from streamhawkes.backends import NumpyBackend, get_backend, list_backends, register_backend

PARAMS = HawkesParams.from_arrays(
    [0.7, 0.4],
    [[[0.1, 0.05], [0.2, 0.4]], [[0.3, 0.12], [0.05, 0.25]]],
    [[1.0, 4.0], [2.0, 5.0]],
)


def assert_residual(actual, expected):
    if expected is None:
        assert actual is None
    else:
        assert actual is not None and abs(actual - expected) < 1e-10


@settings(max_examples=100, deadline=None)
@given(
    d=st.integers(1, 5),
    m=st.integers(1, 4),
    n=st.integers(1, 60),
    start=st.one_of(st.none(), st.floats(-100, 100)),
    seed=st.integers(0, 2**32 - 1),
)
@example(d=5, m=4, n=60, start=None, seed=42)
@example(d=3, m=2, n=60, start=-3.5, seed=791)
def test_recursive_matches_direct_sums(d, m, n, start, seed):
    rng = np.random.default_rng(seed)
    # Absolute tolerances need a bounded integral: at 2**19 one float64 ULP
    # already exceeds 1e-10. Bound total baseline rate and each kernel's mass.
    mu = 10 ** rng.uniform(-2, 2, d)
    mu /= max(1.0, mu.sum() / 100)
    log_beta = rng.uniform(-2, 2, (d, m))
    log_alpha = rng.uniform(-2, np.minimum(2, log_beta + 2), (d, d, m))
    params = HawkesParams.from_arrays(mu, 10**log_alpha, 10**log_beta)
    gaps = 10 ** rng.uniform(-6, 3, n)
    gaps[1::5] = 0.0
    gaps /= max(1.0, gaps.sum() / 1000)
    times = (0.0 if start is None else start) + np.cumsum(gaps)
    events = [Event(float(t), int(rng.integers(d)), float(rng.uniform(0.05, 1.5))) for t in times]
    engine = HawkesEngine(params, start)
    expected = exact_evaluate_stream(params, events, start)
    for i, (event, ref) in enumerate(zip(events, expected, strict=True)):
        got = engine.step(event)
        assert (got.timestamp, got.dim, got.weight, got.dt) == (
            event.timestamp,
            event.dim,
            event.weight,
            ref.dt,
        )
        for field in ("intensity_before", "intensity_after", "compensator_increment"):
            error = np.max(np.abs(getattr(got, field) - getattr(ref, field)))
            assert error < 1e-10, (i, field, error)
        assert_residual(got.pooled_residual, ref.pooled_residual)
        assert_residual(got.time_rescaled_residual, ref.time_rescaled_residual)
        for end in (None, event.timestamp + 0.75):
            likelihood = exact_log_likelihood(params, events[: i + 1], start, end)
            assert abs(engine.log_likelihood(end) - likelihood) < 1e-10


def test_tied_events_and_reference_times():
    engine = HawkesEngine(PARAMS)
    first = engine.step(Event(3.0, weight=2.0))
    assert first.pooled_residual is first.time_rescaled_residual is None
    second = engine.step(Event(3.0, dim=1))
    assert second.time_rescaled_residual is None
    assert second.pooled_residual == 0.0
    np.testing.assert_array_equal(second.compensator_increment, np.zeros(2))
    np.testing.assert_allclose(second.intensity_before, PARAMS.mu + 2 * PARAMS.alpha[:, 0].sum(1))
    assert engine.step(Event(3.0, dim=1)).time_rescaled_residual == 0.0
    assert engine.event_count == 3
    engine.reset(start_time=2.0)
    assert engine.event_count == 0
    assert engine.log_likelihood() == 0.0
    reset = engine.step(Event(3.0))
    assert reset.time_rescaled_residual == PARAMS.mu[0]
    assert reset.pooled_residual == PARAMS.mu.sum()


def test_empty_window_and_weighted_likelihood():
    params = HawkesParams.univariate(2.0, 0.0, 1.0)
    for start, expected in [(None, 0.0), (1.0, -6.0)]:
        engine = HawkesEngine(params, start)
        np.testing.assert_array_equal(engine.intensity_at(2.0), params.mu)
        assert (
            engine.log_likelihood(4.0) == exact_log_likelihood(params, [], start, 4.0) == expected
        )
        engine.step(Event(2.0, weight=3.0))
        area = 4.0 if start is None else 6.0
        assert engine.log_likelihood(4.0) == 3 * math.log(2.0) - area


def test_invalid_event_inputs():
    for value in [math.inf, -math.inf, math.nan]:
        with pytest.raises(ValueError):
            Event(value)
    for weight in [0.0, -1.0, math.nan, math.inf, -math.inf]:
        with pytest.raises(ValueError):
            Event(0, weight=weight)
    for dim in [-1, 1.5, True, np.nan]:
        with pytest.raises(ValueError):
            Event(0, dim=dim)


def test_invalid_params():
    for value in [0, -1, math.inf, -math.inf, math.nan]:
        with pytest.raises(ValueError):
            HawkesParams.univariate(value, 0.3, 1.0)
        with pytest.raises(ValueError):
            HawkesParams.univariate(1.0, 0.3, value)
        if value != 0:
            with pytest.raises(ValueError):
                HawkesParams.univariate(1.0, value, 1.0)
    for mu, alpha, beta in [
        ([], [], []),
        ([[1]], [[0.2]], [1]),
        ([1], [[0.2]], [1, 2]),
        ([1], [[[0.2]]], [[1], [2]]),
        ([1, 2], [[0.2]], [1]),
        ([1], [[[]]], []),
    ]:
        with pytest.raises(ValueError):
            HawkesParams.from_arrays(mu, alpha, beta)


def test_canonical_arrays_and_stationarity():
    mu = np.arange(1, 5, dtype=np.float32)[::2]
    alpha = np.array([[0.3, 0.2], [0.1, 0.4]], order="F")
    params = HawkesParams.from_arrays(mu, alpha, [2])
    mu[0] = alpha[0, 0] = 100
    assert (params.n_dims, params.n_kernels) == (2, 1)
    for array in (params.mu, params.alpha, params.beta):
        assert array.dtype == np.float64 and array.flags.c_contiguous and not array.flags.writeable
    np.testing.assert_array_equal(params.mu, [1, 3])
    np.testing.assert_array_equal(params.beta, [[2], [2]])
    np.testing.assert_array_equal(params.branching_matrix(), [[0.15, 0.1], [0.05, 0.2]])
    g = np.array([[0.1 + 0.05 / 4, 0.2 / 2 + 0.4 / 5], [0.3 + 0.12 / 4, 0.05 / 2 + 0.25 / 5]])
    np.testing.assert_allclose(PARAMS.branching_matrix(), g)
    assert PARAMS.is_stationary()
    expected = np.linalg.inv(np.eye(2) - g) @ PARAMS.mu
    np.testing.assert_allclose(PARAMS.stationary_intensity(), expected)
    for amplitude in [1.0, 1.2]:
        unstable = HawkesParams.univariate(1, amplitude, 1)
        assert unstable.spectral_radius() == amplitude
        assert not unstable.is_stationary()
        with pytest.raises(ValueError):
            unstable.stationary_intensity()


def test_invalid_steps_and_queries_leave_state_unchanged():
    engine = HawkesEngine(PARAMS, start_time=1.0)
    with pytest.raises(ValueError, match="Timestamps must be non-decreasing"):
        engine.step(Event(0.0))
    with pytest.raises(ValueError):
        engine.step(Event(2.0, dim=2))
    assert engine.last_time == 1.0 and engine.event_count == 0
    engine.step(Event(2.0))
    for t in [1.0, np.nan, np.inf]:
        for query in (engine.intensity_at, engine.decompose_at, engine.log_likelihood):
            with pytest.raises(ValueError):
                query(t)
    with pytest.raises(ValueError):
        exact_evaluate_stream(PARAMS, [Event(2), Event(1)])
    with pytest.raises(ValueError):
        exact_log_likelihood(PARAMS, [Event(2)], end_time=1.0)
    with pytest.raises(ValueError):
        engine.reset(np.nan)
    assert engine.last_time == 2.0 and engine.event_count == 1


def test_extreme_intervals():
    params = HawkesParams.univariate(1.0, [0.4, 0.2], [2.0, 1e308])
    engine = HawkesEngine(params)
    with np.errstate(all="raise"):
        engine.step(Event(0))
        snapshot = engine.step(Event(1e9))
        ref = exact_evaluate_stream(params, [Event(0), Event(1e9)])[-1]
        np.testing.assert_array_equal(snapshot.compensator_increment, ref.compensator_increment)
    np.testing.assert_array_equal(snapshot.intensity_before, params.mu)
    np.testing.assert_array_equal(snapshot.compensator_increment, [1e9 + 0.2])
    assert np.isfinite(snapshot.intensity_after).all()
    engine = HawkesEngine(HawkesParams.univariate(1.0, 3.0, 1e-9))
    engine.step(Event(0.0))
    tiny = engine.step(Event(1e-12))
    assert tiny.pooled_residual == pytest.approx(4e-12, rel=1e-14, abs=0.0)


def test_decomposition_and_nonmutating_queries():
    engine = HawkesEngine(PARAMS, start_time=0.0)
    engine.step(Event(1.0, 1, 2.5))
    engine.step(Event(2.0, 0))
    state = engine.snapshot_state()
    for t in [2.0, 2.1, 10.0]:
        mu, excitation = engine.decompose_at(t)
        np.testing.assert_allclose(
            mu + excitation.sum(axis=1), engine.intensity_at(t), rtol=0, atol=1e-12
        )
        engine.log_likelihood(t)
    np.testing.assert_array_equal(engine.decompose_at()[1], engine.decompose_at(2.0)[1])
    for key, value in engine.snapshot_state().items():
        np.testing.assert_array_equal(value, state[key])


def test_checkpoint_bit_exact_continuation():
    engine = HawkesEngine(PARAMS)
    engine.step(Event(1.0, 1))
    engine.step(Event(2.0, 1, 3.0))
    state = engine.snapshot_state()
    restored = HawkesEngine(PARAMS, 0.0)
    restored.restore_state(state)
    state["r_state"].fill(0)
    assert engine.r_state.any() and restored.r_state.any()
    for event in [Event(2.0), Event(2.1, 1), Event(3.0, 0, 1.2)]:
        original, resumed = engine.step(event), restored.step(event)
        for field in original.__slots__:
            np.testing.assert_array_equal(getattr(original, field), getattr(resumed, field))
        assert engine.log_likelihood(4.0) == restored.log_likelihood(4.0)
    with pytest.raises(ValueError):
        restored.restore_state({**state, "total_compensator": np.zeros(3)})
    for key, value in engine.snapshot_state().items():
        np.testing.assert_array_equal(value, restored.snapshot_state()[key])


def test_backend_registration():
    class CustomBackend(NumpyBackend):
        name = "custom"

    custom = CustomBackend()
    register_backend(custom.name, custom)
    assert {"numpy", "custom"} <= set(list_backends())
    assert get_backend().name == "numpy"
    assert get_backend("custom") is custom
    assert HawkesEngine(PARAMS, backend="custom").backend is custom
    assert HawkesEngine(PARAMS, backend=custom).backend is custom
    with pytest.raises(ValueError):
        get_backend("missing")

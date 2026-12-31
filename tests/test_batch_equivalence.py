"""Public batch contracts against the independent event-at-a-time path."""

import time
from dataclasses import asdict, replace

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from streamhawkes import (
    BatchResult,
    CalibrationConfig,
    HawkesParams,
    OnlineCalibrationConfig,
    StreamHawkes,
    StreamHawkesConfig,
    backends,
    simulate_hawkes,
)
from streamhawkes.backends import NumpyBackend


def assert_close(actual, expected):
    """Compare nested checkpoints, snapshots and attributions, including exact flags."""
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_close(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert type(actual) is type(expected)
        for a, b in zip(actual, expected, strict=True):
            assert_close(a, b)
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_less(np.abs(actual - expected), 1e-10)
    elif isinstance(expected, float):
        assert abs(actual - expected) < 1e-10
    else:
        assert type(actual) is type(expected) and actual == expected


def check_result(result, steps, n):
    assert isinstance(result, BatchResult)
    assert result.n_ingested == n and result.n_emitted == len(steps)
    assert result.dims.dtype == np.intp and result.is_alert.dtype == np.bool_
    np.testing.assert_array_equal(result.dims, [s.event.dim for s in steps])
    np.testing.assert_array_equal(result.is_alert, [s.alert is not None for s in steps])
    for column, expected in (
        (result.timestamps, [s.event.timestamp for s in steps]),
        (result.weights, [s.event.weight for s in steps]),
    ):
        assert column.dtype == np.float64
        np.testing.assert_array_equal(column, expected)
    for column, expected in (
        (result.residual_scores, [s.residual_score for s in steps]),
        (result.intensity_scores, [s.intensity_score for s in steps]),
        (result.combined_scores, [s.combined_score for s in steps]),
        (
            result.intensities_before,
            [s.snapshot.intensity_before[s.event.dim] if s.snapshot else np.nan for s in steps],
        ),
    ):
        assert column.shape == (len(steps),) and column.dtype == np.float64
        np.testing.assert_array_equal(np.isnan(column), np.isnan(expected))
        assert np.all(np.abs(column - expected)[~np.isnan(column)] < 1e-10)
    np.testing.assert_array_equal(
        result.combined_scores, np.maximum(result.residual_scores, result.intensity_scores)
    )
    expected_alerts = tuple(s.alert for s in steps if s.alert is not None)
    assert isinstance(result.alerts, tuple)
    for alert, expected in zip(result.alerts, expected_alerts, strict=True):
        assert alert.timestamp == expected.timestamp
        assert_close(asdict(alert), asdict(expected))


def compare_calls(config, times, dims, weights, ids, cuts):
    batch, single = StreamHawkes(config), StreamHawkes(config)
    start = 0
    for stop in (*cuts, len(times)):
        columns = [x[start:stop] for x in (times, dims, weights, ids)]
        steps = [
            step for row in zip(*columns, strict=True) for step in single.observe_detailed(*row)
        ]
        check_result(batch.observe_batch_detailed(*columns), steps, stop - start)
        assert batch.stats() == single.stats()
        assert_close(batch.snapshot_state(), single.snapshot_state())
        start = stop
    tail, expected = batch.flush_detailed(), single.flush_detailed()
    assert_close([asdict(s) for s in tail], [asdict(s) for s in expected])
    assert batch.stats() == single.stats()
    assert_close(batch.snapshot_state(), single.snapshot_state())
    return batch


@settings(max_examples=70, deadline=None)
@given(
    d=st.integers(1, 4),
    m=st.integers(1, 3),
    policy=st.sampled_from(["keep_zero_dt", "micro_jitter", "merge_count"]),
    delay=st.sampled_from([0.0, 0.25]),
    late=st.sampled_from(["drop", "clamp_to_watermark", "audit_only"]),
    warmup=st.sampled_from([0, 12]),
    refit=st.booleans(),
    cooldown=st.sampled_from([0, 2]),
    seed=st.integers(0, 2**32 - 1),
)
@example(4, 3, "merge_count", 0.25, "audit_only", 12, True, 2, 42)
@example(1, 2, "micro_jitter", 0.0, "clamp_to_watermark", 0, True, 0, 7)
def test_batch_equivalence(d, m, policy, delay, late, warmup, refit, cooldown, seed):
    rng = np.random.default_rng(seed)
    beta = rng.uniform(0.5, 3.0, (d, m))
    params = HawkesParams.from_arrays(
        rng.uniform(0.4, 1.4, d), beta * rng.uniform(0.05, 0.3, (d, d, m)) / (d * m), beta
    )
    config = StreamHawkesConfig(
        dimensions=tuple(f"source-{i}" for i in range(d)),
        initial_params=None if warmup else params,
        n_kernels=m,
        warmup_events=warmup,
        duplicate_policy=policy,
        max_out_of_order_delay=delay,
        late_policy=late,
        enable_online_refit=refit,
        alert_cooldown_events=cooldown,
        online_calibration=OnlineCalibrationConfig(
            window_events=15,
            min_events_to_fit=6,
            refit_interval=5,
            em_config=CalibrationConfig(max_iter=3),
        ),
    )
    n = 64
    gaps = rng.uniform(0.25, 1.5, n)
    gaps[5::7] = 0
    gaps[30:44] = 1e-5
    times = np.cumsum(gaps)
    times[14] = times[13] - 0.125
    times[51] = times[50] - 1.0
    dims = rng.integers(d, size=n)
    weights = rng.uniform(0.2, 1.6, n)
    dims[29:44] = 0
    weights[30:44] = 4.0
    ids = [f"id-{i}" if i % 4 else None for i in range(n)]
    detector = compare_calls(config, times, dims, weights, ids, (5, 37))
    assert detector.stats().alert_count > 0
    if refit:
        assert detector.stats().frozen_events_skipped > 0
        assert detector.stats().refit_count > int(bool(warmup))


PARAMS = HawkesParams.from_arrays([1, 2], [[0.2, 0.1], [0.05, 0.4]], [2.0])
CONFIG = StreamHawkesConfig(dimensions=("a", "b"), initial_params=PARAMS, warmup_events=0)


class Series:
    def __init__(self, values):
        self.values = values

    def to_numpy(self):
        return np.asarray(self.values)


class ArrayColumn:
    def __init__(self, values):
        self.values = values

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.values, dtype=dtype)


@pytest.mark.parametrize("wrap", [list, tuple, np.asarray, Series, ArrayColumn])
@pytest.mark.parametrize("dtype", [np.int32, np.int64, str, object])
def test_columns(wrap, dtype):
    dims = ["a", "b", "b", "b"] if dtype is str else [0, 1, 1, 1]
    if dtype is object:
        dims = ["a", 1, np.int32(1), "b"]
    columns = [
        wrap(np.array([0, 1, 1, 1], dtype=np.float32)),
        wrap(np.array(dims, dtype=dtype)),
        wrap(np.array([1, 1, 10, 2], dtype=np.float64)),
        wrap(np.array([None, "B", "C", "D"], dtype=object)),
    ]
    single = StreamHawkes(CONFIG)
    steps = [
        s
        for row in zip(
            [0, 1, 1, 1], [0, 1, 1, 1], [1, 1, 10, 2], [None, "B", "C", "D"], strict=True
        )
        for s in single.observe_detailed(*row)
    ]
    result = StreamHawkes(CONFIG).observe_batch_detailed(*columns)
    check_result(result, steps, 4)
    assert result.alerts and result.alerts[0].event_id == "C"
    assert StreamHawkes(CONFIG).observe_batch(*columns) == list(result.alerts)


@pytest.mark.parametrize(
    "bad",
    [
        {"timestamps": x}
        for x in (
            "12",
            b"12",
            1,
            [[1, 2]],
            [1, np.nan],
            [1, np.inf],
            [1, True],
            np.array([True, False]),
            np.array([1, np.bool_(True)], dtype=object),
        )
    ]
    + [
        {"dims": x}
        for x in (
            None,
            [0],
            [0, 2],
            [-1, 0],
            [0, "invalid"],
            "ab",
            [0, False],
            [0.0, 1.0],
            np.array([True, False]),
            np.array([0, np.bool_(False)], dtype=object),
            np.array([0, 2**64 - 1], dtype=np.uint64),
            [[0], [1]],
        )
    ]
    + [
        {"weights": x}
        for x in (
            [1],
            [1, 0],
            [1, -0.1],
            [1, np.inf],
            [1, np.nan],
            [1, True],
            np.array([False, True]),
            [[1], [1]],
        )
    ]
    + [{"event_ids": x} for x in ("ab", ["a"], ["a", 1], ["a", False], [["a"], ["b"]])],
)
def test_transactional_validation(bad):
    model = StreamHawkes(replace(CONFIG, max_out_of_order_delay=0.25))
    model.observe_batch([-2, -1], [0, 1])
    before = model.snapshot_state()
    args = {"timestamps": [1, 2], "dims": [0, 1], **bad}
    for method in (model.observe_batch, model.observe_batch_detailed):
        with pytest.raises(ValueError):
            method(**args)
        assert model.snapshot_state() == before


@pytest.mark.parametrize("name", ["timestamps", "dims", "weights", "event_ids"])
def test_masked_column_is_transactional(name):
    model = StreamHawkes(CONFIG)
    model.observe(0, 1)
    before = model.snapshot_state()
    args = dict(timestamps=[1, 2], dims=[0, 1], weights=[1, 2], event_ids=["a", "b"])
    args[name] = np.ma.array(args[name], mask=[False, True])
    for method in (model.observe_batch, model.observe_batch_detailed):
        with pytest.raises(ValueError, match=f"{name} must not contain masked values"):
            method(**args)
        assert model.snapshot_state() == before


def assert_restorable_prefix(model, expected, count):
    state = model.snapshot_state()
    stats = model.stats()
    assert state["engine"]["event_count"] == stats.processed_events == count
    assert stats.dedup.output_count == stats.watermark.emitted_count == count
    assert_close(state, expected.snapshot_state())
    restored = StreamHawkes()
    restored.restore_state(state)
    assert restored.snapshot_state() == state


@pytest.mark.parametrize("method", ["observe_batch", "observe_batch_detailed"])
def test_attribution_overflow_preserves_prior_alerts_and_jitter(method):
    config = StreamHawkesConfig(
        initial_params=HawkesParams.univariate(1.0, 0.5, 2.0),
        warmup_events=0,
        duplicate_policy="micro_jitter",
    )
    model, expected = StreamHawkes(config), StreamHawkes(config)
    times = [0, 0, 0, 20, 20, 21]
    weights = [1, 10, 1, 1e307, 1.7e308, 1]
    assert expected.observe_batch(times[:4], weights=weights[:4])
    with pytest.raises(ValueError, match="Invalid intensity decomposition"):
        getattr(model, method)(times, weights=weights)
    assert_restorable_prefix(model, expected, 4)
    # Retrying the failed jump in a fresh chunk must commit nothing.
    with pytest.raises(ValueError):
        getattr(model, method)(times[4:], weights=weights[4:])
    assert_restorable_prefix(model, expected, 4)


@pytest.mark.parametrize("method", ["observe_batch", "observe_batch_detailed"])
def test_gap_overflow_commits_only_finite_prefix(method):
    model, expected = StreamHawkes(CONFIG), StreamHawkes(CONFIG)
    times = [-1.7e308, -1.6e308, 1.7e308]
    expected.observe_batch(times[:2], [0, 1])
    with pytest.raises(ValueError, match="dt must be finite"):
        getattr(model, method)(times, [0, 1, 0])
    assert_restorable_prefix(model, expected, 2)


def test_vector_overflow_does_not_consume_cooldown():
    d = 24
    params = HawkesParams.from_arrays(
        np.ones(d), np.eye(d)[:, :, None] * np.full(3, 0.25), [1, 2, 3]
    )
    config = StreamHawkesConfig(
        dimensions=d, initial_params=params, warmup_events=0, alert_cooldown_events=2
    )
    model, expected = StreamHawkes(config), StreamHawkes(config)
    assert expected.observe_batch([0, 0], [0, 0], [1, 20])
    with pytest.raises(ValueError, match="Non-finite batch state"):
        model.observe_batch([0, 0, 0], [0, 0, 0], [1, 20, 1.7e308])
    assert_restorable_prefix(model, expected, 2)


def test_failed_refit_preserves_full_window_and_counters(monkeypatch):
    config = replace(
        CONFIG,
        online_calibration=OnlineCalibrationConfig(
            window_events=3, min_events_to_fit=3, refit_interval=4
        ),
    )
    model, expected = StreamHawkes(config), StreamHawkes(config)
    expected.observe_batch([0, 1, 2], [0, 1, 0])

    def fail_fit(*args, **kwargs):
        raise ValueError("failed fit")

    monkeypatch.setattr(type(model._calibrator), "fit_now", fail_fit)
    with pytest.raises(ValueError, match="failed fit"):
        model.observe_batch([0, 1, 2, 3], [0, 1, 0, 1])
    assert_restorable_prefix(model, expected, 3)


def test_invalid_last_row_before_any_chunk_commits():
    model = StreamHawkes(CONFIG)
    before = model.snapshot_state()
    times = np.arange(9000)
    ids = [None] * len(times)
    ids[-1] = 42
    with pytest.raises(ValueError):
        model.observe_batch(times, times % 2, event_ids=ids)
    assert model.snapshot_state() == before


def test_warmup_boundary_and_alert_only_continuation():
    config = StreamHawkesConfig(warmup_events=8, alert_cooldown_events=2)
    single, batch = StreamHawkes(config), StreamHawkes(config)
    times = np.arange(12)
    steps = [s for t in times for s in single.observe_detailed(t)]
    result = batch.observe_batch_detailed(times)
    check_result(result, steps, len(times))
    assert np.isnan(result.intensities_before[:7]).all()
    assert np.isfinite(result.intensities_before[7:]).all()
    assert not result.combined_scores[:8].any()
    spikes = np.full(20, times[-1])
    expected = [asdict(a) for t in spikes for a in single.observe(t)]
    assert expected
    assert_close([asdict(a) for a in batch.observe_batch(spikes)], expected)
    assert batch.stats() == single.stats()
    assert_close(batch.snapshot_state(), single.snapshot_state())


def test_empty_and_pending_batches():
    model = StreamHawkes(replace(CONFIG, duplicate_policy="merge_count"))
    check_result(model.observe_batch_detailed([1, 1], ["b", 0]), [], 2)
    before = model.snapshot_state()
    assert model.observe_batch([]) == []
    check_result(model.observe_batch_detailed([]), [], 0)
    assert model.snapshot_state() == before
    result = model.observe_batch_detailed([2], [0])
    assert result.n_ingested == 1 and result.n_emitted == 2
    assert result.dims.tolist() == [0, 1]
    assert len(model.flush_detailed()) == 1


def test_custom_backend(monkeypatch):
    class CountingBackend(NumpyBackend):
        calls = 0

        def step_inplace(self, *args):
            self.calls += 1
            return super().step_inplace(*args)

    backend = CountingBackend()
    monkeypatch.setitem(backends._backends, "counting", backend)
    config = replace(CONFIG, backend="counting", warmup_events=3)
    compare_calls(config, np.arange(12), [0, 1] * 6, [1.0] * 12, [None] * 12, (2, 7))
    assert backend.calls == 24


def test_chunk_boundaries_and_continuation():
    n = 8300
    times = 1.8e10 + np.arange(n, dtype=np.float64)
    times[4094:4099] = times[4094]
    times[8191:8194] = times[8191]
    original = times.copy()
    config = replace(CONFIG, duplicate_policy="micro_jitter", enable_online_refit=False)
    model = compare_calls(config, times, np.arange(n) % 2, np.ones(n), [None] * n, (4096,))
    np.testing.assert_array_equal(times, original)
    restored = StreamHawkes()
    restored.restore_state(model.snapshot_state())
    restored.observe(times[-1] + 1, 1)
    model.observe_batch([times[-1] + 1], [1])
    assert_close(restored.snapshot_state(), model.snapshot_state())


def test_tied_window_and_delayed_refit():
    config = replace(
        CONFIG,
        online_calibration=OnlineCalibrationConfig(
            window_events=4,
            min_events_to_fit=3,
            refit_interval=3,
            em_config=CalibrationConfig(max_iter=2),
        ),
    )
    model = compare_calls(
        config, [0] * 10 + [1, 2, 3, 4], [0, 1] * 7, [0.2] * 14, list("abcdefghijklmn"), (2, 7)
    )
    assert model.stats().refit_count == 2


@pytest.mark.parametrize("refit", [False, True])
def test_high_dimensional_batch_equivalence(refit):
    d, m, n = 24, 3, 180
    rng = np.random.default_rng(472)
    beta = rng.uniform(0.5, 3, (d, m))
    params = HawkesParams.from_arrays(
        rng.uniform(0.4, 1.4, d), beta * rng.uniform(0.05, 0.3, (d, d, m)) / (d * m), beta
    )
    config = StreamHawkesConfig(
        dimensions=d,
        initial_params=params,
        warmup_events=0,
        enable_online_refit=refit,
        alert_cooldown_events=2,
        online_calibration=OnlineCalibrationConfig(
            window_events=64,
            min_events_to_fit=32,
            refit_interval=40,
            em_config=CalibrationConfig(max_iter=3),
        ),
    )
    gaps = rng.uniform(0.03, 0.1, n)
    dims = rng.integers(d, size=n)
    weights = rng.uniform(0.5, 1.5, n)
    gaps[100:120], dims[100:120], weights[100:120] = 1e-5, 7, 5.0
    ids = [f"id-{i}" for i in range(n)]
    model = compare_calls(config, gaps.cumsum(), dims, weights, ids, (109,))
    assert model.stats().alert_count > 1
    if refit:
        assert model.stats().refit_count >= 2
        assert model.stats().frozen_events_skipped > 0


def measure_steady(d, m):
    n = 10_000
    model = HawkesParams.from_arrays(np.ones(d), np.full((d, d, m), 0.15 / d), np.arange(1, m + 1))
    config = StreamHawkesConfig(
        dimensions=d, initial_params=model, warmup_events=0, enable_online_refit=False
    )
    events = simulate_hawkes(model, max_events=n, seed=42)
    times = np.array([e.timestamp for e in events])
    dims = np.array([e.dim for e in events])
    single, batch = StreamHawkes(config), StreamHawkes(config)
    start = time.perf_counter()
    for event in events:
        single.observe(event.timestamp, event.dim)
    single_time = time.perf_counter() - start
    start = time.perf_counter()
    batch.observe_batch(times, dims)
    batch_time = time.perf_counter() - start
    assert batch.stats() == single.stats()
    assert_close(batch.snapshot_state(), single.snapshot_state())
    return n / single_time, n / batch_time


@pytest.mark.parametrize(("d", "m"), [(1, 2), (3, 1)])
def test_steady_speedup(d, m):
    single, batch = measure_steady(d, m)
    print(f"D={d}, M={m}: {single:.2f} vs {batch:.2f} events/s, {batch / single:.2f}x")
    assert batch >= 2 * single


def test_high_dimensional_throughput():
    single, batch = measure_steady(32, 3)
    print(f"D=32, M=3: {single:.2f} vs {batch:.2f} events/s, {batch / single:.2f}x")
    assert batch >= single

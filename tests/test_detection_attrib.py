"""Statistical and lifecycle checks for the public streaming detector."""

import json
import math
from dataclasses import asdict, replace

import numpy as np
import pytest
from scipy.stats import kstest

from streamhawkes import (
    AnomalyCause,
    CUSUMConfig,
    DualChannelCUSUM,
    EnginePhase,
    Event,
    HawkesEngine,
    HawkesParams,
    OnlineCalibrationConfig,
    StreamHawkes,
    StreamHawkesConfig,
    simulate_hawkes,
)
from streamhawkes.detection import attribute_anomaly

UNI = HawkesParams.univariate(0.7, [0.18, 0.48], [0.6, 3.0])
MULTI = HawkesParams.from_arrays(
    [0.5, 0.65, 0.45],
    [
        [[0.10, 0.22], [0.04, 0.08], [0.08, 0.16]],
        [[0.07, 0.12], [0.13, 0.24], [0.03, 0.15]],
        [[0.03, 0.17], [0.09, 0.16], [0.11, 0.29]],
    ],
    [0.8, 3.0],
)


def check_alert(step):
    alert = step.alert
    if alert is None:
        return
    a = alert.attribution
    assert step.snapshot is not None
    assert alert.dim == step.event.dim and alert.event_id == step.event.event_id
    assert alert.score == step.combined_score == max(step.residual_score, step.intensity_score)
    assert alert.residual_score == a.residual_excess_score == step.residual_score
    assert alert.intensity_score == a.intensity_surge_score == step.intensity_score
    assert abs(a.total_intensity - step.snapshot.intensity_before[alert.dim]) < 1e-10
    assert (
        abs(a.baseline_intensity + a.self_excitation + a.cross_excitation - a.total_intensity)
        < 1e-10
    )
    assert abs(sum(a.cross_excitation_by_dim.values()) - a.cross_excitation) < 1e-10
    assert 0 <= a.endogenous_share <= 1
    if a.endogenous_share > 0:
        assert sum(v for _, v in a.top_trigger_dims) == pytest.approx(1)


def step_one(detector, event):
    (step,) = detector.update_detailed(event)
    check_alert(step)
    return step


@pytest.mark.parametrize("params", [UNI, MULTI], ids=["univariate", "multivariate"])
@pytest.mark.parametrize("warmup", [0, 400])
def test_stationary_null(params, warmup):
    cfg = StreamHawkesConfig(
        dimensions=params.n_dims,
        decay_scales=params.beta[0],
        initial_params=None if warmup else params,
        warmup_events=warmup,
        enable_online_refit=bool(warmup),
        cusum=CUSUMConfig(target_fpr=0.01),
    )
    seeds = (123,) if params.n_dims == 1 else (0, 1, 2, 3, 4, 123)
    check_null(cfg, params, seeds)


@pytest.mark.parametrize("warmup", [0, 400])
def test_stationary_null_with_prior(warmup):
    # Exercise the separate path where warmup EM blends an existing calibration.
    cfg = StreamHawkesConfig(
        dimensions=3,
        initial_params=MULTI,
        warmup_events=warmup,
        enable_online_refit=bool(warmup),
        online_calibration=OnlineCalibrationConfig(ema_blend=0.25),
        cusum=CUSUMConfig(target_fpr=0.01),
    )
    check_null(cfg, MULTI, (456,))


@pytest.mark.parametrize("warmup", [0, 400])
def test_multivariate_holdout(warmup):
    cfg = StreamHawkesConfig(
        dimensions=3,
        initial_params=None if warmup else MULTI,
        decay_scales=MULTI.beta[0],
        warmup_events=warmup,
        enable_online_refit=bool(warmup),
        cusum=CUSUMConfig(target_fpr=0.01),
    )
    check_null(cfg, MULTI, (20261229,))


def check_null(cfg, params, seeds):
    # Test the full residual stream for each run, then each dimension across replications.
    by_dim = [[] for _ in range(params.n_dims)]
    for seed in seeds:
        residuals = check_run(cfg, params, seed)
        for combined, sample in zip(by_dim, residuals, strict=True):
            combined.extend(sample)
    pvalues = [float(kstest(r, "expon").pvalue) for r in by_dim]
    print(f"KS by dimension across seeds {seeds}: {pvalues}")
    assert all(p > 0.01 for p in pvalues)


def check_run(cfg, params, seed):
    detector = StreamHawkes(cfg)
    events = simulate_hawkes(params, max_events=3000, seed=seed)
    steps = [step_one(detector, event) for event in events]
    live = steps[cfg.warmup_events :]
    # Include frozen observations so neither KS nor error rates censor anomalies.
    residuals = [[] for _ in range(params.n_dims)]
    active = []
    for step in live:
        tau = step.snapshot.time_rescaled_residual
        if tau is not None:
            residuals[step.event.dim].append(tau)
            if step.phase == EnginePhase.ACTIVE:
                active.append(tau)
    active_p = kstest(active, "expon").pvalue
    pvalues = [kstest(r, "expon").pvalue for r in [np.concatenate(residuals), *residuals]]
    alerts = [s.alert for s in live if s.alert]
    episodes = sum(a.is_episode_start for a in alerts)
    print(
        f"D={params.n_dims} seed={seed} warmup={cfg.warmup_events} "
        f"episodes={episodes}/{len(live)} alerts={len(alerts)}/{len(live)} "
        f"active KS={active_p} all KS={[float(p) for p in pvalues]}"
    )
    assert active_p > 0.01
    assert pvalues[0] > 0.01
    assert episodes / len(live) <= 2 * cfg.cusum.target_fpr
    assert len(alerts) / len(live) < 0.03
    return residuals


def precalibrated(params, **kwargs):
    return StreamHawkes(
        StreamHawkesConfig(
            initial_params=params,
            warmup_events=0,
            enable_online_refit=False,
            **kwargs,
        )
    )


def check_accuracy(alerts, cause):
    correct = sum(a.attribution.primary_cause == cause for a in alerts)
    print(f"{cause.value}: {correct}/{len(alerts)}")
    assert alerts and correct / len(alerts) >= 0.9


def test_exogenous_spike_onsets():
    params = HawkesParams.univariate(0.5, 0.2, 1.0)
    onsets, delays = [], []
    for seed in range(50):
        detector = precalibrated(params)
        for event in simulate_hawkes(params, end_time=100, seed=seed):
            step_one(detector, event)
        rng = np.random.default_rng(500 + seed)
        for i, t in enumerate(100 + rng.exponential(1 / 5.0, 30).cumsum(), start=1):
            step = step_one(detector, Event(t))
            if step.alert:
                assert step.alert.is_episode_start and step.residual_score >= 1
                onsets.append(step.alert)
                delays.append(i)
                break
    assert len(onsets) == 50 and max(delays) <= 20
    print(f"onset mean={np.mean(delays)} max={max(delays)}")
    check_accuracy(onsets, AnomalyCause.EXOGENOUS_SPIKE)


def test_self_cascades():
    params = HawkesParams.univariate(0.08, 0.85, 1.0)
    cluster = HawkesParams.univariate(0.08, 0.95, 1.0)
    alerts = []
    for seed in range(10):
        detector = precalibrated(params)
        events = simulate_hawkes(cluster, max_events=300, seed=seed)
        steps = [step_one(detector, e) for e in events]
        assert any(s.intensity_score >= 1 and s.alert for s in steps)
        alerts.extend(s.alert for s in steps if s.alert)
    check_accuracy(alerts, AnomalyCause.ENDOGENOUS_SELF_CASCADE)


def test_cross_cascades():
    params = HawkesParams.from_arrays([0.1, 0.1], [[0, 0], [0.96, 0.036]], [1.2])
    alerts = []
    for seed in range(10):
        detector = precalibrated(params, dimensions=("order_cancel", "trade"))
        cancels = np.arange(60) * 0.001
        for t in cancels:
            step_one(detector, Event(t, 0))
        # Conditional Ogata thinning on trade with the cancellation history fixed.
        t = cancels[-1]
        excitation = 0.96 * np.exp(-1.2 * (t - cancels)).sum()
        rng = np.random.default_rng(seed)
        trades = []
        while t < 2.0:
            bound = 0.1 + excitation
            dt = rng.exponential(1 / bound)
            t += dt
            excitation *= np.exp(-1.2 * dt)
            if t <= 2.0 and rng.uniform(0, bound) <= 0.1 + excitation:
                trades.append(step_one(detector, Event(t, 1)))
                excitation += 0.036
        assert any(s.intensity_score >= 1 and s.alert for s in trades)
        alerts.extend(s.alert for s in trades if s.alert)
    assert all(a.attribution.top_trigger_dims[0][0] == "order_cancel" for a in alerts)
    check_accuracy(alerts, AnomalyCause.ENDOGENOUS_CROSS_CASCADE)


def test_cusum_weighted_llr_drift_hysteresis_and_restore():
    params = HawkesParams.from_arrays([1, 1], [[0, 0], [0, 0]], [1])
    cusum = DualChannelCUSUM(2, params)
    h = -math.log(0.005 / 4)
    np.testing.assert_allclose(cusum.res_threshold, [h, h])
    np.testing.assert_allclose(cusum.int_threshold, [h, h])
    drift = math.log(3) / 2
    np.testing.assert_allclose(cusum.int_drift, [drift, drift])
    first = HawkesEngine(params).step(Event(0, weight=10))
    assert cusum.update(first, params).residual_score == 0
    snap = replace(first, time_rescaled_residual=0.5, intensity_before=np.array([5, 1]))
    out = cusum.update(snap, params)
    assert out.residual_score == pytest.approx((10 * math.log(2.5) - 0.75) / h)
    assert out.intensity_score == pytest.approx(10 * (math.log(5) - drift) / h)
    assert out.is_episode_start and out.any_alert_active
    assert not cusum.update(replace(snap, dim=1, weight=1), params).alert_active
    state = json.loads(json.dumps(cusum.snapshot_state()))
    for bad in (
        {"alert_active": [False, False]},
        {"res_cusum": [1]},
        {"int_threshold": [0, 2]},
        {"int_drift": [np.nan, 1]},
        {"int_cusum": [100, 1]},
        {"alert_active": [1, 0]},
    ):
        with pytest.raises(ValueError):
            cusum.restore_state({**state, **bad})
        assert cusum.snapshot_state() == state
    capped = cusum.update(replace(snap, weight=1000), params)
    assert capped.residual_score == capped.intensity_score == 3
    assert not capped.is_episode_start
    cusum.reset()
    assert not cusum.alert_active.any()
    cusum.restore_state(state)
    low = replace(first, time_rescaled_residual=100)
    held = cusum.update(low, params)
    assert held.intensity_score == pytest.approx(out.intensity_score - drift / h)
    for _ in range(7):
        held = cusum.update(low, params)
    assert not held.triggered and held.alert_active and held.any_alert_active
    for _ in range(6):
        released = cusum.update(low, params)
    assert not released.any_alert_active


def test_empirical_calibration_and_sparse_fallback():
    params = HawkesParams.from_arrays([1, 1], [[0.1, 0], [0, 0.7]], [1])
    detector = DualChannelCUSUM(2, params)
    sparse_drift = math.log1p(0.7 / 0.3)
    np.testing.assert_allclose(detector.int_drift, [math.log(3) / 2, sparse_drift])
    z = np.repeat([0.0, 1.0, 3.0], [75, 15, 10])
    base = HawkesEngine(params).step(Event(0))
    mean = params.stationary_intensity()
    snapshots = [replace(base, intensity_before=mean * np.exp(v)) for v in z]
    detector.calibrate_from_null([*snapshots, *[replace(base, dim=1)] * 14], params)
    drift = 1 + np.std(z) / 4
    np.testing.assert_allclose(detector.int_drift, [drift, sparse_drift])
    series = np.r_[np.zeros(90), np.arange(1, 11) * (3 - drift)]
    threshold = max(1.05 * series.max(), 1.15 * np.quantile(series, 1 - 0.005 / 4))
    np.testing.assert_allclose(detector.int_threshold, [threshold, -math.log(0.005 / 4)])
    assert all(not detector.update(s, params).triggered for s in snapshots)


def test_attribution_boundaries_and_sources():
    def classify(res, surge, mu=1):
        return attribute_anomaly(
            dim=1,
            dim_names=("a", "b", "c"),
            mu_d=mu,
            excitation_row_before=np.array([3.0, 5.5, 1.5]),
            residual_score=res,
            intensity_score=surge,
        )

    mixed = classify(1, 0.75)
    assert mixed.primary_cause == AnomalyCause.MIXED
    assert mixed.cross_excitation_by_dim == {"a": 3, "c": 1.5}
    assert mixed.top_trigger_dims == (("b", 0.55), ("a", 0.3), ("c", 0.15))
    assert classify(1, 1).primary_cause == AnomalyCause.MIXED
    assert classify(1, 1.5).primary_cause == AnomalyCause.ENDOGENOUS_SELF_CASCADE
    assert classify(1.5, 1, 10).primary_cause == AnomalyCause.EXOGENOUS_SPIKE
    assert classify(0, 1, 11).primary_cause == AnomalyCause.EXOGENOUS_SPIKE
    assert classify(0, 0.8).primary_cause == AnomalyCause.ENDOGENOUS_SELF_CASCADE


def test_config_and_source_specific_bank():
    for options in (
        {"dimensions": True},
        {"dimensions": "trade"},
        {"dimensions": ["a", "a"]},
        {"dimensions": [" "]},
        {"warmup_events": 1},
        {"decay_scales": []},
        {"decay_scales": [0]},
        {"decay_scales": [np.inf]},
        {"alert_cooldown_events": -1},
        {"initial_params": HawkesParams.univariate(1, 1, 1)},
        {"initial_params": MULTI},
        {"initial_params": UNI, "decay_scales": [1]},
        {"duplicate_policy": "unknown"},
    ):
        with pytest.raises(ValueError):
            StreamHawkesConfig(**options)
    for options in (
        {"target_fpr": 0.5},
        {"residual_rate_multiplier": 1},
        {"intensity_surge_ratio": 1},
        {"cusum_cap_factor": 1},
        {"hysteresis_release_ratio": 0},
        {"min_intensity_threshold": 0},
        {"intensity_surge_ratio": np.inf},
    ):
        with pytest.raises(ValueError):
            CUSUMConfig(**options)
    p = HawkesParams.from_arrays([1, 1], [[0.2, 0], [0, 0.3]], [[1], [2]])
    cfg = StreamHawkesConfig(dimensions=["a", "b"], initial_params=p, warmup_events=4)
    assert StreamHawkesConfig.from_dict(json.loads(json.dumps(cfg.to_dict()))) == cfg
    detector = StreamHawkes(cfg)
    for i in range(4):
        detector.observe(i, cfg.dim_names[i % 2])
    np.testing.assert_array_equal(detector.params.beta, p.beta)
    before = detector.snapshot_state()
    for dim in ("c", 2, -1, True):
        with pytest.raises(ValueError):
            detector.observe(5, dim)
        assert detector.snapshot_state() == before


def test_warmup_replay_window_and_tied_fallback():
    for tied in (True, False):
        cfg = StreamHawkesConfig(
            warmup_events=20,
            online_calibration=OnlineCalibrationConfig(
                window_events=10,
                min_events_to_fit=10,
                refit_interval=2,
            ),
        )
        detector = StreamHawkes(cfg)
        events = [Event(0 if tied else i, weight=1.5) for i in range(20)]
        steps = [step_one(detector, e) for e in events]
        assert all(s.snapshot is None and s.phase == EnginePhase.WARMING_UP for s in steps[:-1])
        assert steps[-1].phase == EnginePhase.ACTIVE and steps[-1].combined_score == 0
        assert steps[-1].alert is None and detector.params.is_stationary()
        ref = HawkesEngine(detector.params)
        for event in events:
            expected = ref.step(event)
        np.testing.assert_array_equal(
            expected.intensity_before, steps[-1].snapshot.intensity_before
        )
        state = detector.snapshot_state()
        assert state["engine"]["r_state"] == ref.r_state.tolist()
        assert state["calibrator"]["window"] == [asdict(e) for e in events[-10:]]
        assert detector.stats().accepted_events == 20
        assert detector.stats().refit_count == int(not tied)
        detector.observe(30)
        detector.observe(31)
        assert detector.stats().refit_count == int(not tied) + 1


def test_global_freeze_and_dimension_local_cooldown():
    p = HawkesParams.from_arrays([1, 1], [[0, 0], [0, 0]], [1])
    detector = StreamHawkes(
        StreamHawkesConfig(
            dimensions=2,
            initial_params=p,
            warmup_events=0,
            alert_cooldown_events=2,
        )
    )
    steps = [step_one(detector, Event(i * 0.001)) for i in range(25)]
    hits = [i for i, s in enumerate(steps) if s.alert]
    assert len(hits) >= 4 and np.all(np.diff(hits) == 3)
    assert all(s.combined_score >= 1 for s in steps[hits[0] :])
    assert detector.phase == EnginePhase.FROZEN_ADAPTATION
    cal = detector.snapshot_state()["calibrator"]
    assert cal["frozen_events_skipped"] == len(steps) - hits[0]
    assert detector.observe(1.0, 1) == []
    assert detector.snapshot_state()["calibrator"] == {
        **cal,
        "frozen_events_skipped": cal["frozen_events_skipped"] + 1,
    }
    detector.observe(100.0)
    assert detector.phase == EnginePhase.ACTIVE
    assert detector.stats().accepted_events == hits[0] + 1


def test_dirty_stream_checkpoint(tmp_path):
    names = ("order_new", "order_cancel", "trade")
    cfg = StreamHawkesConfig(
        dimensions=names,
        warmup_events=60,
        max_out_of_order_delay=0.2,
        duplicate_policy="micro_jitter",
        alert_cooldown_events=2,
        online_calibration=OnlineCalibrationConfig(
            window_events=80,
            refit_interval=20,
            min_events_to_fit=40,
        ),
    )
    events = [Event(i * 0.5, i % 3) for i in range(100)]
    events += [Event(50.1, 1), Event(50, 2), Event(50.1, 0), Event(47, 0)]
    events += [Event(51 + i * 0.005, 1, 1.5, f"burst-{i}") for i in range(120)]
    events += [Event(100 + i, i % 3) for i in range(100)]

    def feed(detector, batch):
        steps = []
        for e in batch:
            steps.extend(detector.observe_detailed(e.timestamp, names[e.dim], e.weight, e.event_id))
        return steps

    control = StreamHawkes(cfg)
    prefix = feed(control, events[:185])
    assert control.phase == EnginePhase.FROZEN_ADAPTATION
    assert control.stats().watermark.buffered_count > 0
    assert control.stats().watermark.dropped_late_count == 1
    assert control.stats().dedup.jittered_count == 1
    assert control.stats().refit_count >= 2
    path = tmp_path / "guard.json"
    control.save_checkpoint(path)
    resumed = StreamHawkes.load_checkpoint(path)
    assert resumed.snapshot_state() == control.snapshot_state()
    expected = feed(control, events[185:]) + control.flush_detailed()
    actual = feed(resumed, events[185:]) + resumed.flush_detailed()
    assert any(s.alert and s.alert.event_id for s in expected)
    assert len(expected) == len(actual)
    for s in prefix + expected + actual:
        check_alert(s)
    for left, right in zip(expected, actual, strict=True):
        assert replace(left, snapshot=None) == replace(right, snapshot=None)
        for key, value in asdict(left.snapshot).items():
            np.testing.assert_array_equal(value, getattr(right.snapshot, key))
    assert control.stats() == resumed.stats()
    assert control.snapshot_state() == resumed.snapshot_state()
    assert control.phase == EnginePhase.ACTIVE and control.stats().frozen_events_skipped > 0


def test_restore_pending_merge_and_transactional_rejection():
    detector = StreamHawkes(StreamHawkesConfig(warmup_events=3, duplicate_policy="merge_count"))
    resumed = StreamHawkes()
    for t in [1, 1, 2, 3, 4]:
        resumed.restore_state(json.loads(json.dumps(detector.snapshot_state())))
        assert detector.observe(t) == resumed.observe(t)
        assert detector.snapshot_state() == resumed.snapshot_state()
    assert detector.flush() == resumed.flush()
    before = resumed.snapshot_state()
    corrupt = detector.snapshot_state()
    corrupt["warmup"]["phase"] = "frozen_adaptation"
    with pytest.raises(ValueError):
        resumed.restore_state(corrupt)
    assert resumed.snapshot_state() == before

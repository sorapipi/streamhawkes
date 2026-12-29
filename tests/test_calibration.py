"""Statistical recovery, exact likelihood, and isolation of online adaptation."""

import json

import numpy as np
import pytest

from streamhawkes import (
    CalibrationConfig,
    Event,
    HawkesEngine,
    HawkesParams,
    OnlineCalibrationConfig,
    OnlineCalibrator,
    exact_log_likelihood,
    fit_hawkes_em,
    infer_decay_scales,
    project_spectral_radius,
    simulate_hawkes,
)

UNI = HawkesParams.univariate(0.7, [0.18, 0.48], [0.6, 3.0])
TWO = HawkesParams.from_arrays(
    [0.4, 0.55], [[[0.21, 0.45], [0.14, 0.3]], [[0.12, 0.3], [0.21, 0.54]]], [1.0, 3.0]
)
THREE = HawkesParams.from_arrays(
    [0.5, 0.65, 0.45],
    [
        [[0.10, 0.22], [0.04, 0.08], [0.08, 0.16]],
        [[0.07, 0.12], [0.13, 0.24], [0.03, 0.15]],
        [[0.03, 0.17], [0.09, 0.16], [0.11, 0.29]],
    ],
    [[0.7, 2.5], [0.8, 3.0], [0.9, 3.5]],
)


@pytest.mark.parametrize("model", [UNI, THREE], ids=["univariate", "multivariate"])
def test_em_likelihood(model):
    events = simulate_hawkes(model, max_events=300, seed=2026)
    end = events[-1].timestamp + 0.6
    fit = fit_hawkes_em(events, model.n_dims, model.beta, start_time=0, end_time=end)
    assert len(fit.ll_history) == fit.n_iter + 1
    assert np.all(np.diff(fit.ll_history) >= -1e-9)
    engine = HawkesEngine(fit.params, start_time=0)
    for event in events:
        engine.step(event)
    assert abs(fit.log_likelihood - exact_log_likelihood(fit.params, events, 0, end)) < 1e-9
    assert abs(fit.log_likelihood - engine.log_likelihood(end)) < 1e-9


@pytest.mark.parametrize(("model", "seed"), [(UNI, 123), (TWO, 456)], ids=["1d", "2d"])
def test_parameter_recovery(model, seed):
    events = simulate_hawkes(model, max_events=2500, seed=seed)
    fit = fit_hawkes_em(
        events, model.n_dims, model.beta, start_time=0, config=CalibrationConfig(max_iter=300)
    )
    assert fit.converged
    assert fit.params.spectral_radius() < 1.0
    assert np.all(np.abs(fit.params.mu / model.mu - 1) < 0.2)
    estimated, true = fit.params.branching_matrix(), model.branching_matrix()
    assert abs(estimated.sum() / true.sum() - 1) < 0.2
    assert np.linalg.norm(estimated - true) < 0.2 * np.linalg.norm(true)


def test_weighted_ties_and_zero_mass():
    events = [Event(0, 0, 2), Event(0, 0, 3), Event(1, 1, 2)]
    init = HawkesParams.from_arrays([1, 1], np.full((2, 2), 0.2), [2])
    fit = fit_hawkes_em(
        events, 2, [2], init_params=init, config=CalibrationConfig(max_iter=1, l2_reg=1)
    )
    # The second jump sees weight 2, the last sees both tied jumps after one decay.
    last = 5 * np.exp(-2)
    denominator = 5 * (-np.expm1(-2)) / 2 + 0.5
    np.testing.assert_allclose(fit.params.mu, [2 + 3 / 1.4, 2 / (1 + 0.2 * last)])
    expected = np.array([3 * 0.4 / 1.4, 2 * 0.2 * last / (1 + 0.2 * last)]) / denominator
    np.testing.assert_allclose(fit.params.alpha[:, 0, 0], expected)
    np.testing.assert_array_equal(fit.params.alpha[:, 1, 0], np.zeros(2))
    assert abs(fit.log_likelihood - exact_log_likelihood(fit.params, events)) < 1e-12


def test_projection_and_final_score():
    unstable = HawkesParams.from_arrays([1, 2], [[1.2, 0.3], [0.5, 1.1]], [1])
    stable = project_spectral_radius(unstable, 0.9)
    assert stable.spectral_radius() <= 0.9 + 1e-12
    np.testing.assert_allclose(stable.alpha, unstable.alpha * 0.9 / unstable.spectral_radius())
    assert np.all(stable.stationary_intensity() > 0)
    assert project_spectral_radius(stable) is stable
    events = [Event(0), Event(0.01), Event(0.02), Event(10)]
    fit = fit_hawkes_em(events, 1, [1], config=CalibrationConfig(max_spectral_radius=0.1))
    assert fit.projected and fit.params.spectral_radius() <= 0.1 + 1e-12
    assert abs(fit.log_likelihood - exact_log_likelihood(fit.params, events)) < 1e-12
    for limit in (0, 1, np.nan):
        with pytest.raises(ValueError):
            project_spectral_radius(stable, limit)


def test_decay_scales_and_validation():
    np.testing.assert_allclose(infer_decay_scales([1, 1]), [0.1, 1, 10])
    scales = infer_decay_scales([0, 1, 1, 4], 4)
    assert scales.dtype == np.float64
    np.testing.assert_allclose(scales, np.geomspace(0.05, 5, 4))
    assert np.all(infer_decay_scales([0, 1e-10]) <= 1e4)
    assert np.all(infer_decay_scales([0, 1e10]) >= 1e-4)
    with pytest.raises(ValueError):
        infer_decay_scales([], 0)
    for events in (
        [],
        [Event(1)],
        [Event(1), Event(1)],
        [Event(0), Event(2), Event(1)],
        [Event(0), Event(1, 1)],
    ):
        with pytest.raises(ValueError):
            fit_hawkes_em(events, 1, [1])
    for options in (
        {"start_time": 0.5},
        {"end_time": 0.5},
        {"end_time": np.inf},
        {"init_params": UNI},
    ):
        with pytest.raises(ValueError):
            fit_hawkes_em([Event(0), Event(1)], 1, [1], **options)
    for beta in ([], [0], [np.inf], [[1], [2]]):
        with pytest.raises(ValueError):
            fit_hawkes_em([Event(0), Event(1)], 1, beta)


def test_alert_freezes_window_and_refit_clock():
    config = OnlineCalibrationConfig(window_events=30, refit_interval=10, min_events_to_fit=15)
    normal = simulate_hawkes(UNI, max_events=80, seed=322)
    control, gated = [OnlineCalibrator(1, UNI.beta, config) for _ in range(2)]
    params = UNI
    for i, event in enumerate(normal):
        if i == 39:
            before = gated.snapshot_state()
            for _ in range(500):
                spike = Event(event.timestamp, weight=1e8)
                assert gated.observe(spike, current_params=params, is_alert_active=True) is None
            assert gated.snapshot_state() == {**before, "frozen_events_skipped": 500}
        expected = control.observe(event, current_params=params)
        actual = gated.observe(event, current_params=params)
        if expected is None:
            assert actual is None
        else:
            np.testing.assert_array_equal(actual.params.mu, expected.params.mu)
            np.testing.assert_array_equal(actual.params.alpha, expected.params.alpha)
            params = actual.params
    assert gated.refit_count == 7 and gated.accepted_events == 80
    assert list(gated.window) == normal[-30:]
    assert gated.frozen_events_skipped == 500


def test_online_blend_reprojection_and_delayed_refit():
    config = OnlineCalibrationConfig(refit_interval=2, min_events_to_fit=2, ema_blend=0.25)
    online = OnlineCalibrator(1, [1], config)
    old = HawkesParams.univariate(1, 2, 1)
    events = [Event(1), Event(1), Event(3)]
    assert online.observe(events[0]) is online.observe(events[1]) is None
    result = online.observe(events[2], current_params=old)
    raw = fit_hawkes_em(events, 1, [1], init_params=old, config=config.em_config)
    np.testing.assert_allclose(result.params.mu, 0.75 * old.mu + 0.25 * raw.params.mu)
    assert result.projected
    assert result.params.spectral_radius() == pytest.approx(0.95)
    assert abs(result.log_likelihood - exact_log_likelihood(result.params, events)) < 1e-12
    resumed = OnlineCalibrator(1, [1])
    resumed.restore_state(json.loads(json.dumps(online.snapshot_state())))
    assert resumed.snapshot_state() == online.snapshot_state()


def test_hot_swap_and_engine_restore_validation():
    engine = HawkesEngine(UNI)
    engine.step(Event(1))
    state = engine.snapshot_state()
    updated = HawkesParams.univariate(2, [0.2, 0.3], [0.6, 3])
    engine.update_params(updated)
    for key, value in state.items():
        np.testing.assert_array_equal(engine.snapshot_state()[key], value)
    np.testing.assert_allclose(engine.intensity_at(1), [2.5])
    for wrong in (
        TWO,
        HawkesParams.univariate(1, 1, 1),
        HawkesParams.univariate(1, [1, 1], [1, 3]),
    ):
        with pytest.raises(ValueError):
            engine.update_params(wrong)
        assert engine.params is updated
    for invalid in (
        {"event_count": True},
        {"has_dim_reference": [1]},
        {"has_dim_reference": ["1"]},
    ):
        with pytest.raises(ValueError):
            engine.restore_state({**state, **invalid})
    engine.restore_state({**state, "has_dim_reference": [True]})

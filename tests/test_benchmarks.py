"""Replay contracts, independently calculated metrics and M4 regression gates."""

import json
import sys
from dataclasses import replace

import numpy as np
import pytest

from streamhawkes import (
    Alert,
    AnomalyCause,
    DuplicateTimestampPolicy,
    EnginePhase,
    Event,
    StepResult,
)
from streamhawkes.benchmarks import (
    AnomalyWindow,
    BaselineStep,
    FixedWindowEWMABaseline,
    FixedWindowZScoreBaseline,
    average_precision,
    format_markdown_table,
    list_scenarios,
    load_scenario,
    run_benchmark,
)
from streamhawkes.benchmarks.runner import _evaluate, _main
from streamhawkes.detection import attribute_anomaly

BASELINES = (FixedWindowZScoreBaseline, FixedWindowEWMABaseline)


@pytest.mark.parametrize("name", list_scenarios())
def test_seeded_replay(name):
    scenario = load_scenario(name, seed=42, quick=True)
    assert scenario == load_scenario(name, seed=42, quick=True)
    assert scenario.events != load_scenario(name, seed=43, quick=True).events
    first, second = scenario.ground_truth_windows
    assert scenario.events[scenario.warmup_events - 1].timestamp < first.start_time
    assert second.start_time - first.end_time >= 40
    times = np.array([e.timestamp for e in scenario.events])
    if name == "adclick_dirty_spike":
        assert scenario.is_dirty_stream and scenario.max_out_of_order_delay == 0.15
        assert scenario.duplicate_policy == DuplicateTimestampPolicy.MICRO_JITTER
        assert np.unique(times).size < times.size
        assert np.any(np.diff(times) < 0)
        assert np.max(np.maximum.accumulate(times) - times) > 0.25
    else:
        assert np.all(np.diff(times) >= 0)
    if name == "orderflow_cross_cascade":
        assert first.target_dims == (2,)
        assert first.expected_cause == AnomalyCause.ENDOGENOUS_CROSS_CASCADE
        for window in scenario.ground_truth_windows:
            dims = [
                e.dim
                for e in scenario.events
                if window.start_time <= e.timestamp <= window.end_time
            ]
            assert dims.count(1) >= 50 and dims.count(2) > 20


def test_full_scenarios_and_unknown_name():
    for name in list_scenarios():
        scenario = load_scenario(name)
        assert 3 <= len(scenario.ground_truth_windows) <= 4
        assert scenario.events[-1].timestamp > scenario.ground_truth_windows[-1].end_time
    with pytest.raises(ValueError, match="Unknown"):
        load_scenario("missing")


def test_average_precision():
    truth = [True, True, False, False]
    assert average_precision(truth, [4, 3, 2, 1]) == 1.0
    assert average_precision(truth, [1, 2, 3, 4]) == pytest.approx((1 / 3 + 2 / 4) / 2)
    assert average_precision([False, False], [1, 2]) == 0.0
    assert average_precision([], []) == 0.0
    assert average_precision(truth, [1] * 4) == 0.5
    # The second positive enters with a negative, so precision drops to 2/3.
    for labels in (truth, [True, False, True, False]):
        assert average_precision(np.array(labels), np.array([3.0, 2.0, 2.0, 1.0])) == pytest.approx(
            5 / 6
        )
    with pytest.raises(ValueError):
        average_precision([True], [0, 1])


@pytest.mark.parametrize("cls", BASELINES)
def test_causal_close_silence_and_late_data(cls):
    model = cls(bucket_size=2, min_history=3, n_dims=2)
    assert model.update(Event(0.1, weight=1.5)) == []
    assert model.update(Event(1.9, weight=0.5)) == []
    closed = model.update(Event(6, weight=20))
    assert [s.timestamp for s in closed] == [2, 2, 4, 4, 6, 6]
    assert [s.count for s in closed] == [2, 0, 0, 0, 0, 0]
    assert all(not s.triggered for s in closed)
    assert model.update(Event(5.99, weight=100)) == []
    assert model.update(Event(7.5, 1)) == []
    first, second = model.flush()
    assert first.bucket_start == 6 and first.timestamp == first.bucket_end == 8
    assert first.count == 20 and first.triggered
    assert second.count == 1 and second.score == 1000
    assert model.flush() == []
    assert model.update(Event(7.9)) == []


@pytest.mark.parametrize("cls", BASELINES)
def test_freeze_on_alert(cls):
    def scores(freeze):
        model = cls(min_history=2, freeze_on_alert=freeze)
        steps = []
        for i, count in enumerate([2, 2, 50, 5]):
            steps.extend(model.update(Event(i, weight=count)))
        return steps + model.flush()

    frozen, moving = scores(True), scores(False)
    assert frozen[2] == moving[2] and frozen[2].triggered
    assert frozen[3].triggered and not moving[3].triggered


def test_rolling_and_ewma_moments():
    rolling = FixedWindowZScoreBaseline(rolling_buckets=2, min_history=2)
    ewma = FixedWindowEWMABaseline(alpha=0.5, min_history=2)
    for i, count in enumerate([1, 3, 4, 5]):
        rolling.update(Event(i, weight=count))
        ewma.update(Event(i, weight=count))
    assert rolling.flush()[0].score == 3.0  # trailing counts 3, 4
    assert ewma.flush()[0].score == pytest.approx(2 / np.sqrt(1.5))


def test_window_credit_and_false_alarm_grouping():
    scenario = replace(
        load_scenario("adclick_dirty_spike", quick=True),
        ground_truth_windows=(
            AnomalyWindow(10.1, 10.7, AnomalyCause.EXOGENOUS_SPIKE, (0,), "a"),
            AnomalyWindow(20.1, 20.7, AnomalyCause.EXOGENOUS_SPIKE, (0,), "b"),
        ),
    )

    def bucket(end, dim=0, fired=True):
        return BaselineStep(end, end - 5, end, dim, 5, 4 if fired else 0, fired)

    steps = [
        bucket(15),
        bucket(25, 1),
        bucket(25, fired=False),
        bucket(30),
        bucket(35),
        bucket(40),
        bucket(50),
    ]
    row = _evaluate(scenario, "test", steps, 1.0, bucket_size=5)
    assert row.detection_rate == 0.5 and row.mean_detection_delay == pytest.approx(4.9)
    assert (row.tp_windows, row.fn_windows, row.fp_episodes) == (1, 1, 2)
    assert row.window_f1 == 2 / 5
    assert row.precision == 1 / 6 and row.recall == 1 / 2 and row.f1 == 1 / 4
    assert row.false_alarm_rate == 1 and row.attribution_accuracy is None
    miss = _evaluate(scenario, "test", steps[1:], 1.0, bucket_size=5)
    assert miss.mean_detection_delay is miss.median_detection_delay is None
    assert miss.p95_detection_delay is None and miss.window_f1 == 0


def test_grace_is_only_for_window_credit():
    scenario = replace(
        load_scenario("fraud_burst_pulse", quick=True),
        ground_truth_windows=(
            AnomalyWindow(1, 1.5, AnomalyCause.EXOGENOUS_SPIKE, (), "any"),
            AnomalyWindow(4, 4.5, AnomalyCause.EXOGENOUS_SPIKE, (0,), "second"),
        ),
    )
    cause = attribute_anomaly(
        dim=0,
        dim_names=scenario.dim_names,
        mu_d=1,
        excitation_row_before=np.zeros(1),
        residual_score=1,
        intensity_score=0,
    )
    steps = []
    for t in (2.0, 2.01, 4.25, 4.4):
        alert = Alert(t, 0, "card_auth", 1, 1, 0, True, cause)
        steps.append(StepResult(Event(t), "card_auth", EnginePhase.ACTIVE, None, 1, 0, 1, alert))
    row = _evaluate(scenario, "streamhawkes", steps, 1.0)
    assert row.detection_rate == 1 and row.fp_episodes == 1
    assert row.mean_detection_delay == row.median_detection_delay == 0.625
    assert row.p95_detection_delay == pytest.approx(0.9625)
    assert row.precision == row.pr_auc == 0.5 and row.recall == 1
    assert row.attribution_accuracy == 1


def test_replay_repeatability_without_timing():
    def result():
        run = run_benchmark(["fraud_burst_pulse"], quick=True, include_throughput=False)
        assert run.throughput == () and len(run.rows) == 5
        return [replace(row, throughput_events_per_sec=0) for row in run.rows]

    assert result() == result()


@pytest.fixture(scope="module")
def suite():
    return run_benchmark(seed=42, quick=True)


def test_suite_serialization_and_throughput(suite):
    data = suite.to_dict()
    assert json.loads(json.dumps(data, allow_nan=False)) == data
    assert len(data["rows"]) == 15
    assert all(r.throughput_events_per_sec > 0 for r in suite.rows)
    table = format_markdown_table(suite)
    assert "Scenario Comparison" in table and "Single-Core Throughput" in table
    assert "Window F1" in table and "PR-AUC" in table
    assert {r.label for r in suite.throughput} == {
        "engine_univariate",
        "engine_multivariate_3d",
        "streamhawkes_univariate_steady",
        "streamhawkes_multivariate_3d_steady",
        "streamhawkes_univariate_adaptive",
        "streamhawkes_univariate_batch_steady",
        "streamhawkes_multivariate_3d_batch_steady",
        "streamhawkes_univariate_batch_adaptive",
    }
    for row in suite.throughput:
        assert row.n_events == 2000
        assert row.events_per_sec == pytest.approx(row.n_events / row.elapsed_seconds)
        if not row.label.endswith("_adaptive"):
            assert row.events_per_sec >= 2000


def test_fraud_latency_and_quality(suite):
    rows = {r.detector: r for r in suite.rows if r.scenario == "fraud_burst_pulse"}
    hawkes = rows.pop("streamhawkes")
    assert hawkes.detection_rate == 1.0
    assert hawkes.window_f1 >= 0.8 and hawkes.pr_auc >= 0.7
    assert hawkes.attribution_accuracy >= 0.8
    assert rows.keys() == {"zscore_1s", "zscore_5s", "ewma_1s", "ewma_5s"}
    for baseline in rows.values():
        assert baseline.detection_rate == 1.0
        assert hawkes.mean_detection_delay < baseline.mean_detection_delay
        assert baseline.attribution_accuracy is baseline.trigger_dim_accuracy is None


def test_cascade_attribution(suite):
    row = next(
        r
        for r in suite.rows
        if r.scenario == "orderflow_cross_cascade" and r.detector == "streamhawkes"
    )
    assert row.detection_rate >= 0.5 and row.attribution_accuracy >= 0.7
    assert row.trigger_dim_accuracy >= 0.7


def test_dirty_latency(suite):
    rows = {r.detector: r for r in suite.rows if r.scenario == "adclick_dirty_spike"}
    hawkes = rows["streamhawkes"]
    assert hawkes.detection_rate >= 0.5
    assert hawkes.scored_steps < hawkes.n_events - 200  # dropped late packets
    for name in ("zscore_5s", "ewma_5s"):
        assert hawkes.mean_detection_delay < rows[name].mean_detection_delay


def test_runner_selection_and_json(tmp_path, monkeypatch, capsys):
    path = tmp_path / "suite.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "runner",
            "--scenario",
            "adclick_dirty_spike,fraud_burst_pulse",
            "--seed",
            "7",
            "--quick",
            "--json",
            str(path),
        ],
    )
    _main()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["quick"] and data["seed"] == 7
    assert len(data["rows"]) == 10 and len(data["throughput"]) == 8
    assert "orderflow_cross_cascade" not in capsys.readouterr().out

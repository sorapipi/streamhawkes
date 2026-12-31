"""Replay event-time benchmarks and print comparison tables with python -m."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from functools import partial
from typing import Any

import numpy as np
from numpy.typing import NDArray

from streamhawkes import (
    AnomalyCause,
    CUSUMConfig,
    HawkesEngine,
    HawkesParams,
    StepResult,
    StreamHawkes,
    StreamHawkesConfig,
    simulate_hawkes,
)

from .baselines import BaselineStep, FixedWindowEWMABaseline, FixedWindowZScoreBaseline
from .empirical import (
    EMPIRICAL_SCENARIOS,
    EmpiricalDiagnostics,
    EmpiricalScenario,
    EmpiricalWindow,
    format_empirical_markdown,
    run_empirical_benchmark,
)
from .scenarios import (
    AnomalyWindow,
    BenchmarkScenario,
    _orderflow_params,
    list_scenarios,
    load_scenario,
)


@dataclass(frozen=True, slots=True)
class ThroughputResult:
    label: str
    n_dims: int
    n_kernels: int
    n_events: int
    elapsed_seconds: float
    events_per_sec: float


@dataclass(frozen=True)
class BenchmarkRow:
    scenario: str
    detector: str
    n_events: int
    scored_steps: int
    window_grace: float
    tp_windows: int
    fn_windows: int
    fp_episodes: int
    detection_rate: float
    mean_detection_delay: float | None
    median_detection_delay: float | None
    p95_detection_delay: float | None
    precision: float
    recall: float
    f1: float
    pr_auc: float
    window_f1: float
    false_alarm_rate: float
    attribution_accuracy: float | None
    trigger_dim_accuracy: float | None
    throughput_events_per_sec: float


@dataclass(frozen=True)
class EmpiricalRow(BenchmarkRow):
    tp_alerts: int
    fp_alerts: int
    alert_snr: float
    window_delays: dict[str, float | None]


@dataclass(frozen=True)
class BenchmarkSuiteResult:
    seed: int
    quick: bool
    rows: tuple[BenchmarkRow, ...]
    throughput: tuple[ThroughputResult, ...]

    diagnostics: dict[str, EmpiricalDiagnostics] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            **(
                {"diagnostics": {k: asdict(v) for k, v in self.diagnostics.items()}}
                if self.diagnostics
                else {}
            ),
            "seed": self.seed,
            "quick": self.quick,
            "rows": [asdict(row) for row in self.rows],
            "throughput": [asdict(item) for item in self.throughput],
        }


def average_precision(
    y_true: Sequence[bool] | NDArray[np.bool_],
    scores: Sequence[float] | NDArray[np.float64],
) -> float:
    """Sum precision times recall increments at distinct descending thresholds."""
    labels = np.asarray(y_true, dtype=bool)
    values = np.asarray(scores, dtype=np.float64)
    if labels.ndim != 1 or labels.shape != values.shape or not np.isfinite(values).all():
        raise ValueError("Expected aligned one-dimensional labels and finite scores")
    positives = int(labels.sum())
    if not positives:
        return 0.0
    order = np.argsort(-values, kind="stable")
    ranked = values[order]
    ends = np.flatnonzero(np.r_[ranked[:-1] != ranked[1:], True])
    hits = np.cumsum(labels[order])[ends]
    return float(np.sum(np.diff(hits, prepend=0) * (hits / (ends + 1))) / positives)


def _evaluate(
    scenario: BenchmarkScenario | EmpiricalScenario,
    detector: str,
    steps: Sequence[StepResult | BaselineStep],
    elapsed: float,
    *,
    bucket_size: float = 0.0,
    cooldown_gap: float = 5.0,
) -> BenchmarkRow:
    """Evaluate ordered, post-warmup outputs. Grace never expands point labels.

    Window detection requires a target hit. Paging counts only alerts outside
    the incident time spans, across all dimensions. Wrong-dimension alerts
    within an incident still count against point precision.
    """
    windows: Sequence[AnomalyWindow | EmpiricalWindow] = scenario.ground_truth_windows
    grace = 0.0 if isinstance(scenario, EmpiricalScenario) else max(0.5, bucket_size)
    labels: list[bool] = []
    scores: list[float] = []
    delays: dict[int, float] = {}
    last_false: float | None = None
    tp = fp = episodes = 0
    causes: list[bool] = []
    triggers: list[bool] = []
    for step in steps:
        if isinstance(step, BaselineStep):
            start, t, dim = step.bucket_start, step.bucket_end, step.dim
            fired, score, alert = step.triggered, step.score, None
        else:
            start = t = step.event.timestamp
            dim, alert = step.event.dim, step.alert
            fired, score = alert is not None, step.combined_score
        scores.append(score)
        match: AnomalyWindow | EmpiricalWindow | None = None
        in_incident = False
        for i, window in enumerate(windows):
            if isinstance(window, EmpiricalWindow):
                if window.matches(start, t):
                    match = window
                    in_incident = True
                    if fired:
                        delays.setdefault(i, t - window.start_time)
                continue
            within = window.start_time <= t <= window.end_time + grace
            in_incident |= within
            if window.target_dims and dim not in window.target_dims:
                continue
            if start <= window.end_time and t >= window.start_time and match is None:
                match = window
            if fired and within:
                delays.setdefault(i, t - window.start_time)
        labels.append(match is not None)
        if not fired:
            continue
        if not in_incident:
            if last_false is None or t - last_false > cooldown_gap:
                episodes += 1
            last_false = t
        if match is None:
            fp += 1
            continue
        tp += 1
        if alert is not None and not isinstance(match, EmpiricalWindow):
            attribution = alert.attribution
            causes.append(attribution.primary_cause == match.expected_cause)
            if match.expected_cause == AnomalyCause.ENDOGENOUS_CROSS_CASCADE:
                top = attribution.top_trigger_dims
                triggers.append(bool(top) and top[0][0] == "order_cancel")

    positives = sum(labels)
    detected = len(delays)
    missed = len(windows) - detected
    samples = list(delays.values())
    row = BenchmarkRow(
        scenario=scenario.name,
        detector=detector,
        n_events=len(scenario.events),
        scored_steps=len(steps),
        window_grace=grace,
        tp_windows=detected,
        fn_windows=missed,
        fp_episodes=episodes,
        detection_rate=detected / max(1, len(windows)),
        mean_detection_delay=float(np.mean(samples)) if samples else None,
        median_detection_delay=float(np.median(samples)) if samples else None,
        p95_detection_delay=float(np.percentile(samples, 95)) if samples else None,
        precision=tp / max(1, tp + fp),
        recall=tp / max(1, positives),
        f1=2 * tp / max(1, tp + fp + positives),
        pr_auc=average_precision(labels, scores),
        window_f1=2 * detected / max(1, 2 * detected + missed + episodes),
        false_alarm_rate=fp / max(1, len(steps) - positives),
        attribution_accuracy=sum(causes) / len(causes) if causes else None,
        trigger_dim_accuracy=sum(triggers) / len(triggers) if triggers else None,
        throughput_events_per_sec=len(scenario.events) / elapsed,
    )

    if isinstance(scenario, EmpiricalScenario):
        return EmpiricalRow(
            **asdict(row),
            tp_alerts=tp,
            fp_alerts=fp,
            alert_snr=scenario.alert_snr(tp, fp),
            window_delays={w.label: delays.get(i) for i, w in enumerate(windows)},
        )
    return row


def _replay(
    scenario: BenchmarkScenario | EmpiricalScenario,
) -> tuple[list[BenchmarkRow], list[StepResult], StreamHawkes]:
    if isinstance(scenario, EmpiricalScenario):
        config = scenario.config()
    else:
        config = StreamHawkesConfig(
            dimensions=scenario.dim_names,
            warmup_events=scenario.warmup_events,
            decay_scales=scenario.decay_scales,
            max_out_of_order_delay=scenario.max_out_of_order_delay,
            duplicate_policy=scenario.duplicate_policy,
            # A common short-pulse alternative with limited evidence carry-over.
            cusum=CUSUMConfig(residual_rate_multiplier=5.0, cusum_cap_factor=1.5),
        )
    detector = StreamHawkes(config)
    begin = time.perf_counter()
    steps = [step for event in scenario.events for step in detector.update_detailed(event)]
    steps.extend(detector.flush_detailed())
    elapsed = time.perf_counter() - begin
    # Match baseline comparison time to the last *accepted* warmup event.
    boundary = steps[scenario.warmup_events - 1].event.timestamp
    if isinstance(scenario, EmpiricalScenario):
        boundary = scenario.scoring_start
    steps = steps[scenario.warmup_events :]
    rows = [_evaluate(scenario, "streamhawkes", steps, elapsed)]
    for name, cls in (("zscore", FixedWindowZScoreBaseline), ("ewma", FixedWindowEWMABaseline)):
        for size in scenario.recommended_bucket_sizes:
            baseline = cls(bucket_size=size, n_dims=len(scenario.dim_names))
            begin = time.perf_counter()
            buckets = [s for event in scenario.events for s in baseline.update(event)]
            buckets.extend(baseline.flush())
            elapsed = time.perf_counter() - begin
            rows.append(
                _evaluate(
                    scenario,
                    f"{name}_{size:g}s",
                    [b for b in buckets if b.timestamp > boundary],
                    elapsed,
                    bucket_size=size,
                )
            )
    return rows, steps, detector


def benchmark_throughput(*, seed: int = 42, quick: bool = False) -> tuple[ThroughputResult, ...]:
    """Time serial CPU updates on the same pre-generated inputs, excluding setup."""
    n = 2000 if quick else 10000
    uni = HawkesParams.univariate(2.0, [0.1, 0.4], [1.0, 4.0])
    models = {"univariate": uni, "multivariate_3d": _orderflow_params()}
    streams = {key: simulate_hawkes(p, seed=seed, max_events=n) for key, p in models.items()}
    results = []

    def measure(key: str, label: str, run: Callable[[], object]) -> None:
        params = models[key]
        begin = time.perf_counter()
        run()
        elapsed = time.perf_counter() - begin
        results.append(
            ThroughputResult(label, params.n_dims, params.n_kernels, n, elapsed, n / elapsed)
        )

    def steps(key: str, engine: HawkesEngine) -> None:
        for event in streams[key]:
            engine.step(event)

    def observe(key: str, detector: StreamHawkes) -> None:
        for event in streams[key]:
            detector.observe(event.timestamp, event.dim, event.weight)

    for key, params in models.items():
        engine = HawkesEngine(params)
        measure(key, f"engine_{key}", partial(steps, key, engine))
    for key, adaptive in (("univariate", False), ("multivariate_3d", False), ("univariate", True)):
        model = models[key]
        config = StreamHawkesConfig(
            dimensions=model.n_dims,
            initial_params=model,
            warmup_events=0,
            enable_online_refit=adaptive,
        )
        mode = "adaptive" if adaptive else "steady"
        events = streams[key]
        times = np.fromiter((e.timestamp for e in events), dtype=np.float64)
        dims = np.fromiter((e.dim for e in events), dtype=np.intp)
        weights = np.fromiter((e.weight for e in events), dtype=np.float64)
        single, batch = StreamHawkes(config), StreamHawkes(config)

        measure(key, f"streamhawkes_{key}_{mode}", partial(observe, key, single))
        measure(
            key,
            f"streamhawkes_{key}_batch_{mode}",
            partial(batch.observe_batch, times, dims, weights),
        )
    return tuple(results)


def run_benchmark(
    scenarios: Sequence[str] | None = None,
    *,
    seed: int = 42,
    quick: bool = False,
    include_throughput: bool = True,
    suite: str = "synthetic",
) -> BenchmarkSuiteResult:
    if suite not in ("synthetic", "empirical", "all"):
        raise ValueError(f"Unknown suite: {suite}")
    synthetic = list_scenarios() if suite != "empirical" else ()
    empirical = EMPIRICAL_SCENARIOS if suite != "synthetic" else ()
    available = synthetic + empirical
    names = available if scenarios is None else scenarios
    if any(name not in available for name in names):
        raise ValueError("Expected all or a selection from " + ", ".join(available))
    rows = [
        row
        for name in names
        if name in synthetic
        for row in _replay(load_scenario(name, seed=seed, quick=quick))[0]
    ]
    throughput = benchmark_throughput(seed=seed, quick=quick) if include_throughput and rows else ()
    selected = [name for name in names if name in empirical]
    if not selected:
        return BenchmarkSuiteResult(seed, quick, tuple(rows), throughput)
    real = run_empirical_benchmark(selected)
    return BenchmarkSuiteResult(seed, quick, (*rows, *real.rows), throughput, real.diagnostics)


def _number(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def format_markdown_table(result: BenchmarkSuiteResult) -> str:
    """Render fractions and event-time delays in seconds, with missing values as dashes."""
    mode = f"Seed {result.seed}, {'quick' if result.quick else 'full'} replay"
    if result.diagnostics and all(isinstance(r, EmpiricalRow) for r in result.rows):
        mode = "Full empirical replay"
    lines = [
        "## Scenario Comparison",
        "",
        mode,
        "",
        "| Scenario | Detector | Detection rate | Mean delay (s) | Median (s) | P95 (s) | "
        "Window F1 | Precision | Recall | F1 | PR-AUC | FAR | Attribution accuracy | "
        "Trigger dim accuracy | Events/s |",
        "|:---|:---|" + "---:|" * 13,
    ]
    for row in result.rows:
        metrics = (
            row.detection_rate,
            row.mean_detection_delay,
            row.median_detection_delay,
            row.p95_detection_delay,
            row.window_f1,
            row.precision,
            row.recall,
            row.f1,
            row.pr_auc,
            row.false_alarm_rate,
            row.attribution_accuracy,
            row.trigger_dim_accuracy,
        )
        lines.append(
            f"| {row.scenario} | {row.detector} | "
            + " | ".join(map(_number, metrics))
            + f" | {row.throughput_events_per_sec:,.0f} |"
        )
    if result.diagnostics:
        lines.extend(["", format_empirical_markdown(result)])
    if result.throughput:
        lines.extend(
            [
                "",
                "## Single-Core Throughput",
                "",
                "| Workload | Dims | Kernels | Events | Seconds | Events/s |",
                "|:---|---:|---:|---:|---:|---:|",
            ]
        )
        for item in result.throughput:
            lines.append(
                f"| {item.label} | {item.n_dims} | {item.n_kernels} | {item.n_events} | "
                f"{item.elapsed_seconds:.4f} | {item.events_per_sec:,.0f} |"
            )
    return "\n".join(lines)


def _main() -> None:
    from streamhawkes.cli import main

    status = main(["bench", *sys.argv[1:]])
    if status:
        raise SystemExit(status)


if __name__ == "__main__":
    _main()

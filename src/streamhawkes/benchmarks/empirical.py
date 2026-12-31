"""Offline arrival-count replays. Magnitude and quantity never enter the detector."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.resources import files
from statistics import mean
from typing import TYPE_CHECKING

from streamhawkes import (
    AnomalyCause,
    CUSUMConfig,
    Event,
    OnlineCalibrationConfig,
    StepResult,
    StreamHawkes,
    StreamHawkesConfig,
)

if TYPE_CHECKING:
    from .runner import BenchmarkSuiteResult

USGS = "usgs_ridgecrest_aftershocks"
BINANCE = "binance_btcusdt_trades"
EMPIRICAL_SCENARIOS = (USGS, BINANCE)


@dataclass(frozen=True)
class EmpiricalWindow:
    label: str
    start_time: float
    end_time: float

    def matches(self, start: float, end: float) -> bool:
        """Point in [a,b), or positive overlap of a half-open bucket with [a,b)."""
        if start == end:
            return self.start_time <= end < self.end_time
        return start < self.end_time and end > self.start_time


@dataclass(frozen=True)
class EmpiricalScenario:
    name: str
    dim_names: tuple[str, ...]
    events: tuple[Event, ...]
    ground_truth_windows: tuple[EmpiricalWindow, ...]
    warmup_events: int
    scoring_start: float
    duration: float
    recommended_bucket_sizes: tuple[float, ...]

    def config(self) -> StreamHawkesConfig:
        seismic = self.name == USGS
        # Rates in inverse seconds. The very sparse background warrants a
        # shorter refit interval and a larger residual rate alternative.
        return StreamHawkesConfig(
            dimensions=self.dim_names,
            warmup_events=self.warmup_events,
            decay_scales=(1.0, 0.1, 0.01),
            duplicate_policy="micro_jitter",
            enable_online_refit=True,
            online_calibration=OnlineCalibrationConfig(refit_interval=20 if seismic else 200),
            cusum=CUSUMConfig(
                residual_rate_multiplier=10.0 if seismic else 2.5, cusum_cap_factor=1.5
            ),
        )

    def alert_snr(self, tp: int, fp: int) -> float:
        inside = sum(w.end_time - w.start_time for w in self.ground_truth_windows)
        outside = self.duration - self.scoring_start - inside
        return (tp / inside) / max(fp / outside, 1e-6)


@dataclass(frozen=True)
class SeismicAttributionAudit:
    onset_cause: AnomalyCause | None
    onset_mean_endogenous_share: float | None
    cascade_mean_endogenous_share: float | None
    cascade_alerts: int


@dataclass(frozen=True)
class EmpiricalDiagnostics:
    duplicate_timestamp_count: int
    jittered_count: int
    spectral_radius: float
    refit_count: int
    frozen_events_skipped: int
    attribution_counts: dict[str, dict[str, int]]
    seismic: SeismicAttributionAudit | None
    first_hit_is_episode_start: dict[str, bool | None]


def load_empirical_scenario(name: str) -> EmpiricalScenario:
    """Verify the packaged bytes before parsing. Both series use unit event weights."""
    if name not in EMPIRICAL_SCENARIOS:
        raise ValueError(f"Unknown empirical scenario: {name}")
    root = files("streamhawkes.benchmarks.data")
    info = json.loads(root.joinpath("manifest.json").read_bytes())[name]
    raw = root.joinpath(info["file"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != info["sha256"] or len(raw) != info["bytes"]:
        raise ValueError(f"Checksum or size mismatch: {name}")
    dims: tuple[str, ...] = (
        ("seismic_event",) if name == USGS else ("buy_aggressor", "sell_aggressor")
    )
    events = tuple(
        Event(
            float(row["timestamp"]), dims.index(row.get("dim", dims[0])), event_id=row["event_id"]
        )
        for row in csv.DictReader(io.StringIO(raw.decode("ascii")))
    )
    if len(events) != info["rows"]:
        raise ValueError(f"Row count mismatch: {name}")
    windows = tuple(
        EmpiricalWindow(w["label"], w["start_time"], w["end_time"]) for w in info["windows"]
    )
    return EmpiricalScenario(
        name,
        dims,
        events,
        windows,
        info["warmup_events"],
        info["scoring_start"],
        info["duration"],
        (600.0, 3600.0) if name == USGS else (1.0, 5.0),
    )


def _diagnostics(
    scenario: EmpiricalScenario, steps: Sequence[StepResult], detector: StreamHawkes
) -> EmpiricalDiagnostics:
    counts = {dim: {c.value: 0 for c in AnomalyCause} for dim in scenario.dim_names}
    alerts = [step.alert for step in steps if step.alert is not None]
    for alert in alerts:
        counts[alert.dim_name][alert.attribution.primary_cause.value] += 1
    audit = None
    if scenario.name == USGS:
        first = scenario.ground_truth_windows[0]
        cluster = [a.attribution for a in alerts if first.matches(a.timestamp, a.timestamp)]
        shares = [a.endogenous_share for a in cluster]
        audit = SeismicAttributionAudit(
            cluster[0].primary_cause if cluster else None,
            mean(shares[:5]) if shares else None,
            mean(shares[5:]) if len(shares) > 5 else None,
            len(shares[5:]),
        )
    stats = detector.stats()
    assert detector.params is not None
    return EmpiricalDiagnostics(
        stats.dedup.duplicate_timestamp_count,
        stats.dedup.jittered_count,
        detector.params.spectral_radius(),
        stats.refit_count,
        stats.frozen_events_skipped,
        counts,
        audit,
        {
            w.label: next(
                (a.is_episode_start for a in alerts if w.matches(a.timestamp, a.timestamp)), None
            )
            for w in scenario.ground_truth_windows
        },
    )


def run_empirical_benchmark(
    scenarios: Sequence[str] = EMPIRICAL_SCENARIOS,
) -> BenchmarkSuiteResult:
    from .runner import BenchmarkSuiteResult, _replay

    rows = []
    diagnostics = {}
    for name in scenarios:
        scenario = load_empirical_scenario(name)
        comparisons, steps, detector = _replay(scenario)
        rows.extend(comparisons)
        diagnostics[name] = _diagnostics(scenario, steps, detector)
    return BenchmarkSuiteResult(42, False, tuple(rows), (), diagnostics)


def format_empirical_markdown(result: BenchmarkSuiteResult) -> str:
    from .runner import EmpiricalRow, _number

    lines = [
        "## Empirical diagnostics",
        "",
        "Full offline slices. Unit counts, no magnitude or quantity weighting. "
        "Delays use first in-window alert (including ongoing episodes), in event time. "
        "Buckets require overlap and report at close. F1 and PR-AUC use event or bucket steps.",
        "",
        "| Scenario | Detector | Window delays (s), in order | TP alerts | FP alerts | Alert SNR |",
        "|:---|:---|:---|---:|---:|---:|",
    ]
    for row in result.rows:
        if isinstance(row, EmpiricalRow):
            delays = ", ".join(map(_number, row.window_delays.values()))
            lines.append(
                f"| {row.scenario} | {row.detector} | {delays} | {row.tp_alerts} | "
                f"{row.fp_alerts} | {row.alert_snr:.3f} |"
            )
    for name, d in result.diagnostics.items():
        lines.extend(
            [
                "",
                f"### {name}",
                "",
                f"Duplicate timestamps {d.duplicate_timestamp_count}, jittered {d.jittered_count}, "
                f"final spectral radius {d.spectral_radius:.6f}, "
                f"fits including warmup {d.refit_count}, "
                f"events excluded from fitting during alerts {d.frozen_events_skipped}.",
            ]
        )
        lines.append(
            "First hit starts a new episode for "
            + ", ".join(
                f"{label} ({'missed' if started is None else 'yes' if started else 'no'})"
                for label, started in d.first_hit_is_episode_start.items()
            )
            + "."
        )
        audit = d.seismic
        if audit:
            cause = audit.onset_cause.value if audit.onset_cause else "-"
            lines.extend(
                [
                    "",
                    f"M6.4 onset {cause}. Mean endogenous share "
                    f"{_number(audit.onset_mean_endogenous_share)} (first five alerts) to "
                    f"{_number(audit.cascade_mean_endogenous_share)} "
                    f"(remaining {audit.cascade_alerts} alerts in first 24 h). "
                    "M7.1 follows an active sequence. Attribution is model-based.",
                ]
            )
        lines.extend(
            [
                "",
                "| Dimension | " + " | ".join(c.value for c in AnomalyCause) + " |",
                "|:---|---:|---:|---:|---:|",
            ]
        )
        for dim, counts in d.attribution_counts.items():
            lines.append(f"| {dim} | " + " | ".join(map(str, counts.values())) + " |")
    return "\n".join(lines)

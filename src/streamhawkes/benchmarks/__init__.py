"""Public benchmark API. Load the runner lazily for python -m execution."""

from typing import TYPE_CHECKING, Any

from .baselines import BaselineStep, FixedWindowEWMABaseline, FixedWindowZScoreBaseline
from .empirical import (
    EMPIRICAL_SCENARIOS,
    EmpiricalDiagnostics,
    EmpiricalScenario,
    SeismicAttributionAudit,
    format_empirical_markdown,
    load_empirical_scenario,
    run_empirical_benchmark,
)
from .scenarios import AnomalyWindow, BenchmarkScenario, list_scenarios, load_scenario

if TYPE_CHECKING:
    from .runner import (
        BenchmarkRow,
        BenchmarkSuiteResult,
        EmpiricalRow,
        ThroughputResult,
        average_precision,
        benchmark_throughput,
        format_markdown_table,
        run_benchmark,
    )

__all__ = [
    "AnomalyWindow",
    "BaselineStep",
    "BenchmarkRow",
    "BenchmarkScenario",
    "BenchmarkSuiteResult",
    "EMPIRICAL_SCENARIOS",
    "EmpiricalDiagnostics",
    "EmpiricalRow",
    "EmpiricalScenario",
    "SeismicAttributionAudit",
    "format_empirical_markdown",
    "load_empirical_scenario",
    "run_empirical_benchmark",
    "FixedWindowEWMABaseline",
    "FixedWindowZScoreBaseline",
    "ThroughputResult",
    "average_precision",
    "benchmark_throughput",
    "format_markdown_table",
    "list_scenarios",
    "load_scenario",
    "run_benchmark",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from . import runner

        return getattr(runner, name)
    raise AttributeError(name)

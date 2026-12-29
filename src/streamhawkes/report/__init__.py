"""Offline diagnostic and benchmark reports."""

from .html import (
    DiagnosticTraceCollector,
    render_benchmark_report,
    render_detection_report,
    write_benchmark_report,
    write_detection_report,
)

__all__ = [
    "DiagnosticTraceCollector",
    "render_benchmark_report",
    "render_detection_report",
    "write_benchmark_report",
    "write_detection_report",
]

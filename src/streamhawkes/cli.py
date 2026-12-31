"""Stream CSV or JSONL events, replay benchmarks and inspect saved detectors."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
import sys
from collections.abc import Iterator, Sequence
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from typing import Any, TextIO

from .benchmarks.empirical import EMPIRICAL_SCENARIOS
from .benchmarks.runner import format_markdown_table, run_benchmark
from .benchmarks.scenarios import list_scenarios
from .config import StreamHawkesConfig
from .detection import CUSUMConfig
from .detector import StreamHawkes
from .report import DiagnosticTraceCollector, write_benchmark_report, write_detection_report
from .stream import DuplicateTimestampPolicy, LateEventPolicy
from .types import Event


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="streamhawkes", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    detect = commands.add_parser("detect", help="score a CSV or JSONL stream")
    detect.add_argument("--input", required=True, help="event file, or - for stdin (JSONL)")
    detect.add_argument("--format", choices=["auto", "csv", "jsonl"], default="auto")
    for key, default in (
        ("time", "timestamp"),
        ("dim", "dim"),
        ("weight", "weight"),
        ("id", "event_id"),
    ):
        detect.add_argument(f"--{key}-col", default=default, help=f"default: {default}")
    dims = detect.add_mutually_exclusive_group()
    dims.add_argument("--dims", help="comma-separated dimension names")
    dims.add_argument("--n-dims", type=int, help="number of zero-based dimensions")
    detect.add_argument("--decay-scales", help="comma-separated positive decay rates")
    detect.add_argument("--warmup-events", type=int, default=200)
    detect.add_argument("--max-ooo-delay", type=float, default=0.0, metavar="SECONDS")
    detect.add_argument("--late-policy", choices=[p.value for p in LateEventPolicy], default="drop")
    detect.add_argument(
        "--dup-policy", choices=[p.value for p in DuplicateTimestampPolicy], default="keep_zero_dt"
    )
    detect.add_argument("--target-fpr", type=float, default=0.005)
    detect.add_argument("--cooldown", type=int, default=0)
    detect.add_argument("--no-online-refit", action="store_true")
    detect.add_argument("--load-checkpoint", type=Path, help="resume with stored settings")
    detect.add_argument("--save-checkpoint", type=Path, help="save after flushing the stream")
    detect.add_argument("--output", type=Path, help="write alerts as JSONL (default: stdout)")
    detect.add_argument("--report", type=Path, help="write an offline HTML replay")
    detect.add_argument("--max-report-points", type=int, default=2000)
    detect.add_argument("--quiet", action="store_true", help="suppress stdout alerts")

    bench = commands.add_parser("bench", help="compare event-time and bucket detectors")
    bench.add_argument("--suite", choices=("synthetic", "empirical", "all"), default="synthetic")
    bench.add_argument(
        "--scenario",
        default="all",
        help="all or a subset of " + ", ".join(list_scenarios() + EMPIRICAL_SCENARIOS),
    )
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--quick", action="store_true")
    bench.add_argument("--json", type=Path)
    bench.add_argument("--html", type=Path)

    inspect = commands.add_parser("inspect-checkpoint", help="validate a checkpoint and show stats")
    inspect.add_argument("path", type=Path)
    inspect.add_argument("--json", action="store_true")
    return parser


def _load(path: Path) -> StreamHawkes:
    try:
        return StreamHawkes.load_checkpoint(path)
    except (
        ValueError,
        TypeError,
        LookupError,
        AttributeError,
        ArithmeticError,
        RecursionError,
    ) as e:
        raise ValueError(f"Invalid checkpoint {path}: {e}") from e


def _detector(args: argparse.Namespace) -> StreamHawkes:
    if args.load_checkpoint:
        return _load(args.load_checkpoint)
    dims = args.n_dims if args.n_dims is not None else 1
    if args.dims is not None:
        dims = [s.strip() for s in args.dims.split(",")]
    scales = None
    if args.decay_scales is not None:
        scales = [float(s) for s in args.decay_scales.split(",")]
    return StreamHawkes(
        StreamHawkesConfig(
            dimensions=dims,
            decay_scales=scales,
            warmup_events=args.warmup_events,
            max_out_of_order_delay=args.max_ooo_delay,
            late_policy=args.late_policy,
            duplicate_policy=args.dup_policy,
            cusum=CUSUMConfig(target_fpr=args.target_fpr),
            alert_cooldown_events=args.cooldown,
            enable_online_refit=not args.no_online_refit,
        )
    )


def _number(value: object, name: str) -> float:
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        try:
            result = float(value)
            if math.isfinite(result):
                return result
        except (ValueError, OverflowError):
            pass
    raise ValueError(f"expected a finite number for {name}, got {value!r}")


def _event(row: dict[str, Any], args: argparse.Namespace, config: StreamHawkesConfig) -> Event:
    t = _number(row.get(args.time_col), args.time_col)
    weight = row.get(args.weight_col)
    w = 1.0 if weight in (None, "") else _number(weight, args.weight_col)
    if w <= 0:
        raise ValueError(f"{args.weight_col} must be positive")
    dim = row.get(args.dim_col)
    if dim in (None, "") and config.n_dims == 1:
        dim = 0
    if isinstance(dim, str) and dim not in config.dim_names and dim.strip().isdecimal():
        dim = int(dim)
    if not isinstance(dim, (int, str)):
        raise ValueError(f"unknown or missing {args.dim_col}: {dim!r}")
    try:
        index = config.dim_index(dim)
    except ValueError as exc:
        raise ValueError(f"unknown or missing {args.dim_col}: {dim!r}") from exc
    key = row.get(args.id_col)
    return Event(t, index, w, None if key in (None, "") else str(key))


def _events(
    source: TextIO, args: argparse.Namespace, config: StreamHawkesConfig
) -> Iterator[Event]:
    fmt = args.format
    if fmt == "auto":
        fmt = "csv" if Path(args.input).suffix.lower() == ".csv" else "jsonl"
    if fmt == "csv":
        reader = csv.DictReader(source, strict=True)
        try:
            if args.time_col not in (reader.fieldnames or []):
                raise ValueError(f"missing CSV column {args.time_col!r}")
            for row in reader:
                yield _event(row, args, config)
        except (ValueError, csv.Error) as exc:
            raise ValueError(f"CSV line {reader.line_num}: {exc}") from exc
    else:
        for n, line in enumerate(source, 1):
            if line.strip():
                try:
                    obj = json.loads(line)
                    if not isinstance(obj, dict):
                        raise ValueError("expected a JSON object")
                    yield _event(obj, args, config)
                except (ValueError, RecursionError) as exc:
                    raise ValueError(f"JSONL line {n}: {exc}") from exc


def _distinct(*paths: Path | None) -> None:
    seen: list[Path] = []
    for path in paths:
        if path is None:
            continue
        path = path.resolve()
        if path in seen or (path.exists() and any(p.exists() and p.samefile(path) for p in seen)):
            raise ValueError(f"conflicting paths: {path}")
        seen.append(path)


def _detect(args: argparse.Namespace) -> None:
    input_path = None if args.input == "-" else Path(args.input)
    _distinct(input_path, args.output, args.report, args.save_checkpoint)
    _distinct(args.load_checkpoint, args.output, args.report)
    model = _detector(args)
    trace = None
    if args.report:
        trace = DiagnosticTraceCollector(model.config.dim_names, max_points=args.max_report_points)
    with ExitStack() as stack:
        source: TextIO = sys.stdin
        if input_path:
            source = stack.enter_context(input_path.open(encoding="utf-8-sig", newline=""))
        sink: TextIO | None = None if args.quiet else sys.stdout
        if args.output:
            sink = stack.enter_context(args.output.open("w", encoding="utf-8", newline="\n"))
        events = _events(source, args, model.config)
        for step, mu, row in model._replay(events, decompose=trace is not None):
            if step.alert and sink is not None:
                line = json.dumps(asdict(step.alert), separators=(",", ":"), allow_nan=False)
                print(line, file=sink, flush=True)
            if trace is not None:
                trace.record(step, mu=mu, excitation_row=row)
    stats = model.stats()
    if args.save_checkpoint:
        model.save_checkpoint(args.save_checkpoint)
    if trace is not None:
        write_detection_report(args.report, trace.to_payload(stats, model.params))
    print(
        f"processed_events={stats.processed_events} alerts={stats.alert_count} "
        f"phase={stats.phase.value} late_dropped={stats.watermark.dropped_late_count}",
        file=sys.stderr,
    )


def _bench(args: argparse.Namespace) -> None:
    _distinct(args.json, args.html)
    names = None if args.scenario == "all" else [s.strip() for s in args.scenario.split(",")]
    if args.seed < 0:
        raise ValueError("seed must be non-negative")
    result = run_benchmark(names, seed=args.seed, quick=args.quick, suite=args.suite)
    if args.json:
        args.json.write_text(
            json.dumps(result.to_dict(), indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    if args.html:
        write_benchmark_report(args.html, result)
    print(format_markdown_table(result))


def _inspect(args: argparse.Namespace) -> None:
    model = _load(args.path)
    params = model.params
    info = {
        **asdict(model.stats()),
        "dimensions": model.config.dim_names,
        "n_dims": model.config.n_dims,
        "mu": params.mu.tolist() if params else None,
        "spectral_radius": params.spectral_radius() if params else None,
    }
    if args.json:
        print(json.dumps(info, allow_nan=False))
    else:
        for key, value in info.items():
            print(f"{key}: {json.dumps(value)}")


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    try:
        if args.command == "detect":
            _detect(args)
        elif args.command == "bench":
            _bench(args)
        else:
            _inspect(args)
    except (ValueError, ArithmeticError, OSError, sqlite3.Error) as exc:
        print(f"streamhawkes: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

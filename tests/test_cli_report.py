"""End-to-end release gates for the CLI and offline reports."""

import csv
import io
import json
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from streamhawkes import Event, HawkesParams, StreamHawkes, StreamHawkesConfig
from streamhawkes.cli import main
from streamhawkes.report import (
    DiagnosticTraceCollector,
    render_benchmark_report,
    render_detection_report,
)

DIMS = ("order_new", "order_cancel", "trade")
HOSTILE = '</script><img src=x><!--<script src="https://invalid/"></script> & 雪'


def embedded(page, key="streamhawkes-data"):
    for bad in ("http://", "https://", "<script src", "<link ", "</script><img", "innerHTML"):
        assert bad.lower() not in page.lower()
    assert page.count("</script>") == 2
    assert "<canvas" in page
    match = re.search(
        rf'<script id="{key}" type="application/json">(.*?)</script>', page, re.DOTALL
    )
    assert match
    return json.loads(match[1])


def rows():
    events = [
        dict(timestamp=i * 0.5, dim=DIMS[i % 3], weight=1, event_id=f"normal-{i}")
        for i in range(90)
    ]
    events[6], events[7] = events[7], events[6]
    events[16]["timestamp"] = events[15]["timestamp"]
    events.extend(
        dict(timestamp=45 + i * 0.001, dim="trade", weight=1, event_id=HOSTILE) for i in range(50)
    )
    return events


@pytest.mark.parametrize("fmt", ["csv", "jsonl"])
def test_detect_resume(tmp_path, capsys, fmt):
    source = tmp_path / f"events.{fmt}"
    data = rows()
    with source.open("w", encoding="utf-8", newline="") as fp:
        if fmt == "csv":
            writer = csv.DictWriter(fp, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
        else:
            for row in data:
                print(json.dumps(row), file=fp)
    output, report, checkpoint = [tmp_path / s for s in ("alerts.jsonl", "detect.html", "ck.json")]
    assert (
        main(
            [
                "detect",
                "--input",
                str(source),
                "--dims",
                ",".join(DIMS),
                "--warmup-events",
                "60",
                "--max-ooo-delay",
                "0.6",
                "--dup-policy",
                "micro_jitter",
                "--decay-scales",
                "1",
                "--output",
                str(output),
                "--report",
                str(report),
                "--save-checkpoint",
                str(checkpoint),
                "--quiet",
            ]
        )
        == 0
    )
    console = capsys.readouterr()
    assert not console.out and "processed_events=140" in console.err
    alerts = [json.loads(line) for line in output.read_text().splitlines()]
    assert any(a["timestamp"] >= 45 and a["event_id"] == HOSTILE for a in alerts)
    for a in alerts:
        assert a.keys() >= {
            "timestamp",
            "dim",
            "dim_name",
            "score",
            "residual_score",
            "intensity_score",
            "is_episode_start",
            "event_id",
            "attribution",
        }
        assert a["attribution"].keys() >= {"primary_cause", "top_trigger_dims", "summary"}
    payload = embedded(report.read_text(encoding="utf-8"))
    assert payload["alerts"] == alerts
    assert payload["stats"]["watermark"]["reordered_count"] == 1
    assert payload["stats"]["dedup"]["jittered_count"] == 1
    assert payload["dim_names"] == list(DIMS)
    assert payload["episode_count"] == sum(a["is_episode_start"] for a in alerts)
    assert len(payload["timeline"]) == len(data)
    continuation = tmp_path / "next.ndjson"
    continuation.write_text('\n{"timestamp":46,"dim":"trade"}\n{"timestamp":49,"dim":0}\n')
    model = StreamHawkes.load_checkpoint(checkpoint)
    model.observe(46, "trade")
    model.observe(49)
    model.flush()
    assert (
        main(
            [
                "detect",
                "--input",
                str(continuation),
                "--load-checkpoint",
                str(checkpoint),
                "--save-checkpoint",
                str(checkpoint),
                "--quiet",
            ]
        )
        == 0
    )
    assert StreamHawkes.load_checkpoint(checkpoint).snapshot_state() == model.snapshot_state()


def test_inspect(tmp_path, capsys, monkeypatch):
    path = tmp_path / "state.json"
    monkeypatch.setattr(sys, "stdin", io.StringIO("t,w,id\n1,1,x\n2,1,y\n2,1,z\n"))
    assert (
        main(
            [
                "detect",
                "--input",
                "-",
                "--format",
                "csv",
                "--time-col",
                "t",
                "--weight-col",
                "w",
                "--id-col",
                "id",
                "--warmup-events",
                "2",
                "--dup-policy",
                "merge_count",
                "--save-checkpoint",
                str(path),
            ]
        )
        == 0
    )
    assert main(["inspect-checkpoint", str(path)]) == 0
    assert "spectral_radius" in capsys.readouterr().out
    assert main(["inspect-checkpoint", str(path), "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["dimensions"] == ["dim_0"] and info["phase"] == "active"
    assert info["processed_events"] == 2 and info["alert_count"] == 0
    assert info["watermark"]["ingested_count"] == 3 and info["dedup"]["merged_count"] == 1
    assert info["mu"][0] > 0 and info["spectral_radius"] < 1
    for invalid in ("{", '{"schema_version":2,"payload":{}}', '{"schema_version":1,"payload":{}}'):
        path.write_text(invalid)
        assert main(["inspect-checkpoint", str(path)]) != 0
        assert "checkpoint" in capsys.readouterr().err


def test_stdin_is_incremental(monkeypatch, capsys):
    def stream():
        yield "\n"
        for i in range(70):
            yield json.dumps({"timestamp": min(i, 30), "event_id": i}) + "\n"
        # The generator hasn't reached EOF. A buffered implementation fails here.
        assert json.loads(capsys.readouterr().out.splitlines()[-1])["event_id"] == "69"

    monkeypatch.setattr(sys, "stdin", stream())
    assert main(["detect", "--input", "-", "--warmup-events", "30", "--no-online-refit"]) == 0


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ('{"timestamp":"abc"}', "timestamp"),
        ('{"timestamp":0,"weight":false}', "weight"),
        ('{"timestamp":1,"weight":"NaN"}', "weight"),
        ('{"timestamp":0,"weight":-1}', "weight"),
        ('{"timestamp":0,"dim":5}', "dim"),
        ("[]", "object"),
        ("{", "JSONL"),
    ],
)
def test_bad_input(line, message, capsys, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n" + line))
    assert main(["detect", "--input", "-"]) != 0
    err = capsys.readouterr().err
    assert "line 2" in err and message in err and "Traceback" not in err


def test_arguments_and_conflicts(tmp_path):
    source = tmp_path / "data.csv"
    source.write_text("timestamp\n1\n")
    assert main(["detect", "--input", "-", "--dims", "x", "--n-dims", "1"]) != 0
    assert main(["detect", "--input", str(source), "--output", str(source)]) != 0
    assert source.read_text() == "timestamp\n1\n"
    assert main(["bench", "--scenario", "absent"]) != 0


def test_bounded_trace():
    params = HawkesParams.univariate(1, 0.01, 1)
    model = StreamHawkes(
        StreamHawkesConfig(initial_params=params, warmup_events=0, enable_online_refit=False)
    )
    trace = DiagnosticTraceCollector(["dim_0"], max_points=200, max_alerts=100)
    tiny = DiagnosticTraceCollector(["dim_0"], max_points=2, max_alerts=1)
    starts = []
    for i in range(5000):
        t = (i // 500) * 500 + min(i % 500, 460)
        (step,) = model.update_detailed(Event(t, event_id=str(i)))
        if step.alert and step.alert.is_episode_start:
            starts.append(i)
        trace.record(step)
        tiny.record(step)
    payload = trace.to_payload(model.stats(), model.params)
    assert model.stats().alert_count > 200 and len(starts) == 10
    assert len(payload["timeline"]) <= 200 and len(payload["alerts"]) == 100
    assert payload["episode_count"] == len(starts)
    assert starts == [int(a["event_id"]) for a in payload["alerts"] if a["is_episode_start"]]
    assert set(starts) <= {p["index"] for p in payload["timeline"] if p["is_alert"]}
    limited = tiny.to_payload(model.stats(), params)
    assert [p["index"] for p in limited["timeline"]] == starts[-2:]
    assert int(limited["alerts"][0]["event_id"]) == starts[-1]


def test_peak_retention_and_security():
    trace = DiagnosticTraceCollector(["dim_0"], max_points=10)
    model = StreamHawkes(StreamHawkesConfig(warmup_events=150))
    for i in range(100):
        (step,) = model.update_detailed(Event(i))
        trace.record(step, mu=np.ones(1), excitation_row=np.array([100.0 if i == 33 else 0.0]))
    payload = trace.to_payload(model.stats(), None, HOSTILE)
    assert max(p["total_intensity"] for p in payload["timeline"]) == 101
    assert embedded(render_detection_report(payload))["title"] == HOSTILE


def test_spill_and_decomposition():
    cfg = StreamHawkesConfig(
        dimensions=DIMS,
        warmup_events=60,
        max_out_of_order_delay=5,
        duplicate_policy="micro_jitter",
        decay_scales=[1],
    )
    model, reference = StreamHawkes(cfg), StreamHawkes(cfg)
    events = [Event(i / 10, i % 3) for i in range(300)]
    events += [Event(31 + i % 4, i % 3, event_id=str(i)) for i in range(4200)]
    events += [Event(40), Event(10), Event(41)]
    expected = [s.event for e in events for s in reference.update_detailed(e)]
    expected.extend(s.event for s in reference.flush_detailed())
    actual = []
    for step, mu, row in model._replay(events, decompose=True):
        actual.append(step.event)
        if step.snapshot is not None and not step.alert:
            d = step.event.dim
            assert mu[d] + row.sum() == pytest.approx(step.snapshot.intensity_before[d])
    assert expected == actual
    assert model.snapshot_state() == reference.snapshot_state()


def test_bench(tmp_path, capsys):
    raw, page = tmp_path / "bench.json", tmp_path / "bench.html"
    assert (
        main(
            [
                "bench",
                "--quick",
                "--scenario",
                "fraud_burst_pulse",
                "--json",
                str(raw),
                "--html",
                str(page),
            ]
        )
        == 0
    )
    assert "## Single-Core Throughput" in capsys.readouterr().out
    result = embedded(page.read_text(encoding="utf-8"), "streamhawkes-benchmark-data")
    assert result == json.loads(raw.read_text())
    assert result["throughput"] and result["quick"] and result["seed"] == 42
    assert {r["scenario"] for r in result["rows"]} == {"fraud_burst_pulse"}


def test_benchmark_escaping():
    from streamhawkes.benchmarks.runner import BenchmarkSuiteResult, ThroughputResult

    item = ThroughputResult("demo", 1, 1, 10, 1.0, 10.0)
    suite = BenchmarkSuiteResult(42, True, (), (replace(item, label=HOSTILE),))
    page = render_benchmark_report(suite, HOSTILE)
    assert embedded(page, "streamhawkes-benchmark-data") == suite.to_dict()


def test_example():
    path = Path(__file__).resolve().parents[1] / "examples" / "quickstart_orderflow.py"
    result = subprocess.run([sys.executable, str(path)], text=True, capture_output=True, check=True)
    data = json.loads(result.stdout)
    assert data["primary_cause"] == "endogenous_cross_cascade"
    assert data["endogenous_share"] > 0.5 and data["top_trigger_dims"][0][0] == "order_cancel"

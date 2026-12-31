"""Offline integrity, independent label reconstruction, replay and CLI gates."""

import csv
import hashlib
import io
import json
import socket
import subprocess
import sys
from datetime import datetime
from importlib.resources import files
from itertools import pairwise
from pathlib import Path

import pytest

from streamhawkes import AnomalyCause
from streamhawkes.benchmarks import (
    EMPIRICAL_SCENARIOS,
    EmpiricalRow,
    load_empirical_scenario,
    run_empirical_benchmark,
)
from streamhawkes.benchmarks.empirical import BINANCE, USGS
from streamhawkes.cli import main

DATA = files("streamhawkes.benchmarks.data")
MANIFEST = json.loads(DATA.joinpath("manifest.json").read_bytes())


def records(name):
    raw = DATA.joinpath(MANIFEST[name]["file"]).read_bytes()
    return list(csv.DictReader(io.StringIO(raw.decode("ascii"))))


@pytest.fixture(scope="module", autouse=True)
def offline():
    def reject(*args, **kwargs):
        pytest.fail("Unexpected network access")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket.socket, "connect", reject)
        patch.setattr(socket, "getaddrinfo", reject)
        yield


def test_integrity_and_offline_verifier():
    assert set(MANIFEST) == set(EMPIRICAL_SCENARIOS)
    assert sum(len(f.read_bytes()) for f in DATA.iterdir() if f.is_file()) <= 250 * 1024
    for name, info in MANIFEST.items():
        raw = DATA.joinpath(info["file"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == info["sha256"]
        assert len(raw) == info["bytes"] <= 120 * 1024
        assert len(records(name)) == info["rows"]
        assert info["source_url"].startswith("https://") and info["license"]
    script = Path(__file__).resolve().parents[1] / "scripts/fetch_empirical_datasets.py"
    guard = (
        "import sys, runpy\n"
        "def offline(event,args):\n"
        "    if event.startswith('socket.'): raise AssertionError(event)\n"
        "sys.addaudithook(offline)\n"
        "sys.argv=sys.argv[1:]\n"
        "runpy.run_path(sys.argv[0],run_name='__main__')"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", guard, str(script), "--verify-only"],
        check=True,
        text=True,
        capture_output=True,
    )
    assert "Verified" in result.stdout


@pytest.fixture(scope="module")
def empirical(offline):
    return run_empirical_benchmark()


def compare(empirical, scenario):
    rows = {r.detector: r for r in empirical.rows if r.scenario == scenario.name}
    hawkes = rows.pop("streamhawkes")
    assert set(rows) == {
        f"{kind}_{size:g}s"
        for kind in ("zscore", "ewma")
        for size in scenario.recommended_bucket_sizes
    }
    assert isinstance(hawkes, EmpiricalRow)
    assert hawkes.detection_rate == 1.0 and hawkes.tp_windows == 2
    for row in rows.values():
        assert row.detection_rate == 1.0
        assert hawkes.mean_detection_delay < row.mean_detection_delay
    diag = empirical.diagnostics[scenario.name]
    assert 0 <= diag.spectral_radius < 1 and diag.refit_count > 1
    assert set(diag.attribution_counts) == set(scenario.dim_names)
    assert sum(sum(c.values()) for c in diag.attribution_counts.values()) == (
        hawkes.tp_alerts + hawkes.fp_alerts
    )
    return hawkes, diag


def test_usgs_catalog_and_transition(empirical):
    scenario = load_empirical_scenario(USGS)
    assert scenario.dim_names == ("seismic_event",)
    assert scenario.recommended_bucket_sizes == (600, 3600)
    data = records(USGS)
    start = datetime.fromisoformat(MANIFEST[USGS]["start_utc"].rstrip("Z"))
    assert 1200 <= len(data) <= 2800
    for row, event in zip(data, scenario.events, strict=True):
        origin = datetime.fromisoformat(row["utc_iso"].rstrip("Z"))
        assert (origin - start).total_seconds() == event.timestamp
        assert 1.9 <= float(row["mag"]) <= 7.1
    assert all(a.timestamp <= b.timestamp for a, b in pairwise(scenario.events))
    first, second = scenario.ground_truth_windows
    assert 150 <= sum(e.timestamp < first.start_time for e in scenario.events) <= 400
    for w, key, mag in [(first, "ci38443183", 6.4), (second, "ci38457511", 7.1)]:
        row = next(r for r in data if r["event_id"] == key)
        assert w.label == key and float(row["mag"]) == mag
        assert float(row["timestamp"]) == w.start_time < w.end_time
    hawkes, diag = compare(empirical, scenario)
    audit = diag.seismic
    assert audit.onset_cause == AnomalyCause.EXOGENOUS_SPIKE
    assert audit.cascade_mean_endogenous_share > audit.onset_mean_endogenous_share
    counts = diag.attribution_counts["seismic_event"]
    assert counts["mixed"] + counts["endogenous_self_cascade"] > 0
    assert hawkes.mean_detection_delay < 60


def test_binance_labels_ties_and_snr(empirical):
    scenario = load_empirical_scenario(BINANCE)
    assert scenario.dim_names == ("buy_aggressor", "sell_aggressor")
    assert scenario.recommended_bucket_sizes == (1, 5)
    events = scenario.events
    assert 1800 <= len(events) <= 3500 and {e.dim for e in events} == {0, 1}
    assert all(float(r["qty"]) > 0 for r in records(BINANCE))
    counts = [0] * 29
    for a, b in pairwise(events):
        assert b.timestamp >= a.timestamp and int(b.event_id) == int(a.event_id) + 1
    for e in events:
        counts[int(e.timestamp // 5)] += 1
    assert counts == MANIFEST[BINANCE]["counts_5s"]
    assert 300 <= sum(counts[:8]) == scenario.warmup_events <= 500
    expected = []
    for i, n in enumerate(counts[8:], 8):
        if n / 5 >= 5 * sum(counts[:8]) / 40:
            if expected and i * 5 - expected[-1][1] < 10:
                expected[-1][1] = (i + 1) * 5
            else:
                expected.append([i * 5, (i + 1) * 5])
    assert [[w.start_time, w.end_time] for w in scenario.ground_truth_windows] == expected
    first = scenario.ground_truth_windows[0]
    assert not first.matches(first.start_time - 5, first.start_time)
    assert not first.matches(first.end_time, first.end_time)
    hawkes, diag = compare(empirical, scenario)
    ties = sum(a.timestamp == b.timestamp for a, b in pairwise(events))
    assert diag.duplicate_timestamp_count == diag.jittered_count == ties > 0
    assert hawkes.alert_snr > 5
    inside = sum(b - a for a, b in expected)
    assert hawkes.alert_snr == pytest.approx(
        (hawkes.tp_alerts / inside) / max(hawkes.fp_alerts / (145 - 40 - inside), 1e-6)
    )
    assert all(
        hawkes.alert_snr > r.alert_snr
        for r in empirical.rows
        if r.scenario == BINANCE and r.detector.endswith("_1s")
    )


@pytest.mark.parametrize("suite", ["empirical", "all"])
def test_empirical_cli(tmp_path, suite, capsys):
    raw, page = tmp_path / "bench.json", tmp_path / "bench.html"
    args = ["bench", "--suite", suite, "--json", str(raw), "--html", str(page)]
    if suite == "all":
        args.append("--quick")
    assert main(args) == 0
    assert "Alert SNR" in capsys.readouterr().out
    result = json.loads(raw.read_bytes())
    assert len(result["rows"]) == (25 if suite == "all" else 10)
    assert len([r for r in result["rows"] if "alert_snr" in r]) == 10
    assert result["diagnostics"][USGS]["seismic"]["onset_cause"] == "exogenous_spike"
    assert result["diagnostics"][BINANCE]["duplicate_timestamp_count"] > 0
    html = page.read_text(encoding="utf-8").lower()
    for bad in ("http://", "https://", "<script src", "<link "):
        assert bad not in html
    assert "alert_snr" in html and "onset_mean_endogenous_share" in html


def test_runner_module_and_filter(tmp_path):
    raw, page = tmp_path / "bench.json", tmp_path / "bench.html"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamhawkes.benchmarks.runner",
            "--suite",
            "empirical",
            "--scenario",
            BINANCE,
            "--json",
            str(raw),
            "--html",
            str(page),
        ],
        check=True,
    )
    assert {r["scenario"] for r in json.loads(raw.read_bytes())["rows"]} == {BINANCE}
    assert BINANCE in page.read_text(encoding="utf-8")
    assert main(["bench", "--scenario", BINANCE]) != 0

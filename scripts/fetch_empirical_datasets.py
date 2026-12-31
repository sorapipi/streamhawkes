"""Regenerate the two offline benchmarks from public sources, or verify without HTTP."""

import argparse
import csv
import hashlib
import io
import json
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "src/streamhawkes/benchmarks/data"
USGS = "https://earthquake.usgs.gov/fdsnws/event/1/query"
QUERY = dict(
    format="csv",
    starttime="2018-01-01T00:00:00",
    endtime="2019-07-06T08:00:00",
    minlatitude="35.2",
    maxlatitude="36.3",
    minlongitude="-118.2",
    maxlongitude="-117.1",
    minmagnitude="1.9",
    orderby="time-asc",
    eventtype="earthquake",
)
ARCHIVE = (
    "https://data.binance.vision/data/spot/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2024-08-05.zip"
)
QUAKES = "usgs_ridgecrest_aftershocks"
TRADES = "binance_btcusdt_trades"
FILES = {QUAKES: "usgs_ridgecrest_2019.csv", TRADES: "binance_btcusdt_trades.csv"}


def fetch(url):
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


def utc(text):
    return datetime.fromisoformat(text.removesuffix("Z")).replace(tzinfo=timezone.utc)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(header, rows):
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(header.split(","))
    writer.writerows(rows)
    return stream.getvalue().encode()


def ridgecrest():
    url = USGS + "?" + urllib.parse.urlencode(QUERY)
    raw = fetch(url)
    start, end = utc(QUERY["starttime"]), utc(QUERY["endtime"])
    rows = []
    origins = {}
    for record in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        iso, mag, key = record["time"], record["mag"], record["id"]
        elapsed = (utc(iso) - start).total_seconds()
        rows.append((f"{elapsed:.3f}", iso, mag, key))
        origins[key] = (elapsed, iso, mag)

    duration = int((end - start).total_seconds())
    windows = []
    for key, magnitude in [("ci38443183", 6.4), ("ci38457511", 7.1)]:
        t, iso, mag = origins[key]
        if float(mag) != magnitude:
            raise ValueError(f"Review updated catalog magnitude for {key}")
        windows.append(
            dict(label=key, origin_utc=iso, start_time=t, end_time=min(t + 86400, duration))
        )
    background = sum(float(r[0]) < windows[0]["start_time"] for r in rows)
    if not 150 <= background <= 400 or not 1200 <= len(rows) <= 2800:
        raise ValueError("Review updated Ridgecrest catalog")
    return encode("timestamp,utc_iso,mag,event_id", rows), dict(
        source_url=url,
        query=QUERY,
        source_sha256=sha(raw),
        license="USGS ComCat. USGS-produced data are US public domain. Credit source networks.",
        notice_url="https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits",
        start_utc=QUERY["starttime"] + "Z",
        end_utc=QUERY["endtime"] + "Z",
        pre_rupture_events=background,
        warmup_events=100,
        duration=duration,
        scoring_start=float(rows[99][0]),
        rule="First 24 h from each catalog origin, clipped at query end, [start, end). "
        "Compare first five M6.4-window alerts with remaining alerts in that window.",
        windows=windows,
    )


def binance():
    raw = fetch(ARCHIVE)
    checksum = fetch(ARCHIVE + ".CHECKSUM").decode().split()[0]
    if sha(raw) != checksum:
        raise ValueError("Binance archive checksum mismatch")
    start = "2024-08-05T21:40:30Z"
    end = "2024-08-05T21:42:55Z"
    duration = int((utc(end) - utc(start)).total_seconds())
    start_ms = int(utc(start).timestamp()) * 1000
    counts = [0] * (duration // 5)
    rows = []
    with (
        zipfile.ZipFile(io.BytesIO(raw)) as archive,
        archive.open(ARCHIVE.rsplit("/", 1)[1].replace(".zip", ".csv")) as stream,
    ):
        for line in stream:
            key, _, qty, _, _, time, maker, _ = line.decode("ascii").split(",")
            dt = int(time) - start_ms
            if dt < 0:
                continue
            if dt >= duration * 1000:
                break
            if rows and int(key) != int(rows[-1][-1]) + 1:
                raise ValueError("Non-contiguous aggTrades")
            dim = {"False": "buy_aggressor", "True": "sell_aggressor"}[maker]
            rows.append((f"{dt / 1000:.3f}", dim, qty.rstrip("0").rstrip("."), key))
            counts[dt // 5000] += 1

    warmup = sum(counts[:8])
    windows = []
    for i, count in enumerate(counts[8:], 8):
        if count * 8 < 5 * warmup:
            continue
        t = 5 * i
        if windows and t - windows[-1]["end_time"] < 10:
            windows[-1]["end_time"] = t + 5
        else:
            windows.append(dict(label=f"pulse_{len(windows) + 1}", start_time=t, end_time=t + 5))
    if not (300 <= warmup <= 500 and 1800 <= len(rows) <= 3500 and 1 <= len(windows) <= 3):
        raise ValueError("Review updated Binance archive")
    return encode("timestamp,dim,qty,event_id", rows), dict(
        source_url=ARCHIVE,
        checksum_url=ARCHIVE + ".CHECKSUM",
        source_sha256=checksum,
        query={},
        license="Binance public spot market archive. No separate redistribution license "
        "verified. Data are not relicensed under the software MIT license.",
        notice_url="https://github.com/binance/binance-public-data",
        start_utc=start,
        end_utc=end,
        duration=duration,
        scoring_start=40,
        warmup_events=warmup,
        first_id=rows[0][-1],
        last_id=rows[-1][-1],
        selection="Contiguous [start, end) UTC excerpt selected for abrupt, high-count pulses. "
        "Aggregate trade ID, original BTC quantity, buyer maker means sell aggressor.",
        rule="Non-overlapping [start, end) 5 s bins anchored at slice start. From 40 s "
        "flag count/5 >= 5 * (first 40 s count/40). Merge gaps strictly below 10 s.",
        counts_5s=counts,
        windows=windows,
    )


def verify(datasets, payloads, manifest):
    size = len(manifest) + sum(
        p.stat().st_size
        for p in DATA.iterdir()
        if p.is_file() and p.name not in {*FILES.values(), "manifest.json"}
    )
    for name, filename in FILES.items():
        info, payload = datasets[name], payloads[name]
        if (
            info["file"] != filename
            or sha(payload) != info["sha256"]
            or len(payload) != info["bytes"]
            or len(payload) > 120 * 1024
            or payload.count(b"\n") - 1 != info["rows"]
        ):
            raise ValueError(f"Invalid dataset: {filename}")
        size += len(payload)
        print(f"{filename}: {info['rows']} rows, {len(payload)} bytes, SHA-256 {sha(payload)}")
    if size > 250 * 1024:
        raise ValueError("Bundle exceeds 250 KiB")
    print(f"Verified {size} bytes including manifest and local package files")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Check local files offline")
    path = DATA / "manifest.json"
    if parser.parse_args().verify_only:
        manifest = path.read_bytes()
        payloads = {key: (DATA / file).read_bytes() for key, file in FILES.items()}
        verify(json.loads(manifest), payloads, manifest)
        return

    datasets, payloads = {}, {}
    for name, generate in [(QUAKES, ridgecrest), (TRADES, binance)]:
        payload, info = generate()
        payloads[name] = payload
        datasets[name] = dict(
            file=FILES[name],
            retrieved_utc=datetime.now(timezone.utc).date().isoformat(),
            rows=payload.count(b"\n") - 1,
            bytes=len(payload),
            sha256=sha(payload),
            **info,
        )
    manifest = (json.dumps(datasets, indent=2) + "\n").encode()
    verify(datasets, payloads, manifest)
    for key, data in payloads.items():
        (DATA / FILES[key]).write_bytes(data)
    path.write_bytes(manifest)


if __name__ == "__main__":
    main()

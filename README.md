# StreamHawkes

**Detect bursts in asynchronous event streams and explain which sources drove them.**
StreamHawkes scores each arrival at its own timestamp. A trading desk can distinguish a
sudden influx of orders from a wave of cancellations that raises the expected trade rate.
Each alert includes two scores, a breakdown of the pre-event intensity and ranked triggers.

Use it when the gaps between events and the direction of influence matter. A fixed-window
workflow built with tools such as River, Merlion or PySAD starts with a choice of aggregation
interval. StreamHawkes takes raw event times directly. For teams familiar with offline
point-process experiments in tick or EasyTPP, it packages a specific exponential Hawkes model
with stream ordering, online calibration, alerting, checkpoint recovery and offline diagnostics.
To explore Hawkes cascades, Level-3 order-book microstructure, and Time-Rescaling Q–Q diagnostics
interactively in the browser, try **[Microstructure Playground](https://sorapipi.github.io/microstructure-playground/)**
and **[Point Process Playground](https://sorapipi.github.io/point-process-playground/)**.

## Replay previews

**USGS Ridgecrest.** Follow the M6.4 onset into the aftershock sequence. The timeline
and attribution table start at the rupture. The counters include the earlier catalog history.

![Ridgecrest replay with pre-event intensity, both CUSUM scores and the shift from baseline to self-excitation](https://raw.githubusercontent.com/sorapipi/streamhawkes/main/docs/assets/replay-usgs-ridgecrest.png)

**Binance BTCUSDT.** Compare buy and sell aggressors across a burst of aggregate trades.
Stream health shows how the detector handled 1,640 duplicate timestamps.

![BTCUSDT replay with duplicate counts, intensity components, CUSUM scores and buy and sell attribution](https://raw.githubusercontent.com/sorapipi/streamhawkes/main/docs/assets/replay-binance-btcusdt.png)

## Install

Python 3.10 or later. The runtime requires NumPy ≥ 1.24 and SciPy ≥ 1.10.

```sh
pip install streamhawkes
```

For development, run this from a source checkout in a virtual environment.

```sh
python -m pip install -e ".[dev]"
pytest -v
```

## Python quickstart

This example warms up on regular traffic, then injects 40 arrivals in 40 milliseconds.

```python
from streamhawkes import StreamHawkes, StreamHawkesConfig

detector = StreamHawkes(StreamHawkesConfig(dimensions=["auth"], warmup_events=200))
for i in range(200):
    detector.observe(i * 0.5, "auth")

for i in range(40):
    for alert in detector.observe(100 + i / 1000, "auth", event_id=str(i)):
        if alert.is_episode_start:
            print(alert.timestamp, alert.attribution.summary)

for alert in detector.flush():
    print(alert.attribution.summary)
```

Run `python examples/quickstart_orderflow.py` for a three-dimensional cancel-to-trade
cascade with a checkpoint round trip. The example uses known parameters. Without an initial
model, the detector estimates parameters during warmup and starts scoring the next event.

### Process columns in batches

Pass aligned one-dimensional NumPy arrays, pandas Series or Polars Series directly.
For a DataFrame `df`, use `detector.observe_batch(df["timestamp"], df["dim"])`.
Multivariate streams require dimension names or zero-based indices. Optional `weights`
and `event_ids` default to unit weights and missing IDs.
Each `event_ids` entry must be `str | None`, so replace missing IDs stored as
`NaN` in a DataFrame with `None` before calling `observe_batch`.

```python
import numpy as np
from streamhawkes import BatchResult, StreamHawkes, StreamHawkesConfig

detector = StreamHawkes(StreamHawkesConfig(dimensions=["auth"], warmup_events=200))
alerts = detector.observe_batch(np.arange(200) * 0.5)
burst: BatchResult = detector.observe_batch_detailed(100 + np.arange(40) / 1000)
print(burst.n_ingested, burst.n_emitted, burst.combined_scores[burst.is_alert])
alerts.extend(burst.alerts)
alerts.extend(detector.flush())
```

`observe_batch` returns a list of alerts. `observe_batch_detailed` also returns the
released events, pre-event intensities and both channel scores in a `BatchResult`.
Reordering and duplicate merging can carry events across batches, so `n_emitted`
can differ from `n_ingested`. Flush once at the end of the stream.

## Command line

Save the following as `events.csv`. Timestamps are finite numbers in seconds, dimensions
are names or zero-based indices, and weights must be positive. Weight and ID are optional.
A one-dimensional stream can omit the dimension column.

```csv
timestamp,dim,weight,event_id
0.00,order_new,1,o1
0.08,order_cancel,1,c1
0.06,order_new,1,o2
0.09,trade,1,t1
```

```sh
streamhawkes detect --input events.csv --dims order_new,order_cancel,trade --max-ooo-delay 0.1 --output alerts.jsonl --report replay.html --save-checkpoint state.json
streamhawkes inspect-checkpoint state.json --json
streamhawkes detect --input next.jsonl --load-checkpoint state.json --save-checkpoint state.json
streamhawkes bench --quick --scenario fraud_burst_pulse --json bench.json --html bench.html
streamhawkes bench --suite empirical --html empirical.html
streamhawkes bench --suite all --seed 42
```

The default `synthetic` suite includes throughput tests. Choose `--suite empirical` for
the two bundled offline datasets or `--suite all` to run both suites. The `--quick`
flag shortens synthetic runs only.

The four sample rows exercise reordering and checkpointing. The detector stays in warmup
until it processes 200 events by default. Supply later events in `next.jsonl`, one object
per line, for example `{"timestamp":0.21,"dim":"trade"}`. A resumed detector uses its saved
configuration. At EOF, detection flushes pending events before saving. Split files at
committed boundaries so a subsequent chunk does not need to reorder or merge earlier rows.

- Use `--input -` for JSONL on stdin, or add `--format csv` for a headered CSV stream.
  Remap fields with `--time-col`, `--dim-col`, `--weight-col` and `--id-col`.
- Alerts go immediately to stdout as JSONL or to `--output`. The summary goes to stderr.
  `--quiet` suppresses stdout alerts. A parse error stops the run with a nonzero status.
  Earlier alert lines remain available.
- Choose `--late-policy drop`, `clamp_to_watermark` or `audit_only`. Use `--dup-policy`
  with `keep_zero_dt`, `micro_jitter` or `merge_count`. See `streamhawkes detect --help`
  for calibration, decay rates and cooldown controls.
- Open the HTML files locally. Each includes its own data, scripts and styles. Treat it
  as sensitive if the input contains sensitive identifiers. Filter by dimension and cause,
  hover over samples, or compare benchmark scenarios. The SDK exposes the same writers
  through `streamhawkes.report`.

### Memory and replay fidelity

With fixed dimensions, kernel count, row size and configured limits, `detect` uses bounded
RAM. The CLI moves the reorder queue to a temporary SQLite database at 4,096 buffered events.
Disk use depends on the densest uncommitted window. The SDK's ordinary `update` interface
keeps its reorder window in memory. Warmup and rolling refits have separate event budgets.

A diagnostic report retains up to `--max-report-points` samples and 2,000 alert summaries by
default. Each budget prioritizes episode starts. If starts alone exceed a budget, the most
recent starts survive. The timeline next favors other alerts and uses progressively wider
event buckets to retain intensity peaks. Use the JSONL output for every emitted alert.
With a resumed checkpoint, detector counters are cumulative while the timeline and episode
count cover this replay. Warmup samples without a fitted model have no intensity estimate.

## Architecture

```mermaid
flowchart LR
    A[WatermarkBuffer] --> B[DuplicateHandler]
    B --> C["O(1) Multi-Exp Hawkes Engine"]
    C --> D[Dual-Channel CUSUM]
    D --> E[Exogenous/Endogenous Attribution]
    D -->|Freeze during episodes| F[Rolling EM calibration]
    F -->|Update parameters| C
```

### Mathematical contract

For an arrival of weight $w$ on dimension $d$ after gap $\Delta$, let $R_{jm}$ be the
post-event tail at the previous time for source $j$ and kernel $m$. The rates $\beta_{jm}$
are positive. Amplitudes $\alpha_{ijm}$ connect source $j$ to target $i$.

$$
R^-_{jm}=R_{jm}e^{-\beta_{jm}\Delta},\qquad
\lambda_i(t^-)=\mu_i+\sum_{j,m}\alpha_{ijm}R^-_{jm},\qquad
R^+_{jm}=R^-_{jm}+w\,\mathbf{1}_{j=d}.
$$

The update costs $O(1)$ in stream length for fixed model size. Dense evaluation costs
$O(D^2 M)$ with $O(DM)$ tail state, excluding parameters and periodic refits.
The exact integrated intensity over the gap uses the previous post-event tails.

$$
\Delta\Lambda_i=\mu_i\Delta+\sum_{j,m}
\alpha_{ijm}R_{jm}\frac{1-e^{-\beta_{jm}\Delta}}{\beta_{jm}}.
$$

The branching matrix is $G_{ij}=\sum_m\alpha_{ijm}/\beta_{jm}$. Stationarity requires
$\rho(G)<1$ for the unit-weight model, with mean intensity
$\bar\lambda=(I-G)^{-1}\mu$.

- **Channel A, residual LLR-CUSUM.** Sum $\Delta\Lambda_d$ since the preceding event
  on $d$ to obtain $\tau_d$. For alternative rate multiplier $k>1$, the increment is
  $u_A=w\log k-(k-1)\tau_d$. Skip the update until a reference time exists.
- **Channel B, intensity surge.** Let $z=\log(\lambda_d(t^-)/\bar\lambda_d)-b_d$
  with calibrated drift $b_d$. The increment is $u_B=w\max(z,0)+\min(z,0)$.

For each channel with threshold $h$ and cap factor $c$, update
$S\leftarrow\min(ch,\max(0,S+u))$. A normalized score $S/h\geq 1$ on either
channel triggers detection. Hysteresis controls episode release. Online refits pause
while any episode is active. The requested false-positive rate is a calibration target.

Attribution separates $\mu_d$, self-excitation ($j=d$) and cross-excitation ($j\ne d$)
before applying the new jump. Trigger shares rank source contributions to the endogenous
component. These are model-based explanations. Establishing causality requires separate evidence.

## Reading the benchmarks

Reproduce the synthetic tables with `streamhawkes bench --seed 42`. The output below was measured
on Windows with Python 3.14.0, NumPy 2.6.0 and SciPy 1.18.1. Timing varies by host and load.
The replay compares the same synthetic streams against 1 s and 5 s Z-score and EWMA baselines.
StreamHawkes uses the benchmark's pulse settings ($k=5$, $c=1.5$).

A window hit requires an alert on a target dimension within the incident or its grace period.
Mean delay covers detected windows. Window F1 counts missed incidents and false alert episodes.
Point metrics score individual arrivals for StreamHawkes and buckets for the baselines.
PR-AUC is average precision. Attribution accuracy covers matched alerts and trigger accuracy
covers matched cross-cascade alerts. A dash means the metric is unavailable.

In this run StreamHawkes detected all injected windows with mean delays of 111–135 ms.
The 5 s Z-score baseline achieved higher window F1 on order flow (0.889 versus 0.800)
with longer mean delay (2.842 s versus 0.135 s). The separate throughput test times
serial updates on pre-generated events with setup excluded.

## Scenario Comparison

Seed 42, full replay

| Scenario | Detector | Detection rate | Mean delay (s) | Median (s) | P95 (s) | Window F1 | Precision | Recall | F1 | PR-AUC | FAR | Attribution accuracy | Trigger dim accuracy | Events/s |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fraud_burst_pulse | streamhawkes | 1.000 | 0.111 | 0.098 | 0.179 | 0.727 | 0.915 | 0.857 | 0.885 | 0.915 | 0.009 | 1.000 | - | 15,211 |
| fraud_burst_pulse | zscore_1s | 1.000 | 0.519 | 0.484 | 0.914 | 0.571 | 0.500 | 1.000 | 0.667 | 1.000 | 0.014 | - | - | 218,047 |
| fraud_burst_pulse | zscore_5s | 0.750 | 3.923 | 3.958 | 5.029 | 0.750 | 0.750 | 0.500 | 0.600 | 0.806 | 0.013 | - | - | 941,984 |
| fraud_burst_pulse | ewma_1s | 1.000 | 0.519 | 0.484 | 0.914 | 0.400 | 0.200 | 1.000 | 0.333 | 0.976 | 0.057 | - | - | 1,440,382 |
| fraud_burst_pulse | ewma_5s | 0.750 | 3.923 | 3.958 | 5.029 | 0.750 | 0.750 | 0.500 | 0.600 | 0.821 | 0.013 | - | - | 3,433,551 |
| orderflow_cross_cascade | streamhawkes | 1.000 | 0.135 | 0.134 | 0.144 | 0.800 | 0.470 | 0.908 | 0.619 | 0.466 | 0.053 | 1.000 | 0.989 | 14,104 |
| orderflow_cross_cascade | zscore_1s | 1.000 | 0.592 | 0.610 | 0.826 | 0.308 | 0.156 | 0.625 | 0.250 | 0.268 | 0.021 | - | - | 195,667 |
| orderflow_cross_cascade | zscore_5s | 1.000 | 2.842 | 2.977 | 3.517 | 0.889 | 0.444 | 1.000 | 0.615 | 0.440 | 0.020 | - | - | 984,805 |
| orderflow_cross_cascade | ewma_1s | 1.000 | 0.592 | 0.610 | 0.826 | 0.258 | 0.078 | 0.625 | 0.139 | 0.260 | 0.046 | - | - | 1,686,543 |
| orderflow_cross_cascade | ewma_5s | 1.000 | 2.842 | 2.977 | 3.517 | 0.615 | 0.286 | 1.000 | 0.444 | 0.365 | 0.039 | - | - | 2,670,163 |
| adclick_dirty_spike | streamhawkes | 1.000 | 0.134 | 0.133 | 0.204 | 1.000 | 0.929 | 0.832 | 0.878 | 0.921 | 0.005 | 1.000 | - | 15,110 |
| adclick_dirty_spike | zscore_1s | 1.000 | 0.519 | 0.484 | 0.914 | 0.444 | 0.316 | 1.000 | 0.480 | 0.958 | 0.015 | - | - | 156,067 |
| adclick_dirty_spike | zscore_5s | 1.000 | 1.769 | 1.484 | 3.764 | 0.889 | 0.857 | 1.000 | 0.923 | 1.000 | 0.006 | - | - | 750,050 |
| adclick_dirty_spike | ewma_1s | 1.000 | 0.519 | 0.484 | 0.914 | 0.276 | 0.167 | 1.000 | 0.286 | 0.958 | 0.034 | - | - | 750,020 |
| adclick_dirty_spike | ewma_5s | 1.000 | 3.019 | 3.310 | 4.970 | 0.727 | 0.625 | 0.833 | 0.714 | 0.910 | 0.017 | - | - | 2,926,868 |

## Single-Core Throughput

| Workload | Dims | Kernels | Events | Seconds | Events/s |
|:---|---:|---:|---:|---:|---:|
| engine_univariate | 1 | 2 | 10000 | 0.1642 | 60,917 |
| engine_multivariate_3d | 3 | 1 | 10000 | 0.1601 | 62,480 |
| streamhawkes_univariate_steady | 1 | 2 | 10000 | 0.2732 | 36,597 |
| streamhawkes_univariate_batch_steady | 1 | 2 | 10000 | 0.0106 | 941,912 |
| streamhawkes_multivariate_3d_steady | 3 | 1 | 10000 | 0.2668 | 37,486 |
| streamhawkes_multivariate_3d_batch_steady | 3 | 1 | 10000 | 0.0190 | 524,962 |
| streamhawkes_univariate_adaptive | 1 | 2 | 10000 | 0.7899 | 12,659 |
| streamhawkes_univariate_batch_adaptive | 1 | 2 | 10000 | 0.5640 | 17,731 |

For each 10,000-event stream, divide the batch rate by the matching per-event
`observe` rate. With fixed parameters, `observe_batch` ran **25.74×** as fast in
one dimension and **14.00×** as fast in three. With online refits enabled, the
univariate speedup was **1.40×**. Timings exclude simulation and column preparation.

## Real-World Empirical Benchmarks (Offline Bundled)

Run `streamhawkes bench --suite empirical` to replay both packaged slices offline.
Each arrival has unit weight. Magnitude and trade quantity do not enter the model.
These selected windows illustrate detector behavior on two short sequences. They
cannot establish performance on unseen data or validate causal explanations.

Both replays use `decay_scales=(1.0, 0.1, 0.01)`, `duplicate_policy="micro_jitter"`,
`cusum_cap_factor=1.5` and online rolling EM refits (`enable_online_refit=True`).
The residual rate multiplier (`k`) and refit interval vary by slice.

| Slice | `residual_rate_multiplier` | `refit_interval` (accepted events) |
|:---|---:|---:|
| USGS Ridgecrest | 10.0 | 20 |
| Binance BTCUSDT | 2.5 | 200 |

### Full empirical replay

| Scenario | Detector | Detection rate | Mean delay (s) | Median (s) | P95 (s) | Window F1 | Precision | Recall | F1 | PR-AUC | FAR | Attribution accuracy | Trigger dim accuracy | Events/s |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| usgs_ridgecrest_aftershocks | streamhawkes | 1.000 | 0.000 | 0.000 | 0.000 | 0.031 | 0.926 | 1.000 | 0.961 | 0.932 | 0.759 | - | - | 17,583 |
| usgs_ridgecrest_aftershocks | zscore_600s | 1.000 | 188.980 | 188.980 | 352.798 | 0.036 | 0.606 | 0.954 | 0.741 | 0.843 | 0.007 | - | - | 1,936 |
| usgs_ridgecrest_aftershocks | zscore_3600s | 1.000 | 1988.980 | 1988.980 | 2365.162 | 0.058 | 0.316 | 1.000 | 0.480 | 0.945 | 0.025 | - | - | 11,041 |
| usgs_ridgecrest_aftershocks | ewma_600s | 1.000 | 188.980 | 188.980 | 352.798 | 0.036 | 0.606 | 0.954 | 0.741 | 0.843 | 0.007 | - | - | 13,413 |
| usgs_ridgecrest_aftershocks | ewma_3600s | 1.000 | 1988.980 | 1988.980 | 2365.162 | 0.058 | 0.316 | 1.000 | 0.480 | 0.945 | 0.025 | - | - | 73,568 |
| binance_btcusdt_trades | streamhawkes | 1.000 | 0.918 | 0.918 | 1.719 | 0.400 | 0.705 | 0.795 | 0.747 | 0.732 | 0.397 | - | - | 19,434 |
| binance_btcusdt_trades | zscore_1s | 1.000 | 1.500 | 1.500 | 1.950 | 0.500 | 0.420 | 0.700 | 0.525 | 0.546 | 0.161 | - | - | 693,444 |
| binance_btcusdt_trades | zscore_5s | 1.000 | 5.000 | 5.000 | 5.000 | 0.667 | 0.714 | 0.833 | 0.769 | 0.766 | 0.056 | - | - | 2,845,228 |
| binance_btcusdt_trades | ewma_1s | 1.000 | 1.500 | 1.500 | 1.950 | 0.444 | 0.364 | 0.667 | 0.471 | 0.494 | 0.194 | - | - | 1,662,349 |
| binance_btcusdt_trades | ewma_5s | 1.000 | 5.000 | 5.000 | 5.000 | 0.800 | 0.833 | 0.833 | 0.833 | 0.692 | 0.028 | - | - | 2,030,897 |

### Delays and alert concentration

Delays measure event time to the first alert inside each half-open window, including
alerts from ongoing episodes. A baseline bucket counts if it overlaps the window and
reports at bucket close. There is no grace period. Window F1 penalizes missed windows
and false alert episodes. Point F1 and PR-AUC use individual events for StreamHawkes
and dimension-specific buckets for baselines, so their units differ.

Alert SNR divides the alert rate inside the windows by the rate outside them, with
a floor of `1e-6` alerts/s on the denominator. TP and FP count alerts, including
repeated alerts in one episode. A high SNR can coexist with many false alerts.

| Scenario | Detector | Window delays (s), in order | TP alerts | FP alerts | Alert SNR |
|:---|:---|:---|---:|---:|---:|
| usgs_ridgecrest_aftershocks | streamhawkes | 0.000, 0.000 | 1604 | 129 | 1133.929 |
| usgs_ridgecrest_aftershocks | zscore_600s | 371.000, 6.960 | 166 | 108 | 140.170 |
| usgs_ridgecrest_aftershocks | zscore_3600s | 1571.000, 2406.960 | 30 | 65 | 42.090 |
| usgs_ridgecrest_aftershocks | ewma_600s | 371.000, 6.960 | 166 | 108 | 140.170 |
| usgs_ridgecrest_aftershocks | ewma_3600s | 1571.000, 2406.960 | 30 | 65 | 42.090 |
| binance_btcusdt_trades | streamhawkes | 1.808, 0.027 | 1008 | 421 | 14.366 |
| binance_btcusdt_trades | zscore_1s | 2.000, 1.000 | 21 | 29 | 4.345 |
| binance_btcusdt_trades | zscore_5s | 5.000, 5.000 | 5 | 2 | 15.000 |
| binance_btcusdt_trades | ewma_1s | 2.000, 1.000 | 20 | 35 | 3.429 |
| binance_btcusdt_trades | ewma_5s | 5.000, 5.000 | 5 | 1 | 30.000 |

### USGS Ridgecrest aftershocks

The 1,874-event catalog slice covers the July 2019 M6.4 and M7.1 ruptures. Each
window starts at the catalog origin and lasts up to 24 hours, clipped at the end
of the slice. The M6.4 arrival started a new episode labeled `exogenous_spike`.
Mean `endogenous_share` rose from **0.793** for the first five alerts to **0.929**
for the remaining 712 alerts in that window. The model assigned more of the
expected arrival rate to previous earthquakes as aftershocks accumulated.

We chose these settings for this sparse catalog slice. The **0.000 s** M6.4
delay (`residual_score = 1.004`) depends on both `k = 10` and the residual
evidence accumulated from three events in the preceding 31 minutes. The score
uses only arrivals through the rupture. With all other settings fixed, each
`k` tested from 5 to 9.5 in steps of 0.5 triggered on the next event, **72.66 s**
after onset. The 600 s baselines took **371.0 s**, about five times as long.

**The M7.1 hit was part of an ongoing episode.** Its 0.000 s delay measures an
alert at the catalog origin and provides no evidence of advance warning or
independent onset detection. Both windows were hit, yet Window F1 was only
0.031, with 129 alerts outside the windows.

| Dimension | exogenous_spike | endogenous_self_cascade | endogenous_cross_cascade | mixed |
|:---|---:|---:|---:|---:|
| seismic_event | 25 | 1 | 0 | 1707 |

### Binance BTCUSDT aggregate trades

The 145 s excerpt from 2024-08-05 contains 2,695 trades split by aggressor side.
The detector applied `micro_jitter` to all **1,640 duplicate timestamps**.
The excerpt was selected for high-count pulses. A 5 s bin qualifies when its
rate reaches five times the first 40 s average. Merging gaps under 10 s yields
windows at [95, 100) and [115, 125) seconds. These count-derived labels use the
same bin size as the 5 s baselines. They do not independently identify market events.

StreamHawkes averaged **0.918 s** to first hit versus **5.000 s** for both 5 s
baselines. Only the first pulse started a new episode. The 5 s Z-score and EWMA
baselines achieved higher Window F1 (0.667 and 0.800 versus 0.400). StreamHawkes
had higher Alert SNR (14.366) than the 1 s Z-score and EWMA baselines (4.345
and 3.429), but lower SNR than their 5 s counterparts (15.000 and 30.000).

| Dimension | exogenous_spike | endogenous_self_cascade | endogenous_cross_cascade | mixed |
|:---|---:|---:|---:|---:|
| buy_aggressor | 110 | 18 | 0 | 77 |
| sell_aggressor | 397 | 186 | 0 | 641 |

### Data Provenance & Attribution

- [USGS ComCat](https://earthquake.usgs.gov/fdsnws/event/1/) and contributing
  seismic networks supplied the earthquake catalog. USGS-produced data are in
  the [US public domain](https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits).
  Credit the contributing networks when reusing catalog records.
- [Binance public spot archive](https://data.binance.vision/?prefix=data/spot/daily/aggTrades/BTCUSDT/)
  supplied the BTCUSDT `aggTrades` excerpt. No separate redistribution license was
  verified. The project’s MIT license does **not** relicense Binance data.
  See the [archive documentation](https://github.com/binance/binance-public-data).

The [dataset manifest](https://github.com/sorapipi/streamhawkes/blob/main/src/streamhawkes/benchmarks/data/manifest.json)
records source URLs, selection rules, window boundaries and checksums. In a source
checkout, run `python scripts/fetch_empirical_datasets.py --verify-only` to check
the local files offline. Running it without the flag downloads and rebuilds the slices.

## Roadmap

Evaluate optional Numba and Rust implementations of `KernelBackend` against the reference
likelihood and checkpoint continuation tests. Keep NumPy as the default backend.

## Related projects

- **[Microstructure Playground](https://sorapipi.github.io/microstructure-playground/)** ([source](https://github.com/sorapipi/microstructure-playground)) — Zero-backend interactive Level-3 limit order book and 6D Hawkes microstructure sandbox covering cancel-driven flash crashes, Avellaneda–Stoikov market making, optimal execution, and local CSV Kyle's `λ` diagnostics.
- **[Point Process Playground](https://sorapipi.github.io/point-process-playground/)** ([source](https://github.com/sorapipi/point-process-playground)) — Zero-backend interactive browser sandbox for univariate Hawkes trees, signed excitation/inhibition networks, hidden confounders, 2D ETAS aftershocks, and Time-Rescaling Q–Q / KS diagnostics.
- **[spatio-ab](https://github.com/sorapipi/spatio-ab)** — Python design, simulation, and audit toolkit for switchback, cluster, and spatio-temporal experiments with carryover diagnostics, CUPED/CUPAC, and Always-Valid mSPRT (`pip install spatio-ab`).

## License

[MIT](LICENSE) © 2026 StreamHawkes contributors.

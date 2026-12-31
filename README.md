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
```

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
- Open either HTML file locally. Each includes its own data, scripts and styles. Treat it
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

Reproduce the tables with `streamhawkes bench --seed 42`. The output below was measured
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
| fraud_burst_pulse | streamhawkes | 1.000 | 0.111 | 0.098 | 0.179 | 0.727 | 0.915 | 0.857 | 0.885 | 0.915 | 0.009 | 1.000 | - | 17,868 |
| fraud_burst_pulse | zscore_1s | 1.000 | 0.519 | 0.484 | 0.914 | 0.571 | 0.500 | 1.000 | 0.667 | 1.000 | 0.014 | - | - | 119,896 |
| fraud_burst_pulse | zscore_5s | 0.750 | 3.923 | 3.958 | 5.029 | 0.750 | 0.750 | 0.500 | 0.600 | 0.806 | 0.013 | - | - | 655,003 |
| fraud_burst_pulse | ewma_1s | 1.000 | 0.519 | 0.484 | 0.914 | 0.400 | 0.200 | 1.000 | 0.333 | 0.976 | 0.057 | - | - | 1,451,458 |
| fraud_burst_pulse | ewma_5s | 0.750 | 3.923 | 3.958 | 5.029 | 0.750 | 0.750 | 0.500 | 0.600 | 0.821 | 0.013 | - | - | 2,726,178 |
| orderflow_cross_cascade | streamhawkes | 1.000 | 0.135 | 0.134 | 0.144 | 0.800 | 0.470 | 0.908 | 0.619 | 0.466 | 0.053 | 1.000 | 0.989 | 15,402 |
| orderflow_cross_cascade | zscore_1s | 1.000 | 0.592 | 0.610 | 0.826 | 0.308 | 0.156 | 0.625 | 0.250 | 0.268 | 0.021 | - | - | 288,058 |
| orderflow_cross_cascade | zscore_5s | 1.000 | 2.842 | 2.977 | 3.517 | 0.889 | 0.444 | 1.000 | 0.615 | 0.440 | 0.020 | - | - | 931,093 |
| orderflow_cross_cascade | ewma_1s | 1.000 | 0.592 | 0.610 | 0.826 | 0.258 | 0.078 | 0.625 | 0.139 | 0.260 | 0.046 | - | - | 1,393,213 |
| orderflow_cross_cascade | ewma_5s | 1.000 | 2.842 | 2.977 | 3.517 | 0.615 | 0.286 | 1.000 | 0.444 | 0.365 | 0.039 | - | - | 3,044,923 |
| adclick_dirty_spike | streamhawkes | 1.000 | 0.134 | 0.133 | 0.204 | 1.000 | 0.929 | 0.832 | 0.878 | 0.921 | 0.005 | 1.000 | - | 19,156 |
| adclick_dirty_spike | zscore_1s | 1.000 | 0.519 | 0.484 | 0.914 | 0.444 | 0.316 | 1.000 | 0.480 | 0.958 | 0.015 | - | - | 163,104 |
| adclick_dirty_spike | zscore_5s | 1.000 | 1.769 | 1.484 | 3.764 | 0.889 | 0.857 | 1.000 | 0.923 | 1.000 | 0.006 | - | - | 946,412 |
| adclick_dirty_spike | ewma_1s | 1.000 | 0.519 | 0.484 | 0.914 | 0.276 | 0.167 | 1.000 | 0.286 | 0.958 | 0.034 | - | - | 742,141 |
| adclick_dirty_spike | ewma_5s | 1.000 | 3.019 | 3.310 | 4.970 | 0.727 | 0.625 | 0.833 | 0.714 | 0.910 | 0.017 | - | - | 2,568,517 |

## Single-Core Throughput

| Workload | Dims | Kernels | Events | Seconds | Events/s |
|:---|---:|---:|---:|---:|---:|
| engine_univariate | 1 | 2 | 10000 | 0.2120 | 47,168 |
| engine_multivariate_3d | 3 | 1 | 10000 | 0.1776 | 56,303 |
| streamhawkes_univariate_steady | 1 | 2 | 10000 | 0.2684 | 37,263 |
| streamhawkes_multivariate_3d_steady | 3 | 1 | 10000 | 0.2637 | 37,927 |
| streamhawkes_univariate_adaptive | 1 | 2 | 10000 | 0.6622 | 15,102 |

## Roadmap

Evaluate optional Numba and Rust implementations of `KernelBackend` against the reference
likelihood and checkpoint continuation tests. Keep NumPy as the default backend.

## Related projects

- **[Microstructure Playground](https://sorapipi.github.io/microstructure-playground/)** ([source](https://github.com/sorapipi/microstructure-playground)) — Zero-backend interactive Level-3 limit order book and 6D Hawkes microstructure sandbox covering cancel-driven flash crashes, Avellaneda–Stoikov market making, optimal execution, and local CSV Kyle's `λ` diagnostics.
- **[Point Process Playground](https://sorapipi.github.io/point-process-playground/)** ([source](https://github.com/sorapipi/point-process-playground)) — Zero-backend interactive browser sandbox for univariate Hawkes trees, signed excitation/inhibition networks, hidden confounders, 2D ETAS aftershocks, and Time-Rescaling Q–Q / KS diagnostics.
- **[spatio-ab](https://github.com/sorapipi/spatio-ab)** — Python design, simulation, and audit toolkit for switchback, cluster, and spatio-temporal experiments with carryover diagnostics, CUPED/CUPAC, and Always-Valid mSPRT (`pip install spatio-ab`).

## License

[MIT](LICENSE) © 2026 StreamHawkes contributors.

# Changelog

All notable changes are recorded here following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Version numbers follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.2.0] - 2026-12-31

### Added

- `observe_batch` and `observe_batch_detailed` accept aligned event columns.
  `BatchResult` exposes released events, pre-event intensities, scores and alerts.
- Bundled offline benchmarks for USGS Ridgecrest earthquakes and Binance BTCUSDT
  aggregate trades, with a provenance manifest and `scripts/fetch_empirical_datasets.py`
  for fetching or verifying the data.
- `streamhawkes bench --suite synthetic|empirical|all` selects the benchmark suite.
  Empirical diagnostics include per-window delays, alert SNR and attribution counts.
- README previews of both interactive replays, with batch throughput measurements
  and a guide to interpreting the empirical results.
- CI verification of bundled data, empirical HTML output and distribution metadata,
  plus an empirical smoke test of the installed wheel before PyPI publication.

## [0.1.1] - 2026-12-30

### Changed

- Completed PyPI packaging metadata (`authors`, `license-files`, `[project.urls]`, and Python 3.13 classifier).
- Added GitHub Actions OIDC Trusted Publishing workflow (`.github/workflows/publish-pypi.yml`).
- Added README cross-links to `point-process-playground` and `spatio-ab`.

## [0.1.0] - 2026-12-29

### Added

- Multivariate Hawkes inference with exponential kernel mixtures, exact compensators,
  time-rescaled residuals, simulation and reference likelihood evaluation.
- Warmup calibration, EM fitting with spectral-radius control and rolling refits
  that pause during alert episodes.
- Event-time reordering, late-event policies, duplicate handling and versioned JSON checkpoints.
- Two CUSUM channels for arrival-rate changes and intensity surges, with per-alert
  baseline, self-excitation, cross-excitation and ranked trigger dimensions.
- Streaming CSV and JSONL detection, checkpoint inspection and benchmark commands.
- Offline HTML replays with bounded traces and interactive benchmark comparisons.
- Three synthetic replay scenarios, fixed-window baselines, throughput measurements,
  a runnable order-flow example and Linux and Windows CI.

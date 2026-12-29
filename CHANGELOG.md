# Changelog

All notable changes are recorded here following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Version numbers follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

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

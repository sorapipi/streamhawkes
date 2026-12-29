"""Weighted Hawkes EM with a fixed exponential bank and bounded online refits."""

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from streamhawkes.types import Event, FloatArray, HawkesParams


def _check_radius(limit: float) -> None:
    if not 0.0 < limit < 1.0:
        raise ValueError("max_spectral_radius must be in (0, 1)")


def _check_count(name: str, value: int, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def project_spectral_radius(
    params: HawkesParams, max_spectral_radius: float = 0.95
) -> HawkesParams:
    """Scale all excitation amplitudes together, preserving their relative masses."""
    _check_radius(max_spectral_radius)
    radius = params.spectral_radius()
    if radius <= max_spectral_radius:
        return params
    return HawkesParams(params.mu, params.alpha * (max_spectral_radius / radius), params.beta)


def infer_decay_scales(timestamps: Sequence[float], n_kernels: int = 3) -> FloatArray:
    """Span two decades around the inverse median positive inter-arrival gap."""
    _check_count("n_kernels", n_kernels)
    times = np.asarray(timestamps, dtype=np.float64)
    if times.ndim != 1 or not np.isfinite(times).all():
        raise ValueError("Expected a finite sequence of timestamps")
    gaps = np.diff(times)
    positive = gaps[gaps > 0]
    median = float(np.median(positive)) if positive.size else 1.0
    lo, hi = np.clip([0.1 / median, 10.0 / median], 1e-4, 1e4)
    return np.geomspace(lo, hi, n_kernels, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class CalibrationConfig:
    max_iter: int = 100
    tol: float = 1e-6
    max_spectral_radius: float = 0.95
    l2_reg: float = 0.0
    min_mu: float = 1e-8

    def __post_init__(self) -> None:
        _check_count("max_iter", self.max_iter)
        _check_radius(self.max_spectral_radius)
        if not math.isfinite(self.tol) or self.tol < 0:
            raise ValueError("tol must be finite and non-negative")
        if not math.isfinite(self.l2_reg) or self.l2_reg < 0:
            raise ValueError("l2_reg must be finite and non-negative")
        if not math.isfinite(self.min_mu) or self.min_mu <= 0:
            raise ValueError("min_mu must be finite and positive")


@dataclass(frozen=True, slots=True)
class FitResult:
    """History includes initialization and each EM step, before projection or blending."""

    params: HawkesParams
    log_likelihood: float
    n_iter: int
    converged: bool
    projected: bool
    ll_history: tuple[float, ...]


def _decay_bank(n_dims: int, beta: ArrayLike) -> FloatArray:
    _check_count("n_dims", n_dims)
    rates = np.asarray(beta, dtype=np.float64)
    if rates.ndim == 1:
        rates = np.broadcast_to(rates, (n_dims, rates.size))
    if (
        rates.ndim != 2
        or rates.shape[0] != n_dims
        or rates.size == 0
        or not np.isfinite(rates).all()
        or np.any(rates <= 0)
    ):
        raise ValueError("beta must be positive and finite with shape (M,) or (D, M)")
    bank: FloatArray = rates.copy()
    bank.setflags(write=False)
    return bank


def fit_hawkes_em(
    events: Sequence[Event],
    n_dims: int,
    beta: ArrayLike,
    *,
    start_time: float | None = None,
    end_time: float | None = None,
    init_params: HawkesParams | None = None,
    config: CalibrationConfig | None = None,
) -> FitResult:
    """Fit a fixed decay bank from empty history, with ties in observation order."""
    return _fit(
        events,
        _decay_bank(n_dims, beta),
        config or CalibrationConfig(),
        init_params,
        start_time=start_time,
        end_time=end_time,
    )


def _fit(
    events: Sequence[Event],
    beta: FloatArray,
    config: CalibrationConfig,
    init_params: HawkesParams | None,
    *,
    start_time: float | None = None,
    end_time: float | None = None,
    ema_blend: float = 1.0,
) -> FitResult:
    if len(events) < 2:
        raise ValueError("At least two events are required")
    if init_params is not None and not np.array_equal(beta, init_params.beta):
        raise ValueError("Initial parameters must use the same dimensions and beta")
    start = events[0].timestamp if start_time is None else start_time
    end = events[-1].timestamp if end_time is None else end_time
    duration = end - start
    if not math.isfinite(duration) or duration <= 0 or end < events[-1].timestamp:
        raise ValueError("A finite positive window covering all events is required")

    n_dims, n_kernels = beta.shape
    dims = np.empty(len(events), dtype=np.intp)
    weights = np.empty(len(events), dtype=np.float64)
    before = np.empty((len(events), n_dims, n_kernels), dtype=np.float64)
    tails = np.zeros_like(beta)
    mass = np.zeros_like(beta)
    previous = start
    with np.errstate(over="ignore", under="ignore"):
        for n, event in enumerate(events):
            t, d = event.timestamp, event.dim
            if t < previous or not 0 <= d < n_dims:
                raise ValueError("Expected ordered events within the window and dimension range")
            dims[n], weights[n] = d, event.weight
            tails *= np.exp(-beta * (t - previous))
            before[n] = tails
            tails[d] += event.weight
            mass[d] += event.weight * (-np.expm1(-beta[d] * (end - t)) / beta[d])
            previous = t

    if init_params is None:
        counts = np.bincount(dims, weights=weights, minlength=n_dims)
        mu = np.maximum(config.min_mu, 0.5 * np.where(counts > 0, counts, 1.0) / duration)
        # Equal integrated mass for every edge and scale gives row sums of 0.3.
        alpha = np.broadcast_to(beta * (0.3 / beta.size), (n_dims, n_dims, n_kernels))
    else:
        mu, alpha = init_params.mu, init_params.alpha

    def evaluate(baseline: FloatArray, amplitudes: FloatArray) -> tuple[FloatArray, float]:
        intensity = baseline[dims] + np.einsum("njm,njm->n", amplitudes[dims], before)
        integral = duration * baseline.sum() + np.einsum("ijm,jm->", amplitudes, mass)
        return intensity, float(weights @ np.log(intensity) - integral)

    intensity, ll = evaluate(mu, alpha)
    history = [ll]
    denominator = mass + config.l2_reg / beta
    converged = False
    for _ in range(config.max_iter):
        # Accumulate responsibilities by observed target without a dense N x D one-hot.
        ratio = weights / intensity
        mu = np.maximum(
            config.min_mu, mu * np.bincount(dims, weights=ratio, minlength=n_dims) / duration
        )
        sums = np.zeros_like(alpha)
        np.add.at(sums, dims, before * ratio[:, None, None])
        sums *= alpha
        alpha = np.divide(sums, denominator, out=np.zeros_like(sums), where=mass > 0)
        intensity, ll = evaluate(mu, alpha)
        history.append(ll)
        if abs(ll - history[-2]) <= config.tol * (1.0 + abs(history[-2])):
            converged = True
            break

    raw = HawkesParams(mu, alpha, beta)
    params = project_spectral_radius(raw, config.max_spectral_radius)
    projected = params is not raw
    if init_params is not None and ema_blend < 1.0:
        blended = HawkesParams(
            (1 - ema_blend) * init_params.mu + ema_blend * params.mu,
            (1 - ema_blend) * init_params.alpha + ema_blend * params.alpha,
            beta,
        )
        params = project_spectral_radius(blended, config.max_spectral_radius)
        projected = projected or params is not blended
    if params is not raw:
        _, ll = evaluate(params.mu, params.alpha)
    return FitResult(params, ll, len(history) - 1, converged, projected, tuple(history))


@dataclass(frozen=True, slots=True)
class OnlineCalibrationConfig:
    window_events: int = 1000
    refit_interval: int = 200
    min_events_to_fit: int = 50
    em_config: CalibrationConfig = CalibrationConfig(max_iter=30, tol=1e-5)
    ema_blend: float = 0.5

    def __post_init__(self) -> None:
        _check_count("window_events", self.window_events, 2)
        _check_count("refit_interval", self.refit_interval)
        _check_count("min_events_to_fit", self.min_events_to_fit, 2)
        if self.min_events_to_fit > self.window_events:
            raise ValueError("min_events_to_fit exceeds window capacity")
        if not 0 < self.ema_blend <= 1:
            raise ValueError("ema_blend must be in (0, 1]")


class OnlineCalibrator:
    """Refit on a rolling window of accepted events only."""

    def __init__(
        self, n_dims: int, beta: ArrayLike, config: OnlineCalibrationConfig | None = None
    ) -> None:
        self.n_dims = n_dims
        self.beta = _decay_bank(n_dims, beta)
        self.config = config or OnlineCalibrationConfig()
        self.window: deque[Event] = deque(maxlen=self.config.window_events)
        self.accepted_events = 0
        self.frozen_events_skipped = 0
        self.events_since_refit = 0
        self.refit_count = 0

    def observe(
        self,
        event: Event,
        *,
        current_params: HawkesParams | None = None,
        is_alert_active: bool = False,
    ) -> FitResult | None:
        if is_alert_active:
            self.frozen_events_skipped += 1
            return None
        if event.dim >= self.n_dims or (
            self.window and event.timestamp < self.window[-1].timestamp
        ):
            raise ValueError("Invalid dimension or out-of-order observation")
        if current_params is not None and not np.array_equal(current_params.beta, self.beta):
            raise ValueError("Current parameters must use the same dimensions and beta")
        self.window.append(event)
        self.accepted_events += 1
        self.events_since_refit += 1
        if (
            len(self.window) >= self.config.min_events_to_fit
            and self.events_since_refit >= self.config.refit_interval
            and self.window[-1].timestamp > self.window[0].timestamp
        ):
            return self.fit_now(init_params=current_params)
        return None

    def fit_now(
        self, events: Sequence[Event] | None = None, *, init_params: HawkesParams | None = None
    ) -> FitResult:
        """Fit the window or an explicit warmup batch without double-counting observations."""
        result = _fit(
            list(self.window) if events is None else events,
            self.beta,
            self.config.em_config,
            init_params,
            ema_blend=self.config.ema_blend,
        )
        self.events_since_refit = 0
        self.refit_count += 1
        return result

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "beta": self.beta.tolist(),
            "config": asdict(self.config),
            "window": [asdict(e) for e in self.window],
            "accepted_events": self.accepted_events,
            "frozen_events_skipped": self.frozen_events_skipped,
            "events_since_refit": self.events_since_refit,
            "refit_count": self.refit_count,
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        if not np.array_equal(state["beta"], self.beta):
            raise ValueError("Checkpoint dimensions or beta differ")
        settings = dict(state["config"])
        settings["em_config"] = CalibrationConfig(**settings["em_config"])
        config = OnlineCalibrationConfig(**settings)
        events = [Event(**item) for item in state["window"]]
        for key in (
            "accepted_events",
            "frozen_events_skipped",
            "events_since_refit",
            "refit_count",
        ):
            _check_count(key, state[key], 0)
        if (
            len(events) != min(state["accepted_events"], config.window_events)
            or state["events_since_refit"] > state["accepted_events"]
            or any(e.dim >= self.n_dims for e in events)
            or any(events[i].timestamp < events[i - 1].timestamp for i in range(1, len(events)))
        ):
            raise ValueError("Invalid calibration window")
        self.config = config
        self.window = deque(events, maxlen=config.window_events)
        self.accepted_events = state["accepted_events"]
        self.frozen_events_skipped = state["frozen_events_skipped"]
        self.events_since_refit = state["events_since_refit"]
        self.refit_count = state["refit_count"]

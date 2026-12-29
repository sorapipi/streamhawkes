"""Seeded industrial replays. Event timestamps stay in event time, even after delivery jitter."""

from dataclasses import dataclass

import numpy as np

from streamhawkes import (
    AnomalyCause,
    DuplicateTimestampPolicy,
    Event,
    HawkesParams,
    simulate_hawkes,
)


@dataclass(frozen=True, slots=True)
class AnomalyWindow:
    start_time: float
    end_time: float
    expected_cause: AnomalyCause
    target_dims: tuple[int, ...]
    label: str


@dataclass(frozen=True, slots=True)
class BenchmarkScenario:
    name: str
    description: str
    dim_names: tuple[str, ...]
    events: tuple[Event, ...]
    ground_truth_windows: tuple[AnomalyWindow, ...]
    warmup_events: int
    max_out_of_order_delay: float
    duplicate_policy: DuplicateTimestampPolicy
    decay_scales: tuple[float, ...]
    recommended_bucket_sizes: tuple[float, ...] = (1.0, 5.0)
    is_dirty_stream: bool = False


def list_scenarios() -> tuple[str, ...]:
    return ("fraud_burst_pulse", "orderflow_cross_cascade", "adclick_dirty_spike")


def _orderflow_params() -> HawkesParams:
    """Stable feed-forward chain from new orders through cancels to trades."""
    return HawkesParams.from_arrays([3.0, 1.5, 1.0], [[0.4, 0, 0], [2.0, 0, 0], [0, 6.0, 0]], [8.0])


def _dirty_delivery(events: list[Event], rng: np.random.Generator) -> tuple[Event, ...]:
    # A collector batches on a 20 ms clock. Network delay affects only delivery order.
    batched = [Event(round(e.timestamp * 50) / 50, e.dim) for e in events]
    n = len(batched)
    lag = rng.uniform(0, 0.15, n)
    late = rng.choice(n, size=round(0.01 * n), replace=False)
    lag[late] = rng.uniform(0.3, 1.0, len(late))
    arrivals = np.array([e.timestamp for e in batched]) + lag
    return tuple(batched[i] for i in np.argsort(arrivals, kind="stable"))


def _cascade(start: float, rng: np.random.Generator, beta: float) -> list[Event]:
    # By Poisson superposition each extra cancel at s adds intensity
    # 0.9 * beta * exp(-beta * (t-s)) for t > s. Trades have no descendants.
    # Sampling offspring counts and exponential lags is exact for this kernel.
    events = []
    for cancel in rng.uniform(start, start + 0.4, 50):
        events.append(Event(cancel, 1))
        for lag in rng.exponential(1 / beta, rng.poisson(0.9)):
            events.append(Event(cancel + lag, 2))
    return events


def load_scenario(name: str, *, seed: int = 42, quick: bool = False) -> BenchmarkScenario:
    """Simulate stationary background with burn-in and independently seeded interventions."""
    dirty = name == "adclick_dirty_spike"
    cascade = name == "orderflow_cross_cascade"
    dims: tuple[str, ...]
    if name == "fraud_burst_pulse":
        dims = ("card_auth",)
        description = "Card-testing pulses on a low-rate authorization stream"
        params = HawkesParams.univariate(2.3, 0.05, 0.8)
        warmup, prefix = 180, "botnet_pulse"
    elif cascade:
        dims = ("order_new", "order_cancel", "trade")
        description = "Rapid cancellations drive an exponential surge of trades"
        params = _orderflow_params()
        warmup, prefix = 600, "cancel_to_trade_cascade"
    elif dirty:
        dims = ("ad_click", "conversion")
        description = "Click-farm pulses with batching, network jitter and late packets"
        params = HawkesParams.from_arrays([2.5, 0.5], [[0.06, 0], [0.12, 0.05]], [1.0])
        warmup, prefix = 200, "click_farm"
    else:
        raise ValueError(f"Unknown benchmark scenario: {name!r}")

    horizon = 220.0 if quick else 500.0
    background, pulse, delivery = np.random.SeedSequence(seed).spawn(3)
    events = [
        e
        for e in simulate_hawkes(
            params, start_time=-20, end_time=horizon, seed=int(background.generate_state(1)[0])
        )
        if e.timestamp >= 0
    ]
    rng = np.random.default_rng(pulse)
    windows = []
    beta = float(params.beta[0, 0])
    # Vary phase relative to the tumbling grid, leaving ample warmup and recovery.
    first = max(105.0, events[warmup - 1].timestamp + 5)
    for i in range(2 if quick else 4):
        start = first + i * (75 if quick else 110) + float(rng.uniform(0, 5))
        if cascade:
            events.extend(_cascade(start, rng, beta))
            cause = AnomalyCause.ENDOGENOUS_CROSS_CASCADE
            duration = 0.4 + 6 / beta
        else:
            events.extend(Event(t) for t in rng.uniform(start, start + 0.6, 30))
            cause = AnomalyCause.EXOGENOUS_SPIKE
            duration = 0.6
        windows.append(
            AnomalyWindow(
                start, start + duration, cause, (2 if cascade else 0,), f"{prefix}_{i + 1}"
            )
        )

    events.sort(key=lambda e: e.timestamp)
    return BenchmarkScenario(
        name=name,
        description=description,
        dim_names=dims,
        events=_dirty_delivery(events, np.random.default_rng(delivery)) if dirty else tuple(events),
        ground_truth_windows=tuple(windows),
        warmup_events=warmup,
        max_out_of_order_delay=0.15 if dirty else 0.0,
        duplicate_policy=(
            DuplicateTimestampPolicy.MICRO_JITTER
            if dirty
            else DuplicateTimestampPolicy.KEEP_ZERO_DT
        ),
        decay_scales=(beta,),
        is_dirty_stream=dirty,
    )

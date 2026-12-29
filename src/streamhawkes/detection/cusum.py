"""Dimension-wise likelihood and event-time intensity change detection."""

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from streamhawkes.types import FloatArray, HawkesParams, IntensitySnapshot


@dataclass(frozen=True, slots=True)
class CUSUMConfig:
    target_fpr: float = 0.005
    residual_rate_multiplier: float = 2.5
    intensity_surge_ratio: float = 3.0
    hysteresis_release_ratio: float = 0.5
    cusum_cap_factor: float = 3.0
    min_intensity_threshold: float = 4.0

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, float(value))
        if not 0 < self.target_fpr < 0.5:
            raise ValueError("target_fpr must be in (0, 0.5)")
        if self.residual_rate_multiplier <= 1 or self.intensity_surge_ratio <= 1:
            raise ValueError("Rate and intensity multipliers must exceed one")
        if not 0 < self.hysteresis_release_ratio <= 1:
            raise ValueError("hysteresis_release_ratio must be in (0, 1]")
        if self.cusum_cap_factor < 1.5 or self.min_intensity_threshold <= 0:
            raise ValueError("Invalid CUSUM cap or intensity threshold")


@dataclass(frozen=True, slots=True)
class CUSUMUpdate:
    dim: int
    residual_score: float
    intensity_score: float
    combined_score: float
    triggered: bool
    alert_active: bool
    any_alert_active: bool
    is_episode_start: bool


class DualChannelCUSUM:
    """Use a Wald threshold for residuals and an arrival-time null for intensity."""

    def __init__(
        self, n_dims: int, params: HawkesParams, config: CUSUMConfig | None = None
    ) -> None:
        if type(n_dims) is not int or n_dims != params.n_dims:
            raise ValueError("n_dims must match the model")
        self.n_dims = n_dims
        self.config = config or CUSUMConfig()
        self._alpha = self.config.target_fpr / (2 * n_dims)
        self._wald = (
            -math.log(self._alpha)
            if self._alpha
            else math.log(2 * n_dims) - math.log(self.config.target_fpr)
        )
        self._floor = max(self.config.min_intensity_threshold, self._wald)
        self._min_drift = 0.5 * math.log(self.config.intensity_surge_ratio)
        self.res_threshold: FloatArray = np.full(n_dims, self._wald, dtype=np.float64)
        self.res_cusum: FloatArray = np.zeros(n_dims, dtype=np.float64)
        self.int_cusum: FloatArray = np.zeros(n_dims, dtype=np.float64)
        self.alert_active: NDArray[np.bool_] = np.zeros(n_dims, dtype=bool)
        self._params: HawkesParams | None = None
        self.calibrate_from_null([], params)

    def _log_mean(self, params: HawkesParams) -> FloatArray:
        # HawkesParams is immutable. Solve only on initialization or parameter swaps.
        if params is not self._params:
            if params.n_dims != self.n_dims:
                raise ValueError("Incompatible model dimensions")
            mean = params.stationary_intensity()
            if not np.isfinite(mean).all() or np.any(mean <= 0):
                raise ValueError("Invalid stationary intensity")
            self._log_stationary: FloatArray = np.log(mean)
            self._params = params
        return self._log_stationary

    def calibrate_from_null(
        self, snapshots: Sequence[IntensitySnapshot], params: HawkesParams
    ) -> None:
        """Use pre-jump intensities replayed with params, in event order."""
        log_mean = self._log_mean(params)
        row_mass = params.branching_matrix().sum(axis=1)
        drift = np.maximum(
            self._min_drift, np.log1p(row_mass / max(0.15, 1 - params.spectral_radius()))
        )
        threshold = np.full(self.n_dims, self._floor, dtype=np.float64)
        samples: list[list[float]] = [[] for _ in range(self.n_dims)]
        for snap in snapshots:
            d = snap.dim
            samples[d].append(math.log(float(snap.intensity_before[d])) - float(log_mean[d]))
        for d, values in enumerate(samples):
            if len(values) < 15:
                continue
            drift[d] = max(self._min_drift, np.quantile(values, 0.85) + 0.25 * np.std(values))
            c = 0.0
            series = []
            for z in values:
                c = max(0.0, c + z - float(drift[d]))
                series.append(c)
            threshold[d] = max(
                self._floor, 1.15 * np.quantile(series, 1 - self._alpha), 1.05 * max(series)
            )
        self.int_drift: FloatArray = drift
        self.int_threshold: FloatArray = threshold

    def update(self, snapshot: IntensitySnapshot, params: HawkesParams) -> CUSUMUpdate:
        d, w = snapshot.dim, snapshot.weight
        if not 0 <= d < self.n_dims:
            raise ValueError("Event dimension out of range")
        z = math.log(float(snapshot.intensity_before[d])) - float(self._log_mean(params)[d])
        cap = self.config.cusum_cap_factor
        tau = snapshot.time_rescaled_residual
        if tau is not None:
            k = self.config.residual_rate_multiplier
            llr = w * math.log(k) - (k - 1) * tau
            self.res_cusum[d] = min(cap * self.res_threshold[d], max(0, self.res_cusum[d] + llr))
        delta = z - self.int_drift[d]
        if delta > 0:
            delta *= w
        self.int_cusum[d] = min(cap * self.int_threshold[d], max(0, self.int_cusum[d] + delta))

        res = float(self.res_cusum[d] / self.res_threshold[d])
        surge = float(self.int_cusum[d] / self.int_threshold[d])
        score = max(res, surge)
        triggered = score >= 1.0
        was_active = bool(self.alert_active[d])
        active = triggered or (was_active and score >= self.config.hysteresis_release_ratio)
        self.alert_active[d] = active
        return CUSUMUpdate(
            d,
            res,
            surge,
            score,
            triggered,
            active,
            bool(self.alert_active.any()),
            triggered and not was_active,
        )

    def reset(self) -> None:
        """Clear accumulated evidence while keeping the null calibration."""
        self.res_cusum.fill(0)
        self.int_cusum.fill(0)
        self.alert_active.fill(False)

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "config": asdict(self.config),
            "res_cusum": self.res_cusum.tolist(),
            "int_cusum": self.int_cusum.tolist(),
            "res_threshold": self.res_threshold.tolist(),
            "int_threshold": self.int_threshold.tolist(),
            "int_drift": self.int_drift.tolist(),
            "alert_active": self.alert_active.tolist(),
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        """Validate both channels and the hysteresis band before committing."""
        if state.get("config") != asdict(self.config):
            raise ValueError("Incompatible CUSUM config")

        def vector(key: str) -> FloatArray:
            data = state.get(key)
            if not isinstance(data, list) or any(type(x) not in (int, float) for x in data):
                raise ValueError(f"Invalid {key}")
            a = np.array(data, dtype=np.float64)
            if a.shape != (self.n_dims,) or not np.isfinite(a).all() or np.any(a < 0):
                raise ValueError(f"Invalid {key}")
            return a

        res, surge = vector("res_cusum"), vector("int_cusum")
        hr, hi, drift = vector("res_threshold"), vector("int_threshold"), vector("int_drift")
        flags = state.get("alert_active")
        if (
            not isinstance(flags, list)
            or len(flags) != self.n_dims
            or any(type(x) is not bool for x in flags)
            or np.any(hr != self._wald)
            or np.any(hi < self._floor)
            or np.any(drift < self._min_drift)
            or np.any(res > self.config.cusum_cap_factor * hr)
            or np.any(surge > self.config.cusum_cap_factor * hi)
        ):
            raise ValueError("Invalid CUSUM state")
        active = np.array(flags, dtype=bool)
        score = np.maximum(res / hr, surge / hi)
        if np.any(active & (score < self.config.hysteresis_release_ratio)) or np.any(
            ~active & (score >= 1)
        ):
            raise ValueError("Inconsistent alert latch")
        self.res_cusum, self.int_cusum = res, surge
        self.res_threshold, self.int_threshold, self.int_drift = hr, hi, drift
        self.alert_active = active

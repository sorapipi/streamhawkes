"""Validated settings for ingestion, calibration and detection."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .backends import get_backend
from .core import CalibrationConfig, OnlineCalibrationConfig
from .detection import CUSUMConfig
from .stream import (
    DuplicateTimestampHandler,
    DuplicateTimestampPolicy,
    LateEventPolicy,
    WatermarkBuffer,
)
from .types import HawkesParams


def _params_dict(params: HawkesParams) -> dict[str, Any]:
    return {"mu": params.mu.tolist(), "alpha": params.alpha.tolist(), "beta": params.beta.tolist()}


@dataclass(frozen=True, eq=False)
class StreamHawkesConfig:
    dimensions: int | Sequence[str] = 1
    decay_scales: Sequence[float] | None = None
    n_kernels: int = 3
    initial_params: HawkesParams | None = None
    warmup_events: int = 200
    max_out_of_order_delay: float = 0.0
    late_policy: LateEventPolicy | str = LateEventPolicy.DROP
    max_audit_late: int = 1000
    duplicate_policy: DuplicateTimestampPolicy | str = DuplicateTimestampPolicy.KEEP_ZERO_DT
    jitter_epsilon: float = 1e-6
    enable_online_refit: bool = True
    online_calibration: OnlineCalibrationConfig = OnlineCalibrationConfig()
    cusum: CUSUMConfig = CUSUMConfig()
    alert_cooldown_events: int = 0
    backend: str = "numpy"
    dim_names: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        dims = self.dimensions
        if isinstance(dims, int) and not isinstance(dims, bool):
            names = tuple(f"dim_{i}" for i in range(dims))
        elif isinstance(dims, Sequence) and not isinstance(dims, (str, bytes)):
            names = tuple(dims)
            object.__setattr__(self, "dimensions", names)
        else:
            raise ValueError("Expected a dimension count or a sequence of names")
        if (
            not names
            or any(not isinstance(s, str) or not s.strip() for s in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("Expected unique, non-empty dimension names")
        object.__setattr__(self, "dim_names", names)
        initial = self.initial_params
        if initial is not None and (
            not isinstance(initial, HawkesParams)
            or initial.n_dims != self.n_dims
            or not initial.is_stationary()
        ):
            raise ValueError("initial_params must be stationary and match dimensions")

        scales = self.decay_scales
        if scales is not None:
            if (
                isinstance(scales, (str, bytes))
                or not isinstance(scales, (Sequence, np.ndarray))
                or (isinstance(scales, np.ndarray) and scales.ndim != 1)
                or any(
                    isinstance(x, bool)
                    or not isinstance(x, (int, float, np.integer, np.floating))
                    or not math.isfinite(x)
                    or x <= 0
                    for x in scales
                )
            ):
                raise ValueError("Expected positive finite decay scales")
            rates = tuple(float(x) for x in scales)
            if not rates or (
                initial is not None
                and (len(rates) != initial.n_kernels or not np.all(initial.beta == rates))
            ):
                raise ValueError("Missing or incompatible decay scales")
            object.__setattr__(self, "decay_scales", rates)
        elif initial is not None and np.all(initial.beta == initial.beta[0]):
            # Source-specific banks stay in initial_params rather than losing rows.
            object.__setattr__(self, "decay_scales", tuple(map(float, initial.beta[0])))

        for name, value, minimum in (
            ("n_kernels", self.n_kernels, 1),
            ("warmup_events", self.warmup_events, 2 if initial is None else 0),
            ("alert_cooldown_events", self.alert_cooldown_events, 0),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if (
            type(self.enable_online_refit) is not bool
            or not isinstance(self.online_calibration, OnlineCalibrationConfig)
            or not isinstance(self.online_calibration.em_config, CalibrationConfig)
            or not isinstance(self.cusum, CUSUMConfig)
        ):
            raise ValueError("Invalid calibration or CUSUM settings")
        watermark = WatermarkBuffer(
            self.max_out_of_order_delay, self.late_policy, self.max_audit_late
        )
        dedup = DuplicateTimestampHandler(self.duplicate_policy, self.jitter_epsilon)
        object.__setattr__(self, "late_policy", watermark.late_policy)
        object.__setattr__(self, "duplicate_policy", dedup.policy)
        object.__setattr__(self, "max_out_of_order_delay", watermark.max_out_of_order_delay)
        object.__setattr__(self, "jitter_epsilon", dedup.jitter_epsilon)
        get_backend(self.backend)

    @property
    def n_dims(self) -> int:
        return len(self.dim_names)

    def dim_index(self, dim: int | str) -> int:
        if isinstance(dim, str):
            return self.dim_names.index(dim)
        if (
            isinstance(dim, bool)
            or not isinstance(dim, (int, np.integer))
            or not 0 <= dim < self.n_dims
        ):
            raise ValueError("Dimension out of range")
        return int(dim)

    def __eq__(self, other: object) -> bool:
        # Comparing multi-element parameter arrays directly is ambiguous in NumPy.
        return isinstance(other, StreamHawkesConfig) and self.to_dict() == other.to_dict()

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimensions": self.dimensions
            if isinstance(self.dimensions, int)
            else list(self.dim_names),
            "decay_scales": list(self.decay_scales) if self.decay_scales is not None else None,
            "n_kernels": self.n_kernels,
            "initial_params": _params_dict(self.initial_params) if self.initial_params else None,
            "warmup_events": self.warmup_events,
            "max_out_of_order_delay": self.max_out_of_order_delay,
            "late_policy": LateEventPolicy(self.late_policy).value,
            "max_audit_late": self.max_audit_late,
            "duplicate_policy": DuplicateTimestampPolicy(self.duplicate_policy).value,
            "jitter_epsilon": self.jitter_epsilon,
            "enable_online_refit": self.enable_online_refit,
            "online_calibration": asdict(self.online_calibration),
            "cusum": asdict(self.cusum),
            "alert_cooldown_events": self.alert_cooldown_events,
            "backend": self.backend,
        }

    @classmethod
    def from_dict(cls, state: dict[str, Any]) -> StreamHawkesConfig:
        data = dict(state)
        if data.get("initial_params") is not None:
            data["initial_params"] = HawkesParams.from_arrays(**data["initial_params"])
        if "online_calibration" in data:
            online = dict(data["online_calibration"])
            if "em_config" in online:
                online["em_config"] = CalibrationConfig(**online["em_config"])
            data["online_calibration"] = OnlineCalibrationConfig(**online)
        if "cusum" in data:
            data["cusum"] = CUSUMConfig(**data["cusum"])
        return cls(**data)

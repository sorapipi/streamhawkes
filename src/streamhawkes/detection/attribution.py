"""Explain threshold crossings using the predictable (pre-event) intensity."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import NDArray

from streamhawkes.stream import EnginePhase
from streamhawkes.types import Event, FloatArray, IntensitySnapshot


class AnomalyCause(str, Enum):
    EXOGENOUS_SPIKE = "exogenous_spike"
    ENDOGENOUS_SELF_CASCADE = "endogenous_self_cascade"
    ENDOGENOUS_CROSS_CASCADE = "endogenous_cross_cascade"
    MIXED = "mixed"


@dataclass(frozen=True, slots=True)
class Attribution:
    primary_cause: AnomalyCause
    baseline_intensity: float
    self_excitation: float
    cross_excitation: float
    total_intensity: float
    endogenous_share: float
    self_share_of_endogenous: float
    cross_excitation_by_dim: dict[str, float]
    top_trigger_dims: tuple[tuple[str, float], ...]
    residual_excess_score: float
    intensity_surge_score: float
    summary: str


@dataclass(frozen=True, slots=True)
class Alert:
    timestamp: float
    dim: int
    dim_name: str
    score: float
    residual_score: float
    intensity_score: float
    is_episode_start: bool
    attribution: Attribution
    event_id: str | None = None


@dataclass(frozen=True, slots=True)
class BatchResult:
    """Ordered outputs released by one batch, excluding any still-buffered tail."""

    timestamps: FloatArray
    dims: NDArray[np.intp]
    weights: FloatArray
    residual_scores: FloatArray
    intensity_scores: FloatArray
    combined_scores: FloatArray
    intensities_before: FloatArray
    is_alert: NDArray[np.bool_]
    alerts: tuple[Alert, ...]
    n_ingested: int
    n_emitted: int


@dataclass(frozen=True, slots=True)
class StepResult:
    event: Event
    dim_name: str
    phase: EnginePhase
    snapshot: IntensitySnapshot | None
    residual_score: float
    intensity_score: float
    combined_score: float
    alert: Alert | None


def attribute_anomaly(
    *,
    dim: int,
    dim_names: Sequence[str],
    mu_d: float,
    excitation_row_before: FloatArray,
    residual_score: float,
    intensity_score: float,
) -> Attribution:
    row = excitation_row_before
    if (
        not 0 <= dim < len(dim_names)
        or row.shape != (len(dim_names),)
        or not np.isfinite(row).all()
        or np.any(row < 0)
        or not math.isfinite(mu_d)
        or mu_d <= 0
    ):
        raise ValueError("Invalid intensity decomposition")
    self_exc = float(row[dim])
    cross_exc = float(row.sum() - self_exc)
    endo = self_exc + cross_exc
    total = mu_d + endo
    share = endo / total
    self_share = self_exc / endo if endo else 0.0
    cross = {name: float(row[j]) for j, name in enumerate(dim_names) if j != dim}
    sources = [(name, float(row[j]) / endo) for j, name in enumerate(dim_names) if row[j] > 0]
    sources.sort(key=lambda item: item[1], reverse=True)

    endogenous = (
        AnomalyCause.ENDOGENOUS_SELF_CASCADE
        if len(dim_names) == 1 or self_share >= 0.55
        else AnomalyCause.ENDOGENOUS_CROSS_CASCADE
    )
    res, surge = residual_score >= 1, intensity_score >= 1
    if res and surge:
        if residual_score >= 1.5 * intensity_score and share < 0.65:
            cause = AnomalyCause.EXOGENOUS_SPIKE
        elif intensity_score >= 1.5 * residual_score and share >= 0.65:
            cause = endogenous
        else:
            cause = AnomalyCause.MIXED
    elif res:
        cause = (
            AnomalyCause.MIXED
            if share >= 0.70 and intensity_score >= 0.75
            else AnomalyCause.EXOGENOUS_SPIKE
        )
    elif share >= 0.50 and (surge or intensity_score > residual_score):
        cause = endogenous
    else:
        cause = AnomalyCause.EXOGENOUS_SPIKE

    summary = (
        f"{dim_names[dim]}: {cause.value}, {share:.1%} endogenous "
        f"(self {self_exc:.3g}, cross {cross_exc:.3g}), "
        f"residual {residual_score:.2f}, surge {intensity_score:.2f}"
    )
    return Attribution(
        cause,
        mu_d,
        self_exc,
        cross_exc,
        total,
        share,
        self_share,
        cross,
        tuple(sources),
        residual_score,
        intensity_score,
        summary,
    )

"""End-to-end streaming anomaly detection."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import StreamHawkesConfig, _params_dict
from .core import HawkesEngine, OnlineCalibrator, infer_decay_scales
from .detection import Alert, CUSUMUpdate, DualChannelCUSUM, StepResult, attribute_anomaly
from .stream import (
    DedupStats,
    DuplicateTimestampHandler,
    EnginePhase,
    StreamIngestionPipeline,
    WarmupStateMachine,
    WatermarkBuffer,
    WatermarkStats,
    load_json_checkpoint,
    save_json_checkpoint,
)
from .types import Event, FloatArray, HawkesParams, IntensitySnapshot


@dataclass(frozen=True, slots=True)
class StreamHawkesStats:
    phase: EnginePhase
    processed_events: int
    alert_count: int
    accepted_events: int
    frozen_events_skipped: int
    refit_count: int
    watermark: WatermarkStats
    dedup: DedupStats


class StreamHawkes:
    """Ingest observations in arrival order. Flush to release any buffered tail."""

    def __init__(self, config: StreamHawkesConfig | None = None) -> None:
        cfg = self.config = config or StreamHawkesConfig()
        self._pipeline = StreamIngestionPipeline(
            WatermarkBuffer(cfg.max_out_of_order_delay, cfg.late_policy, cfg.max_audit_late),
            DuplicateTimestampHandler(cfg.duplicate_policy, cfg.jitter_epsilon),
        )
        self._warmup = WarmupStateMachine(cfg.warmup_events, cfg.initial_params is not None)
        self._alert_count = 0
        self._cooldown = [0] * cfg.n_dims
        self._engine: HawkesEngine | None = None
        self._calibrator: OnlineCalibrator | None = None
        self._cusum: DualChannelCUSUM | None = None
        if cfg.initial_params is not None and cfg.warmup_events == 0:
            self._activate(cfg.initial_params)

    @property
    def phase(self) -> EnginePhase:
        return self._warmup.phase

    @property
    def params(self) -> HawkesParams | None:
        return self._engine.params if self._engine else None

    def _activate(self, params: HawkesParams, calibrator: OnlineCalibrator | None = None) -> None:
        cfg = self.config
        self._calibrator = calibrator or OnlineCalibrator(
            cfg.n_dims, params.beta, cfg.online_calibration
        )
        self._engine = HawkesEngine(params, backend=cfg.backend)
        self._cusum = DualChannelCUSUM(cfg.n_dims, params, cfg.cusum)

    def _finish_warmup(self, batch: list[Event]) -> IntensitySnapshot:
        cfg = self.config
        initial = cfg.initial_params
        if initial is not None:
            beta = initial.beta
        elif cfg.decay_scales is not None:
            beta = np.asarray(cfg.decay_scales, dtype=np.float64)
        else:
            beta = infer_decay_scales([e.timestamp for e in batch], cfg.n_kernels)
        cal = OnlineCalibrator(cfg.n_dims, beta, cfg.online_calibration)
        if batch[-1].timestamp > batch[0].timestamp:
            params = cal.fit_now(batch, init_params=initial).params
        elif initial is not None:
            params = initial
        else:
            # No exposure time to estimate a rate. Retain positive EM seeds on every edge.
            mass = min(0.3, cal.config.em_config.max_spectral_radius)
            alpha = np.broadcast_to(
                cal.beta * (mass / cal.beta.size), (cfg.n_dims, *cal.beta.shape)
            )
            params = HawkesParams(np.ones(cfg.n_dims), alpha, cal.beta)
        cal.window.extend(batch)
        cal.accepted_events = len(batch)
        self._activate(params, cal)
        assert self._engine is not None and self._cusum is not None
        snapshots = [self._engine.step(e) for e in batch]
        self._cusum.calibrate_from_null(snapshots, params)
        return snapshots[-1]

    def _emit(self, event: Event, scores: CUSUMUpdate) -> Alert | None:
        d = event.dim
        if self._cooldown[d]:
            self._cooldown[d] -= 1
            return None
        if not scores.triggered:
            return None
        assert self._engine is not None
        mu, after = self._engine.decompose_at()
        row = after[d].copy()
        # Only source d jumped at this step, even for simultaneous arrivals.
        row[d] = max(0.0, row[d] - event.weight * float(self._engine.params.alpha[d, d].sum()))
        attribution = attribute_anomaly(
            dim=d,
            dim_names=self.config.dim_names,
            mu_d=float(mu[d]),
            excitation_row_before=row,
            residual_score=scores.residual_score,
            intensity_score=scores.intensity_score,
        )
        self._alert_count += 1
        self._cooldown[d] = self.config.alert_cooldown_events
        return Alert(
            event.timestamp,
            d,
            self.config.dim_names[d],
            scores.combined_score,
            scores.residual_score,
            scores.intensity_score,
            scores.is_episode_start,
            attribution,
            event.event_id,
        )

    def _process_ordered_event(self, event: Event) -> StepResult:
        name = self.config.dim_names[self.config.dim_index(event.dim)]
        if self.phase in (EnginePhase.COLD, EnginePhase.WARMING_UP):
            batch = self._warmup.record_event(event)
            boundary = self._finish_warmup(batch) if batch is not None else None
            return StepResult(event, name, self.phase, boundary, 0.0, 0.0, 0.0, None)

        assert self._engine is not None and self._cusum is not None and self._calibrator is not None
        snapshot = self._engine.step(event)
        scores = self._cusum.update(snapshot, self._engine.params)
        self._warmup.set_alert_active(scores.any_alert_active)
        alert = self._emit(event, scores)
        if self.config.enable_online_refit:
            fit = self._calibrator.observe(
                event, current_params=self._engine.params, is_alert_active=scores.any_alert_active
            )
            if fit is not None:
                self._engine.update_params(fit.params)
        return StepResult(
            event,
            name,
            self.phase,
            snapshot,
            scores.residual_score,
            scores.intensity_score,
            scores.combined_score,
            alert,
        )

    def update_detailed(self, event: Event) -> list[StepResult]:
        # Reject invalid dimensions before mutating the watermark, even for late events.
        self.config.dim_index(event.dim)
        return [self._process_ordered_event(e) for e in self._pipeline.ingest(event)]

    def update(self, event: Event) -> list[Alert]:
        return [s.alert for s in self.update_detailed(event) if s.alert is not None]

    def observe_detailed(
        self, timestamp: float, dim: int | str = 0, weight: float = 1.0, event_id: str | None = None
    ) -> list[StepResult]:
        return self.update_detailed(Event(timestamp, self.config.dim_index(dim), weight, event_id))

    def observe(
        self, timestamp: float, dim: int | str = 0, weight: float = 1.0, event_id: str | None = None
    ) -> list[Alert]:
        return self.update(Event(timestamp, self.config.dim_index(dim), weight, event_id))

    def flush_detailed(self) -> list[StepResult]:
        return [self._process_ordered_event(e) for e in self._pipeline.flush()]

    def flush(self) -> list[Alert]:
        return [s.alert for s in self.flush_detailed() if s.alert is not None]

    def _replay(
        self, events: Iterable[Event], *, decompose: bool
    ) -> Iterator[tuple[StepResult, FloatArray | None, FloatArray | None]]:
        """Stream a complete CLI input, including both buffered tails."""
        pipeline = self._pipeline

        def ordered() -> Iterator[Event]:
            for event in pipeline.watermark._replay(events):
                yield from pipeline.dedup.process_one(event)
            yield from pipeline.dedup.flush()

        for event in ordered():
            # The step can refit alpha and mu. Save the model used for scoring.
            params = self.params
            step = self._process_ordered_event(event)
            if not decompose or step.snapshot is None or step.alert is not None:
                yield step, None, None
                continue
            # At the warmup boundary the first model has just become available.
            params = params or self.params
            assert params is not None and self._engine is not None
            d = event.dim
            row = np.einsum("jm,jm->j", params.alpha[d], self._engine.r_state)
            row[d] = max(0.0, row[d] - event.weight * params.alpha[d, d].sum())
            yield step, params.mu, row

    def stats(self) -> StreamHawkesStats:
        cal = self._calibrator
        dedup = self._pipeline.dedup.stats()
        return StreamHawkesStats(
            self.phase,
            dedup.output_count,
            self._alert_count,
            cal.accepted_events if cal else 0,
            cal.frozen_events_skipped if cal else 0,
            cal.refit_count if cal else 0,
            self._pipeline.watermark.stats(),
            dedup,
        )

    def snapshot_state(self) -> dict[str, Any]:
        engine = self._engine.snapshot_state() if self._engine else None
        if engine is not None:
            engine = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in engine.items()}
        return {
            "config": self.config.to_dict(),
            "pipeline": self._pipeline.snapshot_state(),
            "warmup": self._warmup.snapshot_state(),
            "params": _params_dict(self._engine.params) if self._engine else None,
            "engine": engine,
            "calibrator": self._calibrator.snapshot_state() if self._calibrator else None,
            "cusum": self._cusum.snapshot_state() if self._cusum else None,
            "alert_count": self._alert_count,
            "cooldown": self._cooldown.copy(),
        }

    @classmethod
    def _from_state(cls, state: dict[str, Any]) -> StreamHawkes:
        cfg = StreamHawkesConfig.from_dict(state["config"])
        restored = cls(cfg)
        pipeline = restored._pipeline
        pipeline.restore_state(state["pipeline"])
        wm, dedup = pipeline.watermark, pipeline.dedup
        warm = restored._warmup
        warm.restore_state(state["warmup"])
        count = dedup.output_count
        if (
            wm.late_policy != cfg.late_policy
            or wm.max_out_of_order_delay != cfg.max_out_of_order_delay
            or wm.max_audit_late != cfg.max_audit_late
            or wm.emitted_count != dedup.input_count
            or wm.last_emitted_time != dedup.last_input_time
            or dedup.policy != cfg.duplicate_policy
            or dedup.jitter_epsilon != cfg.jitter_epsilon
            or warm.warmup_events != cfg.warmup_events
        ):
            raise ValueError("Inconsistent checkpoint ingestion settings")
        for _, item in state["pipeline"]["watermark"]["heap"]:
            cfg.dim_index(item["dim"])
        for item in state["pipeline"]["dedup"]["pending"]:
            cfg.dim_index(item["dim"])
        for event in wm.late_audit_events():
            cfg.dim_index(event.dim)
        cooldown, alerts = state["cooldown"], state["alert_count"]
        if (
            type(alerts) is not int
            or not 0 <= alerts <= max(0, count - cfg.warmup_events)
            or not isinstance(cooldown, list)
            or len(cooldown) != cfg.n_dims
            or any(type(x) is not int or not 0 <= x <= cfg.alert_cooldown_events for x in cooldown)
            or (not alerts and any(cooldown))
        ):
            raise ValueError("Invalid alert counters")
        restored._alert_count = alerts
        restored._cooldown = cooldown.copy()
        if count < cfg.warmup_events:
            batch = warm.warmup_buffer
            if (
                warm.phase != (EnginePhase.WARMING_UP if count else EnginePhase.COLD)
                or len(batch) != count
                or any(e.dim >= cfg.n_dims for e in batch)
                or any(batch[i].timestamp < batch[i - 1].timestamp for i in range(1, len(batch)))
                or (batch and batch[-1].timestamp != dedup.last_output_time)
                or any(state[k] is not None for k in ("params", "engine", "calibrator", "cusum"))
            ):
                raise ValueError("Inconsistent warmup state")
            return restored

        params = HawkesParams.from_arrays(**state["params"])
        if (
            params.n_dims != cfg.n_dims
            or (
                cfg.initial_params is not None
                and not np.array_equal(params.beta, cfg.initial_params.beta)
            )
            or (
                cfg.decay_scales is not None
                and (
                    params.n_kernels != len(cfg.decay_scales)
                    or not np.all(params.beta == cfg.decay_scales)
                )
            )
            or (
                cfg.initial_params is None
                and cfg.decay_scales is None
                and params.n_kernels != cfg.n_kernels
            )
        ):
            raise ValueError("Incompatible checkpoint model")
        restored._activate(params)
        engine, cal, cusum = restored._engine, restored._calibrator, restored._cusum
        assert engine is not None and cal is not None and cusum is not None
        engine.restore_state(state["engine"])
        cal.restore_state(state["calibrator"])
        cusum.restore_state(state["cusum"])
        expected_phase = (
            EnginePhase.FROZEN_ADAPTATION if cusum.alert_active.any() else EnginePhase.ACTIVE
        )
        if (
            warm.phase != expected_phase
            or engine.event_count != count
            or engine.last_time != dedup.last_output_time
            or cal.config != cfg.online_calibration
            or cal.accepted_events < cfg.warmup_events
            or (
                cal.window
                and (engine.last_time is None or cal.window[-1].timestamp > engine.last_time)
            )
            or cal.accepted_events + cal.frozen_events_skipped
            != (count if cfg.enable_online_refit else cfg.warmup_events)
        ):
            raise ValueError("Inconsistent detector clocks or phase")
        return restored

    def restore_state(self, state: dict[str, Any]) -> None:
        """Replace the full detector only after successful component and consistency checks."""
        restored = self._from_state(state)
        self.__dict__.update(vars(restored))

    def save_checkpoint(self, path: str | Path) -> None:
        save_json_checkpoint(path, self.snapshot_state())

    @classmethod
    def load_checkpoint(cls, path: str | Path) -> StreamHawkes:
        return cls._from_state(load_json_checkpoint(path))

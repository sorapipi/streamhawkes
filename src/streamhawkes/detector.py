"""End-to-end streaming anomaly detection."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from copy import copy
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .backends.numpy_backend import NumpyBackend, batch_factors
from .config import StreamHawkesConfig, _params_dict
from .core import HawkesEngine, OnlineCalibrator, infer_decay_scales
from .detection import Alert, CUSUMUpdate, DualChannelCUSUM, StepResult, attribute_anomaly
from .detection.attribution import BatchResult
from .stream import (
    DedupStats,
    DuplicateTimestampHandler,
    DuplicateTimestampPolicy,
    EnginePhase,
    StreamIngestionPipeline,
    WarmupStateMachine,
    WatermarkBuffer,
    WatermarkStats,
    load_json_checkpoint,
    save_json_checkpoint,
)
from .types import Event, FloatArray, HawkesParams, IntensitySnapshot

_CHUNK_SIZE = 4096
_OVERFLOW_JUMP = math.ulp(float(np.finfo(np.float64).max)) / 2


def _column(values: Any, name: str, size: int | None = None) -> NDArray[Any]:
    if hasattr(values, "to_numpy"):
        try:
            values = values.to_numpy()
        except (TypeError, ValueError):
            # Some Arrow columns require permission to copy variable-width values.
            values = values.to_numpy(zero_copy_only=False)
    if isinstance(values, np.ma.MaskedArray) and np.any(values.mask):
        raise ValueError(f"{name} must not contain masked values")
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a column")
    # Preserve mixed names/indices and booleans before NumPy can promote the sequence.
    if isinstance(values, Sequence) and not hasattr(values, "__array__"):
        array: NDArray[Any] = np.asarray(values, dtype=object)
    else:
        array = np.asarray(values)
    if array.ndim != 1 or (size is not None and len(array) != size):
        raise ValueError(f"{name} must be one-dimensional and aligned with timestamps")
    return array


def _numeric(values: Any, name: str, size: int | None = None) -> FloatArray:
    array = _column(values, name, size)
    if array.dtype.kind == "O":
        if any(
            isinstance(x, (bool, np.bool_))
            or not isinstance(x, (int, float, np.integer, np.floating))
            for x in array
        ):
            raise ValueError(f"{name} must contain real numbers")
    elif array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers")
    try:
        with np.errstate(over="ignore"):
            result: FloatArray = np.asarray(array, dtype=np.float64)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds float64 range") from exc
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


@dataclass(slots=True)
class _Columns:
    times: FloatArray
    dims: NDArray[np.intp]
    weights: FloatArray
    ids: NDArray[np.object_] | None
    raw_times: FloatArray | None = None  # Only direct chunks have uncommitted clocks.

    @classmethod
    def validate(
        cls, cfg: StreamHawkesConfig, timestamps: Any, dims: Any, weights: Any, event_ids: Any
    ) -> _Columns:
        times = _numeric(timestamps, "timestamps")
        n = len(times)
        indices: NDArray[np.intp]
        if dims is None:
            if n and cfg.n_dims != 1:
                raise ValueError("dims is required for multivariate batches")
            indices = np.zeros(n, dtype=np.intp)
        else:
            raw = _column(dims, "dims", n)
            if raw.dtype.kind in "iu":
                if np.any(raw < 0) or np.any(raw >= cfg.n_dims):
                    raise ValueError("Dimension out of range")
                indices = np.asarray(raw, dtype=np.intp)
            elif raw.dtype.kind in "UOT" or not n:
                indices = np.fromiter((cfg.dim_index(d) for d in raw), dtype=np.intp, count=n)
            else:
                raise ValueError("dims must contain names or integer indices")
        marks: FloatArray = (
            np.ones(n, dtype=np.float64) if weights is None else _numeric(weights, "weights", n)
        )
        if np.any(marks <= 0):
            raise ValueError("weights must be positive")
        ids: NDArray[np.object_] | None = None
        if event_ids is not None:
            ids = np.asarray(_column(event_ids, "event_ids", n), dtype=object)
            if any(x is not None and not isinstance(x, str) for x in ids):
                raise ValueError("event_ids must contain strings or None")
        return cls(times, indices, marks, ids)

    def event(self, i: int) -> Event:
        return Event(
            float(self.times[i]),
            int(self.dims[i]),
            float(self.weights[i]),
            None if self.ids is None else self.ids[i],
        )


class _Scores:
    def __init__(self, n: int) -> None:
        self.residual: FloatArray = np.zeros(n, dtype=np.float64)
        self.intensity: FloatArray = np.zeros(n, dtype=np.float64)
        self.before: FloatArray = np.full(n, np.nan, dtype=np.float64)
        self.emitted: NDArray[np.bool_] = np.zeros(n, dtype=bool)


class _BatchWindow:
    """Defer constructing accepted Events until a fit or a chunk boundary needs them."""

    def __init__(self, cal: OnlineCalibrator, chunk: _Columns) -> None:
        self.cal = cal
        self.chunk = chunk
        self.pending: deque[int] = deque(maxlen=cal.config.window_events)

    def commit(self) -> None:
        self.cal.window.extend(self.chunk.event(i) for i in self.pending)
        self.pending.clear()

    def accept(
        self, i: int, params: HawkesParams, detector: DualChannelCUSUM
    ) -> HawkesParams | None:
        cal, pending = self.cal, self.pending
        cfg = cal.config
        size = len(cal.window) + len(pending) + 1
        if cal.events_since_refit + 1 >= cfg.refit_interval and size >= cfg.min_events_to_fit:
            # A tied window cannot be fitted, even if the interval has elapsed.
            if cal.window and len(pending) + 1 < cfg.window_events:
                oldest = cal.window[max(0, size - cfg.window_events)].timestamp
            else:
                first = max(0, len(pending) + 1 - cfg.window_events)
                oldest = float(self.chunk.times[pending[first]])
            if self.chunk.times[i] > oldest:
                # Publish the candidate window and counters only after a successful fit.
                self.commit()
                candidate = copy(cal)
                candidate.window = cal.window.copy()
                candidate.window.append(self.chunk.event(i))
                candidate.accepted_events += 1
                fitted = candidate.fit_now(init_params=params).params
                detector._log_mean(fitted)
                self.cal = candidate
                return fitted
        pending.append(i)
        cal.accepted_events += 1
        cal.events_since_refit += 1
        return None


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
        alert = self._make_alert(
            event.timestamp,
            d,
            event.weight,
            event.event_id,
            scores.residual_score,
            scores.intensity_score,
            scores.is_episode_start,
        )
        self._alert_count += 1
        self._cooldown[d] = self.config.alert_cooldown_events
        return alert

    def _make_alert(
        self,
        timestamp: float,
        d: int,
        weight: float,
        event_id: str | None,
        residual: float,
        surge: float,
        episode_start: bool,
    ) -> Alert:
        assert self._engine is not None
        mu, after = self._engine.decompose_at()
        row = after[d].copy()
        # Only source d jumped at this step, even for simultaneous arrivals.
        row[d] = max(0.0, row[d] - weight * float(self._engine.params.alpha[d, d].sum()))
        attribution = attribute_anomaly(
            dim=d,
            dim_names=self.config.dim_names,
            mu_d=float(mu[d]),
            excitation_row_before=row,
            residual_score=residual,
            intensity_score=surge,
        )
        return Alert(
            timestamp,
            d,
            self.config.dim_names[d],
            max(residual, surge),
            residual,
            surge,
            episode_start,
            attribution,
            event_id,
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

    def observe_batch(
        self, timestamps: Any, dims: Any = None, weights: Any = None, event_ids: Any = None
    ) -> list[Alert]:
        """Ingest aligned columns in arrival order and return alerts without flushing.

        Supply dimension names or indices for multivariate input. Weights default
        to one and IDs to None. Column validation is atomic. If numerical overflow
        occurs later, state retains the completed prefix and the call raises
        without returning partial alerts. Buffered releases commit as a group.
        """
        data = _Columns.validate(self.config, timestamps, dims, weights, event_ids)
        alerts: list[Alert] = []
        self._ingest_columns(data, alerts)
        return alerts

    def observe_batch_detailed(
        self, timestamps: Any, dims: Any = None, weights: Any = None, event_ids: Any = None
    ) -> BatchResult:
        """Report released events, including prior buffered rows and any warmup rows.

        Scores are zero during warmup. Pre-event intensity is NaN until the first fit.
        Column validation is atomic. On subsequent numerical overflow, state
        retains the completed prefix and no partial results or alerts are returned.
        Buffered releases commit as a group.
        """
        data = _Columns.validate(self.config, timestamps, dims, weights, event_ids)
        alerts: list[Alert] = []
        chunks: list[_Columns] = []
        scores: list[_Scores] = []
        self._ingest_columns(data, alerts, (chunks, scores))
        if not chunks:
            chunks.append(_Columns(data.times[:0], data.dims[:0], data.weights[:0], None))
            scores.append(_Scores(0))
        residual: FloatArray = np.concatenate([s.residual for s in scores])
        intensity: FloatArray = np.concatenate([s.intensity for s in scores])
        return BatchResult(
            np.concatenate([c.times for c in chunks]),
            np.concatenate([c.dims for c in chunks]),
            np.concatenate([c.weights for c in chunks]),
            residual,
            intensity,
            np.maximum(residual, intensity),
            np.concatenate([s.before for s in scores]),
            np.concatenate([s.emitted for s in scores]),
            tuple(alerts),
            len(data.times),
            len(residual),
        )

    def _ingest_columns(
        self,
        data: _Columns,
        alerts: list[Alert],
        outputs: tuple[list[_Columns], list[_Scores]] | None = None,
    ) -> None:
        def process(chunk: _Columns) -> None:
            out = _Scores(len(chunk.times)) if outputs is not None else None
            self._process_chunk(chunk, alerts, out)
            if outputs is not None and out is not None:
                outputs[0].append(chunk)
                outputs[1].append(out)

        wm, dedup = self._pipeline.watermark, self._pipeline.dedup
        direct = (
            self.config.backend == "numpy"
            and wm.max_out_of_order_delay == 0
            and dedup.policy != DuplicateTimestampPolicy.MERGE_COUNT
        )
        for start in range(0, len(data.times), _CHUNK_SIZE):
            stop = min(start + _CHUNK_SIZE, len(data.times))
            times = data.times[start:stop]
            if (
                direct
                and (wm.max_seen_time is None or times[0] >= wm.max_seen_time)
                and not np.any(times[1:] < times[:-1])
            ):
                ordered = self._prepare_times(times)
                process(
                    _Columns(
                        ordered,
                        data.dims[start:stop],
                        data.weights[start:stop],
                        None if data.ids is None else data.ids[start:stop],
                        times,
                    )
                )
                if len(ordered) < len(times):
                    raise ValueError("timestamp must be finite")
                continue

            # One arrival can release many buffered events. Commit each input
            # chunk as a group so a failed release cannot strand the pipeline.
            checkpoint = self.snapshot_state()
            try:
                released = (
                    e for i in range(start, stop) for e in self._pipeline.ingest(data.event(i))
                )
                while events := list(islice(released, _CHUNK_SIZE)):
                    process(
                        _Columns(
                            np.array([e.timestamp for e in events], dtype=np.float64),
                            np.array([e.dim for e in events], dtype=np.intp),
                            np.array([e.weight for e in events], dtype=np.float64),
                            np.array([e.event_id for e in events], dtype=object),
                        )
                    )
            except Exception:
                self.restore_state(checkpoint)
                raise

    def _prepare_times(self, times: FloatArray) -> FloatArray:
        """Compute the representable jittered prefix without advancing either clock."""
        dedup = self._pipeline.dedup
        previous = dedup.last_output_time
        if dedup.policy == DuplicateTimestampPolicy.MICRO_JITTER and (
            (previous is not None and times[0] <= previous) or np.any(times[1:] == times[:-1])
        ):
            times = times.copy()
            for i, t in enumerate(times.tolist()):
                if previous is not None and t <= previous:
                    t = max(previous + dedup.jitter_epsilon, math.nextafter(previous, math.inf))
                    if not math.isfinite(t):
                        return times[:i]
                    times[i] = t
                previous = t
        return times

    def _commit_clocks(self, chunk: _Columns, start: int, stop: int) -> None:
        if chunk.raw_times is None or stop == start:
            return
        wm, dedup = self._pipeline.watermark, self._pipeline.dedup
        raw = chunk.raw_times[start:stop]
        n = stop - start
        last = float(raw[-1])
        wm.ingested_count += n
        wm.emitted_count += n
        wm.max_seen_time = wm.last_emitted_time = wm.watermark = last
        dedup.input_count += n
        dedup.output_count += n
        dedup.duplicate_timestamp_count += int(np.count_nonzero(raw[1:] == raw[:-1]))
        dedup.duplicate_timestamp_count += int(float(raw[0]) == dedup.last_input_time)
        if chunk.times is not chunk.raw_times:
            dedup.jittered_count += int(np.count_nonzero(raw != chunk.times[start:stop]))
        dedup.last_input_time = last
        dedup.last_output_time = float(chunk.times[stop - 1])

    def _process_chunk(self, chunk: _Columns, alerts: list[Alert], out: _Scores | None) -> None:
        for i in range(len(chunk.times)):
            if (
                self._engine is not None
                and self.config.backend == "numpy"
                and type(self._engine.backend) is NumpyBackend
            ):
                try:
                    with np.errstate(over="raise", invalid="raise", under="ignore"):
                        self._active_chunk(chunk, i, alerts, out)
                except FloatingPointError as exc:
                    raise ValueError("Non-finite batch state") from exc
                return
            warm = self._warmup
            boundary = self._engine is None and len(warm.warmup_buffer) + 1 == warm.warmup_events
            if boundary:
                previous = warm.warmup_buffer.copy()
                phase = warm.phase
            try:
                step = self._process_ordered_event(chunk.event(i))
            except Exception:
                if boundary:
                    warm.phase, warm.warmup_buffer = phase, previous
                    self._engine = self._calibrator = self._cusum = None
                raise
            self._commit_clocks(chunk, i, i + 1)
            if step.alert is not None:
                alerts.append(step.alert)
            if out is not None:
                out.residual[i] = step.residual_score
                out.intensity[i] = step.intensity_score
                out.emitted[i] = step.alert is not None
                if step.snapshot is not None:
                    out.before[i] = step.snapshot.intensity_before[step.event.dim]

    def _active_chunk(
        self, chunk: _Columns, start: int, alerts: list[Alert], out: _Scores | None
    ) -> None:
        """Advance NumPy state in source-major order, scoring only the firing target."""
        engine, detector, cal = self._engine, self._cusum, self._calibrator
        assert engine is not None and detector is not None and cal is not None
        p = engine.params
        dims, kernels = p.n_dims, p.n_kernels
        width = dims * kernels
        vector = dims > 1 and dims * width > 256
        times = chunk.times[start:]
        try:
            dt, decays, factors = batch_factors(p.beta, times, engine.last_time)
        except ValueError:
            # batch_factors validates all gaps together. Locate the first bad
            # subtraction only on failure, so the preceding rows still commit.
            previous = engine.last_time
            for valid, timestamp in enumerate(times.tolist()):
                if previous is not None and not 0 <= timestamp - previous < math.inf:
                    if valid == 0:
                        raise
                    dt, decays, factors = batch_factors(p.beta, times[:valid], engine.last_time)
                    break
                previous = timestamp
            else:
                raise
        gaps: list[float] = dt.tolist()
        indices: list[int] = chunk.dims.tolist()
        marks: list[float] = chunk.weights.tolist()
        alpha_2d = p.alpha.reshape(dims, width)
        # Keep the last completed row intact until attribution and any refit
        # succeed. Reuse the two sets of buffers across all rows.
        if vector:
            decays_2d = decays.reshape(len(gaps), width)
            factors_2d = factors.reshape(len(gaps), width)
            tails_np = engine.r_state.ravel().copy()
            cum_np = engine.cum_compensator_since_dim_event.copy()
            tot_np = engine.total_compensator.copy()
            next_np = np.empty_like(tails_np)
        else:
            decay: list[float] = decays.ravel().tolist()
            factor: list[float] = factors.ravel().tolist()
            alpha: list[list[float]] = alpha_2d.tolist()
            shared_row = dims > 1 and all(row == alpha[0] for row in alpha[1:])
            tails: list[float] = engine.r_state.ravel().tolist()
            cumulative: list[float] = engine.cum_compensator_since_dim_event.tolist()
            total: list[float] = engine.total_compensator.tolist()
            next_tails, next_cum, next_tot = tails.copy(), cumulative.copy(), total.copy()
            mass = [0.0] * width
            bank = range(width)
            targets = range(dims)
            jumps = [range(d * kernels, (d + 1) * kernels) for d in targets]

        reference: list[bool] = engine.has_dim_reference.tolist()
        log_sum = engine.sum_log_intensity
        mu: list[float] = p.mu.tolist()
        log_mean: list[float] = detector._log_mean(p).tolist()
        res: list[float] = detector.res_cusum.tolist()
        surge: list[float] = detector.int_cusum.tolist()
        hr: list[float] = detector.res_threshold.tolist()
        hi: list[float] = detector.int_threshold.tolist()
        drift: list[float] = detector.int_drift.tolist()
        active: list[bool] = detector.alert_active.tolist()
        active_count = sum(active)
        cooldown = self._cooldown
        cfg = detector.config
        k, cap = cfg.residual_rate_multiplier, cfg.cusum_cap_factor
        log_k = math.log(k)
        res_limit = [cap * threshold for threshold in hr]
        surge_limit = [cap * threshold for threshold in hi]
        window = _BatchWindow(cal, chunk) if self.config.enable_online_refit else None

        completed = 0
        try:
            for offset, gap in enumerate(gaps):
                i = start + offset
                d, w = indices[i], marks[i]
                base = offset * width
                excitation = 0.0
                if vector:
                    mass_np = tails_np * factors_2d[offset]
                    np.multiply(tails_np, decays_2d[offset], out=next_np)
                    excitation = float(alpha_2d[d] @ next_np)
                    inc_np = p.mu * gap + alpha_2d @ mass_np
                    next_tot_np = tot_np + inc_np
                    next_cum_np = cum_np + inc_np
                    tau = float(next_cum_np[d])
                    next_cum_np[d] = 0.0
                    next_np[d * kernels : (d + 1) * kernels] += w
                elif dims == 1:
                    integrated = 0.0
                    row = alpha[0]
                    for j in bank:
                        old = tails[j]
                        integrated += row[j] * (old * factor[base + j])
                        before = old * decay[base + j]
                        excitation += row[j] * before
                        next_tails[j] = before + w
                    increment = mu[0] * gap + integrated
                    next_tot[0] = total[0] + increment
                    tau = cumulative[0] + increment
                    next_cum[0] = 0.0
                else:
                    row = alpha[d]
                    integrated = 0.0
                    if shared_row:
                        # Identical target rows share a single integral, even
                        # when their baselines and residual clocks differ.
                        for j in bank:
                            old = tails[j]
                            integrated += row[j] * (old * factor[base + j])
                            before = old * decay[base + j]
                            excitation += row[j] * before
                            next_tails[j] = before
                    else:
                        for j in bank:
                            mass[j] = tails[j] * factor[base + j]
                            next_tails[j] = tails[j] * decay[base + j]
                            excitation += row[j] * next_tails[j]
                    for target in targets:
                        if not shared_row:
                            integrated = 0.0
                            row = alpha[target]
                            for j in bank:
                                integrated += row[j] * mass[j]
                        increment = mu[target] * gap + integrated
                        next_tot[target] = total[target] + increment
                        if not math.isfinite(next_tot[target]):
                            raise ValueError("Non-finite batch compensator")
                        next_cum[target] = cumulative[target] + increment
                    tau = next_cum[d]
                    next_cum[d] = 0.0
                    for j in jumps[d]:
                        next_tails[j] += w

                intensity = mu[d] + excitation
                log_intensity = math.log(intensity)
                next_log = log_sum + w * log_intensity
                next_res = res[d]
                if reference[d]:
                    llr = w * log_k - (k - 1) * tau
                    next_res += llr
                    if not next_res > 0:
                        next_res = 0.0
                    elif next_res > res_limit[d]:
                        next_res = res_limit[d]
                delta = log_intensity - log_mean[d] - drift[d]
                if delta > 0:
                    delta *= w
                next_surge = surge[d] + delta
                if not next_surge > 0:
                    next_surge = 0.0
                elif next_surge > surge_limit[d]:
                    next_surge = surge_limit[d]
                residual_score, intensity_score = next_res / hr[d], next_surge / hi[d]
                score = residual_score if residual_score > intensity_score else intensity_score
                triggered = score >= 1.0
                was_active = active[d]
                now_active = triggered or (was_active and score >= cfg.hysteresis_release_ratio)
                if out is not None:
                    out.residual[i] = residual_score
                    out.intensity[i] = intensity_score
                    out.before[i] = intensity

                alert = None
                if triggered and not cooldown[d]:
                    engine.r_state.flat[:] = next_np if vector else next_tails
                    alert = self._make_alert(
                        float(chunk.times[i]),
                        d,
                        w,
                        None if chunk.ids is None else chunk.ids[i],
                        residual_score,
                        intensity_score,
                        not was_active,
                    )

                if not math.isfinite(next_log) or (dims == 1 and not math.isfinite(next_tot[0])):
                    raise ValueError("Non-finite batch state")
                # Only a jump of at least half a float64 spacing at the upper
                # limit can overflow a finite, non-increasing tail.
                if not vector and w >= _OVERFLOW_JUMP and not math.isfinite(max(next_tails)):
                    raise ValueError("Non-finite batch tails")

                if window is not None:
                    active_count += now_active - was_active
                    if active_count:
                        window.cal.frozen_events_skipped += 1
                    else:
                        fitted = window.accept(i, p, detector)
                        if fitted is not None:
                            engine.update_params(fitted)
                            p = fitted
                            mu = p.mu.tolist()
                            alpha_2d = p.alpha.reshape(dims, width)
                            if not vector:
                                alpha = alpha_2d.tolist()
                                shared_row = dims > 1 and all(r == alpha[0] for r in alpha[1:])
                            log_mean = detector._log_mean(p).tolist()

                if vector:
                    tails_np, next_np = next_np, tails_np
                    cum_np, tot_np = next_cum_np, next_tot_np
                else:
                    tails, next_tails = next_tails, tails
                    cumulative, next_cum = next_cum, cumulative
                    total, next_tot = next_tot, total
                if cooldown[d]:
                    cooldown[d] -= 1
                elif alert is not None:
                    alerts.append(alert)
                    self._alert_count += 1
                    cooldown[d] = self.config.alert_cooldown_events
                    if out is not None:
                        out.emitted[i] = True
                log_sum = next_log
                reference[d] = True
                res[d], surge[d], active[d] = next_res, next_surge, now_active
                completed += 1
        finally:
            if window is not None:
                window.commit()
                self._calibrator = window.cal
            engine.r_state.flat[:] = tails_np if vector else tails
            engine.cum_compensator_since_dim_event[:] = cum_np if vector else cumulative
            engine.total_compensator[:] = tot_np if vector else total
            engine.has_dim_reference[:] = reference
            engine.sum_log_intensity = log_sum
            if completed:
                engine.last_time = float(chunk.times[start + completed - 1])
                engine.event_count += completed
            detector.res_cusum[:] = res
            detector.int_cusum[:] = surge
            detector.alert_active[:] = active
            self._warmup.set_alert_active(any(active))
            self._commit_clocks(chunk, start, start + completed)
        if len(gaps) < len(times):
            raise ValueError("dt must be finite and non-negative")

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

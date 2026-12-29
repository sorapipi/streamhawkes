"""Dirty input policies, phase changes, and restart equivalence."""

import json
import os
from dataclasses import asdict

import numpy as np
import pytest

from streamhawkes import (
    DuplicateTimestampHandler,
    DuplicateTimestampPolicy,
    EnginePhase,
    Event,
    HawkesEngine,
    HawkesParams,
    LateEventPolicy,
    OnlineCalibrationConfig,
    OnlineCalibrator,
    StreamIngestionPipeline,
    WarmupStateMachine,
    WatermarkBuffer,
    deserialize_checkpoint,
    load_json_checkpoint,
    save_json_checkpoint,
    serialize_checkpoint,
)


def test_bounded_delay_recovery():
    rng = np.random.default_rng(941)
    for delay in (0.0, 0.2, 3.0, 50.0):
        for _ in range(10):
            times = np.cumsum(rng.uniform(0.001, 1, 400))
            order = np.argsort(times + rng.uniform(0, delay, times.size))
            source = [Event(t, i % 2, event_id=str(i)) for i, t in enumerate(times)]
            buffer = WatermarkBuffer(delay)
            output = [e for i in order for e in buffer.push(source[i])] + buffer.flush()
            assert output == source
            stats = buffer.stats()
            assert stats.ingested_count == stats.emitted_count == len(source)
            assert stats.buffered_count == stats.late_count == 0
            assert stats.max_observed_lateness <= delay


@pytest.mark.parametrize("policy", list(LateEventPolicy))
def test_late_events_and_fifo(policy):
    buffer = WatermarkBuffer(2, policy, max_audit_late=1)
    a, b = Event(10, 1, event_id="a"), Event(10, 0, event_id="b")
    assert buffer.push(a) == []
    assert buffer.push(b) == []
    late = [Event(7, 1, 2, "early"), Event(6, 0, 3, "later")]
    output = buffer.push(late[0]) + buffer.push(late[1])
    if policy == LateEventPolicy.CLAMP_TO_WATERMARK:
        assert output == [Event(8, 1, 2, "early"), Event(8, 0, 3, "later")]
        assert buffer.stats().clamped_late_count == 2
    else:
        assert output == []
        assert buffer.stats().dropped_late_count == 2
    assert buffer.push(Event(8)) == [Event(8)]
    assert buffer.stats().late_count == 2
    assert buffer.stats().reordered_count == 3
    assert buffer.stats().max_observed_lateness == 4
    restored = WatermarkBuffer()
    restored.restore_state(json.loads(json.dumps(buffer.snapshot_state())))
    assert restored.late_audit_events() == (
        late[-1:] if policy == LateEventPolicy.AUDIT_ONLY else []
    )
    c = Event(10, 0, event_id="c")
    assert restored.push(c) == []
    assert restored.flush() == [a, b, c]
    # After a flush the last output, 10, takes precedence over the watermark, 8.
    assert restored.push(Event(9)) == []
    assert restored.flush() == ([Event(10)] if policy == LateEventPolicy.CLAMP_TO_WATERMARK else [])
    assert restored.stats().late_count == 3
    assert restored.flush() == []


def test_duplicate_policies():
    ties = [
        Event(5, 1, 1, "a"),
        Event(5, 0, 2, "b"),
        Event(5, 0, 1, "c"),
        Event(5, 1, 0.5),
        Event(5, 0, 3),
    ]
    keep = DuplicateTimestampHandler()
    assert keep.process(ties) == ties
    assert keep.stats().duplicate_timestamp_count == 4
    jitter = DuplicateTimestampHandler(DuplicateTimestampPolicy.MICRO_JITTER)
    output = jitter.process(ties + [Event(5 + 1e-7)])
    assert np.all(np.diff([e.timestamp for e in output]) > 0)
    assert jitter.stats().jittered_count == 5 and jitter.stats().duplicate_timestamp_count == 4
    assert [e.event_id for e in output[:5]] == [e.event_id for e in ties]
    large = jitter.process([Event(1e14), Event(1e14)])
    assert large[1].timestamp > large[0].timestamp
    merge = DuplicateTimestampHandler("merge_count")
    assert merge.process(ties) == []
    assert merge.process_one(Event(6)) == [Event(5, 0, 6, "b"), Event(5, 1, 1.5, "a")]
    assert merge.flush() == [Event(6)]
    assert merge.flush() == []
    assert merge.stats().merged_count == 3 and merge.stats().output_count == 3
    for handler in (keep, jitter, merge):
        with pytest.raises(ValueError):
            handler.process_one(Event(4))


def test_invalid_settings():
    for value in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            WatermarkBuffer(value)
        with pytest.raises(ValueError):
            DuplicateTimestampHandler(jitter_epsilon=value)
    with pytest.raises(ValueError):
        DuplicateTimestampHandler(jitter_epsilon=0)
    with pytest.raises(ValueError):
        WatermarkBuffer(max_audit_late=-1)
    with pytest.raises(ValueError):
        WarmupStateMachine(-1)


def test_warmup_phase_transitions():
    machine = WarmupStateMachine(2)
    assert machine.phase == EnginePhase.COLD
    machine.set_alert_active(True)
    assert machine.record_event(Event(0)) is None
    machine.set_alert_active(True)
    assert machine.phase == EnginePhase.WARMING_UP
    assert machine.record_event(Event(1)) == [Event(0), Event(1)]
    assert machine.phase == EnginePhase.ACTIVE and not machine.warmup_buffer
    machine.set_alert_active(True)
    assert machine.phase == EnginePhase.FROZEN_ADAPTATION
    assert machine.record_event(Event(2)) is None
    machine.set_alert_active(False)
    assert machine.phase == EnginePhase.ACTIVE
    assert WarmupStateMachine(precalibrated=True).phase == EnginePhase.ACTIVE
    cold = WarmupStateMachine()
    assert cold.record_event(Event(1)) is None
    assert cold.phase == EnginePhase.ACTIVE and not cold.warmup_buffer
    assert WarmupStateMachine(1).record_event(Event(1)) == [Event(1)]


def run_chunk(components, arrivals, *, finish=False):
    pipeline, machine, online, engine = components
    emitted = [event for raw in arrivals for event in pipeline.ingest(raw)]
    if finish:
        emitted.extend(pipeline.flush())
    snapshots = []
    for event in emitted:
        snapshots.append(engine.step(event))
        batch = machine.record_event(event)
        if batch is not None:
            engine.update_params(online.fit_now(batch).params)
        elif machine.phase in (EnginePhase.ACTIVE, EnginePhase.FROZEN_ADAPTATION):
            machine.set_alert_active(12 <= event.timestamp < 16)
            result = online.observe(
                event,
                current_params=engine.params,
                is_alert_active=machine.phase == EnginePhase.FROZEN_ADAPTATION,
            )
            if result is not None:
                engine.update_params(result.params)
    return emitted, snapshots


def capture(components):
    pipeline, machine, online, engine = components
    # M1's engine snapshot is relative to the live model, which changes after refits.
    return {
        "pipeline": pipeline.snapshot_state(),
        "warmup": machine.snapshot_state(),
        "online": online.snapshot_state(),
        "params": asdict(engine.params),
        "engine": engine.snapshot_state(),
    }


def resume(state):
    params = HawkesParams.from_arrays(**state["params"])
    pipeline = StreamIngestionPipeline()
    machine = WarmupStateMachine()
    online = OnlineCalibrator(params.n_dims, params.beta)
    engine = HawkesEngine(params)
    pipeline.restore_state(state["pipeline"])
    machine.restore_state(state["warmup"])
    online.restore_state(state["online"])
    engine.restore_state(state["engine"])
    return pipeline, machine, online, engine


@pytest.mark.parametrize(
    ("cut", "phase"), [(18, EnginePhase.WARMING_UP), (180, EnginePhase.FROZEN_ADAPTATION)]
)
@pytest.mark.parametrize("policy", ["merge_count", "micro_jitter", "keep_zero_dt"])
def test_checkpoint_bit_exact(tmp_path, cut, phase, policy):
    rng = np.random.default_rng(772)
    source = [Event((i // 3) * 0.25, i % 2, 0.5 + i % 3, str(i)) for i in range(360)]
    arrivals = sorted(source, key=lambda e: e.timestamp + rng.uniform(0, 0.8))
    params = HawkesParams.from_arrays([1, 1], np.full((2, 2, 2), 0.1), [1, 4])
    pipeline = StreamIngestionPipeline(WatermarkBuffer(0.8), DuplicateTimestampHandler(policy))
    machine = WarmupStateMachine(16)
    online = OnlineCalibrator(
        2,
        params.beta,
        OnlineCalibrationConfig(window_events=32, min_events_to_fit=10, refit_interval=12),
    )
    engine = HawkesEngine(params)
    continuous = pipeline, machine, online, engine
    run_chunk(continuous, arrivals[:cut])
    assert machine.phase == phase
    assert pipeline.watermark.stats().buffered_count > 0
    if policy == "merge_count":
        assert pipeline.dedup.snapshot_state()["pending"]
    if phase == EnginePhase.FROZEN_ADAPTATION:
        assert online.refit_count > 1 and online.frozen_events_skipped > 0
    path = tmp_path / "ckpt.json"
    save_json_checkpoint(path, capture(continuous))
    resumed = resume(load_json_checkpoint(path))
    assert serialize_checkpoint(capture(resumed)) == path.read_text(encoding="utf-8")
    events, snapshots = run_chunk(continuous, arrivals[cut:], finish=True)
    replay, restored = run_chunk(resumed, arrivals[cut:], finish=True)
    assert events == replay and len(events) > 0
    for left, right in zip(snapshots, restored, strict=True):
        for name in left.__slots__:
            x, y = getattr(left, name), getattr(right, name)
            if isinstance(x, np.ndarray):
                assert x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes()
            else:
                assert x == y
    assert engine.log_likelihood() == resumed[-1].log_likelihood()
    assert pipeline.watermark.stats() == resumed[0].watermark.stats()
    assert pipeline.dedup.stats() == resumed[0].dedup.stats()
    assert serialize_checkpoint(capture(continuous)) == serialize_checkpoint(capture(resumed))


def test_corrupt_component_does_not_partially_restore_pipeline():
    pipeline = StreamIngestionPipeline(WatermarkBuffer(1), DuplicateTimestampHandler("merge_count"))
    pipeline.ingest(Event(1))
    pipeline.ingest(Event(2))
    initial = pipeline.snapshot_state()
    invalid = pipeline.snapshot_state()
    invalid["watermark"] = WatermarkBuffer().snapshot_state()
    invalid["dedup"]["pending"][0]["timestamp"] = 3
    with pytest.raises(ValueError):
        pipeline.restore_state(invalid)
    assert pipeline.snapshot_state() == initial
    invalid = pipeline.snapshot_state()
    invalid["watermark"]["heap"][0][1]["timestamp"] = 0
    with pytest.raises(ValueError):
        pipeline.restore_state(invalid)
    assert pipeline.snapshot_state() == initial
    assert pipeline.flush() == [Event(1), Event(2)]


def test_checkpoint_format_and_corruption():
    payload = {"z": np.array([[1, 2]]), "a": [np.bool_(True), np.int64(3), np.float32(0.5)]}
    raw = serialize_checkpoint(payload)
    assert raw == serialize_checkpoint(dict(reversed(list(payload.items()))))
    assert deserialize_checkpoint(raw) == {"z": [[1, 2]], "a": [True, 3, 0.5]}
    with pytest.raises(ValueError):
        serialize_checkpoint({"bad": np.array([np.nan])})
    for bad in (
        "{",
        "null",
        "{}",
        '{"schema_version":2,"payload":{}}',
        '{"schema_version":true,"payload":{}}',
        '{"schema_version":1,"payload":[]}',
        '{"schema_version":1,"payload":{"x":NaN}}',
        '{"schema_version":1,"payload":{"x":1e999}}',
        '{"schema_version":1,"payload":{},"payload":{}}',
    ):
        with pytest.raises(ValueError):
            deserialize_checkpoint(bad)


def test_failed_replace_keeps_previous_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    save_json_checkpoint(path, {"count": 1})

    def fail_replace(src, dst):
        assert src.parent == dst.parent
        assert load_json_checkpoint(src) == {"count": 2}
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated"):
        save_json_checkpoint(path, {"count": 2})
    assert load_json_checkpoint(path) == {"count": 1}
    assert list(tmp_path.iterdir()) == [path]

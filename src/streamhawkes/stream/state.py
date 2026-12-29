"""Ingestion, warmup, and deterministic versioned JSON checkpoints."""

import json
import math
import os
from dataclasses import asdict
from enum import Enum
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np

from streamhawkes.types import Event

from .dedup import DuplicateTimestampHandler
from .watermark import WatermarkBuffer

CHECKPOINT_SCHEMA_VERSION = 1


class EnginePhase(str, Enum):
    COLD = "cold"
    WARMING_UP = "warming_up"
    ACTIVE = "active"
    FROZEN_ADAPTATION = "frozen_adaptation"


class WarmupStateMachine:
    """Release the warmup batch once, then retain only the adaptation phase."""

    def __init__(self, warmup_events: int = 0, precalibrated: bool = False) -> None:
        if (
            isinstance(warmup_events, bool)
            or not isinstance(warmup_events, int)
            or warmup_events < 0
        ):
            raise ValueError("warmup_events must be a non-negative integer")
        self.warmup_events = warmup_events
        self.phase = (
            EnginePhase.ACTIVE if warmup_events == 0 and precalibrated else EnginePhase.COLD
        )
        self.warmup_buffer: list[Event] = []

    def record_event(self, event: Event) -> list[Event] | None:
        if self.phase == EnginePhase.COLD:
            self.phase = EnginePhase.WARMING_UP if self.warmup_events else EnginePhase.ACTIVE
        if self.phase == EnginePhase.WARMING_UP:
            self.warmup_buffer.append(event)
            if len(self.warmup_buffer) >= self.warmup_events:
                self.phase = EnginePhase.ACTIVE
                batch, self.warmup_buffer = self.warmup_buffer, []
                return batch
        return None

    def set_alert_active(self, active: bool) -> None:
        if self.phase in (EnginePhase.ACTIVE, EnginePhase.FROZEN_ADAPTATION):
            self.phase = EnginePhase.FROZEN_ADAPTATION if active else EnginePhase.ACTIVE

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "warmup_events": self.warmup_events,
            "phase": self.phase.value,
            "warmup_buffer": [asdict(e) for e in self.warmup_buffer],
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        restored = WarmupStateMachine(state["warmup_events"])
        restored.phase = EnginePhase(state["phase"])
        restored.warmup_buffer = [Event(**item) for item in state["warmup_buffer"]]
        if restored.phase == EnginePhase.WARMING_UP:
            if not 0 < len(restored.warmup_buffer) < restored.warmup_events:
                raise ValueError("Invalid warmup batch size")
        elif restored.warmup_buffer:
            raise ValueError("Unexpected warmup batch")
        self.__dict__.update(vars(restored))


class StreamIngestionPipeline:
    """Reorder raw observations before applying the timestamp policy."""

    def __init__(
        self,
        watermark: WatermarkBuffer | None = None,
        dedup: DuplicateTimestampHandler | None = None,
    ) -> None:
        self.watermark = watermark if watermark is not None else WatermarkBuffer()
        self.dedup = dedup if dedup is not None else DuplicateTimestampHandler()

    def ingest(self, event: Event) -> list[Event]:
        return self.dedup.process(self.watermark.push(event))

    def flush(self) -> list[Event]:
        return self.dedup.process(self.watermark.flush()) + self.dedup.flush()

    def snapshot_state(self) -> dict[str, Any]:
        return {"watermark": self.watermark.snapshot_state(), "dedup": self.dedup.snapshot_state()}

    def restore_state(self, state: dict[str, Any]) -> None:
        # Validate both snapshots before changing either caller-owned component.
        watermark = WatermarkBuffer._from_state(state["watermark"])
        dedup = DuplicateTimestampHandler._from_state(state["dedup"])
        vars(self.watermark).update(vars(watermark))
        vars(self.dedup).update(vars(dedup))


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(f"Unsupported checkpoint value: {type(value).__name__}")


def serialize_checkpoint(payload: dict[str, Any]) -> str:
    """Store NumPy arrays as lists. Model constructors recover the expected dtypes."""
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint payload must be a dictionary")
    return json.dumps(
        {"schema_version": CHECKPOINT_SCHEMA_VERSION, "payload": payload},
        default=_json_default,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("Non-finite checkpoint value")
    return value


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate checkpoint key")
    return result


def deserialize_checkpoint(raw: str) -> dict[str, Any]:
    data = json.loads(
        raw, parse_float=_finite_float, parse_constant=_finite_float, object_pairs_hook=_unique_keys
    )
    if not isinstance(data, dict) or set(data) != {"schema_version", "payload"}:
        raise ValueError("Invalid checkpoint structure")
    version = data["schema_version"]
    if type(version) is not int or version != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("Unsupported checkpoint schema_version")
    payload = data["payload"]
    if not isinstance(payload, dict):
        raise ValueError("Invalid checkpoint payload")
    return payload


def save_json_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
    """Publish only a complete checkpoint, closing the temporary file before replacement."""
    target = Path(path)
    raw = serialize_checkpoint(payload)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.parent, prefix=f".{target.name}.", delete=False
        ) as temp:
            temporary = Path(temp.name)
            temp.write(raw)
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temporary, target)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_json_checkpoint(path: str | Path) -> dict[str, Any]:
    return deserialize_checkpoint(Path(path).read_text(encoding="utf-8"))

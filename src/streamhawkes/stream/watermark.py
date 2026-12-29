"""Event-time ordering with a bounded delay and a committed output frontier."""

import heapq
import math
from collections import deque
from collections.abc import Iterable, Iterator
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from enum import Enum
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from streamhawkes.types import Event


class LateEventPolicy(str, Enum):
    DROP = "drop"
    CLAMP_TO_WATERMARK = "clamp_to_watermark"
    AUDIT_ONLY = "audit_only"


@dataclass(frozen=True, slots=True)
class WatermarkStats:
    ingested_count: int
    emitted_count: int
    reordered_count: int
    late_count: int
    dropped_late_count: int
    clamped_late_count: int
    max_observed_lateness: float
    buffered_count: int
    watermark: float | None


class WatermarkBuffer:
    """Break timestamp ties by input sequence, including across checkpoint boundaries."""

    def __init__(
        self,
        max_out_of_order_delay: float = 0.0,
        late_policy: LateEventPolicy | str = LateEventPolicy.DROP,
        max_audit_late: int = 1000,
    ) -> None:
        if not math.isfinite(max_out_of_order_delay) or max_out_of_order_delay < 0:
            raise ValueError("max_out_of_order_delay must be finite and non-negative")
        if (
            isinstance(max_audit_late, bool)
            or not isinstance(max_audit_late, int)
            or max_audit_late < 0
        ):
            raise ValueError("max_audit_late must be a non-negative integer")
        self.max_out_of_order_delay = float(max_out_of_order_delay)
        self.late_policy = LateEventPolicy(late_policy)
        self.max_audit_late = max_audit_late
        self.late_audit_log: deque[Event] = deque(maxlen=max_audit_late)
        self._heap: list[tuple[float, int, Event]] = []
        self.max_seen_time: float | None = None
        self.last_emitted_time: float | None = None
        self.watermark: float | None = None
        self.ingested_count = 0
        self.emitted_count = 0
        self.reordered_count = 0
        self.late_count = 0
        self.dropped_late_count = 0
        self.clamped_late_count = 0
        self.max_observed_lateness = 0.0

    def push(self, event: Event) -> list[Event]:
        accepted = self._accept(event)
        if accepted is None:
            return []
        assert self.watermark is not None
        heapq.heappush(self._heap, (accepted.timestamp, self.ingested_count, accepted))
        return self._drain(self.watermark)

    def _accept(self, event: Event) -> Event | None:
        self.ingested_count += 1
        t = event.timestamp
        if self.max_seen_time is None or t > self.max_seen_time:
            self.max_seen_time = t
        elif t < self.max_seen_time:
            self.reordered_count += 1
            self.max_observed_lateness = max(self.max_observed_lateness, self.max_seen_time - t)
        self.watermark = self.max_seen_time - self.max_out_of_order_delay
        # A prior flush can commit output ahead of the calculated watermark.
        frontier = self.watermark
        if self.last_emitted_time is not None:
            frontier = max(frontier, self.last_emitted_time)
        if t < frontier:
            self.late_count += 1
            if self.late_policy != LateEventPolicy.CLAMP_TO_WATERMARK:
                self.dropped_late_count += 1
                if self.late_policy == LateEventPolicy.AUDIT_ONLY:
                    self.late_audit_log.append(event)
                return None
            self.clamped_late_count += 1
            event = replace(event, timestamp=frontier)
        return event

    def _replay(self, events: Iterable[Event]) -> Iterator[Event]:
        """One complete CLI replay. Spill dense windows, including timestamp ties.

        The ordinary heap stays fast for small windows. Once spilled, keep the
        same (time, arrival sequence) ordering and drain one event at a time.
        Checkpoint only after exhaustion, when both queues are empty.
        """
        source = iter(events)
        while len(self._heap) < 4096:
            event = next(source, None)
            if event is None:
                yield from self.flush()
                return
            yield from self.push(event)

        import sqlite3

        with (
            TemporaryDirectory() as folder,
            closing(sqlite3.connect(Path(folder) / "events.db")) as db,
        ):
            db.execute("PRAGMA cache_size = -2048")
            db.execute(
                "CREATE TABLE queue(t REAL, seq INTEGER, dim INTEGER, weight REAL, id TEXT,"
                " PRIMARY KEY(t, seq)) WITHOUT ROWID"
            )
            insert = "INSERT INTO queue VALUES (?, ?, ?, ?, ?)"
            db.executemany(
                insert, ((t, seq, e.dim, e.weight, e.event_id) for t, seq, e in self._heap)
            )
            self._heap.clear()

            def drain(through: float) -> Iterator[Event]:
                query = "SELECT * FROM queue WHERE t <= ? ORDER BY t, seq"
                for t, _, d, w, key in db.execute(query, (through,)):
                    self.last_emitted_time = t
                    self.emitted_count += 1
                    yield Event(t, d, w, key)
                db.execute("DELETE FROM queue WHERE t <= ?", (through,))

            for incoming in source:
                item = self._accept(incoming)
                if item is not None:
                    db.execute(
                        insert,
                        (item.timestamp, self.ingested_count, item.dim, item.weight, item.event_id),
                    )
                    assert self.watermark is not None
                    yield from drain(self.watermark)
            yield from drain(math.inf)

    def _drain(self, through: float) -> list[Event]:
        result = []
        while self._heap and self._heap[0][0] <= through:
            self.last_emitted_time, _, event = heapq.heappop(self._heap)
            result.append(event)
        self.emitted_count += len(result)
        return result

    def flush(self) -> list[Event]:
        return self._drain(math.inf)

    def stats(self) -> WatermarkStats:
        return WatermarkStats(
            self.ingested_count,
            self.emitted_count,
            self.reordered_count,
            self.late_count,
            self.dropped_late_count,
            self.clamped_late_count,
            self.max_observed_lateness,
            len(self._heap),
            self.watermark,
        )

    def late_audit_events(self) -> list[Event]:
        return list(self.late_audit_log)

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "max_out_of_order_delay": self.max_out_of_order_delay,
            "late_policy": self.late_policy.value,
            "max_audit_late": self.max_audit_late,
            "max_seen_time": self.max_seen_time,
            "last_emitted_time": self.last_emitted_time,
            "stats": asdict(self.stats()),
            "heap": [[seq, asdict(event)] for _, seq, event in self._heap],
            "late_audit_log": [asdict(event) for event in self.late_audit_log],
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        self.__dict__.update(vars(self._from_state(state)))

    @classmethod
    def _from_state(cls, state: dict[str, Any]) -> "WatermarkBuffer":
        restored = cls(
            state["max_out_of_order_delay"], state["late_policy"], state["max_audit_late"]
        )
        stats = WatermarkStats(**state["stats"])
        maximum = state["max_seen_time"]
        last = state["last_emitted_time"]
        if (
            (maximum is None) != (stats.ingested_count == 0)
            or (last is None) != (stats.emitted_count == 0)
            or (maximum is not None and not math.isfinite(maximum))
            or (last is not None and (not math.isfinite(last) or maximum is None or last > maximum))
        ):
            raise ValueError("Invalid watermark clocks")
        expected = None if maximum is None else maximum - restored.max_out_of_order_delay
        if stats.watermark != expected:
            raise ValueError("Inconsistent watermark")
        restored.max_seen_time = maximum
        restored.last_emitted_time = last
        restored.watermark = stats.watermark
        restored.ingested_count = stats.ingested_count
        restored.emitted_count = stats.emitted_count
        restored.reordered_count = stats.reordered_count
        restored.late_count = stats.late_count
        restored.dropped_late_count = stats.dropped_late_count
        restored.clamped_late_count = stats.clamped_late_count
        restored.max_observed_lateness = stats.max_observed_lateness
        restored.late_audit_log.extend(Event(**item) for item in state["late_audit_log"])
        for seq, item in state["heap"]:
            event = Event(**item)
            if (
                expected is None
                or not expected < event.timestamp <= maximum
                or (last is not None and event.timestamp < last)
            ):
                raise ValueError("Buffered event outside the uncommitted window")
            restored._heap.append((event.timestamp, seq, event))
        if (
            stats.buffered_count != len(restored._heap)
            or stats.ingested_count
            != stats.emitted_count + stats.buffered_count + stats.dropped_late_count
            or stats.late_count != stats.dropped_late_count + stats.clamped_late_count
            or len({seq for _, seq, _ in restored._heap}) != stats.buffered_count
            or any(not 1 <= seq <= stats.ingested_count for _, seq, _ in restored._heap)
        ):
            raise ValueError("Invalid watermark counters or heap")
        heapq.heapify(restored._heap)
        return restored

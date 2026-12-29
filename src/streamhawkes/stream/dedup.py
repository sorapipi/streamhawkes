"""Policies for ties in a non-decreasing event stream."""

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from enum import Enum
from typing import Any

from streamhawkes.types import Event


class DuplicateTimestampPolicy(str, Enum):
    KEEP_ZERO_DT = "keep_zero_dt"
    MICRO_JITTER = "micro_jitter"
    MERGE_COUNT = "merge_count"


@dataclass(frozen=True, slots=True)
class DedupStats:
    input_count: int
    output_count: int
    duplicate_timestamp_count: int
    merged_count: int
    jittered_count: int


class DuplicateTimestampHandler:
    """Track raw ties separately from adjustments to the output clock."""

    def __init__(
        self,
        policy: DuplicateTimestampPolicy | str = DuplicateTimestampPolicy.KEEP_ZERO_DT,
        jitter_epsilon: float = 1e-6,
    ) -> None:
        if not math.isfinite(jitter_epsilon) or jitter_epsilon <= 0:
            raise ValueError("jitter_epsilon must be finite and positive")
        self.policy = DuplicateTimestampPolicy(policy)
        self.jitter_epsilon = float(jitter_epsilon)
        self.last_input_time: float | None = None
        self.last_output_time: float | None = None
        self._pending: dict[int, Event] = {}
        self.input_count = 0
        self.output_count = 0
        self.duplicate_timestamp_count = 0
        self.merged_count = 0
        self.jittered_count = 0

    def process_one(self, event: Event) -> list[Event]:
        t = event.timestamp
        if self.last_input_time is not None and t < self.last_input_time:
            raise ValueError("Timestamps must be non-decreasing")
        tied = t == self.last_input_time
        if self.policy == DuplicateTimestampPolicy.MERGE_COUNT:
            result = [] if tied else self.flush()
            first = self._pending.get(event.dim)
            if first is not None:
                event = replace(first, weight=first.weight + event.weight)
                self.merged_count += 1
            self._pending[event.dim] = event
        else:
            last = self.last_output_time
            if (
                self.policy == DuplicateTimestampPolicy.MICRO_JITTER
                and last is not None
                and t <= last
            ):
                # At large epoch times epsilon may be smaller than one representable step.
                adjusted = max(last + self.jitter_epsilon, math.nextafter(last, math.inf))
                event = replace(event, timestamp=adjusted)
                self.jittered_count += 1
            result = [event]
            self.last_output_time = event.timestamp
            self.output_count += 1
        self.input_count += 1
        self.duplicate_timestamp_count += int(tied)
        self.last_input_time = t
        return result

    def process(self, events: Sequence[Event]) -> list[Event]:
        return [output for event in events for output in self.process_one(event)]

    def flush(self) -> list[Event]:
        result = [self._pending[dim] for dim in sorted(self._pending)]
        if result:
            self.last_output_time = result[-1].timestamp
            self.output_count += len(result)
            self._pending.clear()
        return result

    def stats(self) -> DedupStats:
        return DedupStats(
            self.input_count,
            self.output_count,
            self.duplicate_timestamp_count,
            self.merged_count,
            self.jittered_count,
        )

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "policy": self.policy.value,
            "jitter_epsilon": self.jitter_epsilon,
            "last_input_time": self.last_input_time,
            "last_output_time": self.last_output_time,
            "pending": [asdict(e) for e in self._pending.values()],
            "stats": asdict(self.stats()),
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        self.__dict__.update(vars(self._from_state(state)))

    @classmethod
    def _from_state(cls, state: dict[str, Any]) -> "DuplicateTimestampHandler":
        restored = cls(state["policy"], state["jitter_epsilon"])
        stats = DedupStats(**state["stats"])
        restored.last_input_time = state["last_input_time"]
        restored.last_output_time = state["last_output_time"]
        if (
            (restored.last_input_time is None) != (stats.input_count == 0)
            or (restored.last_output_time is None) != (stats.output_count == 0)
            or (state["pending"] and restored.policy != DuplicateTimestampPolicy.MERGE_COUNT)
        ):
            raise ValueError("Inconsistent duplicate handler state")
        for item in state["pending"]:
            event = Event(**item)
            if event.timestamp != restored.last_input_time or event.dim in restored._pending:
                raise ValueError("Invalid pending merge")
            restored._pending[event.dim] = event
        if stats.input_count != stats.output_count + stats.merged_count + len(restored._pending):
            raise ValueError("Invalid duplicate counters")
        restored.input_count = stats.input_count
        restored.output_count = stats.output_count
        restored.duplicate_timestamp_count = stats.duplicate_timestamp_count
        restored.merged_count = stats.merged_count
        restored.jittered_count = stats.jittered_count
        return restored

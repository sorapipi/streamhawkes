"""One-sided causal detectors on half-open, epoch-aligned tumbling buckets."""

import math
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass

import numpy as np

from streamhawkes import Event


@dataclass(frozen=True, slots=True)
class BaselineStep:
    timestamp: float
    bucket_start: float
    bucket_end: float
    dim: int
    count: float
    score: float
    triggered: bool


class _TumblingBaseline(ABC):
    def __init__(
        self,
        bucket_size: float,
        z_threshold: float,
        min_history: int,
        freeze_on_alert: bool,
        n_dims: int | None,
    ) -> None:
        for value in (bucket_size, z_threshold):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("bucket_size and z_threshold must be finite and positive")
        if type(min_history) is not int or min_history < 1:
            raise ValueError("min_history must be a positive integer")
        if n_dims is not None and (type(n_dims) is not int or n_dims < 1):
            raise ValueError("n_dims must be a positive integer")
        self.bucket_size = bucket_size
        self.z_threshold = z_threshold
        self.min_history = min_history
        self.freeze_on_alert = freeze_on_alert
        self._n_dims = n_dims
        self._counts = dict.fromkeys(range(n_dims or 0), 0.0)
        self._bucket: int | None = None
        self._closed = 0
        self._pending = False

    def update(self, event: Event) -> list[BaselineStep]:
        """Close elapsed buckets before adding this mark. Ignore committed history."""
        if self._n_dims is not None and event.dim >= self._n_dims:
            raise ValueError("Dimension out of range")
        idx = math.floor(event.timestamp / self.bucket_size)
        if self._bucket is None:
            self._bucket = idx
        if idx < self._bucket:
            return []
        steps = []
        while self._bucket < idx:
            steps.extend(self._close())
        self._counts[event.dim] = self._counts.get(event.dim, 0.0) + event.weight
        self._pending = True
        return steps

    def flush(self) -> list[BaselineStep]:
        """Commit the final occupied bucket at its scheduled close, once."""
        return self._close() if self._pending else []

    def _close(self) -> list[BaselineStep]:
        assert self._bucket is not None
        start = self._bucket * self.bucket_size
        self._bucket += 1
        end = self._bucket * self.bucket_size
        steps = []
        for dim, count in self._counts.items():
            score = self._score_and_update(dim, count)
            steps.append(
                BaselineStep(end, start, end, dim, count, score, score >= self.z_threshold)
            )
            self._counts[dim] = 0.0
        self._closed += 1
        self._pending = False
        return steps

    def _score(self, count: float, n: int, mean: float, std: float) -> float:
        if n < self.min_history:
            return 0.0
        return max(0.0, (count - mean) / max(std, 1e-3))

    @abstractmethod
    def _score_and_update(self, dim: int, count: float) -> float: ...


class FixedWindowZScoreBaseline(_TumblingBaseline):
    """Rolling population moments. Supply n_dims to score silent dimensions from the start."""

    def __init__(
        self,
        bucket_size: float = 1.0,
        z_threshold: float = 3.0,
        rolling_buckets: int = 60,
        min_history: int = 15,
        freeze_on_alert: bool = True,
        *,
        n_dims: int | None = None,
    ) -> None:
        super().__init__(bucket_size, z_threshold, min_history, freeze_on_alert, n_dims)
        if type(rolling_buckets) is not int or rolling_buckets < min_history:
            raise ValueError("rolling_buckets must be an integer >= min_history")
        self.rolling_buckets = rolling_buckets
        self._history: dict[int, deque[float]] = {}

    def _score_and_update(self, dim: int, count: float) -> float:
        if dim not in self._history:
            zeros = [0.0] * min(self._closed, self.rolling_buckets)
            self._history[dim] = deque(zeros, maxlen=self.rolling_buckets)
        history = self._history[dim]
        score = 0.0
        if len(history) >= self.min_history:
            values = np.asarray(history)
            score = self._score(count, len(history), float(values.mean()), float(values.std()))
        if not (self.freeze_on_alert and score >= self.z_threshold):
            history.append(count)
        return score


class FixedWindowEWMABaseline(_TumblingBaseline):
    """Exponentially weighted moments initialized by the first bucket of each dimension."""

    def __init__(
        self,
        bucket_size: float = 1.0,
        alpha: float = 0.15,
        z_threshold: float = 3.0,
        min_history: int = 15,
        freeze_on_alert: bool = True,
        *,
        n_dims: int | None = None,
    ) -> None:
        super().__init__(bucket_size, z_threshold, min_history, freeze_on_alert, n_dims)
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self._moments: dict[int, tuple[int, float, float]] = {}

    def _score_and_update(self, dim: int, count: float) -> float:
        n, mean, variance = self._moments.get(dim, (self._closed, 0.0, 0.0))
        score = self._score(count, n, mean, math.sqrt(variance))
        if not (self.freeze_on_alert and score >= self.z_threshold):
            a = self.alpha
            variance = (1 - a) * (variance + a * (count - mean) ** 2) if n else 0.0
            mean = (1 - a) * mean + a * count if n else count
            self._moments[dim] = (n + 1, mean, variance)
        return score

"""Streaming Hawkes inference and simulation."""

from . import report
from .config import StreamHawkesConfig
from .core import (
    CalibrationConfig,
    FitResult,
    HawkesEngine,
    OnlineCalibrationConfig,
    OnlineCalibrator,
    exact_evaluate_stream,
    exact_log_likelihood,
    fit_hawkes_em,
    infer_decay_scales,
    project_spectral_radius,
    simulate_hawkes,
)
from .detection import (
    Alert,
    AnomalyCause,
    Attribution,
    CUSUMConfig,
    DualChannelCUSUM,
    StepResult,
)
from .detection.attribution import BatchResult
from .detector import StreamHawkes, StreamHawkesStats
from .stream import (
    CHECKPOINT_SCHEMA_VERSION,
    DedupStats,
    DuplicateTimestampHandler,
    DuplicateTimestampPolicy,
    EnginePhase,
    LateEventPolicy,
    StreamIngestionPipeline,
    WarmupStateMachine,
    WatermarkBuffer,
    WatermarkStats,
    deserialize_checkpoint,
    load_json_checkpoint,
    save_json_checkpoint,
    serialize_checkpoint,
)
from .types import Event, HawkesParams, IntensitySnapshot

__version__ = "0.2.0"

__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "Alert",
    "AnomalyCause",
    "Attribution",
    "BatchResult",
    "CUSUMConfig",
    "CalibrationConfig",
    "DedupStats",
    "DualChannelCUSUM",
    "DuplicateTimestampHandler",
    "DuplicateTimestampPolicy",
    "EnginePhase",
    "Event",
    "FitResult",
    "HawkesEngine",
    "HawkesParams",
    "IntensitySnapshot",
    "LateEventPolicy",
    "OnlineCalibrationConfig",
    "OnlineCalibrator",
    "StepResult",
    "StreamHawkes",
    "StreamHawkesConfig",
    "StreamHawkesStats",
    "StreamIngestionPipeline",
    "WarmupStateMachine",
    "WatermarkBuffer",
    "WatermarkStats",
    "__version__",
    "deserialize_checkpoint",
    "exact_evaluate_stream",
    "exact_log_likelihood",
    "fit_hawkes_em",
    "infer_decay_scales",
    "load_json_checkpoint",
    "project_spectral_radius",
    "report",
    "save_json_checkpoint",
    "serialize_checkpoint",
    "simulate_hawkes",
]

"""Event ingestion and checkpoint utilities."""

from .dedup import (
    DedupStats,
    DuplicateTimestampHandler,
    DuplicateTimestampPolicy,
)
from .state import (
    CHECKPOINT_SCHEMA_VERSION,
    EnginePhase,
    StreamIngestionPipeline,
    WarmupStateMachine,
    deserialize_checkpoint,
    load_json_checkpoint,
    save_json_checkpoint,
    serialize_checkpoint,
)
from .watermark import (
    LateEventPolicy,
    WatermarkBuffer,
    WatermarkStats,
)

__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "DedupStats",
    "DuplicateTimestampHandler",
    "DuplicateTimestampPolicy",
    "EnginePhase",
    "LateEventPolicy",
    "StreamIngestionPipeline",
    "WarmupStateMachine",
    "WatermarkBuffer",
    "WatermarkStats",
    "deserialize_checkpoint",
    "load_json_checkpoint",
    "save_json_checkpoint",
    "serialize_checkpoint",
]

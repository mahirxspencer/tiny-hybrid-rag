"""Shared defaults and validated configuration objects."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

SCHEMA_VERSION = "1"

DEFAULT_CHUNK_SIZE = 900
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_CHUNK_STRATEGY = "sentence"
DEFAULT_TOP_K = 10
DEFAULT_CANDIDATE_K = 50
DEFAULT_RRF_K = 60
DEFAULT_VECTOR_DIM = 384
DEFAULT_EMBED_BATCH_SIZE = 8
DEFAULT_INGEST_BATCH_CHUNKS = 512
DEFAULT_WARM_PASSES = 2
MEMORY_CAP_MB = 1536

MIN_CORPUS_CHUNKS = 5_000
MAX_CORPUS_CHUNKS = 25_000
DEFAULT_TARGET_CHUNKS = 8_000
DEFAULT_SEED = 1337
DEFAULT_THREADS = 2


@dataclass(frozen=True)
class ChunkConfig:
    """Chunking parameters. Sizes are measured in characters."""

    chunk_size: int = DEFAULT_CHUNK_SIZE
    overlap: int = DEFAULT_CHUNK_OVERLAP
    strategy: str = DEFAULT_CHUNK_STRATEGY

    def __post_init__(self) -> None:
        if self.strategy not in {"sentence", "fixed"}:
            raise ValueError("chunk strategy must be 'sentence' or 'fixed'")
        if not isinstance(self.chunk_size, int) or self.chunk_size < 20:
            raise ValueError("chunk_size must be an integer of at least 20 characters")
        if not isinstance(self.overlap, int) or self.overlap < 0:
            raise ValueError("overlap must be a non-negative integer")
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

#!/usr/bin/env python3
"""Generate a synthetic+curated technical QA corpus and ground-truth queries.

Example:
    python scripts/generate_corpus.py \
        --out data/corpus.jsonl --queries data/queries.jsonl \
        --target-chunks 8000 --seed 1337
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tiny_rag.config import (  # noqa: E402
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_STRATEGY,
    DEFAULT_SEED,
    DEFAULT_TARGET_CHUNKS,
    MAX_CORPUS_CHUNKS,
    MIN_CORPUS_CHUNKS,
    ChunkConfig,
)
from tiny_rag.corpus import generate_corpus  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="output corpus JSONL")
    parser.add_argument("--queries", type=Path, required=True, help="output queries JSONL")
    parser.add_argument(
        "--target-chunks",
        type=int,
        default=DEFAULT_TARGET_CHUNKS,
        help=f"target unique chunks, {MIN_CORPUS_CHUNKS}-{MAX_CORPUS_CHUNKS} (default: {DEFAULT_TARGET_CHUNKS})",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    parser.add_argument(
        "--chunk-strategy", choices=["sentence", "fixed"], default=DEFAULT_CHUNK_STRATEGY
    )
    args = parser.parse_args(argv)
    try:
        config = ChunkConfig(
            chunk_size=args.chunk_size,
            overlap=args.chunk_overlap,
            strategy=args.chunk_strategy,
        )
        info = generate_corpus(
            args.out,
            args.queries,
            target_chunks=args.target_chunks,
            seed=args.seed,
            chunk_config=config,
        )
    except (ValueError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(f"Wrote {info.documents} documents and {info.chunks} unique chunks to {args.out}")
    print(f"Wrote {info.queries} ground-truth queries to {args.queries}")
    print("Query types: " + ", ".join(f"{k}={v}" for k, v in info.query_types.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

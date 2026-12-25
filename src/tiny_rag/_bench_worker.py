"""Isolated benchmark workers. Invoked by tiny_rag.bench as subprocesses.

Each worker measures one stage so peak RSS is not polluted by earlier stages.
The last stdout line is a single JSON object.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

from .config import (
    DEFAULT_CANDIDATE_K,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_STRATEGY,
    DEFAULT_EMBED_BATCH_SIZE,
    DEFAULT_INGEST_BATCH_CHUNKS,
    DEFAULT_RRF_K,
    DEFAULT_THREADS,
    DEFAULT_TOP_K,
    DEFAULT_WARM_PASSES,
    MEMORY_CAP_MB,
    ChunkConfig,
)
from .data import load_documents, load_queries
from .embedders import make_embedder
from .metrics import evaluate_retrieval, latency_summary
from .store import DB_FILENAME, DENSE_FILENAME, HybridStore


def peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(usage) / (1024.0 * 1024.0)
    return float(usage) / 1024.0


def evict_file_cache(paths: list[Path]) -> list[str]:
    """Best-effort POSIX_FADV_DONTNEED on clean file pages."""
    advice = getattr(os, "posix_fadvise", None)
    flag = getattr(os, "POSIX_FADV_DONTNEED", None)
    if advice is None or flag is None:
        return []
    evicted: list[str] = []
    for path in paths:
        if not path.exists() or not path.is_file():
            continue
        try:
            fd = os.open(path, os.O_RDONLY)
            try:
                advice(fd, 0, 0, flag)
            finally:
                os.close(fd)
            evicted.append(path.name)
        except OSError:
            continue
    return evicted


def _add_embedder_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--embedder", choices=["hash", "onnx"], default="hash")
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)


def _add_chunk_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    parser.add_argument("--chunk-strategy", choices=["sentence", "fixed"], default=DEFAULT_CHUNK_STRATEGY)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tiny_rag._bench_worker")
    sub = parser.add_subparsers(dest="stage", required=True)

    build = sub.add_parser("build")
    build.add_argument("--index", type=Path, required=True)
    build.add_argument("--corpus", type=Path, required=True)
    _add_embedder_args(build)
    _add_chunk_args(build)
    build.add_argument("--embed-batch-size", type=int, default=DEFAULT_EMBED_BATCH_SIZE)
    build.add_argument("--ingest-batch-chunks", type=int, default=DEFAULT_INGEST_BATCH_CHUNKS)
    build.add_argument("--max-rss-mb", type=int, default=MEMORY_CAP_MB)

    query = sub.add_parser("query")
    query.add_argument("--index", type=Path, required=True)
    query.add_argument("--queries", type=Path, required=True)
    query.add_argument("--mode", choices=["bm25", "dense", "hybrid"], required=True)
    _add_embedder_args(query)
    query.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    query.add_argument("--candidate-k", type=int, default=DEFAULT_CANDIDATE_K)
    query.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K)
    query.add_argument("--warm-passes", type=int, default=DEFAULT_WARM_PASSES)
    query.add_argument("--max-rss-mb", type=int, default=MEMORY_CAP_MB)
    return parser


def _worker_build(args: argparse.Namespace) -> dict:
    config = ChunkConfig(
        chunk_size=args.chunk_size,
        overlap=args.chunk_overlap,
        strategy=args.chunk_strategy,
    )
    started = time.perf_counter()
    embedder = make_embedder(
        args.embedder,
        model_dir=args.model_dir,
        model_name=args.model_name,
        threads=args.threads,
        batch_size=args.embed_batch_size,
    )
    embedder_load_seconds = time.perf_counter() - started
    store = HybridStore(
        args.index,
        embedder,
        chunk_config=config,
        create=True,
    )
    try:
        stats = store.ingest_documents(
            load_documents(args.corpus),
            embed_batch_size=args.embed_batch_size,
            ingest_batch_chunks=args.ingest_batch_chunks,
        )
        meta = store.meta()
    finally:
        store.close()
        embedder.close()
    seconds = time.perf_counter() - started
    peak = peak_rss_mb()
    return {
        "kind": "build",
        "build_seconds": seconds,
        "embedder_load_seconds": embedder_load_seconds,
        "peak_rss_mb": peak,
        "rss_limit_mb": args.max_rss_mb,
        "rss_ok": peak <= args.max_rss_mb,
        "stats": stats.to_dict(),
        "embedder_id": meta.get("embedder_id"),
        "created_at": meta.get("created_at"),
    }


def _worker_query(args: argparse.Namespace) -> dict:
    queries = load_queries(args.queries)
    if args.warm_passes < 1:
        raise ValueError("warm_passes must be at least 1")
    index_dir = args.index
    evicted = evict_file_cache(
        [
            index_dir / DB_FILENAME,
            index_dir / f"{DB_FILENAME}-wal",
            index_dir / f"{DB_FILENAME}-shm",
            index_dir / DENSE_FILENAME,
        ]
    )

    opened = time.perf_counter()
    embedder = None
    if args.mode != "bm25":
        embedder = make_embedder(
            args.embedder,
            model_dir=args.model_dir,
            model_name=args.model_name,
            threads=args.threads,
            batch_size=8,
        )
    store = HybridStore.open(index_dir, embedder, rrf_k=args.rrf_k)
    open_seconds = time.perf_counter() - opened

    rankings: dict[str, list[str]] = {}
    cold_latency_ms: list[float] = []
    try:
        # Cold pass: first touch after best-effort cache eviction in a fresh process.
        for query in queries:
            started = time.perf_counter_ns()
            results = store.search(
                query["query"],
                mode=args.mode,
                top_k=args.top_k,
                candidate_k=args.candidate_k,
            )
            cold_latency_ms.append((time.perf_counter_ns() - started) / 1_000_000.0)
            rankings[query["id"]] = [result.chunk_id for result in results]

        # Warm pass: one unmeasured full pass, then measured repeat passes.
        for query in queries:
            store.search(
                query["query"],
                mode=args.mode,
                top_k=args.top_k,
                candidate_k=args.candidate_k,
            )
        warm_latency_ms: list[float] = []
        for _ in range(args.warm_passes):
            for query in queries:
                started = time.perf_counter_ns()
                store.search(
                    query["query"],
                    mode=args.mode,
                    top_k=args.top_k,
                    candidate_k=args.candidate_k,
                )
                warm_latency_ms.append((time.perf_counter_ns() - started) / 1_000_000.0)
    finally:
        store.close()
        if embedder is not None:
            embedder.close()

    quality = evaluate_retrieval(queries, rankings)
    peak = peak_rss_mb()
    return {
        "kind": "query",
        "mode": args.mode,
        "open_seconds": open_seconds,
        "peak_rss_mb": peak,
        "rss_limit_mb": args.max_rss_mb,
        "rss_ok": peak <= args.max_rss_mb,
        "cold_latency": latency_summary(cold_latency_ms),
        "warm_latency": latency_summary(warm_latency_ms),
        "warm_passes": args.warm_passes,
        "cold_eviction": evicted,
        "quality": quality,
    }


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.stage == "build":
        payload = _worker_build(args)
    else:
        payload = _worker_query(args)
    # Keep stdout machine-readable: one JSON line, parsed by tiny_rag.bench.
    print(json.dumps(payload, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

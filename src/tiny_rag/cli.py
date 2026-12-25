"""Command-line interface: generate, ingest, search, bench."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .bench import format_summary, run_benchmark
from .chunking import normalize_text
from .config import (
    DEFAULT_CANDIDATE_K,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_STRATEGY,
    DEFAULT_EMBED_BATCH_SIZE,
    DEFAULT_INGEST_BATCH_CHUNKS,
    DEFAULT_RRF_K,
    DEFAULT_SEED,
    DEFAULT_TARGET_CHUNKS,
    DEFAULT_THREADS,
    DEFAULT_TOP_K,
    DEFAULT_WARM_PASSES,
    MEMORY_CAP_MB,
    ChunkConfig,
)
from .corpus import generate_corpus
from .data import load_documents
from .embedders import MODEL_PRESETS, make_embedder
from .errors import TinyRagError
from .store import HybridStore, reset_index_dir


def _add_chunk_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"chunk size in characters (default: {DEFAULT_CHUNK_SIZE})",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help=f"maximum overlap in characters (default: {DEFAULT_CHUNK_OVERLAP})",
    )
    parser.add_argument(
        "--chunk-strategy",
        choices=["sentence", "fixed"],
        default=DEFAULT_CHUNK_STRATEGY,
        help=f"chunking strategy (default: {DEFAULT_CHUNK_STRATEGY})",
    )


def _add_embedder_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--embedder",
        choices=["hash", "onnx"],
        default="hash",
        help="embedding backend; hash is offline, onnx needs --model-dir (default: hash)",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="local ONNX model directory containing model.onnx and tokenizer.json",
    )
    parser.add_argument(
        "--model-name",
        choices=sorted(MODEL_PRESETS),
        default=None,
        help="ONNX model preset (default with onnx: bge-small-en-v1.5)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=DEFAULT_THREADS,
        help=f"CPU worker threads for ONNX/BLAS (default: {DEFAULT_THREADS})",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tiny-rag",
        description=(
            "Memory-capped local hybrid retrieval: SQLite FTS5 BM25, INT8 mmap dense "
            "vectors, and Reciprocal Rank Fusion."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser(
        "generate", help="generate a synthetic+curated QA corpus and ground-truth queries"
    )
    generate.add_argument("--out", type=Path, required=True, help="output corpus JSONL path")
    generate.add_argument(
        "--queries", type=Path, required=True, help="output ground-truth queries JSONL path"
    )
    generate.add_argument(
        "--target-chunks",
        type=int,
        default=DEFAULT_TARGET_CHUNKS,
        help=f"target unique chunks, 5000-25000 (default: {DEFAULT_TARGET_CHUNKS})",
    )
    generate.add_argument("--seed", type=int, default=DEFAULT_SEED)
    _add_chunk_args(generate)

    ingest = subparsers.add_parser(
        "ingest", help="build or incrementally update an index from JSONL/TXT/MD"
    )
    ingest.add_argument("corpus", type=Path, help="corpus file or directory")
    ingest.add_argument("--db", type=Path, required=True, help="index directory")
    _add_embedder_args(ingest)
    _add_chunk_args(ingest)
    ingest.add_argument(
        "--embed-batch-size",
        type=int,
        default=DEFAULT_EMBED_BATCH_SIZE,
        help=f"passages per embedder batch (default: {DEFAULT_EMBED_BATCH_SIZE})",
    )
    ingest.add_argument(
        "--ingest-batch-chunks",
        type=int,
        default=DEFAULT_INGEST_BATCH_CHUNKS,
        help=f"chunks per SQLite commit batch (default: {DEFAULT_INGEST_BATCH_CHUNKS})",
    )
    ingest.add_argument(
        "--rebuild",
        action="store_true",
        help="remove existing index files in --db before ingesting",
    )
    ingest.add_argument("--json", action="store_true", help="print stats as JSON")

    search = subparsers.add_parser(
        "search", help="query an index with bm25, dense, or hybrid RRF"
    )
    search.add_argument("query", help="search query")
    search.add_argument("--db", type=Path, required=True, help="index directory")
    _add_embedder_args(search)
    search.add_argument(
        "--mode",
        choices=["bm25", "dense", "hybrid"],
        default="hybrid",
        help="retrieval mode (default: hybrid)",
    )
    search.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    search.add_argument("--candidate-k", type=int, default=DEFAULT_CANDIDATE_K)
    search.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K)
    search.add_argument("--json", action="store_true", help="print results as JSON")

    bench = subparsers.add_parser(
        "bench", help="build and benchmark bm25, dense, and hybrid modes"
    )
    bench.add_argument(
        "--workdir",
        type=Path,
        default=Path("bench-work"),
        help="working directory for generated data, index, and results (default: bench-work)",
    )
    bench.add_argument(
        "--corpus",
        type=Path,
        default=None,
        help="existing corpus JSONL; omit with --queries to generate a fresh corpus",
    )
    bench.add_argument(
        "--queries",
        type=Path,
        default=None,
        help="existing ground-truth queries JSONL; must be paired with --corpus",
    )
    bench.add_argument(
        "--chunks",
        "--target-chunks",
        dest="chunks",
        type=int,
        default=DEFAULT_TARGET_CHUNKS,
        help=f"target chunks when generating, 5000-25000 (default: {DEFAULT_TARGET_CHUNKS})",
    )
    bench.add_argument("--seed", type=int, default=DEFAULT_SEED)
    _add_embedder_args(bench)
    _add_chunk_args(bench)
    bench.add_argument("--embed-batch-size", type=int, default=DEFAULT_EMBED_BATCH_SIZE)
    bench.add_argument(
        "--ingest-batch-chunks", type=int, default=DEFAULT_INGEST_BATCH_CHUNKS
    )
    bench.add_argument(
        "--modes",
        default="bm25,dense,hybrid",
        help="comma-separated modes to run (default: bm25,dense,hybrid)",
    )
    bench.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    bench.add_argument("--candidate-k", type=int, default=DEFAULT_CANDIDATE_K)
    bench.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K)
    bench.add_argument(
        "--warm-passes",
        type=int,
        default=DEFAULT_WARM_PASSES,
        help=f"measured warm passes after one unmeasured pass (default: {DEFAULT_WARM_PASSES})",
    )
    bench.add_argument(
        "--max-rss-mb",
        type=int,
        default=MEMORY_CAP_MB,
        help=f"peak RSS limit per worker stage (default: {MEMORY_CAP_MB})",
    )
    bench.add_argument(
        "--out",
        type=Path,
        default=None,
        help="results JSON path (default: <workdir>/results.json)",
    )
    return parser


def _chunk_config(args: argparse.Namespace) -> ChunkConfig:
    return ChunkConfig(
        chunk_size=args.chunk_size,
        overlap=args.chunk_overlap,
        strategy=args.chunk_strategy,
    )


def _cmd_generate(args: argparse.Namespace) -> int:
    info = generate_corpus(
        args.out,
        args.queries,
        target_chunks=args.target_chunks,
        seed=args.seed,
        chunk_config=_chunk_config(args),
    )
    print(
        f"Wrote {info.documents} documents and {info.chunks} unique chunks to {args.out}"
    )
    print(f"Wrote {info.queries} ground-truth queries to {args.queries}")
    print("Query types: " + ", ".join(f"{k}={v}" for k, v in info.query_types.items()))
    print(
        "Use matching --chunk-size/--chunk-overlap/--chunk-strategy options when ingesting."
    )
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    config = _chunk_config(args)
    if args.rebuild:
        removed = reset_index_dir(args.db)
        if removed and not args.json:
            print(f"Removed {len(removed)} existing index file(s).")
    embedder = make_embedder(
        args.embedder,
        model_dir=args.model_dir,
        model_name=args.model_name,
        threads=args.threads,
        batch_size=args.embed_batch_size,
    )
    try:
        store = HybridStore(args.db, embedder, chunk_config=config, create=True)
        try:
            stats = store.ingest_documents(
                load_documents(args.corpus),
                embed_batch_size=args.embed_batch_size,
                ingest_batch_chunks=args.ingest_batch_chunks,
            )
        finally:
            store.close()
    finally:
        embedder.close()

    if args.json:
        print(json.dumps(stats.to_dict(), indent=2, sort_keys=True))
    else:
        print(
            "Ingest complete: "
            f"docs_indexed={stats.docs_indexed}, docs_skipped={stats.docs_skipped}, "
            f"chunks_added={stats.chunks_added}, chunks_removed={stats.chunks_removed}, "
            f"vectors_added={stats.vectors_added}"
        )
        print(
            f"Index totals: documents={stats.docs_total}, chunks={stats.chunks_total}, "
            f"vectors={stats.vectors_total}, batches={stats.batches}"
        )
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    embedder = None
    try:
        # BM25-only search does not load the embedder, so a dense model is not
        # needed just to run lexical retrieval on an ONNX-built index.
        if args.mode != "bm25":
            embedder = make_embedder(
                args.embedder,
                model_dir=args.model_dir,
                model_name=args.model_name,
                threads=args.threads,
            )
        store = HybridStore.open(args.db, embedder, rrf_k=args.rrf_k)
        try:
            results = store.search(
                args.query,
                mode=args.mode,
                top_k=args.top_k,
                candidate_k=args.candidate_k,
            )
        finally:
            store.close()
    finally:
        if embedder is not None:
            embedder.close()

    if args.json:
        print(json.dumps([result.to_dict() for result in results], indent=2))
        return 0
    if not results:
        print("No results.")
        return 0
    for result in results:
        snippet = normalize_text(result.content)
        if len(snippet) > 180:
            snippet = snippet[:177].rstrip() + "..."
        print(
            f"{result.rank:>2}. score={result.score:.6f}  id={result.chunk_id[:12]}  "
            f"source={result.source}"
        )
        print(f"    {result.title}")
        print(f"    {snippet}")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    modes = tuple(part.strip() for part in args.modes.split(",") if part.strip())
    result = run_benchmark(
        args.workdir,
        corpus_path=args.corpus,
        queries_path=args.queries,
        chunks=args.chunks,
        seed=args.seed,
        embedder_name=args.embedder,
        model_dir=args.model_dir,
        model_name=args.model_name,
        threads=args.threads,
        chunk_config=_chunk_config(args),
        embed_batch_size=args.embed_batch_size,
        ingest_batch_chunks=args.ingest_batch_chunks,
        modes=modes,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        rrf_k=args.rrf_k,
        warm_passes=args.warm_passes,
        max_rss_mb=args.max_rss_mb,
        out_path=args.out,
    )
    print(format_summary(result))
    output = args.out.resolve() if args.out is not None else (args.workdir.resolve() / "results.json")
    print(f"\nResults JSON: {output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "generate":
            return _cmd_generate(args)
        if args.command == "ingest":
            return _cmd_ingest(args)
        if args.command == "search":
            return _cmd_search(args)
        if args.command == "bench":
            return _cmd_bench(args)
    except (TinyRagError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    parser.error(f"unknown command: {args.command}")
    return 2

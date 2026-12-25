"""Benchmark orchestration with isolated workers and honest stage metrics."""

from __future__ import annotations

import json
import os
import platform
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    DEFAULT_CANDIDATE_K,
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
from .data import load_queries
from .errors import MissingModelError, TinyRagError
from .store import DENSE_FILENAME, DB_FILENAME, reset_index_dir

VALID_MODES = ("bm25", "dense", "hybrid")
_RSS_POLL_INTERVAL_S = 0.05


class BenchmarkError(TinyRagError):
    """Raised when a benchmark worker fails or the RSS cap is exceeded."""


def _worker_env(threads: int) -> dict[str, str]:
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = str(threads)
    env["OMP_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)
    env["VECLIB_MAXIMUM_THREADS"] = str(threads)
    env["NUMEXPR_NUM_THREADS"] = str(threads)
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONHASHSEED"] = "0"
    return env


def _parse_last_json(stdout: str) -> dict[str, Any]:
    for line in reversed([item.strip() for item in stdout.splitlines() if item.strip()]):
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise BenchmarkError(f"worker did not return JSON on stdout:\n{stdout}")


def _read_process_rss_mb(pid: int) -> float | None:
    """Read live resident memory for a Linux process from /proc."""
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / 1024.0  # kB -> MiB
    except (OSError, ValueError, IndexError):
        return None
    return None


def _terminate_worker(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5.0)


def _run_worker(arguments: list[str], env: dict[str, str], max_rss_mb: int) -> dict[str, Any]:
    """Run one worker while watching its live RSS and killing it above the cap."""
    command = [sys.executable, "-m", "tiny_rag._bench_worker", *arguments]
    stage = arguments[0] if arguments else "worker"
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as stdout_file, tempfile.TemporaryFile(
        mode="w+", encoding="utf-8"
    ) as stderr_file:
        process = subprocess.Popen(
            command, stdout=stdout_file, stderr=stderr_file, text=True, env=env
        )
        exceeded_rss: float | None = None
        try:
            while process.poll() is None:
                rss = _read_process_rss_mb(process.pid)
                if rss is not None and rss > max_rss_mb:
                    exceeded_rss = rss
                    _terminate_worker(process)
                    break
                time.sleep(_RSS_POLL_INTERVAL_S)
            if process.poll() is None:
                _terminate_worker(process)
            returncode = process.returncode
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
        stdout_file.seek(0)
        stderr_file.seek(0)
        stdout = stdout_file.read()
        stderr = stderr_file.read()

    if exceeded_rss is not None:
        tail = "\n".join(stderr.strip().splitlines()[-5:])
        detail = f"\n{tail}" if tail else ""
        raise BenchmarkError(
            f"{stage} worker exceeded the {max_rss_mb} MiB live RSS cap "
            f"({exceeded_rss:.1f} MiB observed via /proc); process terminated{detail}"
        )
    if returncode != 0:
        detail = stderr.strip() or stdout.strip() or "(no output)"
        raise BenchmarkError(
            f"benchmark worker failed with exit code {returncode} ({stage}):\n{detail}"
        )
    return _parse_last_json(stdout)


def _embedder_worker_args(
    embedder_name: str,
    *,
    model_dir: str | Path | None,
    model_name: str | None,
    threads: int,
) -> list[str]:
    if embedder_name not in {"hash", "onnx"}:
        raise ValueError("embedder must be 'hash' or 'onnx'")
    if embedder_name == "hash":
        return []
    if model_dir is None:
        raise MissingModelError("--model-dir is required with --embedder onnx")
    resolved = Path(model_dir).resolve()
    if not resolved.is_dir():
        raise MissingModelError(f"model directory not found: {resolved}")
    args = ["--embedder", "onnx", "--model-dir", str(resolved), "--threads", str(threads)]
    if model_name:
        args.extend(["--model-name", model_name])
    return args


def _disk_footprint(index_dir: Path) -> dict[str, Any]:
    files: dict[str, int] = {}
    if index_dir.exists():
        for path in sorted(index_dir.iterdir()):
            if path.is_file():
                files[path.name] = path.stat().st_size
    sqlite_bytes = sum(
        size for name, size in files.items() if name.startswith(DB_FILENAME)
    )
    dense_bytes = files.get(DENSE_FILENAME, 0)
    return {
        "sqlite_bytes": sqlite_bytes,
        "dense_bytes": dense_bytes,
        "total_bytes": sum(files.values()),
        "files": files,
    }


def _environment_info(threads: int) -> dict[str, Any]:
    cpu_model = platform.processor() or ""
    try:
        with Path("/proc/cpuinfo").open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    try:
        os_name = platform.freedesktop_os_release().get("PRETTY_NAME", platform.system())
    except (OSError, AttributeError):
        os_name = platform.system()
    return {
        "os": os_name,
        "platform": platform.platform(),
        "kernel": platform.release(),
        "machine": platform.machine(),
        "cpu_model": cpu_model,
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "sqlite": sqlite3.sqlite_version,
        "thread_env": threads,
    }


def run_benchmark(
    workdir: str | Path,
    *,
    corpus_path: str | Path | None = None,
    queries_path: str | Path | None = None,
    chunks: int = DEFAULT_TARGET_CHUNKS,
    seed: int = DEFAULT_SEED,
    embedder_name: str = "hash",
    model_dir: str | Path | None = None,
    model_name: str | None = None,
    threads: int = DEFAULT_THREADS,
    chunk_config: ChunkConfig | None = None,
    embed_batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
    ingest_batch_chunks: int = DEFAULT_INGEST_BATCH_CHUNKS,
    modes: tuple[str, ...] = VALID_MODES,
    top_k: int = DEFAULT_TOP_K,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    rrf_k: int = DEFAULT_RRF_K,
    warm_passes: int = DEFAULT_WARM_PASSES,
    max_rss_mb: int = MEMORY_CAP_MB,
    out_path: str | Path | None = None,
    enforce_memory_cap: bool = True,
) -> dict[str, Any]:
    """Generate/load a corpus, build an index, and benchmark all modes.

    Build and each query mode run in separate Python subprocesses so every
    reported peak RSS belongs to that stage only.
    """
    if (corpus_path is None) != (queries_path is None):
        raise ValueError("provide both corpus_path and queries_path, or neither to generate")
    if not modes:
        raise ValueError("at least one mode is required")
    if len(set(modes)) != len(modes) or any(mode not in VALID_MODES for mode in modes):
        raise ValueError(f"modes must be unique values from {VALID_MODES}")
    if candidate_k < top_k:
        raise ValueError("candidate_k must be >= top_k")
    if warm_passes < 1:
        raise ValueError("warm_passes must be at least 1")
    if threads < 1:
        raise ValueError("threads must be at least 1")
    if embed_batch_size < 1 or ingest_batch_chunks < 1:
        raise ValueError("batch sizes must be positive")
    if max_rss_mb < 1:
        raise ValueError("max_rss_mb must be positive")

    config = chunk_config or ChunkConfig()
    work = Path(workdir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    index_dir = work / "index"

    generated = False
    generation_seconds: float | None = None
    generated_info: dict[str, Any] | None = None
    if corpus_path is None:
        corpus_file = (work / "corpus.jsonl").resolve()
        queries_file = (work / "queries.jsonl").resolve()
        generation_started = time.perf_counter()
        info = generate_corpus(
            corpus_file,
            queries_file,
            target_chunks=chunks,
            seed=seed,
            chunk_config=config,
        )
        generation_seconds = time.perf_counter() - generation_started
        generated_info = info.to_dict()
        generated = True
    else:
        corpus_file = Path(corpus_path).resolve()
        queries_file = Path(queries_path).resolve()
        if not corpus_file.is_file():
            raise FileNotFoundError(f"corpus file not found: {corpus_file}")

    queries = load_queries(queries_file)
    type_counts = Counter(str(query["query_type"]) for query in queries)
    answerable = sum(1 for query in queries if query["relevant_chunk_ids"])
    negative = len(queries) - answerable

    env = _worker_env(threads)
    shared_embedder_args = _embedder_worker_args(
        embedder_name,
        model_dir=model_dir,
        model_name=model_name,
        threads=threads,
    )

    reset_index_dir(index_dir)
    build_args = [
        "build",
        "--index",
        str(index_dir),
        "--corpus",
        str(corpus_file),
        "--chunk-size",
        str(config.chunk_size),
        "--chunk-overlap",
        str(config.overlap),
        "--chunk-strategy",
        config.strategy,
        "--embed-batch-size",
        str(embed_batch_size),
        "--ingest-batch-chunks",
        str(ingest_batch_chunks),
        "--max-rss-mb",
        str(max_rss_mb),
        *shared_embedder_args,
    ]
    build_payload = _run_worker(build_args, env, max_rss_mb)
    disk = _disk_footprint(index_dir)

    mode_payloads: dict[str, dict[str, Any]] = {}
    rss_by_stage: dict[str, float] = {"build": float(build_payload["peak_rss_mb"])}
    rss_ok = {"build": bool(build_payload["rss_ok"])}
    for mode in modes:
        query_args = [
            "query",
            "--index",
            str(index_dir),
            "--queries",
            str(queries_file),
            "--mode",
            mode,
            "--top-k",
            str(top_k),
            "--candidate-k",
            str(candidate_k),
            "--rrf-k",
            str(rrf_k),
            "--warm-passes",
            str(warm_passes),
            "--max-rss-mb",
            str(max_rss_mb),
        ]
        if mode != "bm25":
            query_args.extend(shared_embedder_args)
        payload = _run_worker(query_args, env, max_rss_mb)
        mode_payloads[mode] = {
            "quality": payload["quality"],
            "open_seconds": payload["open_seconds"],
            "peak_rss_mb": payload["peak_rss_mb"],
            "cold_latency": payload["cold_latency"],
            "warm_latency": payload["warm_latency"],
            "cold_eviction": payload["cold_eviction"],
        }
        rss_by_stage[mode] = float(payload["peak_rss_mb"])
        rss_ok[mode] = bool(payload["rss_ok"])

    stats = build_payload["stats"]
    chunk_total = int(stats["chunks_total"])
    vector_total = int(stats["vectors_total"])
    disk["sqlite_bytes_per_chunk"] = (
        disk["sqlite_bytes"] / chunk_total if chunk_total else 0.0
    )
    disk["dense_bytes_per_vector"] = (
        disk["dense_bytes"] / vector_total if vector_total else 0.0
    )

    all_ok = all(rss_ok.values())
    result: dict[str, Any] = {
        "schema": "tiny-rag-bench-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": _environment_info(threads),
        "config": {
            "embedder": embedder_name,
            "embedder_id": build_payload.get("embedder_id"),
            "model_name": model_name if embedder_name == "onnx" else None,
            "threads": threads,
            "chunk_config": asdict(config),
            "embed_batch_size": embed_batch_size,
            "ingest_batch_chunks": ingest_batch_chunks,
            "top_k": top_k,
            "candidate_k": candidate_k,
            "rrf_k": rrf_k,
            "warm_passes": warm_passes,
            "max_rss_mb": max_rss_mb,
        },
        "corpus": {
            "corpus_path": str(corpus_file),
            "queries_path": str(queries_file),
            "generated": generated,
            "generation_seconds": generation_seconds,
            "generated_info": generated_info,
            "documents": int(stats["docs_total"]),
            "chunks": chunk_total,
            "vectors": vector_total,
            "queries_total": len(queries),
            "queries_answerable": answerable,
            "queries_negative": negative,
            "queries_by_type": dict(sorted(type_counts.items())),
        },
        "build": {
            "seconds": float(build_payload["build_seconds"]),
            "embedder_load_seconds": float(build_payload["embedder_load_seconds"]),
            "peak_rss_mb": float(build_payload["peak_rss_mb"]),
            "stats": stats,
        },
        "disk": disk,
        "modes": mode_payloads,
        "memory_cap": {
            "limit_mb": max_rss_mb,
            "all_ok": all_ok,
            "peak_rss_mb_by_stage": rss_by_stage,
            "rss_ok_by_stage": rss_ok,
        },
        "methodology": {
            "isolation": "build and each query mode run in separate Python subprocesses",
            "cold": (
                "fresh worker process; best-effort POSIX_FADV_DONTNEED on index files "
                "before opening the store; first pass over all queries; includes lazy "
                "mmap and metadata warm-up on early queries"
            ),
            "warm": (
                f"same process after one unmeasured full pass, then {warm_passes} measured "
                "full pass(es) over all queries"
            ),
            "quality_rankings": "retrieval IDs from the cold pass; deterministic across passes",
            "negative_queries": (
                "included in latency passes; excluded from Recall/MRR/nDCG because they have no relevant chunk"
            ),
            "os_cache_caveat": (
                "POSIX_FADV_DONTNEED is best-effort and unprivileged; the OS page cache is not guaranteed empty"
            ),
            "dense_similarity": "cosine over dequantized INT8 vectors, exact brute-force scan",
            "bm25_score": "negated FTS5 bm25() score (higher is better)",
            "rrf": f"1 / ({rrf_k} + rank), rank starts at 1",
            "memory_cap_enforcement": (
                f"parent polls /proc/<pid>/status VmRSS every {int(_RSS_POLL_INTERVAL_S * 1000)} ms "
                "and terminates a worker above max_rss_mb; each worker also reports peak "
                "ru_maxrss and the parent fails after writing results if any stage exceeded the cap"
            ),
        },
    }

    output = Path(out_path).resolve() if out_path is not None else work / "results.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    if enforce_memory_cap and not all_ok:
        failures = ", ".join(
            f"{stage}={rss_by_stage[stage]:.1f} MiB"
            for stage, ok in rss_ok.items()
            if not ok
        )
        raise BenchmarkError(
            f"peak RSS exceeded the {max_rss_mb} MiB cap ({failures}); results were written to {output}"
        )
    return result


def format_summary(result: dict[str, Any]) -> str:
    """Format benchmark metrics and timings as plain text tables."""
    corpus = result["corpus"]
    build = result["build"]
    disk = result["disk"]
    lines: list[str] = []
    lines.append(
        f"Corpus: {corpus['documents']} docs, {corpus['chunks']} chunks, "
        f"{corpus['vectors']} vectors; {corpus['queries_total']} queries "
        f"({corpus['queries_answerable']} answerable, {corpus['queries_negative']} negative)"
    )
    lines.append(
        f"Build: {build['seconds']:.3f} s | peak RSS {build['peak_rss_mb']:.1f} MiB "
        f"(cap {result['memory_cap']['limit_mb']} MiB: "
        f"{'OK' if result['memory_cap']['all_ok'] else 'EXCEEDED'})"
    )
    lines.append(
        f"Disk: SQLite {disk['sqlite_bytes'] / 1048576:.2f} MiB | "
        f"dense mmap {disk['dense_bytes'] / 1048576:.2f} MiB | "
        f"total index {disk['total_bytes'] / 1048576:.2f} MiB"
    )
    lines.append("")
    header = (
        f"{'Mode':<8} {'R@5':>6} {'R@10':>6} {'MRR@10':>7} {'nDCG@10':>8} | "
        f"{'Cold p50/p95/p99 ms':>22} | {'Warm p50/p95/p99 ms':>22} | {'Peak RSS':>10}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for mode in ("bm25", "dense", "hybrid"):
        if mode not in result["modes"]:
            continue
        entry = result["modes"][mode]
        quality = entry["quality"]
        cold = entry["cold_latency"]
        warm = entry["warm_latency"]
        cold_text = f"{cold['p50_ms']:.3f}/{cold['p95_ms']:.3f}/{cold['p99_ms']:.3f}"
        warm_text = f"{warm['p50_ms']:.3f}/{warm['p95_ms']:.3f}/{warm['p99_ms']:.3f}"
        lines.append(
            f"{mode:<8} {quality['recall@5']:>6.3f} {quality['recall@10']:>6.3f} "
            f"{quality['mrr@10']:>7.3f} {quality['ndcg@10']:>8.3f} | "
            f"{cold_text:>22} | {warm_text:>22} | {entry['peak_rss_mb']:>7.1f} MiB"
        )
    return "\n".join(lines)

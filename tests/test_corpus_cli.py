import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from tiny_rag.chunking import chunk_text, content_hash
from tiny_rag.config import ChunkConfig
from tiny_rag.corpus import MIN_GENERATOR_CHUNK_SIZE, generate_corpus
from tiny_rag.data import load_documents, load_queries

ROOT = Path(__file__).resolve().parents[1]


def _run_cli(arguments: list[str]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "tiny_rag", *arguments],
        capture_output=True,
        text=True,
        env=env,
        cwd=ROOT,
    )


def test_generator_ground_truth_aligns_with_chunker_and_has_all_query_types(tmp_path):
    corpus_path = tmp_path / "corpus.jsonl"
    queries_path = tmp_path / "queries.jsonl"
    info = generate_corpus(corpus_path, queries_path, target_chunks=5000, seed=11)

    assert info.target_chunks == 5000
    assert 5000 <= info.chunks <= 5100
    assert info.documents > 500
    assert info.query_types["semantic"] == 30
    assert info.query_types["negative"] == 12
    assert info.query_types["lexical"] > 100
    assert sum(info.query_types.values()) == info.queries

    documents = list(load_documents(corpus_path))
    assert len(documents) == info.documents
    assert len({document.source for document in documents}) == info.documents
    sources = {document.source for document in documents}
    all_chunks: set[str] = set()
    for document in documents:
        for content in chunk_text(
            document.text, chunk_size=900, overlap=150, strategy="sentence"
        ):
            all_chunks.add(content_hash(content))
    assert len(all_chunks) == info.chunks

    queries = load_queries(queries_path)
    assert len(queries) == info.queries
    assert len({query["id"] for query in queries}) == len(queries)
    type_counts = Counter(query["query_type"] for query in queries)
    assert dict(type_counts) == info.query_types

    for query in queries:
        relevant = set(query["relevant_chunk_ids"])
        relevant_sources = set(query["relevant_sources"])
        assert relevant_sources <= sources
        if query["query_type"] == "negative":
            assert not relevant
            assert not relevant_sources
            assert query["answer"] is None
        else:
            assert relevant
            assert relevant <= all_chunks
            assert relevant_sources
            assert isinstance(query["answer"], str) and query["answer"]


def test_load_documents_directory_uses_unique_fallbacks_and_text_titles(tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    (root / "a.jsonl").write_text(
        json.dumps({"text": "first anonymous row"})
        + "\n"
        + json.dumps({"text": "second anonymous row"})
        + "\n",
        encoding="utf-8",
    )
    (root / "guide.md").write_text("# Guide Title\n\nBody text.\n", encoding="utf-8")
    (root / "notes.txt").write_text("Plain title line\n\nMore body.\n", encoding="utf-8")
    documents = {document.source: document for document in load_documents(root)}
    assert set(documents) == {"a.jsonl:1", "a.jsonl:2", "guide.md", "notes.txt"}
    assert documents["a.jsonl:1"].text == "first anonymous row"
    assert documents["a.jsonl:2"].text == "second anonymous row"
    assert documents["a.jsonl:2"].title == "a.jsonl:2"
    assert documents["guide.md"].title == "Guide Title"
    assert documents["notes.txt"].title == "Plain title line"


def test_generator_rejects_invalid_chunking_and_cli_errors_cleanly(tmp_path):
    corpus_path = tmp_path / "corpus.jsonl"
    queries_path = tmp_path / "queries.jsonl"
    with pytest.raises(ValueError, match="chunk_size"):
        generate_corpus(
            corpus_path,
            queries_path,
            target_chunks=5000,
            chunk_config=ChunkConfig(chunk_size=MIN_GENERATOR_CHUNK_SIZE - 1, overlap=10),
        )
    with pytest.raises(ValueError, match="sentence"):
        generate_corpus(
            corpus_path,
            queries_path,
            target_chunks=5000,
            chunk_config=ChunkConfig(
                chunk_size=MIN_GENERATOR_CHUNK_SIZE, overlap=10, strategy="fixed"
            ),
        )
    assert not corpus_path.exists()
    assert not queries_path.exists()

    completed = _run_cli(
        [
            "generate",
            "--out",
            str(corpus_path),
            "--queries",
            str(queries_path),
            "--target-chunks",
            "5000",
            "--chunk-size",
            "180",
            "--chunk-overlap",
            "10",
        ]
    )
    assert completed.returncode == 2
    assert "error:" in completed.stderr
    assert "Traceback" not in completed.stderr
    assert not corpus_path.exists()
    assert not queries_path.exists()


def test_generator_rejects_out_of_range_targets(tmp_path):
    for bad_target in (4999, 25001, 0):
        with pytest.raises(ValueError):
            generate_corpus(
                tmp_path / "corpus.jsonl",
                tmp_path / "queries.jsonl",
                target_chunks=bad_target,
            )


def test_load_queries_rejects_inconsistent_rows(tmp_path):
    bad_negative = tmp_path / "negative.jsonl"
    bad_negative.write_text(
        json.dumps(
            {
                "id": "q1",
                "query": "unanswerable",
                "query_type": "negative",
                "relevant_chunk_ids": ["abc"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_queries(bad_negative)

    bad_positive = tmp_path / "positive.jsonl"
    bad_positive.write_text(
        json.dumps(
            {
                "id": "q1",
                "query": "answerable",
                "query_type": "lexical",
                "relevant_chunk_ids": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_queries(bad_positive)

    bad_type = tmp_path / "type.jsonl"
    bad_type.write_text(
        json.dumps(
            {
                "id": "q1",
                "query": "answerable",
                "query_type": "other",
                "relevant_chunk_ids": ["abc"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_queries(bad_type)


def test_cli_ingest_search_and_bm25_without_onnx_model(tmp_path):
    corpus_path = tmp_path / "mini.jsonl"
    documents = [
        {
            "id": "doc-wal",
            "title": "SQLite WAL checkpoint",
            "text": (
                "A PASSIVE checkpoint copies committed frames into the main database file "
                "without blocking writers. A TRUNCATE checkpoint resets the write-ahead log "
                "after readers finish. Repeated WAL checkpoints move frames to disk in batches."
            ),
        },
        {
            "id": "doc-avx",
            "title": "Haswell SIMD",
            "text": (
                "Haswell processors support AVX2 and FMA3. One 256-bit instruction handles "
                "eight 32-bit floats. FMA3 combines multiply and add in one operation."
            ),
        },
    ]
    corpus_path.write_text(
        "".join(json.dumps(document) + "\n" for document in documents), encoding="utf-8"
    )
    db_dir = tmp_path / "index"
    chunk_args = [
        "--chunk-size",
        "70",
        "--chunk-overlap",
        "10",
        "--chunk-strategy",
        "fixed",
    ]

    ingested = _run_cli(
        [
            "ingest",
            str(corpus_path),
            "--db",
            str(db_dir),
            "--embedder",
            "hash",
            *chunk_args,
            "--embed-batch-size",
            "2",
            "--ingest-batch-chunks",
            "2",
            "--json",
        ]
    )
    assert ingested.returncode == 0, ingested.stderr
    stats = json.loads(ingested.stdout)
    assert stats["docs_indexed"] == 2
    assert stats["chunks_total"] == stats["vectors_total"] > 1

    searched = _run_cli(
        [
            "search",
            "PASSIVE checkpoint WAL frames",
            "--db",
            str(db_dir),
            "--embedder",
            "hash",
            "--mode",
            "hybrid",
            "--top-k",
            "3",
            "--candidate-k",
            "5",
            "--json",
        ]
    )
    assert searched.returncode == 0, searched.stderr
    results = json.loads(searched.stdout)
    assert len(results) == 3
    assert results[0]["source"] == "doc-wal"
    assert results[0]["rank"] == 1

    # BM25-only search must not construct the ONNX embedder or need model files.
    lexical = _run_cli(
        [
            "search",
            "AVX2 FMA3 256-bit",
            "--db",
            str(db_dir),
            "--embedder",
            "onnx",
            "--mode",
            "bm25",
            "--top-k",
            "3",
            "--json",
        ]
    )
    assert lexical.returncode == 0, lexical.stderr
    assert json.loads(lexical.stdout)[0]["source"] == "doc-avx"

    human = _run_cli(
        ["search", "checkpoint WAL", "--db", str(db_dir), "--mode", "bm25", "--top-k", "2"]
    )
    assert human.returncode == 0, human.stderr
    assert "score=" in human.stdout

    rerun = _run_cli(
        [
            "ingest",
            str(corpus_path),
            "--db",
            str(db_dir),
            "--embedder",
            "hash",
            *chunk_args,
            "--json",
        ]
    )
    assert rerun.returncode == 0, rerun.stderr
    rerun_stats = json.loads(rerun.stdout)
    assert rerun_stats["docs_skipped"] == 2
    assert rerun_stats["docs_indexed"] == 0

    broken_dense = _run_cli(
        ["search", "WAL checkpoint", "--db", str(db_dir), "--embedder", "onnx", "--mode", "dense"]
    )
    assert broken_dense.returncode == 2
    assert "error:" in broken_dense.stderr

    rebuilt = _run_cli(
        [
            "ingest",
            str(corpus_path),
            "--db",
            str(db_dir),
            "--embedder",
            "hash",
            *chunk_args,
            "--rebuild",
            "--json",
        ]
    )
    assert rebuilt.returncode == 0, rebuilt.stderr
    assert json.loads(rebuilt.stdout)["docs_indexed"] == 2

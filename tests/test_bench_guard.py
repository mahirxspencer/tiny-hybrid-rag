import json
from pathlib import Path

import pytest

from tiny_rag.bench import BenchmarkError, _run_worker, _worker_env
from tiny_rag.config import ChunkConfig
from tiny_rag.data import Document
from tiny_rag.embedders import DeterministicHashEmbedder
from tiny_rag.store import HybridStore


@pytest.mark.skipif(
    not Path("/proc/self/status").exists(),
    reason="live RSS watchdog reads /proc/<pid>/status",
)
def test_live_rss_watchdog_terminates_worker_above_cap(tmp_path):
    index_dir = tmp_path / "index"
    with HybridStore(
        index_dir,
        DeterministicHashEmbedder(),
        chunk_config=ChunkConfig(chunk_size=100, overlap=10),
        create=True,
    ) as store:
        store.ingest_documents(
            [
                Document(
                    "doc-1",
                    "Checkpoint note",
                    "Passive checkpoint copies frames into the main database file without "
                    "blocking writers. " * 4,
                )
            ],
            ingest_batch_chunks=10,
        )
    queries_path = tmp_path / "queries.jsonl"
    queries_path.write_text(
        json.dumps(
            {
                "id": "q1",
                "query": "checkpoint frames",
                "query_type": "negative",
                "relevant_chunk_ids": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    arguments = [
        "query",
        "--index",
        str(index_dir),
        "--queries",
        str(queries_path),
        "--mode",
        "bm25",
        "--top-k",
        "10",
        "--candidate-k",
        "10",
        "--max-rss-mb",
        "1",
    ]
    with pytest.raises(BenchmarkError) as excinfo:
        _run_worker(arguments, _worker_env(2), max_rss_mb=1)
    message = str(excinfo.value)
    assert "live RSS cap" in message
    assert "1 MiB" in message
    assert "terminated" in message

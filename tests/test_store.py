import numpy as np
import pytest

from tiny_rag.config import ChunkConfig
from tiny_rag.data import Document
from tiny_rag.dense_store import DenseStore
from tiny_rag.embedders import DeterministicHashEmbedder, Embedder
from tiny_rag.errors import IndexConfigMismatch, TinyRagError
from tiny_rag.fusion import reciprocal_rank_fusion
from tiny_rag.store import DENSE_FILENAME, HybridStore

DOCS = [
    Document(
        source="doc-wal",
        title="SQLite WAL checkpoint",
        text=(
            "A PASSIVE checkpoint copies committed WAL frames into the main database file "
            "without blocking writers. A TRUNCATE checkpoint resets the write-ahead log to "
            "zero bytes after readers finish. In WAL mode, readers and writers do not block "
            "each other during ordinary queries. The pager cache keeps hot pages in memory "
            "while the checkpoint queue drains frames to disk. This note also covers busy "
            "timeout settings and page allocation during snapshot rotation."
        ),
    ),
    Document(
        source="doc-asyncio",
        title="Python asyncio event loop",
        text=(
            "asyncio runs many coroutines on a single event loop thread. A coroutine yields "
            "control at each await expression. A blocking call that never awaits freezes "
            "every other task on the loop. CPU-bound work should move to a worker process "
            "instead of occupying the event loop."
        ),
    ),
    Document(
        source="doc-haswell",
        title="Haswell AVX2 and FMA3",
        text=(
            "Haswell processors support AVX2 and FMA3 instructions. One 256-bit vector "
            "instruction processes eight 32-bit floats or thirty-two 8-bit integers. FMA3 "
            "combines a multiply and an add in one operation. These features reduce the "
            "instruction count for vector math on a two-core laptop."
        ),
    ),
]

TINY_CONFIG = ChunkConfig(chunk_size=20, overlap=0, strategy="fixed")
SENTENCE_CONFIG = ChunkConfig(chunk_size=180, overlap=30, strategy="sentence")


class OtherEmbedder(Embedder):
    name = "other"
    dim = 384

    def embed_documents(self, texts, batch_size=None):
        return np.zeros((len(texts), self.dim), dtype=np.float32)


def _fts_integrity(store: HybridStore) -> None:
    store.conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('integrity-check')")


def test_end_to_end_ingest_search_modes_and_rrf(tmp_path):
    index_dir = tmp_path / "index"
    with HybridStore(
        index_dir, DeterministicHashEmbedder(), chunk_config=SENTENCE_CONFIG, create=True
    ) as store:
        stats = store.ingest_documents(
            DOCS, embed_batch_size=2, ingest_batch_chunks=2
        )
        assert stats.docs_indexed == 3
        assert stats.docs_skipped == 0
        assert stats.chunks_total == stats.vectors_total > 3
        assert stats.chunks_added == stats.chunks_total
        assert stats.chunks_removed == 0
        assert stats.batches >= 2
        assert store.meta()["embedder_id"] == "hash:384:v1"
        _fts_integrity(store)

        query = "PASSIVE checkpoint WAL frames (TRUNCATE)"
        for mode in ("bm25", "dense", "hybrid"):
            results = store.search(query, mode=mode, top_k=3, candidate_k=5)
            assert results, mode
            assert results[0].source == "doc-wal", mode
            assert [result.rank for result in results] == list(range(1, len(results) + 1))
            assert all(result.chunk_id and result.content for result in results)

        lexical = store._bm25_search(query, 5)
        dense = store._dense_search(store._embed_query(query), 5)
        expected = reciprocal_rank_fusion(
            [[chunk_id for chunk_id, _ in lexical], [chunk_id for chunk_id, _ in dense]],
            k=60,
        )[:3]
        hybrid = store.search(query, mode="hybrid", top_k=3, candidate_k=5)
        assert [result.chunk_id for result in hybrid] == [chunk_id for chunk_id, _ in expected]
        assert hybrid[0].score == pytest.approx(expected[0][1])

        with pytest.raises(ValueError):
            store.search("   ")
        with pytest.raises(ValueError):
            store.search("x", mode="invalid")
        with pytest.raises(ValueError):
            store.search("x", top_k=5, candidate_k=4)
        with pytest.raises(ValueError):
            store.search("x", top_k=0)

    with HybridStore.open(index_dir, DeterministicHashEmbedder()) as opened:
        dense_result = opened.search(
            "asyncio event loop blocking call", mode="dense", top_k=3, candidate_k=5
        )
        assert dense_result[0].source == "doc-asyncio"
        hybrid_result = opened.search(
            "Haswell AVX2 FMA3 256-bit floats", mode="hybrid", top_k=3, candidate_k=5
        )
        assert hybrid_result[0].source == "doc-haswell"
        assert opened.counts()["chunks"] == opened.counts()["vectors"]

    with HybridStore.open(index_dir, None) as lexical_only:
        results = lexical_only.search("FMA3 AVX2 256-bit", mode="bm25", top_k=3)
        assert results[0].source == "doc-haswell"
        with pytest.raises(TinyRagError):
            lexical_only.search("anything", mode="dense")


def test_dense_scores_match_dequantized_cosine(tmp_path):
    index_dir = tmp_path / "cosine-index"
    embedder = DeterministicHashEmbedder()
    with HybridStore(
        index_dir, embedder, chunk_config=SENTENCE_CONFIG, create=True
    ) as store:
        store.ingest_documents(DOCS, ingest_batch_chunks=10)
        query_vector = embedder.embed_queries(["PASSIVE checkpoint WAL frames"])[0]
        query_unit = query_vector / np.linalg.norm(query_vector)
        hits = store._dense_search(query_vector, limit=5)
        assert len(hits) == 5
        dense = DenseStore(index_dir / DENSE_FILENAME, embedder.dim, readonly=True)
        try:
            for chunk_id, score in hits:
                row = store.conn.execute(
                    "SELECT vec_id, scale, norm FROM vectors WHERE chunk_id = ?", (chunk_id,)
                ).fetchone()
                raw = dense.matrix_for_ids([int(row["vec_id"])])[0]
                dequantized = raw.astype(np.float32) * np.float32(row["scale"])
                expected = float(np.dot(query_unit, dequantized) / row["norm"])
                assert score == pytest.approx(expected, abs=1e-5)
        finally:
            dense.close()


def test_sha256_dedup_incremental_reindex_and_free_slot_reuse(tmp_path):
    index_dir = tmp_path / "tiny-index"
    alpha_a = Document("doc-a", "Alpha", "alpha beta gamma. " * 10)
    alpha_b = Document("doc-b", "Beta", "alpha beta gamma. " * 4)
    delta_a = Document("doc-a", "Alpha", "delta epsilon zeta. " * 10)
    delta_a_renamed = Document("doc-a", "Alpha renamed", "delta epsilon zeta. " * 10)
    omega_b = Document("doc-b", "Beta", "omega sigma tau. " * 4)
    kappa_c = Document("doc-c", "Kappa", "kappa lambda mu. " * 10)

    with HybridStore(
        index_dir, DeterministicHashEmbedder(), chunk_config=TINY_CONFIG, create=True
    ) as store:
        first = store.ingest_documents([alpha_a, alpha_b], ingest_batch_chunks=10)
        assert first.docs_indexed == 2
        assert first.chunks_added == 1, "repeated fixed chunks and the shared doc chunk dedup to one"
        assert first.chunks_reused == 1
        assert first.chunks_total == 1
        assert first.vectors_total == 1
        counts = store.counts()
        assert counts == {"documents": 2, "chunks": 1, "vectors": 1}
        alpha_chunk = store.search("alpha beta gamma", mode="bm25", top_k=5)[0].chunk_id
        old_alpha_vec_id = int(
            store.conn.execute(
                "SELECT vec_id FROM vectors WHERE chunk_id = ?", (alpha_chunk,)
            ).fetchone()[0]
        )
        assert old_alpha_vec_id == 0

        second = store.ingest_documents([alpha_a, alpha_b], ingest_batch_chunks=10)
        assert second.docs_skipped == 2
        assert second.docs_indexed == 0
        assert second.chunks_added == 0
        assert second.chunks_total == 1
        assert second.vectors_total == 1

        third = store.ingest_documents([delta_a], ingest_batch_chunks=10)
        assert third.docs_indexed == 1
        assert third.docs_skipped == 0
        assert third.chunks_added == 1
        assert third.chunks_removed == 0, "alpha chunk is still referenced by doc-b"
        assert third.vectors_removed == 0
        assert store.counts() == {"documents": 2, "chunks": 2, "vectors": 2}
        delta_chunk = store.search("delta epsilon zeta", mode="bm25", top_k=5)[0].chunk_id
        delta_vec_id = int(
            store.conn.execute(
                "SELECT vec_id FROM vectors WHERE chunk_id = ?", (delta_chunk,)
            ).fetchone()[0]
        )
        assert delta_vec_id == 1

        fourth = store.ingest_documents([delta_a_renamed, omega_b], ingest_batch_chunks=10)
        assert fourth.docs_indexed == 2
        assert fourth.chunks_added == 1
        assert fourth.chunks_removed == 1, "alpha chunk becomes orphaned after doc-b moves on"
        assert fourth.vectors_removed == 1
        assert store.counts() == {"documents": 2, "chunks": 2, "vectors": 2}
        assert store.search("alpha beta gamma", mode="bm25", top_k=5) == []
        omega_chunk = store.search("omega sigma tau", mode="bm25", top_k=5)[0].chunk_id
        store_chunks = {
            str(row[0]) for row in store.conn.execute("SELECT chunk_id FROM chunks").fetchall()
        }
        assert store_chunks == {delta_chunk, omega_chunk}
        free_slots = [int(row[0]) for row in store.conn.execute("SELECT slot FROM free_slots")]
        assert free_slots == [old_alpha_vec_id]
        assert (index_dir / DENSE_FILENAME).stat().st_size == 3 * 384
        _fts_integrity(store)

        fifth = store.ingest_documents([kappa_c], ingest_batch_chunks=10)
        assert fifth.chunks_added == 1
        assert fifth.chunks_removed == 0
        kappa_chunk = store.search("kappa lambda mu", mode="bm25", top_k=5)[0].chunk_id
        kappa_vec_id = int(
            store.conn.execute(
                "SELECT vec_id FROM vectors WHERE chunk_id = ?", (kappa_chunk,)
            ).fetchone()[0]
        )
        assert kappa_vec_id == old_alpha_vec_id, "the freed dense slot is reused"
        assert store.conn.execute("SELECT COUNT(*) FROM free_slots").fetchone()[0] == 0
        assert store.counts() == {"documents": 3, "chunks": 3, "vectors": 3}
        # No new dense row was appended when the free slot was reused.
        assert (index_dir / DENSE_FILENAME).stat().st_size == 3 * 384
        assert store.search("kappa lambda mu", mode="dense", top_k=3, candidate_k=5)[0].source == "doc-c"
        _fts_integrity(store)


def test_shared_chunk_survives_reindex_when_readded_in_same_batch(tmp_path):
    index_dir = tmp_path / "shared-index"
    alpha_a = Document("doc-a", "Alpha", "alpha beta gamma. " * 10)
    alpha_b = Document("doc-b", "Beta", "alpha beta gamma. " * 4)
    delta_a = Document("doc-a", "Alpha", "delta epsilon zeta. " * 10)
    alpha_b_retitled = Document("doc-b", "Beta renamed", "alpha beta gamma. " * 4)

    with HybridStore(
        index_dir, DeterministicHashEmbedder(), chunk_config=TINY_CONFIG, create=True
    ) as store:
        store.ingest_documents([alpha_a, alpha_b], ingest_batch_chunks=100)
        assert store.counts()["chunks"] == 1
        stats = store.ingest_documents(
            [delta_a, alpha_b_retitled], ingest_batch_chunks=100
        )
        assert stats.docs_indexed == 2
        assert stats.chunks_added == 1
        assert stats.chunks_removed == 0
        assert stats.chunks_reused == 1
        assert store.counts() == {"documents": 2, "chunks": 2, "vectors": 2}
        alpha_results = store.search("alpha beta gamma", mode="bm25", top_k=5)
        assert [result.source for result in alpha_results] == ["doc-b"]
        delta_results = store.search("delta epsilon zeta", mode="bm25", top_k=5)
        assert delta_results[0].source == "doc-a"
        _fts_integrity(store)


def test_config_validation_empty_ingest_and_bm25_without_embedder(tmp_path):
    index_dir = tmp_path / "validated-index"
    cfg = ChunkConfig(chunk_size=100, overlap=10, strategy="sentence")
    with HybridStore(
        index_dir, DeterministicHashEmbedder(), chunk_config=cfg, create=True
    ) as store:
        stats = store.ingest_documents(
            [Document("empty", "Empty document", "   \n  ")], ingest_batch_chunks=2
        )
        assert stats.docs_total == 1
        assert stats.chunks_total == 0
        assert stats.vectors_total == 0
        for mode in ("bm25", "dense", "hybrid"):
            assert store.search("anything", mode=mode, top_k=5, candidate_k=5) == []

    with pytest.raises(IndexConfigMismatch) as embedder_error:
        HybridStore.open(index_dir, OtherEmbedder())
    assert "other:384:v1" in str(embedder_error.value)

    with pytest.raises(IndexConfigMismatch) as chunk_error:
        HybridStore(
            index_dir,
            DeterministicHashEmbedder(),
            chunk_config=ChunkConfig(chunk_size=120, overlap=10, strategy="sentence"),
            create=True,
        )
    assert "chunk_size" in str(chunk_error.value)

    with HybridStore.open(index_dir, DeterministicHashEmbedder()) as reopened:
        assert reopened.counts() == {"documents": 1, "chunks": 0, "vectors": 0}

    with HybridStore.open(index_dir, None) as lexical_only:
        assert lexical_only.search("anything", mode="bm25", top_k=5) == []
        with pytest.raises(TinyRagError):
            lexical_only.search("anything", mode="dense")
        with pytest.raises(TinyRagError):
            lexical_only.search("anything", mode="hybrid")


def test_duplicate_source_in_one_batch_keeps_last_document_without_orphans(tmp_path):
    index_dir = tmp_path / "duplicate-source-index"
    old_doc = Document("doc-a", "Alpha", "alpha beta gamma. " * 10)
    new_doc = Document("doc-a", "Alpha", "delta epsilon zeta. " * 10)
    with HybridStore(
        index_dir, DeterministicHashEmbedder(), chunk_config=TINY_CONFIG, create=True
    ) as store:
        stats = store.ingest_documents([old_doc, new_doc], ingest_batch_chunks=100)
        assert stats.docs_seen == 2
        assert stats.docs_indexed == 1
        assert stats.docs_skipped == 1
        assert stats.chunks_added == 1
        assert stats.chunks_total == 1
        assert stats.vectors_total == 1
        assert stats.docs_total == 1
        assert store.search("alpha beta gamma", mode="bm25", top_k=5) == []
        assert store.search("delta epsilon zeta", mode="bm25", top_k=5)[0].source == "doc-a"
        assert store.counts() == {"documents": 1, "chunks": 1, "vectors": 1}
        assert store.conn.execute("SELECT COUNT(*) FROM doc_chunks").fetchone()[0] == 1
        _fts_integrity(store)


def test_index_path_must_be_a_directory(tmp_path):
    blocking_file = tmp_path / "not-a-directory"
    blocking_file.write_text("x", encoding="utf-8")
    with pytest.raises(TinyRagError):
        HybridStore(
            blocking_file, DeterministicHashEmbedder(), chunk_config=TINY_CONFIG, create=True
        )


def test_chunks_missing_vectors_are_repaired_on_next_ingest(tmp_path):
    index_dir = tmp_path / "repair-index"
    with HybridStore(
        index_dir, DeterministicHashEmbedder(), chunk_config=SENTENCE_CONFIG, create=True
    ) as store:
        stats = store.ingest_documents([DOCS[0]], ingest_batch_chunks=10)
        assert stats.chunks_total == stats.vectors_total > 0
        # Simulate committed chunk rows whose vector metadata was lost.
        store.conn.execute("DELETE FROM vectors")
        assert store.search("PASSIVE checkpoint", mode="dense", top_k=3, candidate_k=3) == []

        repaired = store.ingest_documents([DOCS[1]], ingest_batch_chunks=10)
        assert repaired.vectors_repaired == stats.chunks_total
        counts = store.counts()
        assert counts["chunks"] == stats.chunks_total + repaired.chunks_added
        assert counts["vectors"] == counts["chunks"]
        dense_results = store.search(
            "PASSIVE checkpoint WAL frames", mode="dense", top_k=3, candidate_k=5
        )
        assert dense_results
        assert dense_results[0].source == "doc-wal"
        _fts_integrity(store)

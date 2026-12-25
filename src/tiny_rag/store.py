"""Hybrid retrieval store: SQLite FTS5 + flat INT8 mmap vectors + RRF."""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .chunking import chunk_text, deduplicate_chunks
from .config import (
    DEFAULT_EMBED_BATCH_SIZE,
    DEFAULT_INGEST_BATCH_CHUNKS,
    DEFAULT_RRF_K,
    SCHEMA_VERSION,
    ChunkConfig,
)
from .data import Document
from .dense_store import DenseStore
from .embedders import Embedder
from .errors import DenseFormatError, IndexConfigMismatch, TinyRagError
from .fusion import reciprocal_rank_fusion
from .quantization import quantize_vector

DB_FILENAME = "rag.sqlite3"
DENSE_FILENAME = "dense.i8"
_INDEX_FILES = (DB_FILENAME, f"{DB_FILENAME}-wal", f"{DB_FILENAME}-shm", DENSE_FILENAME)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    source TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    doc_hash TEXT NOT NULL,
    chunk_count INTEGER NOT NULL,
    indexed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    content_hash TEXT NOT NULL UNIQUE,
    content TEXT NOT NULL,
    word_count INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS doc_chunks (
    source TEXT NOT NULL REFERENCES documents(source) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    chunk_id TEXT NOT NULL REFERENCES chunks(chunk_id),
    PRIMARY KEY (source, seq)
);

CREATE INDEX IF NOT EXISTS idx_doc_chunks_chunk ON doc_chunks(chunk_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    content,
    content='chunks',
    content_rowid='rowid',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, content) VALUES (new.rowid, new.content);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, content) VALUES ('delete', old.rowid, old.content);
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE OF content ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, content) VALUES ('delete', old.rowid, old.content);
    INSERT INTO chunks_fts(rowid, content) VALUES (new.rowid, new.content);
END;

CREATE TABLE IF NOT EXISTS vectors (
    vec_id INTEGER PRIMARY KEY,
    chunk_id TEXT NOT NULL UNIQUE REFERENCES chunks(chunk_id),
    scale REAL NOT NULL,
    norm REAL NOT NULL,
    dim INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS free_slots (
    slot INTEGER PRIMARY KEY
);
"""


@dataclass(frozen=True)
class SearchResult:
    rank: int
    chunk_id: str
    score: float
    source: str
    title: str
    content: str
    seq: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "chunk_id": self.chunk_id,
            "score": self.score,
            "source": self.source,
            "title": self.title,
            "seq": self.seq,
            "content": self.content,
        }


@dataclass
class IngestStats:
    docs_seen: int = 0
    docs_indexed: int = 0
    docs_skipped: int = 0
    chunks_added: int = 0
    chunks_reused: int = 0
    chunks_removed: int = 0
    vectors_added: int = 0
    vectors_repaired: int = 0
    vectors_removed: int = 0
    batches: int = 0
    docs_total: int = 0
    chunks_total: int = 0
    vectors_total: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "docs_seen": self.docs_seen,
            "docs_indexed": self.docs_indexed,
            "docs_skipped": self.docs_skipped,
            "chunks_added": self.chunks_added,
            "chunks_reused": self.chunks_reused,
            "chunks_removed": self.chunks_removed,
            "vectors_added": self.vectors_added,
            "vectors_repaired": self.vectors_repaired,
            "vectors_removed": self.vectors_removed,
            "batches": self.batches,
            "docs_total": self.docs_total,
            "chunks_total": self.chunks_total,
            "vectors_total": self.vectors_total,
        }


@dataclass(frozen=True)
class _PendingDoc:
    source: str
    title: str
    doc_hash: str
    chunks: list[tuple[str, str]]  # (chunk_id, normalized content)


@dataclass
class _VectorIndex:
    vec_ids: np.ndarray
    scales: np.ndarray
    norms: np.ndarray
    chunk_ids: list[str]
    dense: DenseStore


_PreparedVector = tuple[str, np.ndarray, float, float]  # chunk_id, int8, scale, deq norm


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _raw_doc_hash(title: str, text: str) -> str:
    return hashlib.sha256(f"{title}\n{text}".encode("utf-8")).hexdigest()


def extract_fts_tokens(query: str, limit: int = 64) -> list[str]:
    """Extract safe, case-folded tokens for an OR-based FTS5 MATCH query."""
    tokens: list[str] = []
    seen: set[str] = set()
    for raw in re.findall(r"[^\W_]+", query, flags=re.UNICODE):
        token = raw.lower()
        if token in seen:
            continue
        seen.add(token)
        tokens.append(token)
        if len(tokens) >= limit:
            break
    return tokens


def reset_index_dir(index_dir: str | Path) -> list[str]:
    """Remove only tiny-rag index files from a directory, leaving other files."""
    root = Path(index_dir)
    removed: list[str] = []
    for name in _INDEX_FILES:
        path = root / name
        if path.exists():
            path.unlink()
            removed.append(str(path))
    return removed


class HybridStore:
    """SQLite metadata/FTS5 plus a flat memory-mapped INT8 dense store."""

    def __init__(
        self,
        index_dir: str | Path,
        embedder: Embedder | None = None,
        *,
        chunk_config: ChunkConfig | None = None,
        create: bool = False,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> None:
        if not isinstance(rrf_k, int) or rrf_k < 0:
            raise ValueError("rrf_k must be a non-negative integer")
        self.index_dir = Path(index_dir)
        if self.index_dir.exists() and not self.index_dir.is_dir():
            raise TinyRagError(
                f"index path is not a directory: {self.index_dir} (pass a directory via --db)"
            )
        self.db_path = self.index_dir / DB_FILENAME
        self.dense_path = self.index_dir / DENSE_FILENAME
        self.embedder = embedder
        self.chunk_config = chunk_config or ChunkConfig()
        self.rrf_k = rrf_k
        self._vector_cache: _VectorIndex | None = None
        self._dense_writer: DenseStore | None = None
        self._closed = False
        self.dim = int(embedder.dim) if embedder is not None else 0

        if create:
            self.index_dir.mkdir(parents=True, exist_ok=True)
        elif not self.db_path.exists():
            raise FileNotFoundError(
                f"index not found at {self.db_path}; run 'tiny-rag ingest' first"
            )

        self.conn = sqlite3.connect(
            str(self.db_path), isolation_level=None, timeout=5.0
        )
        self.conn.row_factory = sqlite3.Row
        try:
            self._configure_pragmas(create=create)
            if create:
                self._initialize_or_validate()
            else:
                meta = self._read_meta()
                self._validate_meta(meta, embedder=embedder, check_chunks=False)
                self.dim = int(meta["embedder_dim"])
        except BaseException:
            self.conn.close()
            self._closed = True
            raise

    @classmethod
    def open(
        cls,
        index_dir: str | Path,
        embedder: Embedder | None = None,
        *,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> "HybridStore":
        """Open an existing index. ``embedder`` may be None for BM25-only use."""
        return cls(index_dir, embedder=embedder, create=False, rrf_k=rrf_k)

    def _configure_pragmas(self, *, create: bool) -> None:
        self.conn.execute("PRAGMA busy_timeout = 5000")
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA temp_store = MEMORY")
        self.conn.execute("PRAGMA cache_size = -16384")
        self.conn.execute("PRAGMA mmap_size = 268435456")
        self.conn.execute("PRAGMA synchronous = NORMAL")
        if create:
            self.conn.execute("PRAGMA journal_mode = WAL")
            self.conn.execute("PRAGMA wal_autocheckpoint = 1000")

    def _read_meta(self) -> dict[str, str]:
        try:
            rows = self.conn.execute("SELECT key, value FROM meta").fetchall()
        except sqlite3.DatabaseError as exc:
            raise TinyRagError(
                f"{self.db_path} is not a valid tiny-rag index: {exc}"
            ) from exc
        if not rows:
            raise TinyRagError(f"{self.db_path} has no tiny-rag metadata")
        return {str(row["key"]): str(row["value"]) for row in rows}

    def _validate_meta(
        self,
        meta: Mapping[str, str],
        *,
        embedder: Embedder | None,
        check_chunks: bool,
    ) -> None:
        required = {
            "schema_version",
            "embedder_id",
            "embedder_dim",
            "chunk_size",
            "chunk_overlap",
            "chunk_strategy",
        }
        missing = sorted(required - set(meta))
        if missing:
            raise TinyRagError(f"index metadata is incomplete; missing: {', '.join(missing)}")
        if meta["schema_version"] != SCHEMA_VERSION:
            raise IndexConfigMismatch(
                f"index schema version {meta['schema_version']} does not match "
                f"this build's version {SCHEMA_VERSION}; rebuild the index"
            )
        if embedder is not None and (
            meta["embedder_id"] != embedder.identity
            or int(meta["embedder_dim"]) != int(embedder.dim)
        ):
            raise IndexConfigMismatch(
                f"index was built with embedder '{meta['embedder_id']}' "
                f"(dim {meta['embedder_dim']}), but the current embedder is "
                f"'{embedder.identity}' (dim {embedder.dim}). Use the matching "
                "embedder or rebuild the index."
            )
        if check_chunks:
            config = self.chunk_config
            expected = {
                "chunk_size": str(config.chunk_size),
                "chunk_overlap": str(config.overlap),
                "chunk_strategy": config.strategy,
            }
            mismatches = [
                f"{key}: index={meta[key]!r}, current={value!r}"
                for key, value in expected.items()
                if meta[key] != value
            ]
            if mismatches:
                raise IndexConfigMismatch(
                    "index chunking differs from the current settings ("
                    + "; ".join(mismatches)
                    + "). Use matching --chunk-* options or rebuild the index."
                )

    def _initialize_or_validate(self) -> None:
        self.conn.executescript(SCHEMA_SQL)
        now = _utc_now()
        cur = self.conn.cursor()
        cur.execute("BEGIN IMMEDIATE")
        try:
            rows = cur.execute("SELECT key, value FROM meta").fetchall()
            meta = {str(row["key"]): str(row["value"]) for row in rows}
            if not meta:
                if self.embedder is None:
                    raise TinyRagError("creating an index requires an embedder")
                initial = {
                    "schema_version": SCHEMA_VERSION,
                    "embedder_id": self.embedder.identity,
                    "embedder_dim": str(self.embedder.dim),
                    "chunk_size": str(self.chunk_config.chunk_size),
                    "chunk_overlap": str(self.chunk_config.overlap),
                    "chunk_strategy": self.chunk_config.strategy,
                    "created_at": now,
                    "updated_at": now,
                }
                cur.executemany(
                    "INSERT INTO meta(key, value) VALUES (?, ?)", list(initial.items())
                )
                meta = initial
            else:
                self._validate_meta(meta, embedder=self.embedder, check_chunks=True)
            cur.execute("COMMIT")
        except BaseException:
            cur.execute("ROLLBACK")
            raise
        self.dim = int(meta["embedder_dim"])

    # ------------------------------------------------------------------
    # Write path
    # ------------------------------------------------------------------

    def _invalidate_vector_cache(self) -> None:
        if self._vector_cache is not None:
            try:
                self._vector_cache.dense.close()
            except Exception:
                pass
            self._vector_cache = None

    def _close_dense_writer(self) -> None:
        if self._dense_writer is not None:
            self._dense_writer.close()
            self._dense_writer = None

    def _dense_for_write(self) -> DenseStore:
        self._invalidate_vector_cache()
        if self._dense_writer is None:
            self._dense_writer = DenseStore(self.dense_path, self.dim, readonly=False)
        return self._dense_writer

    def _prepare_vectors(
        self, items: Sequence[tuple[str, str]], embed_batch_size: int
    ) -> list[_PreparedVector]:
        if not items:
            return []
        if self.embedder is None:
            raise TinyRagError("embedding vectors requires an embedder")
        chunk_ids = [chunk_id for chunk_id, _ in items]
        texts = [content for _, content in items]
        raw = self.embedder.embed_documents(texts, batch_size=embed_batch_size)
        matrix = np.asarray(raw, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape != (len(items), self.dim):
            raise TinyRagError(
                f"embedder returned shape {matrix.shape}, expected ({len(items)}, {self.dim})"
            )
        if not np.all(np.isfinite(matrix)):
            raise TinyRagError("embedder returned non-finite values")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix = matrix / np.where(norms > 0, norms, 1.0)

        prepared: list[_PreparedVector] = []
        for chunk_id, row in zip(chunk_ids, matrix):
            quantized, scale = quantize_vector(row)
            dequantized = quantized.astype(np.float32) * np.float32(scale)
            dequantized_norm = float(np.linalg.norm(dequantized))
            prepared.append((chunk_id, quantized, scale, dequantized_norm))
        return prepared

    def _insert_prepared_vectors(
        self, cur: sqlite3.Cursor, prepared: Sequence[_PreparedVector]
    ) -> int:
        if not prepared:
            return 0
        dense = self._dense_for_write()
        count = len(prepared)

        free_slots = [
            int(row[0])
            for row in cur.execute(
                "SELECT slot FROM free_slots ORDER BY slot LIMIT ?", (count,)
            ).fetchall()
        ]
        if free_slots:
            cur.executemany(
                "DELETE FROM free_slots WHERE slot = ?", [(slot,) for slot in free_slots]
            )

        remaining = count - len(free_slots)
        new_slots: list[int] = []
        if remaining > 0:
            max_vec = int(
                cur.execute("SELECT COALESCE(MAX(vec_id), -1) FROM vectors").fetchone()[0]
            )
            start = max(dense.rows, max_vec + 1)
            new_slots = list(range(start, start + remaining))
        slots = free_slots + new_slots

        int8_matrix = np.stack([item[1] for item in prepared]).astype(np.int8, copy=False)
        dense.write_rows(slots, int8_matrix)
        cur.executemany(
            "INSERT INTO vectors(vec_id, chunk_id, scale, norm, dim) VALUES (?, ?, ?, ?, ?)",
            [
                (slot, chunk_id, float(scale), float(norm), self.dim)
                for slot, (chunk_id, _q, scale, norm) in zip(slots, prepared)
            ],
        )
        return count

    def _repair_missing_vectors(self, stats: IngestStats, embed_batch_size: int) -> None:
        rows = self.conn.execute(
            """
            SELECT c.chunk_id, c.content
            FROM chunks AS c
            LEFT JOIN vectors AS v ON v.chunk_id = c.chunk_id
            WHERE v.chunk_id IS NULL
            ORDER BY c.rowid
            """
        ).fetchall()
        if not rows:
            return
        items = [(str(row["chunk_id"]), str(row["content"])) for row in rows]
        for start in range(0, len(items), 512):
            part = items[start : start + 512]
            prepared = self._prepare_vectors(part, embed_batch_size)
            cur = self.conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                inserted = self._insert_prepared_vectors(cur, prepared)
                cur.execute("COMMIT")
            except BaseException:
                cur.execute("ROLLBACK")
                raise
            stats.vectors_repaired += inserted
            stats.batches += 1
            self._invalidate_vector_cache()

    def _lookup_doc_hashes(self, sources: Sequence[str]) -> dict[str, str]:
        unique = list(dict.fromkeys(sources))
        found: dict[str, str] = {}
        for start in range(0, len(unique), 400):
            part = unique[start : start + 400]
            placeholders = ",".join("?" for _ in part)
            rows = self.conn.execute(
                f"SELECT source, doc_hash FROM documents WHERE source IN ({placeholders})",
                part,
            ).fetchall()
            for row in rows:
                found[str(row[0])] = str(row[1])
        return found

    def _lookup_existing_chunk_ids(self, chunk_ids: Iterable[str]) -> set[str]:
        unique = list(dict.fromkeys(chunk_ids))
        found: set[str] = set()
        for start in range(0, len(unique), 400):
            part = unique[start : start + 400]
            placeholders = ",".join("?" for _ in part)
            rows = self.conn.execute(
                f"SELECT chunk_id FROM chunks WHERE chunk_id IN ({placeholders})", part
            ).fetchall()
            found.update(str(row[0]) for row in rows)
        return found

    def _flush_docs(
        self,
        pending: Sequence[_PendingDoc],
        stats: IngestStats,
        embed_batch_size: int,
    ) -> None:
        # A source can appear more than once in one batch (for example, two
        # records with the same id in a JSONL file). Last one wins, so stale
        # chunks from an earlier copy in this batch are never committed or
        # orphaned.
        latest: dict[str, _PendingDoc] = {}
        for doc in pending:
            latest[doc.source] = doc
        effective = list(latest.values())
        overridden = len(pending) - len(effective)

        existing_hashes = self._lookup_doc_hashes([doc.source for doc in effective])
        changed = [
            doc for doc in effective if existing_hashes.get(doc.source) != doc.doc_hash
        ]
        stats.docs_skipped += overridden + (len(effective) - len(changed))
        if not changed:
            return

        needed: dict[str, str] = {}
        total_links = 0
        for doc in changed:
            for chunk_id, content in doc.chunks:
                needed.setdefault(chunk_id, content)
                total_links += 1

        existing_chunks = self._lookup_existing_chunk_ids(needed.keys())
        new_chunks = {
            chunk_id: content
            for chunk_id, content in needed.items()
            if chunk_id not in existing_chunks
        }
        prepared = self._prepare_vectors(list(new_chunks.items()), embed_batch_size)
        batch_needed_ids = set(needed.keys())
        now = _utc_now()

        cur = self.conn.cursor()
        cur.execute("BEGIN IMMEDIATE")
        try:
            if new_chunks:
                cur.executemany(
                    "INSERT INTO chunks(chunk_id, content_hash, content, word_count) "
                    "VALUES (?, ?, ?, ?)",
                    [
                        (chunk_id, chunk_id, content, len(content.split()))
                        for chunk_id, content in new_chunks.items()
                    ],
                )
            self._insert_prepared_vectors(cur, prepared)

            for doc in changed:
                old_ids = [
                    str(row[0])
                    for row in cur.execute(
                        "SELECT chunk_id FROM doc_chunks WHERE source = ? ORDER BY seq",
                        (doc.source,),
                    ).fetchall()
                ]
                cur.execute(
                    """
                    INSERT INTO documents(source, title, doc_hash, chunk_count, indexed_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(source) DO UPDATE SET
                        title = excluded.title,
                        doc_hash = excluded.doc_hash,
                        chunk_count = excluded.chunk_count,
                        indexed_at = excluded.indexed_at
                    """,
                    (doc.source, doc.title, doc.doc_hash, len(doc.chunks), now),
                )
                cur.execute("DELETE FROM doc_chunks WHERE source = ?", (doc.source,))
                if doc.chunks:
                    cur.executemany(
                        "INSERT INTO doc_chunks(source, seq, chunk_id) VALUES (?, ?, ?)",
                        [
                            (doc.source, seq, chunk_id)
                            for seq, (chunk_id, _content) in enumerate(doc.chunks)
                        ],
                    )

                new_ids = {chunk_id for chunk_id, _content in doc.chunks}
                for old_id in old_ids:
                    if old_id in new_ids or old_id in batch_needed_ids:
                        continue
                    still_used = cur.execute(
                        "SELECT 1 FROM doc_chunks WHERE chunk_id = ? LIMIT 1", (old_id,)
                    ).fetchone()
                    if still_used is not None:
                        continue
                    vec_row = cur.execute(
                        "SELECT vec_id FROM vectors WHERE chunk_id = ?", (old_id,)
                    ).fetchone()
                    if vec_row is not None:
                        cur.execute("DELETE FROM vectors WHERE chunk_id = ?", (old_id,))
                        cur.execute(
                            "INSERT OR IGNORE INTO free_slots(slot) VALUES (?)",
                            (int(vec_row[0]),),
                        )
                        stats.vectors_removed += 1
                    cur.execute("DELETE FROM chunks WHERE chunk_id = ?", (old_id,))
                    stats.chunks_removed += 1

            cur.execute(
                "INSERT INTO meta(key, value) VALUES ('updated_at', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (now,),
            )
            cur.execute("COMMIT")
        except BaseException:
            cur.execute("ROLLBACK")
            raise

        stats.docs_indexed += len(changed)
        stats.chunks_added += len(new_chunks)
        stats.chunks_reused += total_links - len(new_chunks)
        stats.vectors_added += len(prepared)
        stats.batches += 1
        self._invalidate_vector_cache()

    def _refresh_totals(self, stats: IngestStats) -> None:
        stats.docs_total = int(self.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
        stats.chunks_total = int(self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        stats.vectors_total = int(self.conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0])

    def ingest_documents(
        self,
        documents: Iterable[Document],
        *,
        embed_batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
        ingest_batch_chunks: int = DEFAULT_INGEST_BATCH_CHUNKS,
        optimize: bool = True,
    ) -> IngestStats:
        """Ingest or incrementally re-index documents in batched transactions."""
        if self.embedder is None:
            raise TinyRagError("ingesting documents requires an embedder")
        if not isinstance(embed_batch_size, int) or embed_batch_size < 1:
            raise ValueError("embed_batch_size must be a positive integer")
        if not isinstance(ingest_batch_chunks, int) or ingest_batch_chunks < 1:
            raise ValueError("ingest_batch_chunks must be a positive integer")

        stats = IngestStats()
        self._repair_missing_vectors(stats, embed_batch_size)

        pending: list[_PendingDoc] = []
        pending_chunks = 0

        def flush() -> None:
            nonlocal pending, pending_chunks
            if not pending:
                return
            self._flush_docs(pending, stats, embed_batch_size)
            pending = []
            pending_chunks = 0

        config = self.chunk_config
        for doc in documents:
            if not isinstance(doc, Document):
                raise TypeError("ingest_documents expects Document objects")
            stats.docs_seen += 1
            raw_chunks = chunk_text(
                doc.text,
                chunk_size=config.chunk_size,
                overlap=config.overlap,
                strategy=config.strategy,
            )
            unique_chunks = deduplicate_chunks(raw_chunks)
            pending.append(
                _PendingDoc(
                    source=doc.source,
                    title=doc.title,
                    doc_hash=_raw_doc_hash(doc.title, doc.text),
                    chunks=unique_chunks,
                )
            )
            pending_chunks += len(unique_chunks)
            if pending_chunks >= ingest_batch_chunks or len(pending) >= 512:
                flush()
        flush()

        self._refresh_totals(stats)
        did_write = stats.docs_indexed > 0 or stats.vectors_repaired > 0
        if optimize and (stats.chunks_added > 0 or stats.chunks_removed > 0):
            self.conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('optimize')")
        if did_write:
            self.conn.execute("PRAGMA optimize")
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        self._close_dense_writer()
        self._invalidate_vector_cache()
        return stats

    # ------------------------------------------------------------------
    # Read path
    # ------------------------------------------------------------------

    def _load_vector_index(self) -> _VectorIndex:
        if self._vector_cache is not None:
            return self._vector_cache
        self._close_dense_writer()

        rows = self.conn.execute(
            "SELECT vec_id, chunk_id, scale, norm FROM vectors ORDER BY vec_id"
        ).fetchall()
        dense = DenseStore(self.dense_path, self.dim, readonly=True)
        if rows:
            vec_ids = np.asarray([int(row["vec_id"]) for row in rows], dtype=np.int64)
            max_vec = int(vec_ids.max())
            if dense.rows <= max_vec:
                dense.close()
                raise DenseFormatError(
                    f"dense file has {dense.rows} rows but metadata references vector slot {max_vec}"
                )
            scales = np.asarray([float(row["scale"]) for row in rows], dtype=np.float32)
            norms = np.asarray([float(row["norm"]) for row in rows], dtype=np.float32)
            chunk_ids = [str(row["chunk_id"]) for row in rows]
        else:
            vec_ids = np.empty(0, dtype=np.int64)
            scales = np.empty(0, dtype=np.float32)
            norms = np.empty(0, dtype=np.float32)
            chunk_ids = []
        self._vector_cache = _VectorIndex(
            vec_ids=vec_ids,
            scales=scales,
            norms=norms,
            chunk_ids=chunk_ids,
            dense=dense,
        )
        return self._vector_cache

    def _bm25_search(self, query: str, limit: int) -> list[tuple[str, float]]:
        if limit <= 0:
            return []
        tokens = extract_fts_tokens(query)
        if not tokens:
            return []
        match_query = " OR ".join(f'"{token}"' for token in tokens)
        try:
            rows = self.conn.execute(
                """
                SELECT c.chunk_id AS chunk_id, bm25(chunks_fts) AS score
                FROM chunks_fts
                JOIN chunks AS c ON c.rowid = chunks_fts.rowid
                WHERE chunks_fts MATCH ?
                ORDER BY bm25(chunks_fts) ASC, c.chunk_id ASC
                LIMIT ?
                """,
                (match_query, int(limit)),
            ).fetchall()
        except sqlite3.OperationalError as exc:
            raise TinyRagError(f"FTS5 query failed: {exc}") from exc
        # FTS5 bm25() is lower-is-better; negate it so every mode reports higher-is-better.
        return [(str(row["chunk_id"]), -float(row["score"])) for row in rows]

    def _dense_search(
        self, query_vector: np.ndarray, limit: int
    ) -> list[tuple[str, float]]:
        if limit <= 0:
            return []
        cache = self._load_vector_index()
        count = len(cache.chunk_ids)
        if count == 0:
            return []
        query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if query.shape[0] != self.dim:
            raise TinyRagError(
                f"query vector has dimension {query.shape[0]}, expected {self.dim}"
            )
        norm = float(np.linalg.norm(query))
        if norm == 0.0:
            return []
        query = query / norm

        scores = np.empty(count, dtype=np.float32)
        block_size = 4096
        for start in range(0, count, block_size):
            end = min(count, start + block_size)
            raw_block = cache.dense.matrix_for_ids(cache.vec_ids[start:end])
            # Factor the per-vector scale out of the dot product:
            # (scale * int8) . q == scale * (int8 . q). This avoids allocating
            # and multiplying a scaled float32 copy of every vector dimension.
            block_scores = raw_block.astype(np.float32) @ query
            block_scores *= cache.scales[start:end]
            block_norms = cache.norms[start:end]
            block_scores = np.divide(
                block_scores,
                block_norms,
                out=np.zeros_like(block_scores),
                where=block_norms > 0,
            )
            scores[start:end] = block_scores

        top = min(int(limit), count)
        order = np.argsort(-scores, kind="stable")[:top]
        return [(cache.chunk_ids[int(index)], float(scores[int(index)])) for index in order]

    def _hydrate(self, hits: Sequence[tuple[str, float]]) -> list[SearchResult]:
        if not hits:
            return []
        chunk_ids = [chunk_id for chunk_id, _ in hits]
        unique_ids = list(dict.fromkeys(chunk_ids))
        placeholders = ",".join("?" for _ in unique_ids)
        rows = self.conn.execute(
            f"""
            SELECT dc.chunk_id AS chunk_id, dc.source AS source, dc.seq AS seq,
                   d.title AS title, c.content AS content
            FROM doc_chunks AS dc
            JOIN documents AS d ON d.source = dc.source
            JOIN chunks AS c ON c.chunk_id = dc.chunk_id
            WHERE dc.chunk_id IN ({placeholders})
            ORDER BY dc.chunk_id ASC, dc.source ASC, dc.seq ASC
            """,
            unique_ids,
        ).fetchall()
        metadata: dict[str, sqlite3.Row] = {}
        for row in rows:
            metadata.setdefault(str(row["chunk_id"]), row)

        results: list[SearchResult] = []
        rank = 1
        for chunk_id, score in hits:
            row = metadata.get(chunk_id)
            if row is None:
                continue
            results.append(
                SearchResult(
                    rank=rank,
                    chunk_id=chunk_id,
                    score=float(score),
                    source=str(row["source"]),
                    title=str(row["title"]),
                    content=str(row["content"]),
                    seq=int(row["seq"]),
                )
            )
            rank += 1
        return results

    def search(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        top_k: int = 10,
        candidate_k: int = 50,
    ) -> list[SearchResult]:
        """Search with ``bm25``, ``dense``, or ``hybrid`` (RRF) mode."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if mode not in {"bm25", "dense", "hybrid"}:
            raise ValueError("mode must be 'bm25', 'dense', or 'hybrid'")
        if not isinstance(top_k, int) or top_k < 1 or top_k > 1000:
            raise ValueError("top_k must be between 1 and 1000")
        if not isinstance(candidate_k, int) or candidate_k < top_k:
            raise ValueError("candidate_k must be an integer >= top_k")

        if mode == "bm25":
            hits = self._bm25_search(query, top_k)
        elif mode == "dense":
            if self.embedder is None:
                raise TinyRagError("dense search requires an embedder")
            query_vector = self._embed_query(query)
            hits = self._dense_search(query_vector, top_k)
        else:
            lexical_hits = self._bm25_search(query, candidate_k)
            if self.embedder is None:
                raise TinyRagError("hybrid search requires an embedder")
            query_vector = self._embed_query(query)
            dense_hits = self._dense_search(query_vector, candidate_k)
            fused = reciprocal_rank_fusion(
                [
                    [chunk_id for chunk_id, _ in lexical_hits],
                    [chunk_id for chunk_id, _ in dense_hits],
                ],
                k=self.rrf_k,
            )
            hits = fused[:top_k]

        return self._hydrate(hits)

    def _embed_query(self, query: str) -> np.ndarray:
        if self.embedder is None:
            raise TinyRagError("query embedding requires an embedder")
        vectors = self.embedder.embed_queries([query], batch_size=1)
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape != (1, self.dim):
            raise TinyRagError(
                f"embedder returned query shape {matrix.shape}, expected (1, {self.dim})"
            )
        return matrix[0]

    def meta(self) -> dict[str, str]:
        return self._read_meta()

    def counts(self) -> dict[str, int]:
        return {
            "documents": int(self.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]),
            "chunks": int(self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]),
            "vectors": int(self.conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._invalidate_vector_cache()
        self._close_dense_writer()
        self.conn.close()
        self._closed = True

    def __enter__(self) -> "HybridStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

"""Synthetic + curated technical QA corpus and ground-truth query generator.

The corpus has three layers:
  * 30 hand-written technical facts, each with a lexical query and a semantic
    paraphrase query whose target chunk is known by construction.
  * Templated technical runbooks scaled until the requested chunk target is met;
    every 12th runbook carries two tuning facts with exact-term lexical queries.
  * A fixed set of unanswerable negative-distractor queries (empty relevance).

Chunk IDs are computed with the same chunker the indexer uses. Generate and
ingest with identical chunking options so the ground truth stays aligned.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .chunking import chunk_text, deduplicate_chunks, normalize_text
from .config import (
    DEFAULT_SEED,
    DEFAULT_TARGET_CHUNKS,
    MAX_CORPUS_CHUNKS,
    MIN_CORPUS_CHUNKS,
    ChunkConfig,
)


@dataclass(frozen=True)
class CuratedFact:
    key: str
    title: str
    fact: str
    lexical_query: str
    semantic_query: str


CURATED_FACTS: tuple[CuratedFact, ...] = (
    CuratedFact(
        key="wal-checkpoint",
        title="SQLite WAL checkpoint behavior",
        fact=(
            "In SQLite WAL mode, a PASSIVE checkpoint copies committed frames into the main "
            "database file without blocking writers, and a TRUNCATE checkpoint also resets "
            "the write-ahead log to zero bytes after readers finish."
        ),
        lexical_query="SQLite WAL PASSIVE TRUNCATE checkpoint zero bytes readers writers",
        semantic_query=(
            "How can completed changes be moved back into the main file and the side log "
            "emptied without stopping concurrent writers?"
        ),
    ),
    CuratedFact(
        key="fts5-bm25-direction",
        title="SQLite FTS5 BM25 score direction",
        fact=(
            "SQLite FTS5 bm25() returns a smaller value for a better match, so the usual query "
            "orders results by bm25(table) in ascending order."
        ),
        lexical_query="FTS5 bm25() ascending order smaller value better match",
        semantic_query=(
            "Why does listing a full-text rank from lowest to highest put the strongest hit first?"
        ),
    ),
    CuratedFact(
        key="rrf-formula",
        title="Reciprocal Rank Fusion weights",
        fact=(
            "Reciprocal Rank Fusion scores a document by summing 1 / (k + rank) across ranked "
            "lists; with k = 60, a first-place vote is worth 1/61 and a tenth-place vote is worth 1/70."
        ),
        lexical_query=(
            "Reciprocal Rank Fusion 1 / (k + rank) k = 60 1/61 1/70 tenth-place vote"
        ),
        semantic_query=(
            "How do you combine leaderboards from two search systems using only the positions "
            "of each item?"
        ),
    ),
    CuratedFact(
        key="int8-symmetric",
        title="Symmetric INT8 quantization rule",
        fact=(
            "Symmetric INT8 quantization computes one scale per vector as max(abs(x)) / 127, "
            "stores every coordinate rounded to [-127, 127], and reconstructs a value by "
            "multiplying the stored integer by that scale."
        ),
        lexical_query=(
            "symmetric INT8 quantization scale max(abs(x)) / 127 [-127, 127] coordinate"
        ),
        semantic_query=(
            "How can a list of decimals be squeezed into one byte per number while keeping a "
            "single multiplier to restore its size?"
        ),
    ),
    CuratedFact(
        key="mmap-major-fault",
        title="Memory-mapped file major page fault",
        fact=(
            "When a process reads a memory-mapped file page that is absent from the page cache, "
            "the kernel raises a major page fault, reads the page from disk, and maps it into "
            "the process page tables."
        ),
        lexical_query=(
            "memory-mapped file major page fault page cache kernel page tables disk"
        ),
        semantic_query=(
            "What happens the first time software touches a mapped region that is missing from RAM?"
        ),
    ),
    CuratedFact(
        key="haswell-avx2",
        title="Haswell AVX2 and FMA3 width",
        fact=(
            "Haswell processors support AVX2 and FMA3, so one 256-bit vector instruction can "
            "process eight 32-bit floats or thirty-two 8-bit integers, and FMA3 combines a "
            "multiply and an add in one operation."
        ),
        lexical_query=(
            "Haswell AVX2 FMA3 256-bit eight 32-bit floats thirty-two 8-bit integers"
        ),
        semantic_query=(
            "Which wide-instruction features in a fourth-generation Core chip let it do eight "
            "decimal calculations or thirty-two small integers at once?"
        ),
    ),
    CuratedFact(
        key="fadvise-dontneed",
        title="Linux POSIX_FADV_DONTNEED limits",
        fact=(
            "The POSIX_FADV_DONTNEED advice asks Linux to drop clean cached pages for a file, "
            "but mapped pages and dirty pages are not evicted immediately, so it is only a "
            "best-effort hint."
        ),
        lexical_query=(
            "POSIX_FADV_DONTNEED Linux drop clean cached pages mapped dirty pages best-effort hint"
        ),
        semantic_query=(
            "Can an application politely tell the kernel to forget a file it just read without "
            "special privileges?"
        ),
    ),
    CuratedFact(
        key="fts5-external-content",
        title="FTS5 external-content delete trigger",
        fact=(
            "An FTS5 external-content table stores only the inverted index and reads document "
            "text from the content table by rowid, so delete triggers must pass the old column "
            "values to the special delete command."
        ),
        lexical_query=(
            "FTS5 external-content table inverted index content table rowid delete triggers "
            "old column values"
        ),
        semantic_query=(
            "Why must a full-text index that borrows another table's rows keep the previous "
            "words when removing an entry?"
        ),
    ),
    CuratedFact(
        key="btree-split",
        title="SQLite B-tree page split propagation",
        fact=(
            "When a SQLite B-tree leaf page overflows, it splits into two pages and promotes a "
            "separator key to the parent; if the parent is also full, the split propagates "
            "upward and can add a new root level."
        ),
        lexical_query=(
            "SQLite B-tree leaf page overflows splits separator key parent root level"
        ),
        semantic_query=(
            "What happens in a balanced search tree when an inserted key leaves no room in a node?"
        ),
    ),
    CuratedFact(
        key="lsm-compaction",
        title="LSM-tree memtable and compaction",
        fact=(
            "An LSM-tree writes incoming records to an in-memory memtable and flushes sorted "
            "immutable runs to disk; compaction merges those runs and discards overwritten keys "
            "and tombstones to reclaim space."
        ),
        lexical_query=(
            "LSM-tree memtable immutable runs disk compaction overwritten keys tombstones "
            "reclaim space"
        ),
        semantic_query=(
            "How does a write-optimized store clean up its many sorted files and recover room "
            "from deleted records?"
        ),
    ),
    CuratedFact(
        key="bloom-filter-fpr",
        title="Bloom filter false-positive probability",
        fact=(
            "A Bloom filter with m bits, n inserted keys, and k hash functions has an approximate "
            "false-positive probability of (1 - e^(-kn/m))^k and never returns a false negative "
            "unless bits are lost."
        ),
        lexical_query=(
            "Bloom filter m bits n inserted keys k hash functions false-positive probability "
            "false negative"
        ),
        semantic_query=(
            "What formula predicts how often a compact membership sketch says yes for an absent item?"
        ),
    ),
    CuratedFact(
        key="tcp-slow-start",
        title="TCP slow start window growth",
        fact=(
            "TCP slow start increases the congestion window by about one segment for each "
            "acknowledged segment, so the window doubles every round-trip time until it reaches "
            "the slow-start threshold or a loss signal."
        ),
        lexical_query=(
            "TCP slow start congestion window acknowledged segment doubles round-trip time "
            "slow-start threshold loss signal"
        ),
        semantic_query=(
            "How does a sender quickly probe for available network capacity at the beginning "
            "of a connection?"
        ),
    ),
    CuratedFact(
        key="tls13-handshake",
        title="TLS 1.3 handshake round trips",
        fact=(
            "A TLS 1.3 handshake needs one round trip before application data because the "
            "client's first flight already carries key shares, and resumption with a pre-shared "
            "key can reach zero round-trip time."
        ),
        lexical_query=(
            "TLS 1.3 handshake one round trip client first flight key shares pre-shared key "
            "zero round-trip time"
        ),
        semantic_query="Why can modern encrypted connections send data sooner than older ones?",
    ),
    CuratedFact(
        key="python-gil",
        title="CPython global interpreter lock",
        fact=(
            "CPython's global interpreter lock allows only one thread at a time to execute "
            "Python bytecode, so CPU-bound threads do not run in parallel, while I/O-bound work "
            "and many C extensions release the lock."
        ),
        lexical_query=(
            "CPython global interpreter lock one thread Python bytecode CPU-bound threads "
            "I/O-bound C extensions release"
        ),
        semantic_query=(
            "Why do extra threads fail to speed up pure number crunching in the standard "
            "Python runtime?"
        ),
    ),
    CuratedFact(
        key="git-packfile-delta",
        title="Git packfile delta chains",
        fact=(
            "Git first stores loose objects compressed with zlib, then packs them into a single "
            "file using delta chains so a new object records only the differences from a "
            "similar base object."
        ),
        lexical_query=(
            "Git loose objects zlib packfile delta chains new object differences similar base object"
        ),
        semantic_query=(
            "How does version control avoid storing a complete copy of every similar file revision?"
        ),
    ),
    CuratedFact(
        key="raid5-rebuild",
        title="RAID 5 parity and rebuild risk",
        fact=(
            "RAID 5 stripes data and parity across at least three disks; one disk can fail "
            "without data loss, but rebuilding a large array is slow and a second failure "
            "during rebuild destroys the array."
        ),
        lexical_query=(
            "RAID 5 stripes data parity three disks fail rebuild second failure destroys array"
        ),
        semantic_query=(
            "What is the risk of using single-parity disk striping with very large drives?"
        ),
    ),
    CuratedFact(
        key="crc32-vs-sha256",
        title="CRC32 versus SHA-256 checksums",
        fact=(
            "CRC32 detects accidental burst errors with a 32-bit checksum, while SHA-256 "
            "produces a 256-bit cryptographic digest designed to resist deliberate collisions."
        ),
        lexical_query=(
            "CRC32 accidental burst errors 32-bit checksum SHA-256 256-bit cryptographic digest "
            "deliberate collisions"
        ),
        semantic_query=(
            "When should integrity checking use a fast linear code instead of a "
            "security-focused fingerprint?"
        ),
    ),
    CuratedFact(
        key="mvcc-snapshots",
        title="MVCC snapshot isolation and vacuum",
        fact=(
            "In MVCC, each transaction reads a consistent snapshot of rows while writers create "
            "new row versions, so readers never block writers and writers never block readers; "
            "vacuum removes versions that no snapshot can see."
        ),
        lexical_query=(
            "MVCC transaction consistent snapshot rows writers new versions readers block "
            "vacuum removes"
        ),
        semantic_query=(
            "How can a database show one user an unchanged view while another user edits the "
            "same row?"
        ),
    ),
    CuratedFact(
        key="dns-ttl-cache",
        title="DNS resolver TTL caching",
        fact=(
            "A DNS resolver caches each answer for its TTL in seconds, so a record change is "
            "invisible to clients that already hold the old answer until the TTL expires."
        ),
        lexical_query=(
            "DNS resolver caches answer TTL seconds record change old answer expires clients"
        ),
        semantic_query=(
            "Why does a moved website keep sending some visitors to the old address for an hour?"
        ),
    ),
    CuratedFact(
        key="http2-hol",
        title="HTTP/2 TCP head-of-line blocking",
        fact=(
            "HTTP/2 multiplexes streams over one TCP connection, but a lost TCP packet still "
            "stalls every stream on that connection because TCP delivers bytes in order; QUIC "
            "avoids this by making streams independent."
        ),
        lexical_query=(
            "HTTP/2 multiplexes streams TCP connection lost packet stalls QUIC independent "
            "bytes in order"
        ),
        semantic_query=(
            "Why can one missing network packet freeze several requests that share a single "
            "encrypted channel?"
        ),
    ),
    CuratedFact(
        key="cache-line-false-sharing",
        title="CPU cache line false sharing",
        fact=(
            "A CPU cache line on x86-64 is 64 bytes, so an array of 64-bit integers brings "
            "eight neighbors into cache together; false sharing occurs when two cores write "
            "different variables in the same line."
        ),
        lexical_query=(
            "x86-64 CPU cache line 64 bytes 64-bit integers eight neighbors false sharing two cores"
        ),
        semantic_query=(
            "Why do threads writing unrelated counters sometimes slow each other down?"
        ),
    ),
    CuratedFact(
        key="tlb-huge-pages",
        title="TLB misses and huge pages",
        fact=(
            "A translation lookaside buffer caches virtual-to-physical page translations; a TLB "
            "miss forces a page-table walk, and huge pages reduce misses by covering more memory "
            "per entry."
        ),
        lexical_query=(
            "translation lookaside buffer virtual-to-physical page translations TLB miss "
            "page-table walk huge pages"
        ),
        semantic_query=(
            "What hardware shortcut avoids repeating address lookups for every memory access, "
            "and how do larger pages help it?"
        ),
    ),
    CuratedFact(
        key="asyncio-blocking",
        title="asyncio event loop blocking",
        fact=(
            "asyncio runs many coroutines on one event loop thread; a coroutine yields control "
            "at each await, so a blocking call that never awaits freezes every other task."
        ),
        lexical_query=(
            "asyncio coroutines event loop thread await blocking call freezes tasks"
        ),
        semantic_query=(
            "Why does one slow synchronous function stop an entire cooperative server?"
        ),
    ),
    CuratedFact(
        key="overlayfs-copy-up",
        title="OverlayFS copy-up behavior",
        fact=(
            "OverlayFS presents a merged view of read-only image layers and a writable upper "
            "layer; changing a file triggers copy-up, which copies the whole file into the "
            "upper layer before the write."
        ),
        lexical_query=(
            "OverlayFS merged view read-only image layers writable upper layer copy-up whole "
            "file write"
        ),
        semantic_query=(
            "Why does editing one small file inside a container sometimes duplicate a much "
            "larger file?"
        ),
    ),
    CuratedFact(
        key="onnx-thread-tuning",
        title="ONNX Runtime CPU thread settings",
        fact=(
            "ONNX Runtime chooses CPU parallelism with intra_op_num_threads for work inside one "
            "operator and inter_op_num_threads for independent graph branches; on a two-core "
            "laptop, setting both high causes oversubscription."
        ),
        lexical_query=(
            "ONNX Runtime intra_op_num_threads inter_op_num_threads independent graph branches "
            "two-core laptop oversubscription"
        ),
        semantic_query=(
            "Which settings stop an inference library from creating more worker threads than a "
            "small processor can use?"
        ),
    ),
    CuratedFact(
        key="int8-error-bound",
        title="INT8 quantization error bound",
        fact=(
            "Rounding every component to INT8 adds at most half a quantization step of error "
            "per coordinate; for a unit-normalized vector the worst-case coordinate error is "
            "1 / 254 when the largest magnitude is near one."
        ),
        lexical_query=(
            "Rounding INT8 half quantization step error coordinate unit-normalized vector "
            "worst-case 1 / 254 largest magnitude"
        ),
        semantic_query=(
            "How large can the distortion be in each dimension after reducing a unit vector to "
            "eight-bit storage?"
        ),
    ),
    CuratedFact(
        key="wal-recovery",
        title="Write-ahead log crash recovery",
        fact=(
            "A write-ahead log appends redo records and flushes them before dirty data pages "
            "reach disk, so after a crash recovery can replay committed changes that were not "
            "yet checkpointed."
        ),
        lexical_query=(
            "write-ahead log appends redo records flushes dirty data pages disk crash recovery "
            "replay committed changes checkpointed"
        ),
        semantic_query=(
            "How does a database rebuild recent changes after power loss if data pages were "
            "still incomplete?"
        ),
    ),
    CuratedFact(
        key="content-addressed-dedup",
        title="Content-addressed chunk deduplication",
        fact=(
            "Content-addressed deduplication hashes normalized chunk text with SHA-256 and "
            "stores one copy per digest, so repeated passages share a single lexical index row "
            "and a single dense vector."
        ),
        lexical_query=(
            "content-addressed deduplication hashes normalized chunk text SHA-256 one copy "
            "digest repeated passages lexical index dense vector"
        ),
        semantic_query=(
            "How can an index avoid paying to store and encode the same paragraph twice?"
        ),
    ),
    CuratedFact(
        key="flat-ann-tradeoff",
        title="Flat dense index versus ANN methods",
        fact=(
            "A flat dense index compares the query with every stored vector, which gives exact "
            "answers but scales linearly; IVF, HNSW, and product quantization trade a little "
            "recall or memory for much faster search."
        ),
        lexical_query=(
            "flat dense index exact answers scales linearly IVF HNSW product quantization "
            "recall memory faster search"
        ),
        semantic_query=(
            "What is the cost of checking every embedding instead of using a graph or coarse "
            "clusters?"
        ),
    ),
    CuratedFact(
        key="page-cache-warmth",
        title="Linux page cache and warm scans",
        fact=(
            "The Linux page cache keeps recently read file blocks in free RAM, so a second scan "
            "of an index is much faster than the first unless memory pressure or cache eviction "
            "removes those pages."
        ),
        lexical_query=(
            "Linux page cache recently read file blocks free RAM second scan index cache "
            "eviction memory pressure"
        ),
        semantic_query=(
            "Why does running the same report twice often cost far less the second time?"
        ),
    ),
)


NEGATIVE_QUERIES: tuple[str, ...] = (
    "What is the default compression level for the Zephyr-9 quantum WAL codec in SQLite 4.0?",
    "Which flux_capacitor_cache setting tunes the BGE tokenizer on RISC-V?",
    "How many bytes is a 128-bit CRC64 checksum in the RAID 6 parity header?",
    "What does the tiny_rag_teleport() function return for a negative HNSW seed?",
    "Which port does the built-in Tesseract-OCR plugin listen on in ONNX Runtime 9?",
    "What is the maximum chunk count of the Lucene 12.0 sandbox?",
    "How do you configure Kerberos ticket delegation for the SQLite FTS6 extension?",
    "What is the default swap size for a WasmEdge Kubernetes operator on ARM32?",
    "Which HTTP/4 frame type carries compressed JPEG thumbnails over raw UDP?",
    "How does the Apollo 18 guidance computer schedule GPU tensor cores?",
    "What is the mmap_color_depth flag for NVMe-oF optical drives?",
    "Which YAML key enables Byzantine fault tolerance in the Redis 9 filesystem driver?",
)


@dataclass(frozen=True)
class DomainSpec:
    label: str
    components: tuple[str, ...]
    params: tuple[tuple[str, str], ...]
    metrics: tuple[str, ...]
    scenarios: tuple[str, ...]
    profiles: tuple[str, ...]


DOMAIN_SPECS: dict[str, DomainSpec] = {
    "sqlite": DomainSpec(
        label="SQLite storage",
        components=(
            "WAL index",
            "pager cache",
            "FTS5 segment",
            "checkpoint queue",
            "page allocator",
            "query planner",
            "B-tree leaf",
            "freelist trunk",
        ),
        params=(
            ("checkpoint_batch", "frames"),
            ("busy_timeout_ms", "ms"),
            ("cache_size_kib", "KiB"),
            ("mmap_size_mb", "MiB"),
            ("sorter_chunk_pages", "pages"),
            ("secure_delete_passes", "passes"),
            ("wal_frame_limit", "frames"),
            ("lookaside_slots", "slots"),
        ),
        metrics=(
            "write stall",
            "p99 commit delay",
            "checkpoint backlog",
            "page fault rate",
            "index bloat",
            "read amplification",
        ),
        scenarios=(
            "snapshot rotation",
            "bulk import",
            "nightly vacuum",
            "replica catch-up",
            "crash recovery drill",
        ),
        profiles=("laptop HDD", "small SSD node", "edge gateway", "single-core container"),
    ),
    "networking": DomainSpec(
        label="Network transport",
        components=(
            "retransmit queue",
            "receive ring",
            "route cache",
            "DNS resolver",
            "TLS session cache",
            "QUIC stream table",
            "packet scheduler",
            "socket buffer",
        ),
        params=(
            ("retransmit_budget", "segments"),
            ("receive_window_kib", "KiB"),
            ("keepalive_interval_s", "s"),
            ("route_cache_entries", "entries"),
            ("queue_depth_packets", "packets"),
            ("dns_cache_ttl_s", "s"),
            ("congestion_alpha_pct", "percent"),
            ("coalesce_batch_bytes", "bytes"),
        ),
        metrics=(
            "retransmit rate",
            "tail queue delay",
            "packet drop rate",
            "handshake latency",
            "route miss count",
            "stream reset count",
        ),
        scenarios=(
            "cold connection burst",
            "packet loss drill",
            "mobile handoff",
            "resolver failover",
            "backpressure test",
        ),
        profiles=("laptop HDD", "small SSD node", "edge gateway", "shared VM"),
    ),
    "os": DomainSpec(
        label="Linux memory and scheduling",
        components=(
            "page cache",
            "writeback worker",
            "TLB shootdown path",
            "inode cache",
            "hugepage pool",
            "CFS run queue",
            "block I/O scheduler",
            "swap fault path",
        ),
        params=(
            ("dirty_writeback_ticks", "ticks"),
            ("min_free_kib", "KiB"),
            ("swappiness_target", "points"),
            ("readahead_window_kib", "KiB"),
            ("inotify_watch_limit", "watches"),
            ("numa_balance_ticks", "ticks"),
            ("page_cluster_order", "pages"),
            ("hugepage_reserve", "pages"),
        ),
        metrics=(
            "page reclaim stall",
            "readahead waste",
            "run queue latency",
            "TLB miss rate",
            "writeback backlog",
            "swap fault count",
        ),
        scenarios=(
            "memory pressure test",
            "suspend resume",
            "large file copy",
            "container churn",
            "kernel upgrade boot",
        ),
        profiles=("laptop HDD", "small SSD node", "edge gateway", "shared VM"),
    ),
    "ml": DomainSpec(
        label="ML inference runtime",
        components=(
            "quantized MatMul kernel",
            "tokenizer pipeline",
            "ONNX session",
            "embedding table",
            "attention workspace",
            "batch scheduler",
            "warmup loop",
            "feature hasher",
        ),
        params=(
            ("intra_op_threads", "threads"),
            ("inter_op_threads", "threads"),
            ("max_sequence_length", "tokens"),
            ("quant_block_size", "weights"),
            ("eval_batch_size", "samples"),
            ("warmup_iterations", "steps"),
            ("grad_accum_steps", "steps"),
            ("token_cache_slots", "slots"),
        ),
        metrics=(
            "tokenization overhead",
            "batch latency",
            "workspace growth",
            "kernel tail time",
            "cache miss rate",
            "first token delay",
        ),
        scenarios=(
            "model warmup",
            "batch replay",
            "vocabulary refresh",
            "thread oversubscription test",
            "long prompt audit",
        ),
        profiles=("laptop HDD", "two-core laptop", "edge gateway", "single-core container"),
    ),
    "storage": DomainSpec(
        label="Storage engine",
        components=(
            "LSM compactor",
            "WAL segment",
            "bloom filter",
            "B-tree leaf",
            "stripe mirror",
            "journal queue",
            "block allocator",
            "checksum worker",
        ),
        params=(
            ("stripe_unit_kib", "KiB"),
            ("log_segment_mb", "MiB"),
            ("compaction_fanout", "runs"),
            ("bloom_bits_per_key", "bits"),
            ("journal_queue_depth", "records"),
            ("erase_block_kib", "KiB"),
            ("readahead_sectors", "sectors"),
            ("checksum_stride_bytes", "bytes"),
        ),
        metrics=(
            "compaction backlog",
            "write amplification",
            "checksum overhead",
            "read latency",
            "space amplification",
            "flush stall",
        ),
        scenarios=(
            "drive rebuild",
            "snapshot clone",
            "yearly archive",
            "node decommission",
            "cold cache scan",
        ),
        profiles=("laptop HDD", "small SSD node", "edge gateway", "shared VM"),
    ),
    "distributed": DomainSpec(
        label="Distributed coordination",
        components=(
            "lease manager",
            "quorum log",
            "replica follower",
            "snapshot sender",
            "hinted handoff queue",
            "partition router",
            "gossip table",
            "retry timer",
        ),
        params=(
            ("lease_timeout_ms", "ms"),
            ("heartbeat_interval_ms", "ms"),
            ("quorum_size", "voters"),
            ("replica_lag_limit", "entries"),
            ("retry_backoff_ms", "ms"),
            ("snapshot_batch_entries", "entries"),
            ("hinted_handoff_ttl_s", "s"),
            ("partition_count", "shards"),
        ),
        metrics=(
            "lease renewal delay",
            "replica lag",
            "quorum commit time",
            "snapshot backlog",
            "retry storm rate",
            "handoff queue depth",
        ),
        scenarios=(
            "leader failover",
            "region partition",
            "rolling deploy",
            "snapshot restore",
            "membership change",
        ),
        profiles=("small SSD node", "edge gateway", "shared VM", "two-core laptop"),
    ),
    "security": DomainSpec(
        label="Application security",
        components=(
            "key ring",
            "nonce cache",
            "audit log",
            "TLS ticket store",
            "rate limiter",
            "lockout tracker",
            "signature check",
            "secret cache",
        ),
        params=(
            ("key_rotation_days", "days"),
            ("nonce_cache_entries", "entries"),
            ("audit_buffer_events", "events"),
            ("tls_ticket_lifetime_s", "s"),
            ("rate_limit_burst", "requests"),
            ("lockout_threshold", "attempts"),
            ("signature_window_s", "s"),
            ("secret_cache_ttl_s", "s"),
        ),
        metrics=(
            "ticket cache miss rate",
            "audit drop count",
            "rate limit delay",
            "key rotation lag",
            "lockout churn",
            "signature tail time",
        ),
        scenarios=(
            "key rotation drill",
            "credential leak test",
            "login storm",
            "certificate renewal",
            "audit replay",
        ),
        profiles=("laptop HDD", "small SSD node", "edge gateway", "shared VM"),
    ),
}

ENTITY_BASES: tuple[str, ...] = (
    "Alder",
    "Birch",
    "Cedar",
    "Rowan",
    "Lark",
    "Finch",
    "Heron",
    "Otter",
    "Pika",
    "Vireo",
    "Juniper",
    "Aspen",
    "Willow",
    "Hazel",
    "Maple",
    "Spruce",
    "Kestrel",
    "Merlin",
    "Osprey",
    "Piper",
    "Badger",
    "Ferret",
    "Marten",
    "Weasel",
    "Bison",
    "Elk",
    "Moose",
    "Lynx",
    "Cougar",
    "Ocelot",
    "Jackal",
    "Dingo",
)

LIMIT_UNITS: tuple[str, ...] = ("ms", "MiB", "ops/s", "errors/min", "percent", "KiB")


def _compute_min_generator_chunk_size() -> int:
    """Upper bound on fact sentence length so every fact fits inside one chunk."""
    max_curated = max(len(normalize_text(fact.fact)) for fact in CURATED_FACTS)
    entity = max(ENTITY_BASES, key=len).lower() + "000000"
    component = max(
        (item for domain in DOMAIN_SPECS.values() for item in domain.components),
        key=len,
    )
    params = [pair for domain in DOMAIN_SPECS.values() for pair in domain.params]
    param = max((name for name, _unit in params), key=len)
    param_unit = max((unit for _name, unit in params), key=len)
    metric = max(
        (item for domain in DOMAIN_SPECS.values() for item in domain.metrics),
        key=len,
    )
    limit_unit = max(LIMIT_UNITS, key=len)
    scenario = max(
        (item for domain in DOMAIN_SPECS.values() for item in domain.scenarios),
        key=len,
    )
    synthetic = (
        f"Tuning fact TUNE-000000-A: for {entity}'s {component}, setting {param} "
        f"to 256 {param_unit} keeps {metric} below 250 {limit_unit} during {scenario}."
    )
    return max(max_curated, len(normalize_text(synthetic)))


# Ground-truth facts are matched as whole sentences, so generation needs at least
# this chunk size (currently 214 characters) and the sentence-aware strategy.
MIN_GENERATOR_CHUNK_SIZE = _compute_min_generator_chunk_size()

SECTION_NAMES: tuple[str, ...] = (
    "Overview",
    "Configuration",
    "Saturation checks",
    "Failure handling",
    "Verification",
    "Capacity planning",
    "Rollback",
    "Monitoring",
    "Audit trail",
)

SENTENCE_TEMPLATES: tuple[str, ...] = (
    "Runbook {doc_code} covers the {component} on {entity} during {scenario}.",
    "{entity} uses {param} = {value} {param_unit} with {other_component} on the {profile} profile.",
    "The baseline for {entity} is {ops} operations per second at {latency} ms median latency.",
    "Operators watch {metric}; the warning threshold is {limit} {limit_unit} and the page threshold is {high} {limit_unit}.",
    "When {scenario} starts, {entity} drains {other_component} before it updates the {component} state.",
    "A safe rollback for {entity} restores {param} to {value2} {param_unit} and repeats the {scenario} check.",
    "The {profile} deployment reserves one spare {component} slot and verifies checksums after restart.",
    "Trace records for {entity} include {param}, {metric}, and runbook {doc_code}.",
    "Changing {param2} to {value2} {param2_unit} shifts the {metric} reading for {entity} by about {delta} percent.",
    "During {scenario}, {entity} samples {metric} every {interval} seconds and exports the result to the local audit log.",
    "If {metric} stays above {limit} {limit_unit} for two intervals, {entity} reduces {param} and opens runbook {doc_code}.",
    "The {component} on {entity} keeps at most {cap} active entries and drops expired records before {scenario}.",
    "Validation for {entity} replays a {requests}-request trace against the {profile} profile and checks {metric}.",
    "A cold start of {entity} loads {entries} metadata entries before the {component} becomes ready.",
    "For capacity planning, {entity} assumes a burst factor of {burst} times the {ops} operations per second baseline.",
    "The audit step for {entity} records {param}, {param2}, {ops} operations per second, and {latency} ms in runbook {doc_code}.",
)

FACT_DOC_EVERY = 12
FACTS_PER_FACT_DOC = 2


@dataclass(frozen=True)
class CorpusInfo:
    documents: int
    chunks: int
    queries: int
    target_chunks: int
    query_types: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "documents": self.documents,
            "chunks": self.chunks,
            "queries": self.queries,
            "target_chunks": self.target_chunks,
            "query_types": self.query_types,
        }


@dataclass(frozen=True)
class _QueryDraft:
    query_type: str
    query: str
    relevant_chunk_ids: list[str]
    relevant_sources: list[str]
    answer: str | None
    fact_id: str


def _pick(rng: random.Random, values: tuple[Any, ...]) -> Any:
    return values[rng.randrange(len(values))]


def _render_curated_doc(fact: CuratedFact) -> str:
    intro = (
        f"This field note covers {fact.title.lower()}. It applies to the default "
        "configuration unless a local policy overrides it."
    )
    notes = (
        "Record the result in the change ticket and re-check the same behavior after the "
        "next restart. Roll back if the service misses its latency or error budget."
    )
    return "\n".join(
        [
            fact.title,
            "",
            "Overview",
            "",
            intro,
            "",
            "Verified behavior",
            "",
            fact.fact,
            "",
            "Operational note",
            "",
            notes,
        ]
    )


def _render_synthetic_doc(
    rng: random.Random, doc_num: int, *, include_facts: bool
) -> tuple[str, str, list[dict[str, str]]]:
    domain_key = _pick(rng, tuple(DOMAIN_SPECS))
    domain = DOMAIN_SPECS[domain_key]
    base = _pick(rng, ENTITY_BASES)
    entity = f"{base.lower()}{doc_num:04d}"
    title_name = f"{base.capitalize()}{doc_num:04d}"
    doc_code = f"RB-{doc_num:05d}"
    component = _pick(rng, domain.components)
    other_component = _pick(
        rng, tuple(item for item in domain.components if item != component)
    )
    param, param_unit = _pick(rng, domain.params)
    param2, param2_unit = _pick(rng, domain.params)
    value = rng.randint(2, 256)
    value2 = rng.randint(2, 256)
    limit = rng.randint(5, 250)
    ctx: dict[str, Any] = {
        "doc_code": doc_code,
        "entity": entity,
        "domain_label": domain.label,
        "component": component,
        "other_component": other_component,
        "param": param,
        "param_unit": param_unit,
        "param2": param2,
        "param2_unit": param2_unit,
        "value": value,
        "value2": value2,
        "metric": _pick(rng, domain.metrics),
        "limit": limit,
        "limit_unit": _pick(rng, LIMIT_UNITS),
        "high": limit + rng.randint(5, 60),
        "scenario": _pick(rng, domain.scenarios),
        "profile": _pick(rng, domain.profiles),
        "ops": rng.randint(40, 9500),
        "latency": rng.randint(2, 240),
        "delta": rng.randint(1, 45),
        "interval": _pick(rng, (5, 10, 15, 30, 60)),
        "cap": rng.randint(16, 4096),
        "requests": rng.randint(200, 8000),
        "entries": rng.randint(100, 20000),
        "burst": rng.randint(1, 4),
    }

    title = f"{domain.label} runbook {doc_code}: {title_name} {component}"
    lines = [title, ""]
    for section in SECTION_NAMES:
        templates = rng.sample(SENTENCE_TEMPLATES, k=4)
        body = " ".join(template.format(**ctx) for template in templates)
        body += f" Reference {doc_code} closes this check."
        lines.extend([section, "", body, ""])

    facts: list[dict[str, str]] = []
    if include_facts:
        lines.extend(["Tuning facts", ""])
        for index in range(FACTS_PER_FACT_DOC):
            letter = chr(ord("A") + index)
            fact_code = f"TUNE-{doc_num:05d}-{letter}"
            fparam, funit = _pick(rng, domain.params)
            fvalue = rng.randint(2, 256)
            fmetric = _pick(rng, domain.metrics)
            flimit = rng.randint(5, 250)
            flimit_unit = _pick(rng, LIMIT_UNITS)
            fscenario = _pick(rng, domain.scenarios)
            sentence = (
                f"Tuning fact {fact_code}: for {entity}'s {component}, setting {fparam} "
                f"to {fvalue} {funit} keeps {fmetric} below {flimit} {flimit_unit} "
                f"during {fscenario}."
            )
            lines.extend([sentence, ""])
            facts.append(
                {
                    "fact_id": fact_code,
                    "sentence": sentence,
                    "query": f"{fact_code} {fparam} {fvalue} {funit} {fmetric} {fscenario}",
                }
            )

    return title, "\n".join(lines).rstrip() + "\n", facts


def _find_fact_chunk(chunks: list[tuple[str, str]], sentence: str) -> str:
    anchor = normalize_text(sentence)
    for chunk_id, content in chunks:
        if anchor in normalize_text(content):
            return chunk_id
    raise RuntimeError(
        "a generated fact sentence was split across chunks; increase --chunk-size or inspect the generator"
    )


def generate_corpus(
    corpus_path: str | Path,
    queries_path: str | Path,
    *,
    target_chunks: int = DEFAULT_TARGET_CHUNKS,
    seed: int = DEFAULT_SEED,
    chunk_config: ChunkConfig | None = None,
) -> CorpusInfo:
    """Write a corpus JSONL and a ground-truth queries JSONL.

    ``target_chunks`` must be in [5000, 25000]. The synthetic part stops as
    soon as the unique chunk count reaches the target, so the actual count can
    overshoot by roughly one document. Ground-truth fact sentences must stay
    inside one chunk, so generation requires ``strategy='sentence'`` and
    ``chunk_size >= MIN_GENERATOR_CHUNK_SIZE``.
    """
    if not isinstance(target_chunks, int) or not (
        MIN_CORPUS_CHUNKS <= target_chunks <= MAX_CORPUS_CHUNKS
    ):
        raise ValueError(
            f"target_chunks must be between {MIN_CORPUS_CHUNKS} and {MAX_CORPUS_CHUNKS}"
        )
    config = chunk_config or ChunkConfig()
    if config.strategy != "sentence":
        raise ValueError(
            "corpus generation requires the 'sentence' chunk strategy so fact sentences stay in one chunk"
        )
    if config.chunk_size < MIN_GENERATOR_CHUNK_SIZE:
        raise ValueError(
            f"chunk_size must be at least {MIN_GENERATOR_CHUNK_SIZE} for corpus generation "
            "so every ground-truth fact sentence stays in one chunk"
        )
    corpus_file = Path(corpus_path)
    queries_file = Path(queries_path)
    corpus_file.parent.mkdir(parents=True, exist_ok=True)
    queries_file.parent.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    drafts: list[_QueryDraft] = []
    seen_chunk_ids: set[str] = set()
    seen_queries: set[str] = set()
    doc_count = 0
    chunk_count = 0

    def chunks_for(text: str) -> list[tuple[str, str]]:
        return deduplicate_chunks(
            chunk_text(
                text,
                chunk_size=config.chunk_size,
                overlap=config.overlap,
                strategy=config.strategy,
            )
        )

    def add_draft(draft: _QueryDraft) -> None:
        key = normalize_text(draft.query).lower()
        if key in seen_queries:
            raise RuntimeError(f"duplicate generated query text: {draft.query!r}")
        seen_queries.add(key)
        drafts.append(draft)

    with corpus_file.open("w", encoding="utf-8") as corpus_handle:
        for fact in CURATED_FACTS:
            source = f"curated-{fact.key}"
            title = fact.title
            text = _render_curated_doc(fact)
            chunks = chunks_for(text)
            relevant_id = _find_fact_chunk(chunks, fact.fact)
            for chunk_id, _content in chunks:
                if chunk_id not in seen_chunk_ids:
                    seen_chunk_ids.add(chunk_id)
                    chunk_count += 1
            doc_count += 1
            corpus_handle.write(
                json.dumps({"id": source, "title": title, "text": text}, ensure_ascii=False)
                + "\n"
            )
            add_draft(
                _QueryDraft(
                    query_type="lexical",
                    query=fact.lexical_query,
                    relevant_chunk_ids=[relevant_id],
                    relevant_sources=[source],
                    answer=fact.fact,
                    fact_id=f"curated:{fact.key}:lexical",
                )
            )
            add_draft(
                _QueryDraft(
                    query_type="semantic",
                    query=fact.semantic_query,
                    relevant_chunk_ids=[relevant_id],
                    relevant_sources=[source],
                    answer=fact.fact,
                    fact_id=f"curated:{fact.key}:semantic",
                )
            )

        doc_num = 0
        while chunk_count < target_chunks:
            doc_num += 1
            if doc_num > 200_000:
                raise RuntimeError("corpus generator did not reach the target chunk count")
            include_facts = doc_num % FACT_DOC_EVERY == 0
            title, text, facts = _render_synthetic_doc(
                rng, doc_num, include_facts=include_facts
            )
            chunks = chunks_for(text)
            new_chunk_count = sum(
                1 for chunk_id, _content in chunks if chunk_id not in seen_chunk_ids
            )
            if new_chunk_count == 0:
                continue

            source = f"syn-{doc_num:05d}"
            for chunk_id, _content in chunks:
                seen_chunk_ids.add(chunk_id)
            chunk_count += new_chunk_count
            doc_count += 1
            corpus_handle.write(
                json.dumps({"id": source, "title": title, "text": text}, ensure_ascii=False)
                + "\n"
            )

            for fact in facts:
                relevant_id = _find_fact_chunk(chunks, fact["sentence"])
                add_draft(
                    _QueryDraft(
                        query_type="lexical",
                        query=fact["query"],
                        relevant_chunk_ids=[relevant_id],
                        relevant_sources=[source],
                        answer=fact["sentence"],
                        fact_id=f"synthetic:{fact['fact_id']}",
                    )
                )

    for index, query in enumerate(NEGATIVE_QUERIES, start=1):
        add_draft(
            _QueryDraft(
                query_type="negative",
                query=query,
                relevant_chunk_ids=[],
                relevant_sources=[],
                answer=None,
                fact_id=f"negative:{index:02d}",
            )
        )

    query_rng = random.Random(seed ^ 0x5EED)
    query_rng.shuffle(drafts)
    with queries_file.open("w", encoding="utf-8") as query_handle:
        for index, draft in enumerate(drafts, start=1):
            query_handle.write(
                json.dumps(
                    {
                        "id": f"q{index:04d}",
                        "query": draft.query,
                        "query_type": draft.query_type,
                        "relevant_chunk_ids": draft.relevant_chunk_ids,
                        "relevant_sources": draft.relevant_sources,
                        "answer": draft.answer,
                        "fact_id": draft.fact_id,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    type_counts = Counter(draft.query_type for draft in drafts)
    return CorpusInfo(
        documents=doc_count,
        chunks=chunk_count,
        queries=len(drafts),
        target_chunks=target_chunks,
        query_types=dict(sorted(type_counts.items())),
    )

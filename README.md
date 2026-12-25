# tiny-hybrid-rag

A memory-capped local hybrid retrieval engine for constrained CPUs. It combines SQLite FTS5 (BM25), quantized dense vectors (INT8 in a flat memory-mapped file), and Reciprocal Rank Fusion (RRF). It needs no cloud API keys and no network access at query time.

The offline `hash` embedder path is built, tested, and benchmarked below. The ONNX embedder path is also tested, and it was run for real with approved, pinned INT8 `bge-small-en-v1.5` weights. Those ONNX measurements use a smaller 5,000-chunk configuration and a matching hash control; see that section for why. The `all-MiniLM-L6-v2` weights were not downloaded, and CI stays offline.

## Measured results: offline hash embedder (8,000 chunks, default chunking)

These are real measurements from `benchmarks/results-hash.json`, recorded on 2026-12-25T06:24:28+00:00 on the machine below. Nothing in these tables is estimated or synthetic. A separate ONNX BGE-small run and matching hash control at 5,000 chunks and 300-character chunks follow in the next measured section; those numbers are not directly comparable to these.

**Machine and software**

| Item | Value |
|---|---|
| CPU | Intel Core i5-4210U (2 cores / 4 threads, AVX2/FMA3, 1.70 GHz base) |
| RAM | 7.7 GiB |
| Disk | 1 TB rotating disk (`sda`, ROTA=1) |
| OS / kernel | Linux Mint 22.3 (Zena) / 6.8.0-163-generic |
| Python / NumPy | 3.12.3 / 2.5.5 |
| SQLite | 3.45.1, FTS5 enabled |
| Worker thread env | 2 BLAS/OMP threads; ONNX not used in this run |

**Corpus and configuration**

| Item | Value |
|---|---|
| Generated target / actual chunks | 8,000 / 8,002 |
| Documents | 1,336 (30 curated + 1,306 synthetic runbooks) |
| Vectors | 8,002 x 384 INT8 |
| Queries | 288 total: 246 lexical, 30 semantic, 12 negative distractors |
| Answerable queries / negatives | 276 / 12 |
| Chunking | sentence-aware, 900 chars, 150 char overlap |
| Embedder | `hash:384:v1` (zero-download signed feature hashing) |
| Ingest batching | embed batch 8, 512 chunks per SQLite commit, 16 batches |
| Retrieval settings | top-10 results; hybrid candidate pool 50 per mode; RRF k=60 |

**Retrieval quality** (averages over the 276 answerable queries; negative queries are excluded because they have no relevant chunk)

| Mode | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|
| BM25-only | 0.953 | 0.953 | 0.925 | 0.932 |
| Dense-only | 0.757 | 0.833 | 0.665 | 0.705 |
| Hybrid RRF (k=60) | 0.870 | 0.953 | 0.776 | 0.818 |

**Query latency and peak RSS** (milliseconds; cold = 288 samples, warm = 576 samples from 2 measured passes)

| Mode | Cold p50 | Cold p95 | Cold p99 | Warm p50 | Warm p95 | Warm p99 | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25-only | 38.94 | 72.59 | 115.39 | 37.74 | 67.59 | 90.39 | 49.2 |
| Dense-only | 19.02 | 35.86 | 50.30 | 18.38 | 32.30 | 42.43 | 58.4 |
| Hybrid RRF | 60.38 | 113.12 | 155.21 | 59.95 | 102.41 | 126.72 | 61.0 |

**Index build, disk footprint, and memory cap**

| Metric | Measured |
|---|---:|
| Build wall time (includes embedder init, corpus parse, chunk, embed, FTS/dense writes, FTS optimize, WAL checkpoint, close) | 28.970 s |
| Corpus generation time (excluded from build time) | 3.147 s |
| Build peak RSS | 59.7 MiB |
| SQLite file (`rag.sqlite3`, includes FTS5 index and metadata) | 17,600,512 bytes (16.79 MiB) |
| Dense mmap file (`dense.i8`) | 3,072,768 bytes (2.93 MiB) |
| Total index files | 20,673,280 bytes (19.72 MiB) |
| SQLite bytes per chunk | 2,199.5 |
| Dense bytes per vector | 384.0 (384 INT8 values) |
| Highest peak RSS in any stage | 61.0 MiB, against the 1,536 MiB cap |
| Query store-open time (excluded from query latency) | 0.033-0.035 s |

**How to read these numbers honestly**

- The hash embedder has no semantic knowledge. It matches hashed words and word pairs, so it does surprisingly well on exact-term synthetic queries and poorly on paraphrases. BM25 beats it on every quality metric here.
- Hybrid RRF did **not** beat BM25 on this run. It matched BM25 at Recall@10 (0.953) but lost on Recall@5, MRR@10, and nDCG@10 because weak dense candidates received the same vote weight as BM25 candidates. The default candidate pool (50) and k (60) were not tuned on the test queries.
- BM25 latency is higher than dense latency because each BM25 query scores an OR of up to 64 unique query tokens across the full FTS5 index; FTS5's `bm25()` has to accumulate scores for many matching rows before sorting. Dense mode scans all 8,002 vectors exactly, but with the per-vector scale applied after the dot product it is faster at this corpus size.
- The 30 semantic paraphrase queries are a small sample. The 12 negative queries are included in latency passes and excluded from ranking averages; this project does not report a no-answer rejection score.
- Cold latency is a fresh-process first pass after best-effort unprivileged `POSIX_FADV_DONTNEED` on the index files. It is not a root-level page-cache drop. Cold p99 includes lazy vector metadata/mmap initialization on early queries.
- Peak RSS per stage comes from `resource.getrusage(RUSAGE_SELF).ru_maxrss` in a separate worker process for the build and for each mode. In addition, the parent polls `/proc/<pid>/status` VmRSS every 50 ms and terminates a worker that exceeds the 1,536 MiB cap before results are written. This is a process-level watchdog, not an OS cgroup limit.
- Latency excludes process start, embedder/store open, and corpus loading. It includes query embedding, retrieval, and result hydration. Values are from one run on a laptop-class CPU and vary with CPU frequency, thermal state, and page cache.
- Timings varied materially between runs of the same benchmark on this laptop: an earlier 8,000-chunk run built in 21.264 s with dense warm p50 12.81 ms, while this saved run built in 28.970 s with dense warm p50 18.38 ms. Quality metrics and disk footprint were identical; CPU frequency, thermal state, and background load were not controlled.

## Measured results: ONNX BGE-small INT8 (5,000 chunks, reduced configuration)

These are real measurements from `benchmarks/results-onnx-bge.json` (ONNX BGE-small) and `benchmarks/results-hash-5k300.json` (matching hash control), recorded on 2026-12-25T07:04:44+00:00 and 2026-12-25T06:52:15+00:00. Both runs used byte-identical generated `corpus.jsonl` and `queries.jsonl` files (checked with `cmp`), the same machine and software listed above, and `onnxruntime 1.32.0` plus `tokenizers 0.23.3` for the ONNX run. Nothing in these tables is estimated.

**Why the reduced configuration:** A full 8,000-chunk ONNX build with the default 900-character chunks was projected at roughly 50-60 minutes on this laptop (about 0.4 s per typical chunk, while desktop processes used most of the 2 physical cores). The ONNX benchmark and its hash control therefore use `--chunks 5000 --chunk-size 300 --chunk-overlap 50 --seed 1337`, producing 5,017 chunks and 116 queries. These numbers are not directly comparable to the 8,000-chunk / 900-character tables above. The ONNX and hash rows in this section use the same corpus and settings, and the runs happened one after the other, not at the same time.

**Corpus and configuration**

| Item | Value |
|---|---|
| Generated target / actual chunks | 5,000 / 5,017 |
| Documents | 302 (30 curated + 272 synthetic runbooks) |
| Vectors | 5,017 x 384 INT8 |
| Queries | 116 total: 74 lexical, 30 semantic, 12 negative distractors |
| Answerable queries / negatives | 104 / 12 |
| Chunking | sentence-aware, 300 chars, 50 char overlap |
| Embedders | `hash:384:v1`; `onnx:bge-small-en-v1.5:384:v1` (INT8 ONNX, CLS pooling + BGE query prefix, 2 threads) |
| ONNX model files | `model.onnx` 34,014,426 bytes (SHA-256 verified), `tokenizer.json` 711,396 bytes |
| Ingest batching | embed batch 8, 512 chunks per SQLite commit, 10 batches |
| Retrieval settings | top-10 results; hybrid candidate pool 50 per mode; RRF k=60; 2 measured warm passes |

**Retrieval quality** (averages over the 104 answerable queries; negative queries are excluded because they have no relevant chunk)

| Embedder | Mode | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
|---|---|---:|---:|---:|---:|
| Hash | BM25-only | 0.865 | 0.875 | 0.809 | 0.825 |
| Hash | Dense-only | 0.788 | 0.788 | 0.779 | 0.781 |
| Hash | Hybrid RRF | 0.817 | 0.865 | 0.789 | 0.807 |
| BGE-small ONNX | BM25-only | 0.865 | 0.875 | 0.809 | 0.825 |
| BGE-small ONNX | Dense-only | 0.913 | 0.942 | 0.865 | 0.883 |
| BGE-small ONNX | Hybrid RRF | 0.913 | 0.933 | 0.861 | 0.879 |

**Query latency and peak RSS** (milliseconds; cold = 116 samples, warm = 232 samples from 2 measured passes; ONNX dense/hybrid latency includes per-query ONNX inference)

| Embedder | Mode | Cold p50 | Cold p95 | Cold p99 | Warm p50 | Warm p95 | Warm p99 | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Hash | BM25-only | 15.78 | 49.47 | 59.03 | 14.67 | 30.13 | 54.74 | 38.0 |
| Hash | Dense-only | 13.42 | 26.26 | 45.26 | 8.26 | 15.11 | 17.89 | 48.1 |
| Hash | Hybrid RRF | 24.69 | 76.24 | 90.28 | 23.96 | 54.00 | 89.77 | 48.6 |
| BGE-small ONNX | BM25-only | 18.49 | 42.67 | 72.86 | 16.69 | 32.55 | 49.40 | 38.2 |
| BGE-small ONNX | Dense-only | 86.70 | 159.76 | 195.73 | 88.95 | 162.67 | 179.40 | 148.5 |
| BGE-small ONNX | Hybrid RRF | 119.70 | 214.61 | 260.61 | 95.00 | 190.29 | 246.80 | 150.3 |

**Build, disk footprint, and memory cap**

| Metric | Hash control | BGE-small ONNX |
|---|---:|---:|
| Build wall time (includes embedder init/load, corpus parse, chunk, embed, FTS/dense writes, FTS optimize, WAL checkpoint, close) | 8.461 s | 630.009 s |
| Embedder load time (inside build wall time) | <0.001 s | 1.361 s |
| Corpus generation time (excluded from build time) | 0.560 s | 0.571 s |
| Build peak RSS | 43.6 MiB | 162.1 MiB |
| SQLite file (`rag.sqlite3`, includes FTS5 index and metadata) | 6,082,560 bytes (5.80 MiB) | 6,082,560 bytes (5.80 MiB) |
| Dense mmap file (`dense.i8`) | 1,926,528 bytes (1.84 MiB) | 1,926,528 bytes (1.84 MiB) |
| Total index files | 8,009,088 bytes (7.64 MiB) | 8,009,088 bytes (7.64 MiB) |
| SQLite bytes per chunk | 1,212.4 | 1,212.4 |
| Dense bytes per vector | 384.0 | 384.0 |
| Highest peak RSS in any stage | 48.6 MiB (hybrid) | 162.1 MiB (build) |
| Query store-open time (excluded from query latency) | 0.024-0.032 s | 0.054 s (BM25); 1.090-1.211 s (dense/hybrid, includes ONNX model load) |

All stages are under the 1,536 MiB cap.

**How to read these numbers honestly**

- BM25 does not use the embedder, so its quality is identical for both embedders; the small BM25 latency differences between runs are scheduling noise on a busy laptop.
- BGE-small improves dense and hybrid quality over the deterministic hash baseline on this corpus: dense Recall@5 rises from 0.788 to 0.913 and MRR@10 from 0.779 to 0.865; hybrid Recall@5 rises from 0.817 to 0.913 and MRR@10 from 0.789 to 0.861. Dense-only with BGE matched hybrid Recall@5 and slightly exceeded hybrid MRR@10; RRF was not tuned on these queries.
- ONNX dense/hybrid latency is dominated by per-query ONNX inference. Hash dense warm p50 is 8.26 ms versus 88.95 ms for BGE-small; BM25 stays lexical-only. These latency samples are small (116 queries) and were taken with heavy background CPU load, so treat absolute times as noisy and pessimistic.
- BGE ONNX dense/hybrid latency includes 2 threads; ONNX warm p50 slightly exceeds cold p50 for dense because of run noise and scheduling. Cold p99 includes lazy mmap/metadata initialization and process warm-up.
- Memory: the 162.1 MiB build peak includes the ONNX Runtime session, the 34,014,426-byte INT8 weights, and small batch-8 embeddings. Query peak RSS is 150.3 MiB or less. All stages are far below 1,536 MiB.
- The 30 semantic paraphrases and 12 negatives are a small sample. Negative queries are included in latency passes and excluded from quality averages.
- Both runs used the reduced 5,000-chunk / 300-character configuration and ran one after the other while other desktop processes used most of the CPU. Run-to-run timing variation is large; see the hash section above.

## Architecture

```text
                corpus: JSONL / TXT / MD (file or directory)
                                  |
                                  v
                 +----------------------------------+
                 |  Chunker: sentence / fixed       |
                 |  SHA-256 content-hash dedup      |
                 |  incremental per-source map      |
                 +----------------+-----------------+
                                  |
                  +---------------+---------------+
                  |                               |
                  v                               v
        +--------------------+         +---------------------------+
        |  Embedder layer    |         |  (same chunk_id key)      |
        |  hash | ONNX INT8   |         |                           |
        +---------+----------+         +---------------------------+
                  |                                   |
     tokens / text|                                   | vectors
                  v                                   v
   +-------------------------------+     +-------------------------------+
   | SQLite: rag.sqlite3 (WAL)     |     | dense.i8 (flat mmap file)     |
   |  chunks / doc_chunks          |     |  row = vec_id * 384 bytes     |
   |  chunks_fts (FTS5 unicode61)  |     |  symmetric INT8 per vector    |
   |  vectors: scale, norm, vec_id |     |  no header, no padding         |
   |  free_slots, meta             |     +---------------+---------------+ 
   +---------------+---------------+                     |
                   | BM25 top-K                          | exact cosine top-K
                   v                                     v
        +-----------------------------------------------------------+
        |  Fusion: RRF = sum over lists of 1 / (60 + rank)          |
        |  modes: BM25-only | Dense-only | Hybrid RRF               |
        +-----------------------------+-----------------------------+
                                      v
                       ranked chunks + source + title
```

### Storage layout

- `rag.sqlite3`: `documents` (source, title, doc hash), `chunks` (SHA-256 `chunk_id`, content), `doc_chunks` (source-to-chunk mapping for shared chunks), `chunks_fts` (external-content FTS5 index), `vectors` (slot, chunk, scale, norm, dim), `free_slots`, and `meta` (schema/config identity).
- `dense.i8`: headerless flat file. Slot `vec_id` occupies bytes `[vec_id * 384, (vec_id + 1) * 384)`. Per-vector float scale and post-quantization norm live in SQLite.
- The FTS5 table is kept in sync by insert/delete/update triggers. `doc_chunks` lets two documents share one deduplicated chunk and one dense vector. When an updated source drops a chunk, the chunk and vector are removed only after no source references them; freed dense slots are reused.

### Quantization and dense scoring

For each L2-normalized embedding `x`:

```text
scale = max(abs(x)) / 127
q     = clip(round(x / scale), -127, 127)     # stored as int8
x_hat = scale * q                             # dequantized reconstruction
```

The cosine score is computed without a scaled float copy of the matrix:

```text
cos(q, x_hat) = scale * (q . int8) / ||int8 * scale||
```

For a unit-normalized vector the worst-case coordinate error is `1/254`; the tests check this bound and cosine similarity above 0.999 on random vectors. Quantization uses `[-127, 127]` (symmetric, no `-128`).

### Lexical search and RRF

- FTS5 uses `unicode61 remove_diacritics 2`. A query is converted to up to 64 unique word tokens and joined with `OR` as quoted terms, so punctuation cannot inject FTS syntax. Rows are ordered by `bm25(chunks_fts) ASC`; reported BM25 scores are negated so every mode is higher-is-better.
- Dense search is an exact block scan over the mmap file (block 4,096 rows), computing dequantized cosine scores and returning the top candidates. It is O(N) per query by design.
- RRF merges the lexical and dense top-50 ID lists: `score(d) = sum(1 / (60 + rank))` with ranks starting at 1. Ties break by chunk ID. Final top 10 results are hydrated from SQLite.

### Write path, HDD-safe I/O, and memory cap

- SQLite pragmas: WAL journal, `synchronous=NORMAL`, 16 MiB page cache, memory temp store, 256 MiB mmap cap, 5 s busy timeout, foreign keys on.
- Documents are processed in batches; embeddings are computed in small batches (default 8) outside the write transaction, then chunks, vector metadata, document mappings, and orphan cleanup commit together. The default commit batch is 512 chunks. At the end of a changed ingest, FTS5 segments are optimized and `wal_checkpoint(TRUNCATE)` consolidates the WAL for an accurate single-file footprint.
- The dense file grows in sequential row writes and is only touched at its mmap region during search. No per-query disk writes occur.
- `hash` embedding uses BLAKE2b over tokens/bigrams so it is deterministic across processes. The baseline is intentionally simple: it is for offline tests, CI, and a reference point, not a semantic model.

## Quick start (offline, hash embedder)

Requirements: Linux or another POSIX system with Python 3.10+, a SQLite build with FTS5, and NumPy. No API keys.

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
```

Generate a corpus and its ground-truth `--queries` JSONL (or use `python scripts/generate_corpus.py` with the same options):

```bash
tiny-rag generate \
  --out data/corpus.jsonl --queries data/queries.jsonl \
  --target-chunks 8000 --seed 1337
```

Ingest, search, and benchmark:

```bash
tiny-rag ingest data/corpus.jsonl --db data/index --embedder hash

tiny-rag search "How can finished pages be copied back without halting writers?" \
  --db data/index --embedder hash --mode hybrid --top-k 5

tiny-rag bench --workdir bench-work/hash --embedder hash \
  --chunks 8000 --seed 1337 --out benchmarks/results-hash.json
```

Useful CLI details:

- `ingest` accepts a JSONL file (objects with `id` or `source`, optional `title`, and `text`), a `.txt`/`.md` file, or a directory. Re-running with unchanged documents skips them; changed documents are re-chunked, new chunks are embedded, and orphaned chunks/vectors are removed. `--rebuild` deletes only tiny-rag index files inside `--db`.
- `generate` and `ingest` expose `--chunk-size`, `--chunk-overlap`, and `--chunk-strategy sentence|fixed`. Use the same chunking options for generation and ingestion so ground-truth chunk IDs match. `generate` requires the `sentence` strategy and `--chunk-size` of at least 214 characters; invalid values exit with code 2 before any output files are created. The index records chunking and embedder identity and refuses mismatched re-ingest or dense search.
- `search --mode bm25` never loads the embedder, so lexical queries on an ONNX-built index work without model files.
- `bench` with no `--corpus`/`--queries` generates a fresh corpus in `--workdir`; pass both paths to benchmark an existing corpus/query set. Build and every query mode run in isolated subprocesses. `--max-rss-mb` defaults to 1536: the parent polls `/proc/<pid>/status` every 50 ms and terminates a worker above the cap, and any stage whose reported peak exceeds the cap makes the command fail after writing the JSON.

## ONNX embedder (local weights only; download approval required)

`src/tiny_rag/embedders.py` contains `ONNXEmbedder`:

- Loads `model.onnx` (INT8/quantized export) and `tokenizer.json` from `--model-dir`. It never downloads model files.
- Uses ONNX Runtime CPU execution with `intra_op_num_threads=--threads` (default 2), `inter_op_num_threads=1`, sequential execution, and graph optimizations enabled.
- Supports two presets: `bge-small-en-v1.5` (384 dims, CLS pooling, BGE query prefix, max length 512) and `all-minilm-l6-v2` (384 dims, mean pooling, no query prefix, max length 256).
- Encodes passages through `embed_documents` and queries through `embed_queries` (which adds the BGE query instruction only for BGE). Documents and queries are L2-normalized; passage batch size defaults to 8 to keep memory bounded.

```bash
pip install -e ".[onnx]"

# Weights are never downloaded automatically. Only after approval (and --dry-run check):
python scripts/download_onnx_model.py --model bge-small-en-v1.5 --dry-run
python scripts/download_onnx_model.py --model bge-small-en-v1.5 --dest models/bge-small-en-v1.5

tiny-rag ingest data/corpus.jsonl --db data/index-onnx \
  --embedder onnx --model-dir models/bge-small-en-v1.5 --model-name bge-small-en-v1.5

tiny-rag search "your query" --db data/index-onnx \
  --embedder onnx --model-dir models/bge-small-en-v1.5 --model-name bge-small-en-v1.5 --mode hybrid

# The measured 5,000-chunk / 300-character ONNX benchmark:
tiny-rag bench --workdir bench-work/onnx-bge-5k --embedder onnx \
  --model-dir models/bge-small-en-v1.5 --model-name bge-small-en-v1.5 \
  --chunks 5000 --seed 1337 --chunk-size 300 --chunk-overlap 50 \
  --out benchmarks/results-onnx-bge.json

# Matching hash control on the same 5,000-chunk corpus and chunk settings:
tiny-rag bench --workdir bench-work/hash-5k300 --embedder hash \
  --chunks 5000 --seed 1337 --chunk-size 300 --chunk-overlap 50 \
  --out benchmarks/results-hash-5k300.json
```

The downloader fetches only from pinned Hugging Face revisions, verifies SHA-256 for `model.onnx` and git blob SHA-1 for `tokenizer.json`, writes through a `.part` file, and stores the files as `model.onnx` and `tokenizer.json`:

| Preset | Source revision | `model.onnx` source | Bytes | SHA-256 |
|---|---|---|---:|---|
| `bge-small-en-v1.5` | `Xenova/bge-small-en-v1.5@ea104dacec62c0de699686887e3f920caeb4f3e3` | `onnx/model_quantized.onnx` | 34,014,426 | `6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4` |
| `all-minilm-l6-v2` | `Xenova/all-MiniLM-L6-v2@751bff37182d3f1213fa05d7196b954e230abad9` | `onnx/model_quantized.onnx` | 22,972,370 | `afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1` |

**Status:** `bge-small-en-v1.5` INT8 weights were downloaded after approval, verified against the pinned size/SHA-256 (and tokenizer git blob SHA-1), and benchmarked for real; the files remain in gitignored `models/bge-small-en-v1.5/` on this machine and are not part of the source tree. `all-MiniLM-L6-v2` weights were not downloaded. Unit tests still cover the ONNX path through an injected stub session and tokenizer (missing-file fail-fast, presets, mean and CLS pooling, padding masks, batch invariance, query prefix, output selection, and use after close); CI does not download weights or run ONNX. Real-run numbers are in the ONNX results section above.

## Corpus generator

`tiny_rag.corpus.generate_corpus` (also exposed by `tiny-rag generate` and `scripts/generate_corpus.py`) builds:

1. **30 curated technical facts** across SQLite/WAL/FTS5, RRF, INT8 quantization, mmap page faults, AVX2/FMA3, Linux caching/TLB/OverlayFS, TCP/TLS/HTTP2/DNS, Python GIL/asyncio, Git packfiles, RAID 5, CRC32/SHA-256, MVCC, cache lines, ONNX Runtime threads, WAL recovery, dedup, and flat versus ANN indexes. Each contributes one lexical query and one semantic paraphrase query targeting the chunk that contains its fact sentence.
2. **Templated technical runbooks** (7 domains) until the unique-chunk count reaches `--target-chunks` (5,000-25,000; default 8,000). Every 12th synthetic runbook includes two tuning facts, each contributing an exact-term lexical query. Chunks are deduplicated globally while counting.
3. **12 unanswerable negative-distractor queries** with empty relevance, mixing corpus vocabulary with nonexistent features/versions.

Ground-truth chunk IDs are computed with the same `chunk_text` implementation used by ingestion. Queries are written as JSONL with `id`, `query`, `query_type` (`lexical|semantic|negative`), `relevant_chunk_ids`, `relevant_sources`, `answer`, and `fact_id`. `load_queries` enforces that non-negative rows have relevant chunks and negative rows have none.

Generation validates its settings before opening any output file: it requires the `sentence` strategy and a `chunk_size` of at least 214 characters (currently derived from the longest curated or templated fact sentence), so every ground-truth fact stays in one chunk. Invalid settings raise `ValueError` in Python and exit with code 2 in the CLI without leaving partial files.

## Benchmark method

- **Isolation:** `tiny-rag bench` launches one subprocess for the index build and one fresh subprocess per query mode. Peak RSS is measured inside each worker with `resource.getrusage(RUSAGE_SELF).ru_maxrss` (KiB on Linux). The parent separately polls live VmRSS from `/proc/<pid>/status` every 50 ms and terminates any worker above `--max-rss-mb`.
- **Quality:** rankings from each mode's top-10 results are scored with Recall@5, Recall@10, MRR@10, and binary-relevance nDCG@10 over the answerable queries (276 for the 8,000-chunk hash run; 104 for the 5,000-chunk hash/ONNX runs). Negative queries are included in latency passes but excluded from quality averages.
- **Cold pass:** before the worker opens the store, it calls unprivileged `POSIX_FADV_DONTNEED` on existing index files (in all saved runs both `rag.sqlite3` and `dense.i8` were accepted), then measures one pass over all queries (288 for the 8,000-chunk run; 116 for the 5,000-chunk runs) in the fresh process. Early queries pay lazy vector metadata/mmap initialization; the OS page cache is not guaranteed empty.
- **Warm pass:** after one unmeasured full pass in the same process, two full passes are measured, giving 576 samples (8,000-chunk run) or 232 samples (5,000-chunk runs). Percentiles use linear interpolation over the raw per-query millisecond samples.
- **Build timing:** wall time from before embedder construction through corpus loading, chunking, embedding, SQLite/FTS/dense writes, FTS optimize, WAL truncate checkpoint, and close. Corpus generation is timed separately and excluded. The 16 commit batches (10 in the 5,000-chunk runs) are included.
- **Disk footprint:** file sizes on disk after the build subprocess exits, with SQLite in a single checkpointed file. `dense.i8` is exactly `8,002 * 384 = 3,072,768` bytes in the 8,000-chunk run and `5,017 * 384 = 1,926,528` bytes in the 5,000-chunk runs.
- **Worker environment:** `OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TOKENIZERS_PARALLELISM=false`, `PYTHONHASHSEED=0`; ONNX uses two intra-op threads and one inter-op thread via ONNX Runtime (`--threads 2`). No other CPU pinning or OS tuning was applied. The disk is a rotating drive, but after the cold pass the index pages are served from RAM; these numbers are not raw HDD-read benchmarks.
- **Reproduce:** 8,000-chunk hash run: `tiny-rag bench --workdir bench-work/hash --embedder hash --chunks 8000 --seed 1337 --out benchmarks/results-hash.json`. The matching 5,000-chunk hash control and ONNX BGE-small runs use the commands in the ONNX embedder section. Each saved JSON contains stage-level RSS, timings, config, corpus counts, and methodology strings. In the three saved JSON files, the `corpus_path` and `queries_path` metadata fields are shortened to `corpus.jsonl` and `queries.jsonl` for publication; no measured value was changed.

## Tests and CI

The test suite does not need ONNX Runtime, model weights, or network calls:

```bash
python -m pytest -q
# 49 passed in the measured environment
```

Coverage includes sentence/fixed chunking and overlap behavior, SHA-256 dedup, symmetric INT8 error bounds and cosine quality, RRF math, Recall/MRR/nDCG/percentile math, flat dense mmap sparse writes and slot reuse, end-to-end hash ingest/search in all three modes, hybrid equals RRF over the same candidate lists, dequantized cosine scoring, incremental dedup/re-indexing, duplicate-source batch handling, missing-vector repair, config mismatch errors, invalid index paths, directory JSONL source fallback, corpus/query ground-truth alignment, generator chunking validation, ONNX embedder logic with a stub session/tokenizer (pooling, masks, batching, query prefix, output selection, closed state), live benchmark RSS watchdog termination, and CLI ingest/search/generate/rebuild behavior.

`.github/workflows/ci.yml` installs `.[dev]` (base NumPy + pytest, no ONNX extra), runs `pytest`, verifies SQLite FTS5 is available, and runs a `tiny-rag bench --embedder hash --chunks 5000` smoke test that checks all three modes, negative queries, and the RSS cap. "Offline" here means no model downloads, no cloud APIs, and no network use by tests or the hash benchmark; `pip install` itself needs package access unless wheels are mirrored. The real BGE-small ONNX benchmark is not part of CI; the local run used `onnxruntime 1.32.0` and `tokenizers 0.23.3` after the weights download was approved.

## Limitations

- **This is a synthetic + curated benchmark, not a production corpus evaluation.** Most lexical queries come from templated tuning facts, which inflates BM25 and hash-dense scores relative to messy real text. The 8,000-chunk hash run has 276 answerable queries; the 5,000-chunk ONNX configuration has 104 answerable queries (including 30 semantic paraphrases) and 12 negatives. These are small samples.
- **The ONNX result uses a reduced configuration and was not isolated from desktop load.** Only `bge-small-en-v1.5` INT8 was downloaded and measured, on 5,017 chunks with 300-character chunks; `all-MiniLM-L6-v2` and the full 8,000-chunk / 900-character ONNX configuration remain unmeasured. The ONNX benchmark ran while other desktop processes used most of the 2 physical cores, so its build time and latencies are pessimistic and variable. In CI, the ONNX code path is still tested with stub session/tokenizer objects, not with real weights.
- **Hybrid can be worse than BM25, and did not beat dense-only with BGE-small.** RRF treats both candidate lists equally. With a weak dense model, dense candidates can displace good BM25 results near the top; in the 8,000-chunk hash run hybrid lost to BM25. With BGE-small, hybrid beat BM25 but was slightly below dense-only on Recall@10, MRR@10, and nDCG@10. Candidate depth and weights were left at untuned defaults.
- **Dense search is exact brute-force**, so per-query work grows linearly with chunk count. The 1,536 MiB cap is enforced by a 50 ms parent poll of `/proc/<pid>/status` VmRSS plus each worker's reported `ru_maxrss`; a short spike between polls could be missed, and this is not an OS cgroup limit.
- **Quantized cosine is approximate** (per-vector symmetric INT8); scores use the stored dequantized norm, and tests bound coordinate error at `scale / 2`.
- **Cold runs are not guaranteed disk-cold.** Unprivileged `POSIX_FADV_DONTNEED` is best-effort, and OS page cache state, CPU frequency scaling, and background system load can change results between runs.
- **BM25 queries use OR of all unique tokens.** This keeps recall broad for natural-language questions but can be slower than AND or stopword-filtered queries; on this run it was kept because filtering stopwords reduced measured BM25 quality and AND-only failed paraphrase queries entirely.

## License

MIT. See [LICENSE](LICENSE).

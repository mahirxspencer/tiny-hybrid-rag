"""Deterministic chunking and SHA-256 content-hash deduplication."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable

from .config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_STRATEGY,
    ChunkConfig,
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def normalize_text(text: str) -> str:
    """Collapse all whitespace to single spaces and strip the ends."""
    return " ".join(text.split())


def content_hash(text: str) -> str:
    """SHA-256 of whitespace-normalized text, used as the deduplication key."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def _split_sentences(text: str) -> list[str]:
    """Split paragraphs into sentence-like units, keeping punctuation."""
    sentences: list[str] = []
    normalized_newlines = text.replace("\r\n", "\n").replace("\r", "\n")
    for block in re.split(r"\n\s*\n", normalized_newlines):
        block = normalize_text(block)
        if not block:
            continue
        for part in _SENTENCE_SPLIT_RE.split(block):
            part = part.strip()
            if part:
                sentences.append(part)
    return sentences


def _fixed_chunks(normalized: str, chunk_size: int, overlap: int) -> list[str]:
    """Word-safe fixed windows over already normalized text.

    ``overlap`` is an upper bound in characters. Window edges snap to word
    boundaries when possible, so the actual overlap can be smaller.
    """
    if not normalized:
        return []
    chunks: list[str] = []
    n = len(normalized)
    start = 0
    while start < n:
        end = min(n, start + chunk_size)
        if end < n:
            space = normalized.rfind(" ", start, end + 1)
            if space > start:
                end = space
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break

        next_start = max(start + 1, end - overlap)
        if next_start > 0 and normalized[next_start - 1] != " ":
            space = normalized.find(" ", next_start - 1)
            if space != -1:
                next_start = space + 1
            # If no space remains, allow a hard character split.
        if next_start >= n:
            break
        if next_start <= start:
            next_start = end
        start = next_start
    return chunks


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    strategy: str = DEFAULT_CHUNK_STRATEGY,
) -> list[str]:
    """Split text into chunks using a fixed or sentence-aware strategy.

    Sentence-aware packing keeps whole sentences together when possible,
    repeats trailing sentences up to the ``overlap`` budget, and falls back to
    fixed splitting for a single sentence longer than ``chunk_size``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    ChunkConfig(chunk_size=chunk_size, overlap=overlap, strategy=strategy)
    if not text.strip():
        return []

    if strategy == "fixed":
        return _fixed_chunks(normalize_text(text), chunk_size, overlap)

    units: list[str] = []
    for sentence in _split_sentences(text):
        if len(sentence) <= chunk_size:
            units.append(sentence)
        else:
            units.extend(_fixed_chunks(sentence, chunk_size, overlap=0))
    if not units:
        return []

    chunks: list[str] = []
    index = 0
    while index < len(units):
        current: list[str] = []
        current_len = 0
        end = index
        while end < len(units):
            candidate = units[end]
            added = len(candidate) + (1 if current else 0)
            if current and current_len + added > chunk_size:
                break
            current.append(candidate)
            current_len += added
            end += 1

        chunks.append(" ".join(current))
        if end >= len(units):
            break

        overlap_units: list[str] = []
        overlap_len = 0
        for unit in reversed(current):
            added = len(unit) + (1 if overlap_units else 0)
            if overlap_len + added > overlap:
                break
            overlap_units.insert(0, unit)
            overlap_len += added

        next_index = end - len(overlap_units)
        if next_index <= index:
            next_index = end
        index = next_index

    return chunks


def deduplicate_chunks(chunks: Iterable[str]) -> list[tuple[str, str]]:
    """Return ``(sha256, normalized_text)`` pairs with duplicates removed."""
    seen: set[str] = set()
    unique: list[tuple[str, str]] = []
    for chunk in chunks:
        normalized = normalize_text(chunk)
        if not normalized:
            continue
        digest = content_hash(normalized)
        if digest in seen:
            continue
        seen.add(digest)
        unique.append((digest, normalized))
    return unique

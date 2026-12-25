"""Document and query loading helpers."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_TEXT_SUFFIXES = {".txt", ".md", ".jsonl"}
_QUERY_TYPES = {"lexical", "semantic", "negative"}


@dataclass(frozen=True)
class Document:
    source: str
    title: str
    text: str


def _iter_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"{path}:{line_number}: JSONL row must be an object")
            yield line_number, item


def _document_from_obj(item: dict[str, Any], default_source: str, location: str) -> Document:
    text = item.get("text")
    if not isinstance(text, str):
        raise ValueError(f"{location}: document needs a string 'text' field")
    source = item.get("source") or item.get("id") or default_source
    title = item.get("title") or str(source)
    if not isinstance(source, str) or not source.strip():
        raise ValueError(f"{location}: document source must be a non-empty string")
    return Document(source=str(source), title=str(title), text=text)


def _document_from_text_file(path: Path, source: str) -> Document:
    text = path.read_text(encoding="utf-8")
    title = path.stem
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip() or title
            break
        title = stripped[:120]
        break
    return Document(source=source, title=title, text=text)


def load_documents(path: str | Path) -> Iterator[Document]:
    """Yield documents from a JSONL file, a text/Markdown file, or a directory."""
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"corpus path does not exist: {root}")
    if root.is_dir():
        files = sorted(
            item for item in root.rglob("*") if item.is_file() and item.suffix.lower() in _TEXT_SUFFIXES
        )
        if not files:
            raise ValueError(f"no .jsonl, .txt, or .md files found under {root}")
        for item in files:
            relative = item.relative_to(root).as_posix()
            if item.suffix.lower() == ".jsonl":
                for line_number, obj in _iter_jsonl(item):
                    # Distinct fallback per row so rows without id/source never collide.
                    yield _document_from_obj(
                        obj, f"{relative}:{line_number}", f"{item}:{line_number}"
                    )
            else:
                yield _document_from_text_file(item, relative)
        return

    suffix = root.suffix.lower()
    if suffix == ".jsonl":
        for line_number, obj in _iter_jsonl(root):
            yield _document_from_obj(obj, f"{root.stem}-{line_number}", f"{root}:{line_number}")
    elif suffix in {".txt", ".md"}:
        yield _document_from_text_file(root, root.name)
    else:
        raise ValueError(f"unsupported corpus file type: {root.suffix or '(none)'}; use .jsonl, .txt, .md, or a directory")


def load_queries(path: str | Path) -> list[dict[str, Any]]:
    """Load and validate evaluation queries from JSONL.

    Each row needs ``id``, ``query``, and ``query_type`` in
    ``lexical|semantic|negative``, plus ``relevant_chunk_ids``. Positive rows
    must have at least one relevant chunk; negative rows must have none.
    """
    query_path = Path(path)
    if not query_path.is_file():
        raise FileNotFoundError(f"queries file does not exist: {query_path}")
    queries: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for line_number, item in _iter_jsonl(query_path):
        location = f"{query_path}:{line_number}"
        query_id = item.get("id")
        text = item.get("query")
        query_type = item.get("query_type")
        relevant = item.get("relevant_chunk_ids", [])
        if not isinstance(query_id, str) or not query_id.strip():
            raise ValueError(f"{location}: query needs a non-empty string 'id'")
        if query_id in seen_ids:
            raise ValueError(f"{location}: duplicate query id '{query_id}'")
        seen_ids.add(query_id)
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{location}: query {query_id} needs non-empty string 'query'")
        if query_type not in _QUERY_TYPES:
            raise ValueError(
                f"{location}: query_type must be one of {sorted(_QUERY_TYPES)}, got {query_type!r}"
            )
        if not isinstance(relevant, list) or not all(isinstance(value, str) for value in relevant):
            raise ValueError(f"{location}: relevant_chunk_ids must be a list of strings")
        if query_type == "negative" and relevant:
            raise ValueError(f"{location}: negative query {query_id} must have no relevant chunks")
        if query_type != "negative" and not relevant:
            raise ValueError(f"{location}: {query_type} query {query_id} needs relevant_chunk_ids")
        normalized = dict(item)
        normalized["relevant_chunk_ids"] = list(relevant)
        queries.append(normalized)
    if not queries:
        raise ValueError(f"queries file is empty: {query_path}")
    return queries

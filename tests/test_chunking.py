import re

import pytest

from tiny_rag.chunking import (
    chunk_text,
    content_hash,
    deduplicate_chunks,
    normalize_text,
)


def _word_indices(chunk: str) -> list[int]:
    return [int(match.group(1)) for match in re.finditer(r"word(\d+)", chunk)]


def test_fixed_chunks_respect_size_cover_words_and_overlap():
    text = " ".join(f"word{i}" for i in range(80))
    chunks = chunk_text(text, chunk_size=80, overlap=20, strategy="fixed")
    assert len(chunks) > 5
    assert all(0 < len(chunk) <= 80 for chunk in chunks)

    seen: set[int] = set()
    previous_end = -1
    for chunk in chunks:
        indices = _word_indices(chunk)
        assert indices
        assert indices[0] <= previous_end + 1, "a word was skipped between chunks"
        seen.update(indices)
        previous_end = max(previous_end, indices[-1])
    assert seen == set(range(80))

    without_overlap = chunk_text(text, chunk_size=80, overlap=0, strategy="fixed")
    assert len(chunks) >= len(without_overlap)
    assert any(
        set(_word_indices(left)).intersection(_word_indices(right))
        for left, right in zip(chunks, chunks[1:])
    )


def test_fixed_hard_split_of_unbroken_token_terminates():
    text = "a" * 200
    chunks = chunk_text(text, chunk_size=50, overlap=10, strategy="fixed")
    assert all(0 < len(chunk) <= 50 for chunk in chunks)
    assert "a" * 200 in "".join(chunks) or len("".join(chunks)) >= 200


def test_sentence_chunks_keep_sentences_and_repeat_overlap():
    sentences = [
        "Alpha beta gamma delta.",
        "Epsilon zeta eta theta.",
        "Iota kappa lambda mu.",
        "Nu xi omicron pi.",
        "Rho sigma tau upsilon.",
        "Phi chi psi omega.",
    ]
    text = " ".join(sentences)
    chunks = chunk_text(text, chunk_size=50, overlap=25, strategy="sentence")
    assert chunks == [
        "Alpha beta gamma delta. Epsilon zeta eta theta.",
        "Epsilon zeta eta theta. Iota kappa lambda mu.",
        "Iota kappa lambda mu. Nu xi omicron pi.",
        "Nu xi omicron pi. Rho sigma tau upsilon.",
        "Rho sigma tau upsilon. Phi chi psi omega.",
    ]
    assert all(len(chunk) <= 50 for chunk in chunks)


def test_sentence_chunks_do_not_split_punctuation_inside_numbers():
    text = (
        "Version 1.25 keeps 3.14 stable for 4.5 seconds. "
        "The next sentence explains the TLS 1.3 handshake clearly. "
        "A final short sentence closes the note."
    )
    chunks = chunk_text(text, chunk_size=90, overlap=0, strategy="sentence")
    joined = " ".join(chunks)
    assert "Version 1.25 keeps 3.14 stable for 4.5 seconds." in joined
    assert "The next sentence explains the TLS 1.3 handshake clearly." in joined
    assert all(len(chunk) <= 90 for chunk in chunks)


def test_sentence_strategy_splits_oversized_sentence_and_terminates():
    text = " ".join(f"segment{i}" for i in range(60)) + "."
    chunks = chunk_text(text, chunk_size=40, overlap=10, strategy="sentence")
    assert len(chunks) > 3
    assert all(0 < len(chunk) <= 40 for chunk in chunks)
    flat = " ".join(chunks)
    for index in range(60):
        assert f"segment{index}" in flat


def test_empty_and_whitespace_text_return_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   \n\t  ", strategy="fixed") == []
    assert chunk_text("...", chunk_size=20, overlap=0, strategy="sentence") == [
        "..."
    ]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"chunk_size": 10},
        {"chunk_size": 100, "overlap": 100},
        {"chunk_size": 100, "overlap": -1},
        {"chunk_size": 100, "overlap": 10, "strategy": "paragraph"},
    ],
)
def test_invalid_chunk_arguments_raise(kwargs):
    with pytest.raises(ValueError):
        chunk_text("Some text to chunk.", **kwargs)


def test_content_hash_normalizes_whitespace_but_preserves_case():
    assert normalize_text("  Alpha \n\t beta  ") == "Alpha beta"
    assert content_hash("Alpha \n beta") == content_hash("Alpha beta")
    assert content_hash("Alpha beta") != content_hash("alpha beta")
    assert len(content_hash("Alpha beta")) == 64


def test_deduplicate_chunks_preserves_first_occurrence_order():
    chunks = [
        "First   passage.",
        "Second passage.",
        " First passage. ",
        "",
        "   ",
        "Third passage.",
        "Second passage.",
    ]
    unique = deduplicate_chunks(chunks)
    assert [content for _digest, content in unique] == [
        "First passage.",
        "Second passage.",
        "Third passage.",
    ]
    assert all(len(digest) == 64 for digest, _content in unique)
    assert len({digest for digest, _content in unique}) == 3

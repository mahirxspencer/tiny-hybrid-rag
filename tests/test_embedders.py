from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tiny_rag.embedders import (
    MODEL_PRESETS,
    DeterministicHashEmbedder,
    ONNXEmbedder,
    make_embedder,
)
from tiny_rag.errors import MissingModelError


def test_hash_embedder_is_deterministic_and_l2_normalized():
    embedder = DeterministicHashEmbedder()
    texts = [
        "SQLite WAL checkpoint copies frames.",
        "SQLite WAL checkpoint copies frames.",
        "Python asyncio event loop.",
        "",
    ]
    first = embedder.embed_documents(texts)
    second = embedder.embed_documents(texts)
    assert first.shape == (4, 384)
    assert first.dtype == np.float32
    assert np.array_equal(first, second)
    assert embedder.identity == "hash:384:v1"
    np.testing.assert_allclose(first[0], first[1])
    assert not np.array_equal(first[0], first[2])
    norms = np.linalg.norm(first[:3], axis=1)
    np.testing.assert_allclose(norms, np.ones(3), rtol=1e-6)
    assert not first[3].any()


def test_hash_embedder_batch_invariance_and_query_alias():
    embedder = DeterministicHashEmbedder(dim=128)
    texts = ["alpha beta", "gamma delta epsilon", "zeta"]
    batched = embedder.embed_documents(texts, batch_size=2)
    single = np.stack([embedder.embed_documents([text])[0] for text in texts])
    np.testing.assert_allclose(batched, single)
    np.testing.assert_array_equal(
        embedder.embed_queries(["alpha beta"]), embedder.embed_documents(["alpha beta"])
    )
    with pytest.raises(ValueError):
        DeterministicHashEmbedder(dim=4)


def test_hash_embedder_shared_terms_give_positive_similarity():
    embedder = DeterministicHashEmbedder()
    vectors = embedder.embed_documents(
        ["passive checkpoint copies frames", "checkpoint frames blocked by readers", "banana"]
    )
    assert float(np.dot(vectors[0], vectors[1])) > 0.0
    assert abs(float(np.dot(vectors[0], vectors[2]))) < 0.2


def test_make_embedder_factory_and_missing_local_model_errors(tmp_path):
    assert isinstance(make_embedder("hash"), DeterministicHashEmbedder)
    with pytest.raises(MissingModelError):
        make_embedder("onnx", model_dir=None)
    with pytest.raises(MissingModelError):
        make_embedder("onnx", model_dir=tmp_path / "does-not-exist")
    with pytest.raises(ValueError):
        make_embedder("other")


def test_onnx_embedder_never_downloads_and_reports_missing_files(tmp_path):
    missing = tmp_path / "missing-model"
    missing.mkdir()
    with pytest.raises(MissingModelError) as excinfo:
        ONNXEmbedder(model_dir=missing, model_name="bge-small-en-v1.5")
    assert "model.onnx" in str(excinfo.value)
    assert "download" in str(excinfo.value).lower()

    (missing / "model.onnx").write_bytes(b"not a real model")
    with pytest.raises(MissingModelError) as tokenizer_error:
        ONNXEmbedder(model_dir=missing, model_name="bge-small-en-v1.5")
    assert "tokenizer.json" in str(tokenizer_error.value)


def test_onnx_presets_document_pooling_and_prefixes():
    bge = MODEL_PRESETS["bge-small-en-v1.5"]
    assert bge.dim == 384
    assert bge.pooling == "cls"
    assert bge.query_prefix.startswith("Represent this sentence")
    minilm = MODEL_PRESETS["all-minilm-l6-v2"]
    assert minilm.dim == 384
    assert minilm.pooling == "mean"
    assert minilm.query_prefix == ""


class _FakeTokenizer:
    """Whitespace tokenizer stub: [CLS]=1, word ids in [100, 499], [SEP]=2, [PAD]=0."""

    def __init__(self) -> None:
        self.max_length: int | None = None
        self.padding_disabled = False
        self.seen_texts: list[str] = []

    def enable_truncation(self, max_length: int) -> None:
        self.max_length = max_length

    def no_padding(self) -> None:
        self.padding_disabled = True

    def token_to_id(self, token: str) -> int | None:
        return 0 if token == "[PAD]" else None

    def encode_batch(self, texts: list[str]) -> list[SimpleNamespace]:
        self.seen_texts.extend(texts)
        encodings = []
        for text in texts:
            ids = [1]
            for word in text.split():
                ids.append(100 + (sum(ord(char) for char in word) % 400))
            ids.append(2)
            if self.max_length is not None:
                ids = ids[: self.max_length]
            encodings.append(
                SimpleNamespace(ids=ids, attention_mask=[1] * len(ids), type_ids=[0] * len(ids))
            )
        return encodings


class _FakeSession:
    """Deterministic BERT-like session stub with padded positions carrying nonzero data."""

    def __init__(self, output_names: tuple[str, ...], dim: int) -> None:
        self.output_names = list(output_names)
        self.dim = dim
        self.feeds: list[dict[str, np.ndarray]] = []

    def get_inputs(self) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(name=name)
            for name in ("input_ids", "attention_mask", "token_type_ids")
        ]

    def get_outputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name=name) for name in self.output_names]

    def _hidden(self, input_ids: np.ndarray) -> np.ndarray:
        batch, sequence = input_ids.shape
        hidden = np.zeros((batch, sequence, self.dim), dtype=np.float32)
        tokens = input_ids.astype(np.float32)
        hidden[:, :, 0] = tokens
        if self.dim > 1:
            hidden[:, :, 1] = 2.0 * tokens
        if self.dim > 2:
            hidden[:, :, 2] = 1.0
        if self.dim > 3:
            hidden[:, :, 3] = (tokens % 5) * 0.05
        return hidden

    def _direct(self, feeds: dict[str, np.ndarray]) -> np.ndarray:
        ids = feeds["input_ids"]
        mask = feeds["attention_mask"]
        batch = ids.shape[0]
        pooled = np.zeros((batch, self.dim), dtype=np.float32)
        for row in range(batch):
            active = ids[row][mask[row] == 1]
            pooled[row, 0] = float(active.sum()) / 100.0
            if self.dim > 1:
                pooled[row, 1] = float(active.shape[0])
        return pooled

    def run(self, _output_names, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.feeds.append({key: value.copy() for key, value in feeds.items()})
        hidden = self._hidden(feeds["input_ids"])
        direct = self._direct(feeds)
        outputs: list[np.ndarray] = []
        for name in self.output_names:
            if name == "sentence_embedding":
                outputs.append(direct)
            else:
                # last_hidden_state, token_embeddings, and unknown names use hidden states.
                outputs.append(hidden)
        return outputs


def _make_fake_onnx(
    base_dir: str | Path,
    *,
    model_name: str = "custom",
    dim: int = 4,
    pooling: str | None = "mean",
    query_prefix: str | None = None,
    max_length: int = 8,
    output_names: tuple[str, ...] = ("last_hidden_state",),
    batch_size: int = 8,
) -> tuple[ONNXEmbedder, _FakeTokenizer, _FakeSession]:
    model_dir = Path(base_dir) / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "model.onnx").write_bytes(b"stub-onnx")
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    tokenizer = _FakeTokenizer()
    session = _FakeSession(output_names=output_names, dim=dim)
    embedder = ONNXEmbedder(
        model_dir=model_dir,
        model_name=model_name,
        dim=dim,
        pooling=pooling,
        query_prefix=query_prefix,
        max_length=max_length,
        threads=1,
        batch_size=batch_size,
        _session_factory=lambda _path: session,
        _tokenizer_factory=lambda _path: tokenizer,
    )
    return embedder, tokenizer, session


def test_onnx_mean_pooling_masks_padding_and_is_batch_invariant(tmp_path):
    embedder, tokenizer, session = _make_fake_onnx(
        tmp_path, pooling="mean", dim=4, max_length=8, batch_size=2
    )
    texts = ["alpha beta", "alpha beta gamma delta epsilon zeta eta theta"]
    batched = embedder.embed_documents(texts)
    singles = np.stack(
        [embedder.embed_documents([text], batch_size=1)[0] for text in texts]
    )
    np.testing.assert_allclose(batched, singles, rtol=1e-5, atol=1e-6)
    assert tokenizer.max_length == 8
    assert tokenizer.padding_disabled is True
    assert session.feeds[0]["input_ids"].shape == (2, 8)
    assert (session.feeds[0]["attention_mask"] == 0).any()
    assert set(session.feeds[0]) == {"input_ids", "attention_mask", "token_type_ids"}

    for row, text in enumerate(texts):
        ids = np.asarray(tokenizer.encode_batch([text])[0].ids, dtype=np.float32)
        hidden = np.stack(
            [ids, 2.0 * ids, np.ones_like(ids), (ids % 5) * 0.05], axis=1
        )
        expected = hidden.mean(axis=0)
        expected /= np.linalg.norm(expected)
        np.testing.assert_allclose(batched[row], expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(batched, axis=1), 1.0, rtol=1e-6)

    embedder.close()
    with pytest.raises(MissingModelError):
        embedder.embed_documents(["after close"])


def test_onnx_cls_pooling_uses_first_token(tmp_path):
    embedder, _tokenizer, _session = _make_fake_onnx(
        tmp_path, pooling="cls", dim=4, max_length=8
    )
    vectors = embedder.embed_documents(
        ["alpha beta", "gamma delta epsilon zeta eta theta"]
    )
    expected = np.array([1.0, 2.0, 1.0, 0.05], dtype=np.float32)
    expected /= np.linalg.norm(expected)
    np.testing.assert_allclose(vectors[0], expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(vectors[1], expected, rtol=1e-6, atol=1e-6)


def test_onnx_output_selection_prefers_sentence_embedding_and_falls_back(tmp_path):
    texts = ["alpha beta", "alpha beta gamma delta epsilon"]
    embedder, tokenizer, _session = _make_fake_onnx(
        tmp_path / "sentence",
        pooling="cls",
        dim=4,
        max_length=8,
        output_names=("last_hidden_state", "sentence_embedding"),
    )
    out = embedder.embed_documents(texts)
    for row, text in enumerate(texts):
        ids = tokenizer.encode_batch([text])[0].ids
        expected = np.array([sum(ids) / 100.0, float(len(ids)), 0.0, 0.0], dtype=np.float32)
        expected /= np.linalg.norm(expected)
        np.testing.assert_allclose(out[row], expected, rtol=1e-6, atol=1e-6)

    fallback, _tok, _sess = _make_fake_onnx(
        tmp_path / "fallback",
        pooling="mean",
        dim=4,
        max_length=8,
        output_names=("custom_pooled",),
    )
    vectors = fallback.embed_documents(["alpha beta", "gamma delta"])
    assert vectors.shape == (2, 4)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-6)
    assert not np.allclose(vectors[0], vectors[1])


def test_onnx_query_prefix_applies_only_to_queries(tmp_path):
    bge, bge_tokenizer, _ = _make_fake_onnx(
        tmp_path / "bge",
        model_name="bge-small-en-v1.5",
        dim=384,
        pooling=None,
        max_length=16,
    )
    prefix = MODEL_PRESETS["bge-small-en-v1.5"].query_prefix
    queries = bge.embed_queries(["find the passage", "second query"])
    assert queries.shape == (2, 384)
    assert bge_tokenizer.seen_texts[-2:] == [prefix + "find the passage", prefix + "second query"]
    bge.embed_documents(["plain document"])
    assert bge_tokenizer.seen_texts[-1] == "plain document"

    minilm, minilm_tokenizer, _ = _make_fake_onnx(
        tmp_path / "minilm",
        model_name="all-minilm-l6-v2",
        dim=384,
        pooling=None,
        max_length=12,
    )
    minilm.embed_queries(["find the passage"])
    assert minilm_tokenizer.seen_texts[-1] == "find the passage"

"""Pluggable embedding backends: offline hash baseline and local ONNX Runtime."""

from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .config import DEFAULT_VECTOR_DIM
from .errors import MissingModelError

_WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)


class Embedder(ABC):
    """Common embedder interface. Embeddings must be finite 2-D float arrays."""

    name: str
    dim: int

    @property
    def identity(self) -> str:
        return f"{self.name}:{self.dim}:v1"

    @abstractmethod
    def embed_documents(
        self, texts: list[str], batch_size: int | None = None
    ) -> np.ndarray:
        """Embed passages for storage."""

    def embed_queries(
        self, texts: list[str], batch_size: int | None = None
    ) -> np.ndarray:
        """Embed search queries. Defaults to document encoding."""
        return self.embed_documents(texts, batch_size=batch_size)

    def close(self) -> None:
        """Release resources. The default embedder has nothing to release."""


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("embedding matrix must be two-dimensional")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    safe = np.where(norms > 0, norms, 1.0)
    return (values / safe).astype(np.float32, copy=False)


class DeterministicHashEmbedder(Embedder):
    """Zero-download signed feature-hashing baseline.

    Hashes lower-cased word unigrams and bigrams with BLAKE2b into ``dim``
    buckets, applies sublinear term weighting, and L2-normalizes the result.
    It is deterministic across processes and good for tests and CI, but it has
    no semantic knowledge: paraphrases with different words do not match.
    """

    name = "hash"

    def __init__(self, dim: int = DEFAULT_VECTOR_DIM) -> None:
        if not isinstance(dim, int) or dim < 8:
            raise ValueError("hash embedder dim must be an integer of at least 8")
        self.dim = dim

    @property
    def identity(self) -> str:
        return f"hash:{self.dim}:v1"

    @staticmethod
    def _features(text: str) -> list[str]:
        tokens = _WORD_RE.findall(text.lower())
        return tokens + [f"{left} {right}" for left, right in zip(tokens, tokens[1:])]

    def _embed_one(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        counts: dict[str, int] = {}
        for feature in self._features(text):
            counts[feature] = counts.get(feature, 0) + 1
        for feature, count in counts.items():
            weight = 1.0 if " " not in feature else 0.4
            weight *= 1.0 + math.log(count)
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "little")
            bucket = value % self.dim
            sign = 1.0 if (value >> 63) & 1 else -1.0
            vector[bucket] += sign * weight
        norm = float(np.linalg.norm(vector))
        if norm > 0.0:
            vector /= norm
        return vector

    def embed_documents(
        self, texts: list[str], batch_size: int | None = None
    ) -> np.ndarray:
        del batch_size  # The baseline is stateless and already fast.
        result = np.zeros((len(texts), self.dim), dtype=np.float32)
        for index, text in enumerate(texts):
            if not isinstance(text, str):
                raise TypeError("embedder input must be strings")
            result[index] = self._embed_one(text)
        return result


@dataclass(frozen=True)
class ModelPreset:
    name: str
    pooling: str
    query_prefix: str
    dim: int
    max_length: int


MODEL_PRESETS: dict[str, ModelPreset] = {
    "bge-small-en-v1.5": ModelPreset(
        name="bge-small-en-v1.5",
        pooling="cls",
        query_prefix="Represent this sentence for searching relevant passages: ",
        dim=384,
        max_length=512,
    ),
    "all-minilm-l6-v2": ModelPreset(
        name="all-minilm-l6-v2",
        pooling="mean",
        query_prefix="",
        dim=384,
        max_length=256,
    ),
}


def _import_onnx_runtime() -> tuple[Any, Any]:
    """Import optional ONNX dependencies only when a real session is needed."""
    try:
        import onnxruntime as ort
        from tokenizers import Tokenizer
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise MissingModelError(
            "ONNX embedding needs optional packages. Install with: pip install -e '.[onnx]'"
        ) from exc
    return ort, Tokenizer


class ONNXEmbedder(Embedder):
    """Local ONNX Runtime embedder for INT8 BGE-small or MiniLM models.

    This class never downloads weights. Pass a local directory that contains
    ``model.onnx`` (an INT8/quantized export) and ``tokenizer.json``.
    ONNX Runtime and tokenizers are imported lazily so the offline hash path
    works without installing the optional ``onnx`` extra.

    ``_session_factory`` and ``_tokenizer_factory`` are private dependency-injection
    seams used by tests to exercise tokenization, padding, pooling, and output
    selection without real ONNX files.
    """

    name = "onnx"

    def __init__(
        self,
        model_dir: str | Path | None = None,
        model_name: str = "bge-small-en-v1.5",
        *,
        model_path: str | Path | None = None,
        tokenizer_path: str | Path | None = None,
        dim: int | None = None,
        pooling: str | None = None,
        query_prefix: str | None = None,
        max_length: int | None = None,
        threads: int = 2,
        batch_size: int = 8,
        _session_factory: Callable[[Path], Any] | None = None,
        _tokenizer_factory: Callable[[Path], Any] | None = None,
    ) -> None:
        if model_dir is None and model_path is None:
            raise MissingModelError(
                "ONNXEmbedder needs --model-dir with local model.onnx and tokenizer.json. "
                "No weights are downloaded automatically; see scripts/download_onnx_model.py."
            )
        preset = MODEL_PRESETS.get(model_name)
        if preset is None and (
            dim is None or pooling is None or max_length is None
        ):
            raise ValueError(
                f"unknown model preset '{model_name}'; provide dim, pooling, and max_length"
            )

        base = Path(model_dir) if model_dir is not None else Path(model_path).parent
        self.model_dir = base
        self.model_name = model_name
        self.model_path = Path(model_path) if model_path is not None else base / "model.onnx"
        self.tokenizer_path = (
            Path(tokenizer_path) if tokenizer_path is not None else base / "tokenizer.json"
        )
        if preset is None:
            assert dim is not None and pooling is not None and max_length is not None
            self.pooling = pooling
            self.query_prefix = query_prefix or ""
            self.dim = int(dim)
            self.max_length = int(max_length)
        else:
            self.pooling = pooling if pooling is not None else preset.pooling
            self.query_prefix = (
                query_prefix if query_prefix is not None else preset.query_prefix
            )
            self.dim = int(dim if dim is not None else preset.dim)
            self.max_length = int(
                max_length if max_length is not None else preset.max_length
            )
        if self.dim <= 0 or self.max_length <= 0:
            raise ValueError("dim and max_length must be positive")
        if self.pooling not in {"cls", "mean"}:
            raise ValueError("pooling must be 'cls' or 'mean'")
        if not isinstance(threads, int) or threads < 1:
            raise ValueError("threads must be a positive integer")
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")

        self.threads = threads
        self.batch_size = batch_size
        self._session_factory = _session_factory
        self._tokenizer_factory = _tokenizer_factory
        self._session = None
        self._tokenizer = None
        self._input_names: set[str] = set()
        self._output_names: list[str] = []
        self._pad_id = 0
        self._load()

    @property
    def identity(self) -> str:
        return f"onnx:{self.model_name}:{self.dim}:v1"

    def _load(self) -> None:
        if not self.model_path.is_file():
            raise MissingModelError(
                f"ONNX model file not found: {self.model_path}. "
                "Downloading weights requires your approval; see scripts/download_onnx_model.py."
            )
        if not self.tokenizer_path.is_file():
            raise MissingModelError(
                f"tokenizer file not found: {self.tokenizer_path}. "
                "Run scripts/download_onnx_model.py to fetch model.onnx and tokenizer.json."
            )
        if self._session_factory is not None:
            self._session = self._session_factory(self.model_path)
        else:
            ort, _ = _import_onnx_runtime()
            options = ort.SessionOptions()
            options.intra_op_num_threads = self.threads
            options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            options.log_severity_level = 3
            self._session = ort.InferenceSession(
                str(self.model_path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
        self._input_names = {item.name for item in self._session.get_inputs()}
        self._output_names = [item.name for item in self._session.get_outputs()]
        if "input_ids" not in self._input_names or "attention_mask" not in self._input_names:
            raise MissingModelError(
                f"unexpected ONNX inputs {sorted(self._input_names)}; expected input_ids and attention_mask"
            )
        unknown = self._input_names - {"input_ids", "attention_mask", "token_type_ids"}
        if unknown:
            raise MissingModelError(
                f"unsupported ONNX inputs {sorted(unknown)}; expected BERT-style inputs"
            )

        if self._tokenizer_factory is not None:
            tokenizer = self._tokenizer_factory(self.tokenizer_path)
        else:
            _, tokenizer_class = _import_onnx_runtime()
            tokenizer = tokenizer_class.from_file(str(self.tokenizer_path))
        tokenizer.enable_truncation(max_length=self.max_length)
        tokenizer.no_padding()
        self._tokenizer = tokenizer
        pad_id = tokenizer.token_to_id("[PAD]")
        self._pad_id = int(pad_id) if pad_id is not None else 0

    def _run_batch(self, texts: list[str]) -> np.ndarray:
        if self._session is None or self._tokenizer is None:
            raise MissingModelError("ONNX embedder is closed")
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        encodings = self._tokenizer.encode_batch(texts)
        max_len = max(1, max(len(enc.ids) for enc in encodings))
        count = len(encodings)
        input_ids = np.full((count, max_len), self._pad_id, dtype=np.int64)
        attention_mask = np.zeros((count, max_len), dtype=np.int64)
        token_type_ids = np.zeros((count, max_len), dtype=np.int64)
        for row, encoding in enumerate(encodings):
            length = min(len(encoding.ids), max_len)
            input_ids[row, :length] = encoding.ids[:length]
            attention_mask[row, :length] = encoding.attention_mask[:length]
            token_type_ids[row, :length] = encoding.type_ids[:length]

        feeds: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = token_type_ids
        outputs = self._session.run(None, feeds)
        by_name = dict(zip(self._output_names, outputs))

        if "sentence_embedding" in by_name:
            pooled = np.asarray(by_name["sentence_embedding"], dtype=np.float32)
            if pooled.ndim == 3:
                pooled = pooled[:, 0, :]
            elif pooled.ndim != 2:
                pooled = pooled.reshape(count, -1)
        else:
            hidden_name = next(
                (
                    name
                    for name in ("last_hidden_state", "token_embeddings")
                    if name in by_name
                ),
                self._output_names[0],
            )
            hidden = np.asarray(by_name[hidden_name], dtype=np.float32)
            if hidden.ndim == 2:
                pooled = hidden
            elif hidden.ndim == 3:
                if self.pooling == "cls":
                    pooled = hidden[:, 0, :]
                else:
                    mask = attention_mask[..., None].astype(np.float32)
                    pooled = (hidden * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1.0, None)
            else:
                raise MissingModelError(
                    f"unsupported ONNX output rank {hidden.ndim} for '{hidden_name}'"
                )

        if pooled.shape != (count, self.dim):
            raise MissingModelError(
                f"ONNX model returned shape {pooled.shape}, expected ({count}, {self.dim})"
            )
        if not np.all(np.isfinite(pooled)):
            raise MissingModelError("ONNX model returned non-finite embeddings")
        return _l2_normalize(pooled)

    def embed_documents(
        self, texts: list[str], batch_size: int | None = None
    ) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        size = self.batch_size if batch_size is None else int(batch_size)
        if size < 1:
            raise ValueError("batch_size must be positive")
        output = np.empty((len(texts), self.dim), dtype=np.float32)
        for start in range(0, len(texts), size):
            batch = texts[start : start + size]
            if not all(isinstance(text, str) for text in batch):
                raise TypeError("embedder input must be strings")
            output[start : start + len(batch)] = self._run_batch(batch)
        return output

    def embed_queries(
        self, texts: list[str], batch_size: int | None = None
    ) -> np.ndarray:
        if self.query_prefix:
            texts = [self.query_prefix + text for text in texts]
        return self.embed_documents(texts, batch_size=batch_size)

    def close(self) -> None:
        self._session = None
        self._tokenizer = None


def make_embedder(
    embedder_name: str,
    *,
    model_dir: str | Path | None = None,
    model_name: str | None = None,
    threads: int = 2,
    batch_size: int = 8,
) -> Embedder:
    """Build an embedder from CLI-style options without downloading anything."""
    if embedder_name == "hash":
        return DeterministicHashEmbedder()
    if embedder_name == "onnx":
        if model_dir is None:
            raise MissingModelError(
                "--model-dir is required with --embedder onnx; no weights are downloaded automatically"
            )
        return ONNXEmbedder(
            model_dir=model_dir,
            model_name=model_name or "bge-small-en-v1.5",
            threads=threads,
            batch_size=batch_size,
        )
    raise ValueError(f"unknown embedder '{embedder_name}'; choose 'hash' or 'onnx'")

"""Project-specific exceptions."""


class TinyRagError(Exception):
    """Base exception for expected, user-facing failures."""


class IndexConfigMismatch(TinyRagError):
    """Raised when an index was built with a different embedder or chunking setup."""


class DenseFormatError(TinyRagError):
    """Raised when the flat INT8 vector file is missing, truncated, or malformed."""


class MissingModelError(TinyRagError):
    """Raised when local ONNX model files or optional dependencies are unavailable."""

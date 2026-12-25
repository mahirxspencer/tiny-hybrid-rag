"""Per-vector symmetric INT8 quantization helpers."""

from __future__ import annotations

import numpy as np

INT8_MAX = 127


def quantize_vector(vector: np.ndarray | list[float]) -> tuple[np.ndarray, float]:
    """Quantize one vector to signed INT8 using a single symmetric scale.

    The scale is ``max(abs(x)) / 127``. The all-zero vector is stored as zeros
    with scale 0.0.
    """
    values = np.asarray(vector, dtype=np.float32)
    if values.ndim != 1:
        raise ValueError("quantize_vector expects a 1-D vector")
    if not np.all(np.isfinite(values)):
        raise ValueError("cannot quantize non-finite values")
    if values.size == 0:
        return np.zeros(0, dtype=np.int8), 0.0

    max_abs = float(np.max(np.abs(values)))
    if max_abs == 0.0:
        return np.zeros(values.shape[0], dtype=np.int8), 0.0

    scale = max_abs / INT8_MAX
    quantized = np.rint(values / scale)
    quantized = np.clip(quantized, -INT8_MAX, INT8_MAX).astype(np.int8)
    return quantized, float(scale)


def dequantize_vector(quantized: np.ndarray, scale: float) -> np.ndarray:
    """Restore a float32 vector from INT8 values and its per-vector scale."""
    return np.asarray(quantized, dtype=np.float32) * np.float32(scale)


def worst_case_component_error(max_abs: float) -> float:
    """Half of one quantization step for a vector with the given max magnitude."""
    return abs(float(max_abs)) / (2.0 * INT8_MAX)

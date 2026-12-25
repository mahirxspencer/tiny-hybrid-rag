import numpy as np
import pytest

from tiny_rag.quantization import (
    INT8_MAX,
    dequantize_vector,
    quantize_vector,
    worst_case_component_error,
)


def test_quantize_known_vector_uses_symmetric_scale():
    vector = np.array([1.0, -0.5, 0.0, 0.25, -1.0], dtype=np.float32)
    quantized, scale = quantize_vector(vector)
    assert quantized.dtype == np.int8
    assert scale == pytest.approx(1.0 / INT8_MAX)
    assert quantized[0] == 127
    assert quantized[-1] == -127
    assert quantized[2] == 0
    assert int(np.max(np.abs(quantized.astype(np.int16)))) <= 127
    reconstructed = dequantize_vector(quantized, scale)
    error = np.abs(reconstructed - vector)
    assert float(error.max()) <= scale / 2.0 + 1e-6


def test_error_bound_holds_for_random_vectors():
    rng = np.random.default_rng(2026)
    vectors = rng.normal(size=(200, 384)).astype(np.float32)
    for vector in vectors:
        quantized, scale = quantize_vector(vector)
        reconstructed = dequantize_vector(quantized, scale)
        max_abs = float(np.max(np.abs(vector)))
        bound = worst_case_component_error(max_abs)
        assert bound == pytest.approx(max_abs / 254.0)
        assert float(np.max(np.abs(reconstructed - vector))) <= bound + 1e-6


def test_unit_vector_quantization_keeps_cosine_above_0999():
    rng = np.random.default_rng(7)
    vectors = rng.normal(size=(50, 384)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    similarities = []
    for vector in vectors:
        quantized, scale = quantize_vector(vector)
        reconstructed = dequantize_vector(quantized, scale)
        # Unit vectors have max_abs <= 1, so the worst-case coordinate error is 1/254.
        assert float(np.max(np.abs(reconstructed - vector))) <= 1.0 / 254.0 + 1e-6
        cosine = float(
            np.dot(vector, reconstructed)
            / (np.linalg.norm(vector) * np.linalg.norm(reconstructed))
        )
        assert cosine > 0.999
        similarities.append(cosine)
    assert float(np.mean(similarities)) > 0.9995


def test_zero_vector_is_handled_without_nan():
    quantized, scale = quantize_vector(np.zeros(16, dtype=np.float32))
    assert scale == 0.0
    assert quantized.dtype == np.int8
    assert not quantized.any()
    assert not dequantize_vector(quantized, scale).any()


def test_quantization_rejects_bad_inputs():
    with pytest.raises(ValueError):
        quantize_vector(np.zeros((2, 2), dtype=np.float32))
    with pytest.raises(ValueError):
        quantize_vector(np.array([1.0, np.nan], dtype=np.float32))
    with pytest.raises(ValueError):
        quantize_vector(np.array([1.0, np.inf], dtype=np.float32))

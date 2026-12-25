import numpy as np
import pytest

from tiny_rag.dense_store import DenseStore
from tiny_rag.errors import DenseFormatError


def test_dense_store_contiguous_sparse_writes_and_reads(tmp_path):
    path = tmp_path / "vectors.i8"
    dim = 8
    with DenseStore(path, dim, readonly=False) as store:
        rows = np.arange(3 * dim, dtype=np.int16).reshape(3, dim).astype(np.int8)
        store.write_rows([0, 1, 2], rows)
        assert store.rows == 3
        assert path.stat().st_size == 3 * dim
        # Write into a new slot after a gap.
        store.write_rows([4], np.full((1, dim), -5, dtype=np.int8))
        assert store.rows == 5
        np.testing.assert_array_equal(store.matrix_for_ids([0, 1, 2]), rows)
        fifth = np.full(dim, -5, dtype=np.int8)
        np.testing.assert_array_equal(store.matrix_for_ids([1, 4]), np.stack([rows[1], fifth]))
        np.testing.assert_array_equal(store.matrix_for_ids([4, 1]), np.stack([fifth, rows[1]]))
        # Overwrite an old slot (free-slot reuse path).
        store.write_rows([1], np.full((1, dim), 7, dtype=np.int8))
        np.testing.assert_array_equal(store.matrix_for_ids([1])[0], np.full(dim, 7, dtype=np.int8))

    reopened = DenseStore(path, dim, readonly=True)
    try:
        assert reopened.rows == 5
        np.testing.assert_array_equal(reopened.matrix_for_ids([0, 1, 2])[0], rows[0])
        np.testing.assert_array_equal(reopened.matrix_for_ids([4])[0], np.full(dim, -5, dtype=np.int8))
        with pytest.raises(DenseFormatError):
            reopened.write_rows([0], np.zeros((1, dim), dtype=np.int8))
        with pytest.raises(DenseFormatError):
            reopened.matrix_for_ids([5])
        assert reopened.matrix_for_ids([]).shape == (0, dim)
    finally:
        reopened.close()


def test_dense_store_rejects_malformed_files_and_shapes(tmp_path):
    path = tmp_path / "vectors.i8"
    path.write_bytes(b"\x00" * 10)
    with pytest.raises(DenseFormatError):
        DenseStore(path, 8, readonly=True)

    valid = tmp_path / "valid.i8"
    with DenseStore(valid, 4, readonly=False) as store:
        with pytest.raises(ValueError):
            store.write_rows([0], np.zeros((2, 4), dtype=np.int8))
        with pytest.raises(ValueError):
            store.write_rows([-1], np.zeros((1, 4), dtype=np.int8))
        store.write_rows([0], np.ones((1, 4), dtype=np.int8))

    missing = DenseStore(tmp_path / "absent.i8", 4, readonly=True)
    assert missing.rows == 0
    assert missing.matrix_for_ids([]).shape == (0, 4)
    with pytest.raises(DenseFormatError):
        missing.matrix_for_ids([0])
    missing.close()

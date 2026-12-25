"""Flat memory-mapped INT8 vector file.

The file has no header and no per-row padding: row ``vec_id`` occupies bytes
``[vec_id * dim, (vec_id + 1) * dim)``. Scales, norms, and chunk mappings live
in SQLite.
"""

from __future__ import annotations

import mmap
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .errors import DenseFormatError


class DenseStore:
    """Read/write access to a flat ``row * dim`` INT8 file via ``mmap``."""

    def __init__(self, path: str | Path, dim: int, readonly: bool = True) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.path = Path(path)
        self.dim = int(dim)
        self.readonly = bool(readonly)
        self.rows = 0
        self._fh = None
        self._mm: mmap.mmap | None = None

        if self.path.exists():
            size = self.path.stat().st_size
            if size % self.dim != 0:
                raise DenseFormatError(
                    f"dense file {self.path} has {size} bytes, not a multiple of dim {self.dim}"
                )
            self.rows = size // self.dim
            if self.rows > 0:
                self._map()
        elif not self.readonly:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def _map(self) -> None:
        self._close_map()
        mode = "rb" if self.readonly else "r+b"
        self._fh = open(self.path, mode)
        size = os.fstat(self._fh.fileno()).st_size
        if size != self.rows * self.dim:
            self._close_map()
            raise DenseFormatError(f"dense file {self.path} changed size while opening")
        if size > 0:
            access = mmap.ACCESS_READ if self.readonly else mmap.ACCESS_WRITE
            self._mm = mmap.mmap(self._fh.fileno(), size, access=access)

    def _close_map(self) -> None:
        if self._mm is not None:
            try:
                if not self.readonly:
                    self._mm.flush()
                self._mm.close()
            except BufferError:
                # A caller may still hold an ndarray view; dropping the
                # reference lets Python close the mapping when the view dies.
                pass
            self._mm = None
        if self._fh is not None:
            try:
                self._fh.close()
            finally:
                self._fh = None

    def ensure_rows(self, rows: int) -> None:
        """Grow the file to at least ``rows`` vectors."""
        if rows < 0:
            raise ValueError("rows must be non-negative")
        if self.readonly:
            raise DenseFormatError("cannot grow a read-only dense store")
        if rows <= self.rows and (self._mm is not None or rows == 0):
            return
        if rows <= self.rows and self._mm is None:
            # Empty or mapped-away writable store with existing data: remap.
            self._map()
            return

        if self._mm is not None:
            self._mm.flush()
            self._mm.close()
            self._mm = None
        if self._fh is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.path, "w+b")
        self._fh.truncate(rows * self.dim)
        self._fh.flush()
        self.rows = rows
        self._mm = mmap.mmap(self._fh.fileno(), rows * self.dim, access=mmap.ACCESS_WRITE)

    def write_rows(self, vec_ids: Sequence[int], rows: np.ndarray) -> None:
        """Write INT8 rows into the given vector slots and flush the mapping."""
        if self.readonly:
            raise DenseFormatError("cannot write to a read-only dense store")
        ids = [int(value) for value in vec_ids]
        matrix = np.ascontiguousarray(rows, dtype=np.int8)
        if matrix.ndim != 2 or matrix.shape != (len(ids), self.dim):
            raise ValueError(
                f"expected an INT8 matrix of shape ({len(ids)}, {self.dim}), got {matrix.shape}"
            )
        if not ids:
            return
        if min(ids) < 0:
            raise ValueError("vector IDs must be non-negative")
        needed = max(ids) + 1
        if needed > self.rows or self._mm is None:
            self.ensure_rows(max(needed, self.rows))
        if self._mm is None:
            raise DenseFormatError("dense mapping is unavailable")

        contiguous = ids == list(range(ids[0], ids[0] + len(ids)))
        if contiguous:
            start = ids[0] * self.dim
            self._mm[start : start + len(ids) * self.dim] = matrix.tobytes()
        else:
            for slot, row in zip(ids, matrix):
                offset = slot * self.dim
                self._mm[offset : offset + self.dim] = row.tobytes()
        self._mm.flush()

    def matrix_for_ids(self, vec_ids: Sequence[int]) -> np.ndarray:
        """Return an INT8 matrix for ``vec_ids``.

        A contiguous run is returned as a read-only view over the mapping.
        Sparse or unsorted IDs use NumPy fancy indexing, which copies the rows.
        """
        if len(vec_ids) == 0:
            return np.empty((0, self.dim), dtype=np.int8)
        if self._mm is None or self.rows == 0:
            raise DenseFormatError(f"dense file {self.path} has no mapped rows")
        ids = np.asarray(vec_ids, dtype=np.int64)
        if ids.ndim != 1:
            raise ValueError("vec_ids must be one-dimensional")
        if int(ids.min()) < 0 or int(ids.max()) >= self.rows:
            raise DenseFormatError(
                f"vector slot out of range for {self.path}: rows={self.rows}"
            )
        consecutive = len(ids) > 0 and int(ids[-1] - ids[0] + 1) == len(ids)
        if consecutive:
            consecutive = bool(np.all(np.diff(ids) == 1))
        if consecutive:
            start = int(ids[0]) * self.dim
            return np.frombuffer(
                self._mm,
                dtype=np.int8,
                count=len(ids) * self.dim,
                offset=start,
            ).reshape(len(ids), self.dim)
        full = np.frombuffer(
            self._mm,
            dtype=np.int8,
            count=self.rows * self.dim,
        ).reshape(self.rows, self.dim)
        return full[ids]

    def close(self) -> None:
        self._close_map()

    def __enter__(self) -> "DenseStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

"""Unpadded batches of arrays with a variable leading dimension."""

from numbers import Integral

import numpy as np

from ray.util.annotations import DeveloperAPI


class RaggedArray(np.ndarray):
    """Mark an individual NumPy row so batching never stacks its contents."""


@DeveloperAPI
class DeferredRow:
    """A row that a RaggedBatch carries in an encoded form.

    Batching, slicing, and framework conversions pass the row through
    unchanged. A Learner materializes the row when it copies a micro-batch
    to its device, so a row is whole only while its micro-batch is computed.
    `len()` of the row is the leading extent of its array.
    """

    __slots__ = ()

    def materialize(self) -> np.ndarray:
        """Return a new array holding the row."""
        raise NotImplementedError


@DeveloperAPI
class RaggedBatch:
    """A batch-axis leaf whose items are NumPy arrays or framework tensors.

    Each item retains its own leading extent and dtype. A leaf stays ragged
    even when the rows in one batch happen to have equal shapes. An item may
    also be a `DeferredRow`, which the batch carries as it is.
    """

    def __init__(self, rows):
        self._rows = tuple(rows)

    def __len__(self):
        return len(self._rows)

    def __iter__(self):
        return iter(self._rows)

    def __getitem__(self, index):
        if isinstance(index, Integral):
            row = self._rows[index]
            return row.view(RaggedArray) if isinstance(row, np.ndarray) else row
        if isinstance(index, slice):
            return RaggedBatch(self._rows[index])
        return RaggedBatch(self._rows[i] for i in index)

    def __add__(self, other):
        if not isinstance(other, RaggedBatch):
            return NotImplemented
        return RaggedBatch((*self._rows, *other._rows))

    def replace(self, index, value):
        """Replace one time-axis row or an equal-length slice of rows."""
        rows = list(self._rows)
        if isinstance(index, slice) and len(range(*index.indices(len(rows)))) != len(
            value
        ):
            raise IndexError("RaggedBatch slice replacement cannot change its length")
        rows[index] = value
        return RaggedBatch(rows)

    def map(self, convert):
        return RaggedBatch(convert(row) for row in self._rows)

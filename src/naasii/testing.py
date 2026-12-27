"""Test doubles shared by the test suite."""

import numpy as np


class SequenceRng:
    def __init__(self, outputs: list[np.ndarray | list[int]]):
        self._outputs = [np.asarray(output, dtype=np.int64) for output in outputs]

    def integers(self, low, high=None, size=None, dtype=np.int64):
        if not self._outputs:
            raise AssertionError("SequenceRng ran out of outputs")

        next_output = self._outputs.pop(0).astype(dtype)
        if size is None:
            expected_shape = ()
        elif isinstance(size, tuple):
            expected_shape = size
        else:
            expected_shape = (size,)

        if next_output.shape != expected_shape:
            raise AssertionError(
                f"Expected shape {expected_shape}, got {next_output.shape}"
            )

        return next_output

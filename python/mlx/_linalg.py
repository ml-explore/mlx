# Copyright © 2026 Apple Inc.

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mlx.core import StreamOrDevice, array


def outer(x1: array, x2: array, /, *, stream: StreamOrDevice = None) -> array:
    """Compute the outer product of two vectors.

    Args:
        x1 (array): First 1-D input.
        x2 (array): Second 1-D input.
        stream (Stream, optional): Stream or device. Defaults to None.

    Returns:
        array: The outer product with shape (x1.size, x2.size).
    """
    import mlx.core as mx

    if x1.ndim != 1 or x2.ndim != 1:
        raise ValueError("Both inputs to linalg.outer must be 1-D arrays.")
    return mx.outer(x1, x2, stream=stream)

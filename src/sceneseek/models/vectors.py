"""Vector helpers."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from sceneseek.models.base import FloatMatrix


def l2_normalize(matrix: NDArray[np.float32]) -> FloatMatrix:
    if matrix.size == 0:
        return matrix.astype(np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    return (matrix / norms).astype(np.float32)

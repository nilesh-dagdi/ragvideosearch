"""Remote SigLIP 2 image/text embedder (served by the vaultstack model server)."""

from __future__ import annotations

import base64
from collections.abc import Sequence
from typing import Any

import numpy as np

from sceneseek.domain.errors import ModelResponseError
from sceneseek.models.base import FloatMatrix
from sceneseek.models.http import JsonPoster
from sceneseek.models.vectors import l2_normalize


class RemoteSiglipEmbedder:
    def __init__(
        self,
        client: JsonPoster,
        *,
        batch_size: int = 16,
        dim: int = 768,
    ) -> None:
        self._client = client
        self._batch_size = batch_size
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    async def embed_images(self, images: Sequence[bytes]) -> FloatMatrix:
        if not images:
            return np.zeros((0, self._dim), dtype=np.float32)
        payload = {
            "images": [base64.b64encode(image).decode("ascii") for image in images],
            "batch_size": self._batch_size,
        }
        data = await self._client.post_json("/embed/visual-images", payload)
        return self._parse(data)

    async def embed_text(self, texts: Sequence[str]) -> FloatMatrix:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        data = await self._client.post_json(
            "/embed/visual-text",
            {"texts": list(texts), "batch_size": self._batch_size},
        )
        return self._parse(data)

    def _parse(self, data: dict[str, Any]) -> FloatMatrix:
        try:
            matrix = np.asarray(data["vectors"], dtype=np.float32)
        except (KeyError, TypeError, ValueError) as exc:
            raise ModelResponseError(f"bad visual embedding response: {exc}") from exc
        if matrix.ndim != 2 or matrix.shape[1] != self._dim:
            raise ModelResponseError(
                f"expected vectors with dim {self._dim}, got shape {matrix.shape}"
            )
        return l2_normalize(matrix)

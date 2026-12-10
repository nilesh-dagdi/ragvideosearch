from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from sceneseek.config import get_settings
from sceneseek.domain.models import Frame, SegmentFrames
from sceneseek.models.factory import build_models

pytestmark = pytest.mark.remote


def _red_jpeg() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (224, 224), (200, 20, 20)).save(buffer, format="JPEG")
    return buffer.getvalue()


@pytest.mark.asyncio
async def test_remote_embeddings_and_vlm_roundtrip() -> None:
    settings = get_settings()
    bundle = build_models(settings)
    try:
        images = await bundle.image_embedder.embed_images([_red_jpeg(), _red_jpeg()])
        assert images.shape == (2, 768)
        assert np.allclose(np.linalg.norm(images, axis=1), 1.0, atol=1e-4)

        visual_text = await bundle.image_embedder.embed_text(["a solid red square"])
        assert visual_text.shape == (1, 768)

        texts = await bundle.text_embedder.embed(["a person looks sad", "a red image"])
        assert texts.shape == (2, 1024)
        assert np.allclose(np.linalg.norm(texts, axis=1), 1.0, atol=1e-4)

        segment = SegmentFrames(
            video_id="v1",
            index=0,
            start_s=0.0,
            end_s=1.0,
            frames=(Frame(0.5, _red_jpeg()),),
        )
        captions = await bundle.captioner.caption([segment])
        assert len(captions) == 1

        scores = await bundle.reranker.score("a red square", [segment])
        assert len(scores) == 1
        assert 0.0 <= scores[0] <= 1.0
    finally:
        await bundle.aclose()

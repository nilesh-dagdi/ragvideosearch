"""Typed application errors."""

from __future__ import annotations


class SceneSeekError(Exception):
    """Base class for all application errors."""


class ConfigError(SceneSeekError):
    pass


class InvalidInputError(SceneSeekError):
    pass


class UnsupportedMediaError(InvalidInputError):
    pass


class UploadTooLargeError(InvalidInputError):
    pass


class ProbeError(SceneSeekError):
    pass


class SceneDetectionError(SceneSeekError):
    pass


class FrameExtractionError(SceneSeekError):
    pass


class ModelError(SceneSeekError):
    pass


class ModelUnavailableError(ModelError):
    pass


class ModelResponseError(ModelError):
    pass


class ModelNotFoundError(ModelResponseError):
    """The configured model is absent from the server (permanent, do not retry)."""


class StorageError(SceneSeekError):
    pass


class IndexingError(SceneSeekError):
    pass


class AsrError(SceneSeekError):
    """Speech transcription failed; the video stays visually searchable."""


class ClipCutError(SceneSeekError):
    pass


class NotFoundError(SceneSeekError):
    pass

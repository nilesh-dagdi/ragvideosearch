"""Shared async HTTP client for remote model servers (with retries)."""

from __future__ import annotations

from typing import Any, Protocol, cast

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from sceneseek.domain.errors import ModelNotFoundError, ModelResponseError, ModelUnavailableError


class JsonPoster(Protocol):
    async def post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]: ...


class RemoteHttpClient:
    def __init__(
        self,
        base_url: str,
        *,
        timeout_s: float = 60.0,
        attempts: int = 3,
    ) -> None:
        self._attempts = max(1, attempts)
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=httpx.Timeout(timeout_s),
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> RemoteHttpClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def get_json(self, path: str) -> dict[str, Any]:
        response = await self._client.get(path)
        return self._parse(response, path)

    async def post_bytes(
        self, path: str, data: bytes, *, headers: dict[str, str] | None = None
    ) -> dict[str, Any]:
        """Post a raw body once (no retry); used for large ASR uploads."""
        response = await self._client.post(path, content=data, headers=headers or {})
        return self._parse(response, path)

    async def post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] | None = None
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(self._attempts),
            wait=wait_exponential(multiplier=0.5, max=8.0),
            retry=retry_if_exception_type((httpx.TransportError, ModelUnavailableError)),
            reraise=True,
        ):
            with attempt:
                response = await self._client.post(path, json=payload)
                result = self._parse(response, path)
        if result is None:  # pragma: no cover - retrying always returns or raises
            raise ModelResponseError(f"no response from {path}")
        return result

    @staticmethod
    def _parse(response: httpx.Response, path: str) -> dict[str, Any]:
        if response.status_code == 429 or response.status_code >= 500:
            raise ModelUnavailableError(
                f"{path} -> HTTP {response.status_code}: {response.text[:200]}"
            )
        if response.status_code == 404:
            body = response.text.lower()
            if "model" in body and "not found" in body:
                raise ModelNotFoundError(f"{path} -> HTTP 404: {response.text[:200]}")
        if response.status_code >= 400:
            raise ModelResponseError(
                f"{path} -> HTTP {response.status_code}: {response.text[:200]}"
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise ModelResponseError(f"{path} returned invalid JSON") from exc
        if not isinstance(data, dict):
            raise ModelResponseError(f"{path} returned unexpected JSON type")
        return cast(dict[str, Any], data)

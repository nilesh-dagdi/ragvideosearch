"""Prometheus metrics for the SceneSeek API and pipelines.

A dedicated :class:`CollectorRegistry` keeps the metrics isolated from any
process-wide default registry (and makes tests deterministic). The helpers below
are the only place that touches the collectors, so call sites stay one-liners.
"""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from starlette.responses import Response

REGISTRY = CollectorRegistry()

HTTP_REQUESTS = Counter(
    "sceneseek_http_requests_total",
    "Total HTTP requests",
    ["method", "path", "status"],
    registry=REGISTRY,
)
HTTP_LATENCY = Histogram(
    "sceneseek_http_request_seconds",
    "HTTP request latency in seconds",
    ["path"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
    registry=REGISTRY,
)

SEARCH_TOTAL = Counter("sceneseek_search_total", "Search requests", ["rerank"], registry=REGISTRY)
SEARCH_LATENCY = Histogram(
    "sceneseek_search_seconds",
    "Search latency in seconds",
    ["rerank"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0),
    registry=REGISTRY,
)
SEARCH_RESULTS = Histogram(
    "sceneseek_search_results",
    "Number of hits returned per search",
    buckets=(0, 1, 2, 3, 5, 8, 10, 15, 20),
    registry=REGISTRY,
)

INDEX_TOTAL = Counter("sceneseek_index_total", "Indexing jobs", ["status"], registry=REGISTRY)
INDEX_LATENCY = Histogram(
    "sceneseek_index_seconds",
    "Indexing job duration in seconds",
    buckets=(5, 15, 30, 60, 120, 300, 600, 1200, 1800),
    registry=REGISTRY,
)
INDEX_SEGMENTS = Counter(
    "sceneseek_index_segments_total",
    "Segments processed by indexing",
    ["outcome"],
    registry=REGISTRY,
)
ACTIVE_JOBS = Gauge("sceneseek_active_jobs", "Currently running indexing jobs", registry=REGISTRY)

CLIP_TOTAL = Counter("sceneseek_clips_total", "Clip renders", ["cached"], registry=REGISTRY)


def observe_http(method: str, path: str, status: int, seconds: float) -> None:
    HTTP_REQUESTS.labels(method=method, path=path, status=str(status)).inc()
    HTTP_LATENCY.labels(path=path).observe(seconds)


def observe_search(rerank: bool, seconds: float, results: int) -> None:
    key = "true" if rerank else "false"
    SEARCH_TOTAL.labels(rerank=key).inc()
    SEARCH_LATENCY.labels(rerank=key).observe(seconds)
    SEARCH_RESULTS.observe(results)


def observe_index(status: str, seconds: float, *, done: int, failed: int) -> None:
    INDEX_TOTAL.labels(status=status).inc()
    INDEX_LATENCY.observe(seconds)
    INDEX_SEGMENTS.labels(outcome="done").inc(done)
    if failed:
        INDEX_SEGMENTS.labels(outcome="failed").inc(failed)


def observe_clip(cached: bool) -> None:
    CLIP_TOTAL.labels(cached="true" if cached else "false").inc()


def metrics_response() -> Response:
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)

# SceneSeek — Video Scene & Emotion Search (RAG)

> Final implemented plan. This document is the source of truth for the build.
> It is adapted to the actual hardware discovered on this workstation.

---

## 1. Goal

A user uploads a video. The system indexes it. The user then types a
natural-language query (e.g. "leaf falling", "boy is sad", "two people laughing
in a kitchen") and receives the best-matching short clips as
`start`/`end` timestamps plus a playable `.mp4` cut from the original,
ranked by relevance.

**Scope (v1):** visual content and emotions only. No audio, no speech, no
Whisper.

### Non-goals (v1)
- Audio/speech search
- Multi-user auth, billing, multi-tenant isolation
- Live streams
- Fine-tuning models

### Success criteria
| Metric | Target |
|---|---|
| Search latency p95 (excluding clip cutting) | < 500 ms (rerank off), < 4 s (rerank on) |
| Recall@5 on the eval set | >= 0.80 |
| Indexing speed | **No 1x realtime requirement.** Remote Ollama captioning is serialized; throughput is measured and documented. |
| Clip accuracy | boundaries within +/- 1 s |
| Core-logic coverage | >= 80% (excluding model wrappers) |

---

## 2. Hardware & environment (verified)

### Local workstation (this PC)
- Windows 11, Intel i5-12450H, 15.7 GB RAM
- GPU: RTX 3050 Laptop (4 GB) — **not used for inference**
- Disk: `D:` 80 GB free (project lives here); `C:` tight
- Python: 3.12 available at `C:\Python312` (pinned via `uv`)
- `uv 0.13.6`, git, Docker Desktop (WSL2 backend), `docker compose v2`
- ffmpeg/ffprobe: `D:\editrepo\tools\ffmpeg\bin` (gyan 9.0.2)
- No `make` → ship `Makefile` (CI/POSIX) **and** `tasks.ps1` (Windows)

### Model host — `vaultstackai` (SSH `nilesh@vaultstackai`, Tailscale)
- GPU: **RTX 5090 Laptop, 24 GB**, CUDA works (`torch 2.14.1+cu130`)
- Env: `/home/nilesh/embed-venv` → torch cu130, transformers 5.18.0,
  sentence-transformers 6.1.0
- Cached HF weights: `BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`
- Ollama 0.16.1: `qwen2.5vl:7b` (Q4), `bge-m3` (F16, 1024-dim, 8192 ctx)
- No SigLIP yet; `transformers` exposes `Siglip2Model`/`Siglip2Processor`
- **No sudo** → cannot edit the root `ollama.service` env (accept default
  parallelism = serialized captioning)
- Disk `/`: 89 GB free; port `11435` free (11434 = Ollama)
- `rsync`/`scp` available

### Inference topology (all models on vaultstack)
```
local PC                                          vaultstackai (RTX 5090 24GB)
+-----------------------------+   SSH -L tunnel   +--------------------------------+
| FastAPI (sceneseek.api)     |------------------>| 127.0.0.1:11435                |
| indexing worker / bg tasks  |                   |   sceneseek model_server       |
| ffmpeg / PyAV decode        |                   |   - SigLIP 2 (image + text)    |
| PySceneDetect               |                   |   - BGE-M3 (text)              |
| Qdrant (Docker, localhost)  |                   | 127.0.0.1:11434                |
| SQLite (local file)         |------------------>|   Ollama: qwen2.5vl:7b         |
+-----------------------------+                   +--------------------------------+
```
- One SSH connection forwards both `11434` and `11435`.
- The local machine runs **no torch** — all embeddings/VLM are HTTP calls.
- Frames are JPEG-encoded locally and shipped to vaultstack, reused for both
  SigLIP embedding and VLM captioning.
- **Single fixed embedding source:** the unified model server (SigLIP + BGE-M3).
  Do not mix runtimes in one index.

---

## 3. Tech stack (pinned choices)

| Concern | Choice |
|---|---|
| Language | Python 3.12 (pinned via `uv`) |
| Package manager | `uv` (lockfile) |
| API | FastAPI + Pydantic v2 |
| Settings | `pydantic-settings` + YAML source + env override |
| Job queue | `BackgroundTasks` behind a `JobQueue` port (arq/Redis optional extra) |
| Metadata DB | SQLite via SQLModel/SQLAlchemy |
| Vector DB | Qdrant (Docker), named vectors + Query API RRF fusion |
| Scene detection | PySceneDetect `AdaptiveDetector` |
| Video IO | ffmpeg/ffprobe subprocess + PyAV decode; Pillow for images |
| Visual embeddings | SigLIP 2 via remote model server |
| Text embeddings | BGE-M3 via remote model server |
| Captioning/rerank VLM | Qwen2.5-VL-7B via Ollama (remote) |
| Logging | structlog (JSON) + correlation ids |
| Testing | pytest, pytest-asyncio, hypothesis, respx |
| Quality | ruff (lint+format), mypy --strict (core), pre-commit |
| Containers | Docker Compose (qdrant; redis optional profile) |
| CI | GitHub Actions (lint, type, unit tests) |

---

## 4. Repository layout

```
sceneseek/
├── PROJECT_PLAN.md
├── pyproject.toml
├── uv.lock
├── README.md
├── Makefile
├── tasks.ps1
├── docker-compose.yml
├── .env.example
├── .pre-commit-config.yaml
├── .gitignore
├── .github/workflows/ci.yml
├── configs/default.yaml
├── prompts/{caption_v1.txt,rerank_v1.txt}
├── deploy/model_server/{server.py,requirements.txt,run.sh,README.md}
├── src/sceneseek/
│   ├── __init__.py
│   ├── config.py
│   ├── logging.py
│   ├── domain/{models.py,errors.py}
│   ├── ingest/{probe.py,scenes.py,segments.py,frames.py}
│   ├── models/{base.py,siglip.py,bge.py,ollama_vlm.py,fakes.py,http.py}
│   ├── store/{vector.py,metadata.py,files.py}
│   ├── pipeline/{indexing.py,search.py,queue.py}
│   ├── clips/cutter.py
│   ├── worker/tasks.py
│   └── api/{main.py,deps.py,schemas.py,routes/{videos.py,search.py,clips.py,health.py}}
├── tests/{unit,integration,fixtures,conftest.py}
├── eval/{dataset.jsonl,videos.json,run_eval.py,README.md}
└── scripts/{index_video.py,search.py,model_tunnel.ps1,probe_ollama.py}
```

---

## 5. Design principles

1. **Ports and adapters.** Every model behind a Protocol in `models/base.py`;
   pipelines never import `httpx`/`qdrant_client` directly.
2. **Pure core logic.** Segment building, RRF, interval merging and scoring are
   pure functions with unit + property tests.
3. **Idempotent indexing.** Deterministic point ids:
   `uuid5(video_id, segment_index, index_version)`.
4. **Versioned indexes.** `index_version` = hash(model ids + digests + prompt
   version + segmenter params + vector_mode) stored in payload.
5. **Config over constants.** Thresholds, model ids, batch sizes, paths from
   config only.
6. **Fail loudly, recover gracefully.** Typed errors, retries with backoff for
   model-server calls, skip failed segments (video `ready` with warning count),
   fail the video only if failed ratio > `max_failed_ratio`.
7. **Batch everything.** Never one frame/segment per GPU call.
8. **Cache expensive work.** Frames and captions keyed by content hash.
9. **No premature complexity.** SQLite + local disk; interfaces ready for
   Postgres/S3.
10. **Security basics.** Validate type/size, argument-list subprocess only,
    sanitize filenames (store by UUID), limit upload size, path-check reads.

---

## 6. Data model

### Domain `Segment`
```
segment_id: str            # uuid5(video_id, idx, index_version)
video_id: str
index: int
start_s: float
end_s: float
frame_times_s: list[float]
caption: Caption | None
```

### `Caption` (structured VLM output, JSON-schema enforced)
```json
{
  "summary": "one sentence describing the moment",
  "actions": ["leaf falls from tree"],
  "objects": ["leaf", "tree", "bench"],
  "scene": "park, autumn, daytime",
  "people": [{"description": "young boy", "emotion": "sad",
              "body_language": "slumped shoulders, looking at ground"}],
  "mood": "melancholic",
  "tags": ["autumn", "sadness", "solitude"]
}
```
`caption_text` is built deterministically from this JSON
(summary + actions + scene + emotions + mood + tags).

### Qdrant collections
- `segments`: named vectors `visual` (SigLIP 2, cosine) and `caption`
  (BGE-M3 1024, cosine). Payload: `video_id, segment_id, index, start_s,
  end_s, caption_json, caption_text, index_version, vector_mode`.
  Payload indexes: `video_id`, `index_version` (keyword).
- `frames` (only when `vector_mode=per_frame`): vector `visual` (SigLIP 2),
  payload `video_id, segment_id, index, frame_ts, index_version`. Best-frame
  score is max over a segment's frame hits.

### SQL tables
- `videos(id, filename, path, duration_s, fps, width, height, status, error,
  created_at, index_version, segments_total, segments_done, segments_failed,
  warnings)`
- `segments(id, video_id, idx, start_s, end_s, caption_json)`
- `clips(id, video_id, start_s, end_s, path, created_at)`

### Video state machine
`queued -> processing -> ready | failed`; `failed -> queued` (retry);
`ready -> reindexing -> ready`.

---

## 7. Configuration (`configs/default.yaml`, env-overridable)

```yaml
paths:
  data_dir: ./data
limits:
  max_upload_mb: 2048
  allowed_ext: [.mp4, .mov, .mkv, .webm, .avi]
segmentation:
  detector: adaptive
  min_segment_s: 1.5
  max_segment_s: 8.0
  window_s: 5.0
  overlap_s: 1.0
  frames_per_segment: 5
  vector_mode: mean          # mean | per_frame
embed_server:
  base_url: http://127.0.0.1:11435
  timeout_s: 60
  batch_size: 16
vlm:
  base_url: http://127.0.0.1:11434
  model: qwen2.5vl:7b
  num_ctx: 8192
  max_image_side: 448
  max_frames: 5
  concurrency: 1             # Ollama default (root service, no sudo)
  timeout_s: 120
  retries: 3
models:
  image_embedder: google/siglip2-base-patch16-224
  text_embedder: BAAI/bge-m3
  embed_batch_size: 16
index:
  version_prefix: v1
  max_failed_ratio: 0.2
  chunk_segments: 32
search:
  candidate_k: 30
  rerank: true
  rerank_k: 10
  rerank_weight: 0.6
  min_score: 0.0
  merge_gap_s: 1.0
  max_clip_s: 15.0
  query_expansion: false
clips:
  pad_s: 0.5
  fast_copy: false
  ffmpeg_dir: D:/editrepo/tools/ffmpeg/bin
  crf: 23
  preset: veryfast
queue:
  backend: background        # background | arq
```
Env override: prefix `SCENESEEK_`, nested delimiter `__`
(e.g. `SCENESEEK_VLM__BASE_URL`).

---

## 8. Phases and Definition of Done

### Phase 0 — Scaffold
- `git init`, `uv` Python 3.12, `pyproject.toml` (**no torch locally**),
  ruff/mypy/pytest/pre-commit, `config.py` + `.env.example`, `logging.py`
  (structlog JSON + correlation id), `Makefile` + `tasks.ps1`,
  Qdrant-only `docker-compose.yml` (Redis optional profile), CI workflow.
- **DoD:** `ruff`, `mypy`, `pytest` green; `tasks.ps1 up` starts Qdrant;
  tunnel + remote model server health-checked.

### Phase 1 — Domain, ports, fakes
- Pydantic domain models, typed errors, Protocols for `ImageEmbedder`,
  `TextEmbedder`, `Captioner`, `Reranker`; deterministic hash fakes.
- **DoD:** mypy proves fakes satisfy Protocols; validation tests.

### Phase 2 — Ingest
- `probe.py` (ffprobe JSON → `VideoMeta`, reject no-video), `scenes.py`
  (AdaptiveDetector, downscaled), `segments.py` (pure merge/split/overlap),
  `frames.py` (PyAV sequential decode, center-weighted sampling, resize).
- **DoD:** hypothesis property tests on invariants; fixture 10 s video with
  known cuts.

### Phase 3 — Model adapters + remote server
- `deploy/model_server/` FastAPI (SigLIP 2 + BGE-M3, batch 16, L2-normalized,
  CPU fallback); deploy to vaultstack `~/sceneseek/model_server` on `11435`.
- HTTP adapters `siglip.py`, `bge.py`, `ollama_vlm.py` (semaphore, tenacity,
  JSON schema, `num_ctx`, ≤448 px); `scripts/probe_ollama.py` tests logprobs
  before falling back to yes/no parsing; prompts versioned.
- **DoD:** contract tests fake-vs-remote; `/health` green; caption+embed smoke.

### Phase 4 — Storage
- Qdrant repo (named vectors, payload indexes, RRF Query API, deterministic
  ids, `frames` collection), SQLModel repos, streaming file store.
- **DoD:** integration tests: idempotent upsert, filtered search, fusion order,
  delete.

### Phase 5 — Indexing pipeline
- `index_video`: probe→scenes→segments→sample frames (chunked), SigLIP mean-pool
  or per-frame, concurrent captions, `caption_text`, BGE-M3, upsert chunk,
  progress counters, failure ratio, caption cache, `BackgroundTasks` task +
  CLI; CPU decode overlapped with remote GPU work; failed segments skipped.
- **DoD:** idempotent re-run with fakes; correct SQL/Qdrant state; real
  throughput logged.

### Phase 6 — Search pipeline
- normalize query → parallel SigLIP text + BGE-M3 → Qdrant RRF
  (`candidate_k`) → optional VLM rerank top `rerank_k` with weighted blend →
  threshold → merge adjacent (`merge_gap_s`, cap `max_clip_s`) → top_k with
  `matched_by` + `explain`.
- **DoD:** unit tests RRF/merge/threshold; synthetic-video integration.

### Phase 7 — Clip cutter
- ffmpeg argument list, `-ss` before `-i`, padding clamped, `fast_copy`
  option, cache by `(video_id,start,end,mode)` hash, subprocess pool +
  timeout.
- **DoD:** duration within tolerance (ffprobe), cache-hit test, bad input
  rejected.

### Phase 8 — API (thin-slice completion)
- All endpoints: upload/list/get/delete video, search, clips (Range), health;
  Pydantic schemas; `{error:{code,message}}`; upload limits + MIME/ffprobe
  validation; request-id middleware; structured access logs; CORS.
- **DoD:** httpx tests with fakes; manual e2e via compose + tunnel.

### Phase 9 — Evaluation harness
- `eval/dataset.jsonl` (30–50 queries over 3–5 **real CC/own** clips from
  `eval/videos.json`), Recall@1/5/10, MRR, temporal IoU, latency
  p50/p95; variants (visual-only / caption-only / fusion / +rerank;
  mean vs per-frame); markdown report to `eval/results/{ts}.md`.
- **DoD:** `tasks.ps1 eval` report; fusion+rerank beats baselines; mean vs
  per-frame compared.

### Phase 10 — Performance & hardening
- Profile stages, tune frames/resolution/concurrency; graceful shutdown, job
  timeouts, stuck-job requeue; Prometheus `/metrics`; README quickstart +
  benchmark table.
- **DoD:** benchmark table; 10 concurrent searches meet latency targets.

---

## 9. API surface

| Method | Path | Description |
|---|---|---|
| POST | `/videos` | multipart upload → `202 {video_id}` |
| GET | `/videos` | list videos + status |
| GET | `/videos/{id}` | status, progress, counts |
| DELETE | `/videos/{id}` | remove file, vectors, rows, clips |
| POST | `/search` | `{query, video_id?, top_k?, rerank?, debug?}` → clips |
| GET | `/clips/{video_id}?start=&end=` | stream/cache mp4 (Range) |
| GET | `/health` | liveness + Qdrant + model-server + VLM checks |
| GET | `/metrics` | Prometheus (Phase 10) |

---

## 10. Testing strategy

| Level | What | Tools |
|---|---|---|
| Unit | segments, RRF, merge, caption-text, config | pytest, hypothesis |
| Contract | adapters (fake + remote) honor Protocols | pytest parametrized |
| Integration | Qdrant, SQL, ffmpeg, pipeline with fakes | pytest |
| Remote smoke | real model server + Ollama (skipped in CI) | `-m remote` |
| E2E | compose + tunnel, upload→index→search→clip | scripted |
| Eval | retrieval metrics | `eval/run_eval.py` |

Fixture videos generated by ffmpeg (`testsrc`/`color` + drawtext); eval uses
real clips via manifest.

---

## 11. Observability

- Structured JSON logs with `video_id, segment_index, job_id, stage,
  duration_ms, request_id`.
- Metrics: `index_segments_total`, `index_stage_seconds{stage}`,
  `search_latency_seconds`, `vlm_errors_total`, `embed_errors_total`.
- `/health` checks Qdrant + model server + VLM.

---

## 12. Risks & mitigations

| Risk | Mitigation |
|---|---|
| Serialized Ollama captioning (no sudo) | Accept + document measured throughput; caption cache; optionally run user-space Ollama later |
| Remote embeddings add network hop | batch 16; keep tunnel warm; measure p95 |
| Frame upload bandwidth over Tailscale | reuse JPEG bytes for SigLIP + VLM; downscale ≤448 px |
| VRAM contention on shared 5090 | lazy load, fp16, monitor `/health`; CPU fallback in model server |
| Emotion queries weak | structured emotion fields, caption-text embedding, VLM rerank |
| VLM hallucination | strict "visible only" prompt, JSON schema, rerank filters |
| Index drift | `index_version` in payload, reindex command, eval before swap |
| Command injection | argument-list subprocess, UUID storage names |

---

## 13. Execution checklist

- [x] Phase 0: scaffold, CI green
- [x] Phase 1: domain, ports, fakes
- [x] Phase 2: ingest
- [x] Phase 3: model adapters + remote server + prompts
- [x] Phase 4: storage
- [x] Phase 5: indexing pipeline
- [x] Phase 6: search pipeline
- [ ] Phase 7: clip cutter
- [ ] Phase 8: REST API (thin slice done)
- [ ] Phase 9: evaluation harness
- [ ] Phase 10: performance, metrics, README

**Rules:** one phase at a time; run `ruff`/`mypy`/`pytest` before finishing a
phase; no hard-coded models/paths/thresholds; tests alongside code; small typed
functions; adapt to real library APIs while keeping Protocol interfaces stable;
report built items, test results, deviations at each phase boundary; conventional
commit after each phase.

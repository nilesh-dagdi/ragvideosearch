# SceneSeek

Video scene & emotion search (visual RAG). Upload a video, index it, then search
with natural language ("leaf falling", "boy is sad") and get ranked clips with
timestamps and playable `.mp4` cuts.

## Status

Phases 0–10 complete (ingest, stores, indexing, search, clips, REST API,
evaluation harness, performance/hardening). Results and caveats are in
[`eval/README.md`](eval/README.md).

## Architecture (summary)

All model inference runs on the `vaultstack` host:

- **SigLIP 2 + BGE-M3** — custom FastAPI model server on `vaultstack:11435`
- **Qwen2.5-VL-7B** — Ollama `qwen2.5vl:7b` on `vaultstack:11434` (caption + rerank)
- **faster-whisper large-v3** — ASR server on `vaultstack:11436` (voice/transcription)
- **Qdrant** — `vaultstack:6333` (named vectors + RRF fusion, plus a `speech` collection)
- **SQLite + local disk** — metadata, videos, clips, transcripts
- **FastAPI** — API + indexing orchestration

## Search channels

`/search` blends a **visual** channel (SigLIP frames + BGE caption vectors, VLM rerank)
with a **speech** channel (Whisper transcripts: FTS5 BM25 + BGE-M3 semantic, word-timestamp
clip boundaries). Pass `"channels": ["speech"]` to search only spoken content, or rely on
auto-routing (quotes / "says/said/mentions" bias toward speech). Results from speech carry
`transcript` and `matched_words`.

## Colleague / remote access (everything hosted on vaultstack)

The API and all model servers run on `vaultstack` and bind to its loopback. Anyone with a
`vaultstack` account reaches the app with a single SSH tunnel — no local install needed:

```bash
ssh -N -L 8100:127.0.0.1:8100 <their-user>@vaultstackai
# then open http://localhost:8100
```

From a fresh checkout, one command deploys + starts everything on vaultstack:

```powershell
.\scripts\vaultstack_deploy.ps1 -SshUser nilesh    # bundle -> clone -> venv -> services -> migrate+reindex
```

See `scripts/vaultstack_setup.sh` for the server-side bootstrap (systemd user units:
`sceneseek-embed`, `sceneseek-asr`, `sceneseek-api`).

## Quickstart

```powershell
.\tasks.ps1 install     # uv + Python 3.12 + deps
.\tasks.ps1 up          # start Qdrant
.\tasks.ps1 tunnel      # open SSH forwards to vaultstack
.\tasks.ps1 deploy      # deploy/launch the remote model server
.\tasks.ps1 health      # check Qdrant + model server + Ollama
.\tasks.ps1 test        # run tests
.\tasks.ps1 server      # run the API on :8000

# start everything local in one command (Qdrant + tunnel + API; Ctrl+C stops API)
uv run python scripts/run_all.py
# include a remote model-server deploy/restart (slow on first run)
uv run python scripts/run_all.py --deploy

# index a local file (registers it, samples frames, captions, embeds, upserts)
uv run sceneseek-index path\to\clip.mp4
# re-index an existing video (captions are served from the content cache)
uv run sceneseek-index --video-id <id>

# search (RRF fusion + optional VLM rerank + adjacent-clip merging)
uv run sceneseek-search "a red screen" --top-k 5
uv run sceneseek-search "boy looks sad" --video-id <id> --no-rerank

# benchmark search latency at a given concurrency (prints a markdown table)
uv run sceneseek-bench --video-id <id> --concurrency 10 --mode both
```

## Evaluation

```powershell
.\tasks.ps1 eval
```

Downloads the CC-licensed clips in `eval/videos.json` (Big Buck Bunny, Sintel,
Elephants Dream, Blender preview) into `eval/media/`, indexes them into separate
eval collections, and scores visual-only / caption-only / fusion / fusion+rerank
and mean vs per-frame variants. Reports land in `eval/results/`.

## API

Run `.\tasks.ps1 server` (docs at `http://127.0.0.1:8000/docs`), then:

```powershell
curl.exe -X POST http://127.0.0.1:8000/videos -F "file=@clip.mp4;type=video/mp4"
curl.exe http://127.0.0.1:8000/videos/<id>
curl.exe -X POST http://127.0.0.1:8000/search -H "Content-Type: application/json" `
  -d '{"query":"a boy crying","top_k":5}'
curl.exe -o clip.mp4 "http://127.0.0.1:8000/clips/<id>?start=2&end=4"
curl.exe -X DELETE http://127.0.0.1:8000/videos/<id>
```

Responses use `{ "error": { "code", "message" } }` on failure. Every response
carries an `X-Request-ID` header (client-supplied values are echoed).

| Method | Path | Description |
|---|---|---|
| POST | `/videos` | multipart upload → `202 {video_id, status}`; index runs in background |
| GET | `/videos` | list videos with status/progress counts |
| GET | `/videos/{id}` | status, duration, progress, index version |
| DELETE | `/videos/{id}` | remove vectors, rows, video file and cached clips |
| POST | `/search` | `{query, video_id?, top_k?, rerank?, channels?:["visual","speech"]}` → ranked segments (visual + speech) |
| GET | `/clips/{id}?start=&end=` | MP4 cut (supports HTTP Range) |
| GET | `/health` | Qdrant, embed server, Ollama, active index version |
| GET | `/metrics` | Prometheus exposition (HTTP, search, index, clip metrics) |

## Observability

- **Metrics** — `GET /metrics` exposes counters/histograms for HTTP requests,
  search (`sceneseek_search_seconds{rerank}`), indexing
  (`sceneseek_index_seconds`, `sceneseek_index_segments_total`), active jobs and
  clip renders (`sceneseek_clips_total{cached}`).
- **Logs** — structured JSON with `request_id` bound via middleware; indexing
  emits per-chunk progress and failure reason.
- **Lifecycle** — indexing runs as tracked asyncio tasks; in-flight jobs are
  cancelled on shutdown and re-queued, and jobs older than
  `index.requeue_stale_s` are re-queued at startup. `index.timeout_s` fails
  hung jobs instead of leaving them `processing` forever.

## Benchmark

`uv run sceneseek-bench` runs N queries at a target concurrency against an
indexed video and reports p50/p95/max. Measured on this setup (1 indexed clip,
10 queries, tunnel warm, `rerank_k=3`):

| rerank | concurrency | n | p50 | p95 | max | target |
|---|---|---|---|---|---|---|
| off | 1 | 10 | 238 ms | 453 ms | 583 ms | PASS (<500 ms) |
| on | 1 | 10 | 1817 ms | 2256 ms | 2388 ms | PASS (<4 s) |
| off | 10 | 10 | 1090 ms | 1343 ms | 1362 ms | FAIL (<500 ms) |
| on | 10 | 10 | 11520 ms | 17318 ms | 17981 ms | FAIL (<4 s) |

Single-request latency meets the targets. At 10-way concurrency the remote
inference hosts serialize requests (one Ollama service without
`OLLAMA_NUM_PARALLEL`; SigLIP/BGE-M3 served from a single GPU worker), so p95
grows with queue depth. Reaching the 10-concurrent targets needs concurrent
model serving on `vaultstack`, which is out of scope for the local codebase.

## Web UI

Open `http://127.0.0.1:8000/` after starting the server (or `run_all.py`).
The single-page UI has two tabs:

- **Library** — drag-and-drop one or more videos, watch `queued → processing →
  ready` progress, and delete videos.
- **Ask** — type a natural-language question (optionally scoped to one video,
  with an opt-in VLM rerank toggle) and get ranked clips with inline playback
  and download links.

The API docs remain available at `/docs`.

## Configuration

Defaults live in `configs/default.yaml`. Override with environment variables
prefixed `SCENESEEK_` using `__` for nesting (see `.env.example`).

## Notes

- Indexing throughput is bounded by serialized Ollama captioning (root-owned
  service, no sudo); it is measured and documented rather than assumed.
  Measured on a 10 s / 3-segment clip: ~13.5 s cold, ~5.9 s re-index with the
  caption cache warm (one 5-frame caption request per segment).
- Embeddings always come from the unified remote model server so document and
  query vectors are consistent. `index_version` records the source.

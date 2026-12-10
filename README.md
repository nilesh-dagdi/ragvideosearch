# SceneSeek

Video scene & emotion search (visual RAG). Upload a video, index it, then search
with natural language ("leaf falling", "boy is sad") and get ranked clips with
timestamps and playable `.mp4` cuts.

## Status

Phases 0–9 complete (ingest, stores, indexing, search, clips, REST API,
evaluation harness). Remaining: performance and hardening (Phase 10). Results
and caveats are in [`eval/README.md`](eval/README.md).

## Architecture (summary)

All model inference runs on the `vaultstack` host over an SSH local-forward:

- **SigLIP 2 + BGE-M3** — custom FastAPI model server on `vaultstack:11435`
- **Qwen2.5-VL-7B** — Ollama `qwen2.5vl:7b` on `vaultstack:11434` (caption + rerank)
- **Qdrant** — local Docker (named vectors + RRF fusion)
- **SQLite + local disk** — metadata, videos, clips
- **FastAPI** — local API and indexing orchestration

## Quickstart

```powershell
.\tasks.ps1 install     # uv + Python 3.12 + deps
.\tasks.ps1 up          # start Qdrant
.\tasks.ps1 tunnel      # open SSH forwards to vaultstack
.\tasks.ps1 deploy      # deploy/launch the remote model server
.\tasks.ps1 health      # check Qdrant + model server + Ollama
.\tasks.ps1 test        # run tests
.\tasks.ps1 server      # run the API on :8000

# index a local file (registers it, samples frames, captions, embeds, upserts)
uv run sceneseek-index path\to\clip.mp4
# re-index an existing video (captions are served from the content cache)
uv run sceneseek-index --video-id <id>

# search (RRF fusion + optional VLM rerank + adjacent-clip merging)
uv run sceneseek-search "a red screen" --top-k 5
uv run sceneseek-search "boy looks sad" --video-id <id> --no-rerank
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
| POST | `/search` | `{query, video_id?, top_k?, rerank?}` → ranked segments |
| GET | `/clips/{id}?start=&end=` | MP4 cut (supports HTTP Range) |
| GET | `/health` | Qdrant, embed server, Ollama, active index version |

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

# SceneSeek

Video scene & emotion search (visual RAG). Upload a video, index it, then search
with natural language ("leaf falling", "boy is sad") and get ranked clips with
timestamps and playable `.mp4` cuts.

## Status

Under construction, phase by phase. See `PROJECT_PLAN.md` for the full plan.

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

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

Object/scene queries stay visual-only: with `search.auto_speech_routing: true`, the speech
channel is searched only for quotes, speech verbs, or an explicit `channels` override.

## Precision gating and calibration

In the default `legacy` pipeline, RRF is used only to build candidates; each candidate is
then gated on its **raw** cosine score and mapped to `[0, 1]` with per-channel bounds before
reranking. In `calibrated` mode, the score pools and agreement-fusion pipeline below replace
that saturation path:

### Candidate recall

By default (`search.candidate_exact: true`) the engine counts segments for the scoped
`index_version` and, when the corpus is at or below
`search.candidate_exact_max_segments` (default `10000`), runs an exact Qdrant scan with
the per-modality gates instead of a fixed `candidate_k` top-K. This removes the top-K
recall cutoff that could drop a genuine segment before reranking. Larger corpora fall
back to a deeper ANN prefetch controlled by `search.candidate_deep_k` (default `200`).
Exact scans cost more Qdrant time but scale with the corpus; lower the threshold or
disable exact mode if latency matters more than recall.

### Opt-in calibrated visual/caption pipeline

The default `search.pipeline: legacy` preserves current production behavior. Setting
`search.pipeline: calibrated` activates a separate ranking path:

1. retrieve visual and caption candidates independently and union them by segment ID;
2. preserve raw scores and modality availability (a missing score is never replaced by `0`);
3. calculate visual and caption median/MAD statistics over the complete retrieved union;
4. calibrate each modality using absolute cosine plus a bounded robust z-score;
5. combine calibrated scores with agreement bonus:
   `min(max(a,b) + agreement_weight*min(a,b), score_cap)`;
6. select up to `search.rerank_count` candidates;
7. ask **one** configured VLM to judge 8–10 timestamped frames and return structured JSON;
8. apply the provisional `search.final_min_score` no-match gate, preserving the existing
   speech channel unchanged during this first phase.

In exact mode, the full corpus is used for both modality score pools before calibration.
`search.max_candidate_pool` defaults to `0`; if set, it is applied only **after**
calibration, never before computing the statistics.

The initial constants are starting points, not proven probabilities. Keep query-type
weights disabled until agreement fusion is validated, and tune model confidence with
labeled validation data before enabling `rerank_confidence_mode: logit`.

- `search.visual_min_score` / `search.caption_min_score` — independent gates for SigLIP
  (visual) and BGE-M3 (caption). Their cosine scales are not comparable, so they are never
  thresholded against a shared value.
- `search.visual_full_score` / `search.caption_full_score` — the cosine treated as a strong
  match for that channel. Measured on the vaultstack corpus: SigLIP visual `~0.10-0.35`
  (relevant) vs `~0.00-0.12` (unrelated); BGE-M3 caption `~0.60-0.70` (relevant) vs
  `~0.20-0.51` (same-topic decoys). The default `caption_min_score` of `0.55` sits in that
  gap. Measure on your own corpus and adjust.
- `search.min_score` — minimum blended score after optional rerank.
- `search.rerank_min_prob` — drop a hit when the VLM's P(yes) is below this.
- `search.rerank_count` — default `30` caps VLM rerank to the top 30 eligible candidates
  (visual-only candidates in legacy mode; fused visual+caption candidates in calibrated
  mode). `0` reranks `max(rerank_k, top_k)`, so a `top_k=10` request is never
  silently reduced to 3; raise the cap for deeper recall at the cost of VLM latency.
  When reranking is enabled, only hits the reranker actually scored are returned, so
  candidates outside the budget are dropped rather than surfaced unvalidated; returning
  fewer than `top_k` is intentional.
- In legacy mode, pre-gating runs before VLM rerank, so irrelevant candidates never
  consume inference. Calibrated mode deliberately retrieves the full candidate union
  before applying the final gate.

Every hit also includes a `breakdown` array (`step`, `formula`, `value`, `inputs`, `note`)
covering retrieval rank, per-modality cosine, normalization, gate, rerank blend, channel
RRF, and adjacent merge. The UI renders this as a collapsible **Why this clip?** panel,
and the same data is returned by `POST /search`.

A query with no candidate above the gates returns `[]` instead of a full list of
confident-looking clips. These are search-only settings: no re-index and no
`index_version` change are required.

### Speech channel confidence

Speech hits keep their own calibrated score:
`max(BGE-M3 semantic cosine, lexical fuzzy confidence)`. Alias-expanded queries add a
small lexical-agreement bonus (`0.05 * lexical confidence`, shown in
`explain.speech_alias_bonus`) so an exact Hindi alias match outranks an incidental
English semantic match. Visual and speech hits are ordered by channel RRF, but RRF is
**not** used as confidence; `explain.channel_rrf` is debug-only. The two channels are
merged in separate streams, so a weak speech chunk never inherits a strong visual
score.

`search.speech_min_score` defaults to `0.63`, validated on the vaultstack corpus:

| Positive speech query | Top score | Negative speech query | Top score |
|---|---|---|---|
| `says camera` | 0.891 | `says helicopter` | 0.620 |
| `says password` | 0.735 | `says cryptocurrency` | 0.604 |
| `says haircut` | 0.690 | `someone saying dog` | 0.597 |
| `says shoes` / `says mummy` | 0.662 / 0.679 | `says elephant` | 0.578 |
| `does he mention the haircut` | 0.646 | `says quantum physics` | 0.538 |
| `i love you is said` | 0.754 | | |

A floor of `0.60` was rejected because `helicopter` and `cryptocurrency` would pass.
The final gate is applied to **every** speech hit, including lexical-only matches, so
weak fuzzy hits cannot bypass the floor. Lexical confidence reports the actual fuzzy
ratio (plus raw BM25 in `explain.speech_bm25`), not the configured threshold.

English queries against Hindi transcripts score systematically lower, so
`search.speech_query_aliases` (default `true`) adds a curated Hindi alias set before
the semantic search. For example, `i love you is said` searches
`मैं तुमसे प्यार करता हूँ` / `मैंने प्यार किया है तुमसे`, retrieving the genuine
Hindi line (raw semantic `0.722`, final `0.754` with lexical agreement) while the
known negatives stay below the floor. This is a zero-latency path and is
search-only. `search.speech_translate` (default `false`)
enables an optional VLM translation fallback for arbitrary English phrases; on
vaultstack it adds roughly **4-8s per query**, so it is opt-in. Both features can be
changed without re-indexing; `index_version` is unchanged.

Remaining P1 gap: short Romanized-Hindi tokens such as `pyar` can still miss because
the translation alias scores below the floor without the surrounding phrase. Queries
that include the full phrase (`i love you`) are covered by the aliases.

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
| POST | `/search` | `{query, video_id?, top_k?, rerank?, channels?}` → ranked segments (visual + speech) |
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
- **Ask** — type a natural-language question, choose **Visual / Speech / Both**,
  optionally scope the search to one ready video, and get ranked clips with
  inline playback and download links. The Ask controls apply immediately when
  Search runs.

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

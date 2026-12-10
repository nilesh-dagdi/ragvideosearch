# Evaluation

Retrieval-quality evaluation for SceneSeek.

- `videos.json` — manifest of real Creative-Commons clips (Big Buck Bunny,
  Sintel, Elephants Dream, Blender internal preview) with source URLs and
  licenses. Clips are downloaded on demand into `eval/media/` (git-ignored).
- `dataset.jsonl` — 33 queries across the 4 clips, each with temporal
  ground-truth intervals: `{"id", "video", "query", "relevant": [[start, end], ...]}`.
- `run_eval.py` — indexes the clips into dedicated collections
  (`eval_segments` / `eval_frames`, SQLite under `eval/media/data`), then scores
  variants and writes `eval/results/{timestamp}.md`.

## Usage

```powershell
.\tasks.ps1 eval
# or with options
uv run python eval/run_eval.py --modes mean --rerank-weight 0.4
```

`--modes both` (default) evaluates mean segment vectors and a second index pass
with `segmentation.vector_mode=per_frame`. Captions are served from the cache on
re-index, so the second pass is fast.

## Metrics

- **Recall@1/5/10** — a hit is relevant when temporal IoU with any ground-truth
  interval is >= 0.3.
- **MRR** — reciprocal rank of the first relevant hit (0 for misses).
- **mean IoU** — best temporal IoU across the returned hits.
- **p50/p95 latency** — includes query embedding, Qdrant retrieval and optional
  VLM rerank.

Clip merging is disabled inside eval (`merge_gap_s=0`, `max_clip_s=2`) so scores
reflect segment retrieval rather than the production clip merger.

## Latest results (33 queries, 4 clips, default rerank weight 0.6)

| Variant | Mode | R@1 | R@5 | R@10 | MRR | mean IoU | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| visual-only | mean | 0.667 | 0.970 | 0.970 | 0.785 | 0.597 | 171 | 227 |
| caption-only | mean | 0.606 | 0.970 | 1.000 | 0.735 | 0.606 | 160 | 205 |
| fusion | mean | 0.636 | 0.970 | 1.000 | 0.781 | 0.606 | 174 | 269 |
| fusion+rerank | mean | 0.727 | 0.909 | 1.000 | 0.822 | 0.606 | 8242 | 9434 |
| per-frame visual | per_frame | 0.667 | 0.939 | 0.970 | 0.784 | 0.597 | 194 | 218 |
| per-frame+rerank | per_frame | 0.697 | 0.939 | 0.970 | 0.808 | 0.597 | 8291 | 9130 |

Observations:

- Fusion + rerank gives the best R@1 and MRR (0.727 / 0.822), beating visual-only
  and caption-only on those ranking metrics.
- Fusion and visual-only keep the best R@5 (0.970); rerank moves two queries out
  of the top 5 (one weak spiral-shaft label and one ambiguous "star shadow").
  This is reported as-is rather than tuned away on the eval set.
- Per-frame visual retrieval is slightly worse than mean-pooled segments here;
  frame-level points cost more to index and did not improve recall.
- Reranking latency is dominated by serialized Ollama calls (~8 s per query with
  10 candidates); candidate pruning/parallelism is Phase 10 work.

Thresholds from the project plan: Recall@5 >= 0.80 is met by every variant;
rerank p95 < 4 s is not yet met.

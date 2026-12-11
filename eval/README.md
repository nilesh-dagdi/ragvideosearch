# Evaluation

Retrieval-quality evaluation for SceneSeek.

- `videos.json` - manifest of real Creative-Commons clips (Big Buck Bunny,
  Sintel, Elephants Dream, Blender internal preview) with source URLs and
  licenses. Clips are downloaded on demand into `eval/media/` (git-ignored).
- `dataset.jsonl` - 33 queries across the 4 clips, each with temporal
  ground-truth intervals: `{"id", "video", "query", "relevant": [[start, end], ...]}`.
- `run_eval.py` - indexes the clips into dedicated collections
  (`eval_segments` / `eval_frames`, SQLite under `eval/media/data`), then scores
  variants and writes `eval/results/{timestamp}.md`.

## Usage

```powershell
.\tasks.ps1 eval
# or with options
uv run python eval/run_eval.py --modes mean --rerank-weight 0.4 --rerank-k 3
```

`--modes both` (default) evaluates mean segment vectors and a second index pass
with `segmentation.vector_mode=per_frame`. Captions are served from the cache on
re-index, so the second pass is fast.

## Metrics

- **Recall@1/5/10** - a hit is relevant when temporal IoU with any ground-truth
  interval is >= 0.3.
- **MRR** - reciprocal rank of the first relevant hit (0 for misses).
- **mean IoU** - best temporal IoU across the returned hits.
- **p50/p95 latency** - includes query embedding, Qdrant retrieval and optional
  VLM rerank.

Clip merging is disabled inside eval (`merge_gap_s=0`, `max_clip_s=2`) so scores
reflect segment retrieval rather than the production clip merger.

## Latest results (33 queries, 4 clips, rerank weight 0.6, k=3)

| Variant | Mode | R@1 | R@5 | R@10 | MRR | mean IoU | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| visual-only | mean | 0.667 | 0.970 | 0.970 | 0.785 | 0.597 | 190 | 245 |
| caption-only | mean | 0.606 | 0.970 | 1.000 | 0.735 | 0.606 | 171 | 278 |
| fusion | mean | 0.636 | 0.970 | 1.000 | 0.781 | 0.606 | 172 | 208 |
| fusion+rerank | mean | 0.727 | 0.970 | 1.000 | 0.829 | 0.606 | 4190 | 5112 |

Observations:

- Fusion + rerank gives the best R@1 and MRR (0.727 / 0.829) while keeping R@5 at
  0.970, beating visual-only and caption-only on ranking metrics.
- `rerank_k=3` is the default: pruning from 10 to 3 candidates restores R@5 to
  0.970 and roughly halves rerank latency versus k=10 (p50 8.2 s -> 4.2 s).
  k=2 regresses R@1 to 0.697, so 3 is the quality/latency sweet spot.
- Per-frame visual retrieval was slightly worse than mean-pooled segments and
  costs more to index, so mean vectors remain the default.
- Rerank latency is still dominated by serialized Ollama calls (no
  `OLLAMA_NUM_PARALLEL` on the remote host). Rerank p95 < 4 s is not met; the
  measured trade-off is documented in the top-level README benchmark table.

Thresholds from the project plan: Recall@5 >= 0.80 is met by every variant.

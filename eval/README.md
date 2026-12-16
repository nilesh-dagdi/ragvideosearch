# Evaluation

Retrieval-quality evaluation for SceneSeek.

- `videos.json` - manifest of real Creative-Commons clips (Big Buck Bunny,
  Sintel, Elephants Dream, Blender internal preview) with source URLs and
  licenses. Clips are downloaded on demand into `eval/media/` (git-ignored).
- `dataset.jsonl` - original 33 visual queries across the 4 clips, each with temporal
  ground-truth intervals: `{"id", "video", "query", "relevant": [[start, end], ...]}`.
- `dataset-expanded.jsonl` - labeled extension with object/action, emotion/event,
  ambiguous, near-match and no-match queries. Empty `relevant` or `"no_match"` category
  defines a no-match query. Optional `graded` entries use `[start, end, level]`.
- `run_eval.py` - indexes the clips into dedicated collections
  (`eval_segments` / `eval_frames`, SQLite under `eval/media/data`), then scores
  variants and writes `eval/results/{timestamp}.md` plus machine-readable `.json`.

## Usage

```powershell
.\tasks.ps1 eval
# Baseline vs opt-in calibrated pipeline, no VLM rerank (fast ablation):
uv run python eval/run_eval.py --dataset eval/dataset-expanded.jsonl --modes mean `
  --pipeline both --no-rerank --top-k 10 --recall-k 150 --label stages-no-rerank

# Include one-VLM reranking. Lower rerank_count for latency-bounded experiments.
uv run python eval/run_eval.py --dataset eval/dataset-expanded.jsonl --modes mean `
  --pipeline both --top-k 10 --recall-k 30 --rerank-count 5 --label rerank5-full
```

`--modes both` evaluates mean segment vectors and a second index pass
with `segmentation.vector_mode=per_frame`. Captions are served from the cache on
re-index, so the second pass is fast.

`--pipeline both` compares the protected legacy scoring path with the new
calibrated retrieval/agreement-fusion path. `--no-rerank` skips rerank variants,
which is useful for isolating retrieval and calibration improvements.

## Metrics

- **Recall@30/150** - a hit is relevant when temporal IoU with any ground-truth
  interval is >= 0.3.
- **Precision@10** - fraction of the top 10 that is relevant; no-match queries score
  1.0 only when no results are returned.
- **nDCG@10** - graded relevance ranking quality over the top 10.
- **MRR** - reciprocal rank of the first relevant hit (0 for misses).
- **No-match accuracy** - fraction of explicitly no-relevance queries returning `[]`.
- **mean IoU** - best temporal IoU across the returned hits.
- **p50/p95 latency** - includes query embedding, Qdrant retrieval, calibration and optional
  VLM rerank.

Per-query results are persisted in the JSON report so baseline/new runs can be diffed.

Clip merging is disabled inside eval (`merge_gap_s=0`, `max_clip_s=2`) so scores
reflect segment retrieval rather than the production clip merger.

## Latest results (51 queries, 4 clips)

`rerank_count=5` was used for the rerank comparison to bound remote-VLM runtime.
The production default remains `30`; a full top-30 run is not practical on the
serialized Ollama host without a longer benchmark window.

| Variant | R@30 | R@150 | P@10 | nDCG@10 | MRR | no-match | mean IoU | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| visual-only | 0.667 | 0.667 | 0.212 | 0.630 | 0.568 | 0.778 | 0.414 | 206 | 420 |
| caption-only | 0.667 | 0.667 | 0.176 | 0.655 | 0.591 | 0.556 | 0.407 | 194 | 303 |
| legacy fusion | 0.881 | 0.881 | 0.210 | 0.806 | 0.726 | 0.556 | 0.538 | 181 | 249 |
| legacy fusion+rerank | 0.690 | 0.690 | 0.233 | 0.675 | 0.603 | 0.889 | 0.429 | 3842 | 7430 |
| calibrated retrieval (no gate) | 1.000 | 1.000 | 0.131 | 0.872 | 0.791 | 0.000 | 0.596 | 257 | 403 |
| calibrated agreement fusion (no rerank) | 0.952 | 0.952 | 0.182 | 0.852 | 0.775 | 0.333 | 0.578 | 257 | 395 |
| calibrated fusion + one VLM + no-match gate | 0.952 | 0.952 | 0.249 | 0.858 | 0.822 | 0.778 | 0.560 | 35314 | 38323 |

Observations:

- Calibrated retrieval recovers every labeled interval in the top 30 (`R@30=1.000`)
  versus `0.881` for legacy fusion, confirming the exact-pool calibration improves recall.
- Agreement fusion trades a small amount of recall for precision/ranking quality; with the
  one-VLM stage it reaches the best nDCG@10 (`0.858`), MRR (`0.822`) and P@10 (`0.249`).
  It also avoids the large legacy-rerank recall drop (`0.881 -> 0.690`).
- A retrieval-only no-match gate cannot solve near-matches: calibrated retrieval returns
  hits for every no-match query, while the VLM rejects 7/9 (legacy rerank rejects 8/9).
  The two remaining false positives are near-match queries (`near-beard-cave`,
  `helicopter`). Keep `final_min_score=0.45` provisional; it cannot separate near-match
  retrieval scores.
- Rerank latency is dominated by serialized remote Ollama calls. At `rerank_count=5`,
  calibrated rerank p50 is `35.3 s`; top-30 is roughly 6-7 s per candidate and therefore
  several minutes per query. Do not promote this pipeline to default until concurrency or
  candidate budgeting is addressed.
- Full top-30 command:
  `uv run python eval/run_eval.py --dataset eval/dataset-expanded.jsonl --modes mean --pipeline both --top-k 10 --recall-k 30 --rerank-count 30 --label rerank30-full`

Per-query JSON includes `top_scores`, `top_segment_ids`, and `result_count` for threshold
sweeps and regression diffs.

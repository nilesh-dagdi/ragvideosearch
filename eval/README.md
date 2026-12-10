# Evaluation

Retrieval quality evaluation for SceneSeek. Filled in during Phase 9.

- `videos.json` — manifest of sample videos (real Creative-Commons clips plus
  generated fixtures) with sources/licenses.
- `dataset.jsonl` — one JSON object per query:
  `{"video": "...", "query": "...", "relevant": [[start_s, end_s], ...]}`
- `run_eval.py` — computes Recall@1/5/10, MRR, temporal IoU, and latency;
  writes `results/{timestamp}.md`.

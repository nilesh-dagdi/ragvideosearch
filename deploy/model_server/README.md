# SceneSeek model server (vaultstack)

Serves SigLIP 2 (image + text) and BGE-M3 (text) as L2-normalized vectors for
the SceneSeek indexing/search pipelines. Runs on `vaultstackai` and is reached
through an SSH local-forward on port `11435`.

## Deploy

From the project root on Windows:

```powershell
.\scripts\deploy_model_server.ps1
```

This copies this directory to `~/sceneseek/model_server`, starts uvicorn with
`~/embed-venv`, waits for `/health` to report both models loaded (the first run
downloads SigLIP ~1 GB), then opens the tunnel.

## Manual run

```bash
cd ~/sceneseek/model_server
~/embed-venv/bin/python -m uvicorn server:app --host 127.0.0.1 --port 11435
```

## Environment

| Var | Default |
|---|---|
| `SIGLIP_MODEL` | `google/siglip2-base-patch16-224` |
| `BGE_MODEL` | `BAAI/bge-m3` |
| `DEVICE` | auto (`cuda` if available) |
| `BATCH_SIZE` | `16` |
| `GPU_CONCURRENCY` | `1` |

## Endpoints

- `GET /health`
- `POST /embed/visual-images` `{"images": [<base64>...], "batch_size": 16}`
- `POST /embed/visual-text` `{"texts": [...], "batch_size": 16}`
- `POST /embed/text` `{"texts": [...], "batch_size": 16}`

All responses are `{"vectors": [[...], ...], "dim": N}` with L2-normalized
`float32` vectors.

## Verified environment

- CUDA `torch 2.14.1+cu130`, transformers `5.18.0`.
- In transformers 5.x, `SiglipModel.get_{image,text}_features` returns
  `BaseModelOutputWithPooling`; the server reads `pooler_output` (dim 768).
- Ollama `0.16.1` + `qwen2.5vl:7b`: `/api/generate` returns token `logprobs`
  with `top_logprobs` (used for graded rerank), and `/api/chat` honors a flat
  JSON-schema `format` for captions. Verify anytime with
  `uv run python scripts/probe_ollama.py`.

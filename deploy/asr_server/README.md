# SceneSeek ASR server

Runs on the GPU host (vaultstackai) and is reached over an SSH local-forward on
port **11436** (alongside 11434 = Ollama VLM, 11435 = embed server).

Transcribes 16 kHz mono PCM WAV with **faster-whisper** (large-v3, int8_float16),
returning word-level timestamps, per-segment language detection, and Silero VAD.

## Why int8_float16 and a separate venv

The host GPU (RTX 5090) has ~6 GB free next to Qwen2.5-VL, so large-v3 runs in
`int8_float16`. CTranslate2 (faster-whisper's backend) is linked against CUDA 12
while the host toolkit is CUDA 13, so the server needs the CUDA-12 runtime wheels
(`nvidia-cublas-cu12`, `nvidia-cudnn-cu12`) on `LD_LIBRARY_PATH` — handled by
`run.sh` and `scripts/deploy_asr_server.ps1`.

faster-whisper's built-in file loader hits a PyAV version mismatch, so the WAV is
decoded here with the standard library (`wave` → numpy) before transcription.

## Deploy

```powershell
.\scripts\deploy_asr_server.ps1   # installs ~/asr-venv, starts uvicorn on 11436, opens tunnel
```

## Endpoints

- `GET  /health` -> `{status, device, model, compute_type, loaded, cache_size}`
- `POST /asr`    -> raw body = 16-bit PCM mono WAV; optional `X-Prefer-Language`.
  Returns `{language, language_probability, duration_s, words[], segments[]}`.
  Transcripts are cached in-process by audio hash.

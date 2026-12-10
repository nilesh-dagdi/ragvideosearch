"""Probe the Ollama endpoint for logprobs and structured-output support.

Run against the local tunnel:

    uv run python scripts/probe_ollama.py

It reports whether `/api/generate` returns token logprobs (needed for a graded
rerank score) and whether `/api/chat` honors a JSON-schema `format`.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import time
from typing import Any

import httpx
from PIL import Image

from sceneseek.models.schema import caption_schema


def _red_image_b64() -> str:
    image = Image.new("RGB", (224, 224), (200, 20, 20))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _summarize_logprobs(data: dict[str, Any]) -> None:
    print("  keys:", sorted(data.keys()))
    logprobs = data.get("logprobs")
    if not logprobs:
        print("  logprobs: NOT PRESENT")
        return
    print(f"  logprobs entries: {len(logprobs)}")
    first = logprobs[0]
    print("  first token:", json.dumps(first)[:400])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="qwen2.5vl:7b")
    args = parser.parse_args()

    image = _red_image_b64()
    prompt = "Is this image mostly red? Answer yes or no."

    with httpx.Client(base_url=args.base_url, timeout=300.0) as client:
        print("== /api/tags ==")
        print(" ", client.get("/api/tags").status_code)

        print("== /api/generate with logprobs ==")
        start = time.time()
        response = client.post(
            "/api/generate",
            json={
                "model": args.model,
                "prompt": prompt,
                "images": [image],
                "stream": False,
                "keep_alive": "30m",
                "logprobs": True,
                "top_logprobs": 5,
                "options": {"num_ctx": 8192, "num_predict": 4, "temperature": 0},
            },
        )
        print("  status:", response.status_code, "elapsed_s:", round(time.time() - start, 2))
        if response.status_code != 200:
            print("  body:", response.text[:300])
        else:
            data = response.json()
            print("  response:", data.get("response", "")[:80])
            _summarize_logprobs(data)

        print("== /v1/chat/completions with logprobs ==")
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": args.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 4,
                "temperature": 0,
                "logprobs": True,
                "top_logprobs": 5,
            },
        )
        print("  status:", response.status_code)
        if response.status_code == 200:
            choice = response.json()["choices"][0]
            print("  keys:", sorted(choice.keys()))
            print("  logprobs:", json.dumps(choice.get("logprobs"))[:400])
        else:
            print("  body:", response.text[:300])

        print("== /api/chat structured format ==")
        start = time.time()
        response = client.post(
            "/api/chat",
            json={
                "model": args.model,
                "messages": [
                    {
                        "role": "user",
                        "content": "Describe this image as JSON.",
                        "images": [image],
                    }
                ],
                "stream": False,
                "format": caption_schema(),
                "keep_alive": "30m",
                "options": {"num_ctx": 8192, "temperature": 0},
            },
        )
        print("  status:", response.status_code, "elapsed_s:", round(time.time() - start, 2))
        if response.status_code == 200:
            content = response.json().get("message", {}).get("content", "")
            print("  content:", content[:400])
            try:
                parsed = json.loads(content)
                print("  parsed keys:", sorted(parsed.keys()))
            except json.JSONDecodeError as exc:
                print("  JSON parse failed:", exc)
        else:
            print("  body:", response.text[:300])


if __name__ == "__main__":
    main()

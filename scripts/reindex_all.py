"""Re-index every registered video on this host (runs on vaultstack).

Reuses the copied caption + ASR caches, so it is mostly embedding + upsert and
also builds the speech index for videos indexed before ASR existed.
"""

from __future__ import annotations

import asyncio
import sys
import time
from collections.abc import Sequence

from sceneseek.config import get_settings
from sceneseek.deps import build_context, build_indexer


async def main(argv: Sequence[str] | None = None) -> int:
    settings = get_settings()
    context = await build_context(settings)
    try:
        indexer = build_indexer(context)
        rows = await context.metadata.list_videos()
        print(f"re-indexing {len(rows)} videos", flush=True)
        for row in rows:
            if row.status == "failed":
                print(f"  skip {row.id[:8]} (failed)", flush=True)
                continue
            started = time.perf_counter()
            try:
                result = await indexer.index(row.id)
                print(
                    f"  {row.id[:8]} {result.status} "
                    f"segs={result.segments_done} speech=see-row "
                    f"({time.perf_counter() - started:.0f}s)",
                    flush=True,
                )
            except Exception as exc:
                print(f"  {row.id[:8]} ERROR {exc}", flush=True)
    finally:
        await context.aclose()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

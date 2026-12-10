"""Small shared helpers for subprocesses and binary resolution."""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path


def _creationflags() -> int:
    if os.name == "nt":
        return int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return 0


def resolve_binary(name: str, directory: str | None = None) -> str:
    """Resolve a binary from an explicit directory, then ``PATH``."""
    candidates: list[Path] = []
    if directory:
        base = Path(directory)
        if base.is_file():
            return str(base)
        candidates.extend([base / name, base / f"{name}.exe"])
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f"could not find binary {name!r} (dir={directory!r})")


def run_capture(args: Sequence[str], *, timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
    """Run a subprocess with an argument list (never a shell string)."""
    return subprocess.run(
        list(args),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
        creationflags=_creationflags(),
    )

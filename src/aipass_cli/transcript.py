"""JSONL transcripts of agent tasks: one file per task, one JSON object per line.

Record types written by ``run_agent_turn``:
``task_start``, ``model_request``, ``model_reply``, ``tool_call``, ``tool_result``, ``task_end``.
Every record carries ``ts`` (ISO-8601, local time with offset) and ``type``.
"""

from __future__ import annotations

import json
import os
import secrets
from datetime import datetime
from pathlib import Path
from typing import Any

from .auth import DEFAULT_CACHE_DIR

TRANSCRIPT_DIR = DEFAULT_CACHE_DIR / "transcripts"
KEEP_TRANSCRIPTS = 200


class Transcript:
    """Append-only JSONL writer. Write failures are swallowed: logging never breaks a task."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fh = None
        self._failed = False

    @classmethod
    def create(cls, directory: Path, *, keep: int = KEEP_TRANSCRIPTS) -> "Transcript":
        name = f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}.jsonl"
        _prune(directory, keep=max(keep - 1, 0))
        return cls(directory / name)

    def record(self, type_: str, **fields: Any) -> None:
        if self._failed:
            return
        entry = {"ts": datetime.now().astimezone().isoformat(timespec="milliseconds"), "type": type_}
        entry.update(fields)
        try:
            if self._fh is None:
                self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                self._fh = os.fdopen(fd, "a", encoding="utf-8", errors="replace")
            self._fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
            self._fh.flush()
        except OSError:
            self._failed = True

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except OSError:
                pass
            self._fh = None


def read_transcript(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _prune(directory: Path, *, keep: int) -> None:
    try:
        files = sorted(directory.glob("*.jsonl"))
    except OSError:
        return
    for old in files[: max(len(files) - keep, 0)]:
        try:
            old.unlink()
        except OSError:
            pass

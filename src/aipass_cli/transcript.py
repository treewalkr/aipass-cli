"""JSONL transcripts of agent tasks: one file per task, one JSON object per line.

Record types written by ``run_agent_turn``:
``task_start``, ``model_request``, ``model_reply``, ``tool_call``, ``tool_result``, ``task_end``.
Every record carries ``ts`` (ISO-8601, local time with offset) and ``type``.

Transcripts hold full prompts, so files unused for ``KEEP_DAYS`` are deleted and text that
looks like a key, token or password is masked before it is written.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from .auth import DEFAULT_CACHE_DIR

TRANSCRIPT_DIR = DEFAULT_CACHE_DIR / "transcripts"
KEEP_TRANSCRIPTS = 200
KEEP_DAYS = 14

MASK = "[masked]"
_SECRETS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern), replacement)
    for pattern, replacement in (
        # Private key blocks, also when cut short or JSON-escaped.
        (r"(-----BEGIN [A-Z ]*PRIVATE KEY-----)[A-Za-z0-9+/=\\\s:,.-]*?(?=-----END|[^A-Za-z0-9+/=\\\s:,.-]|\Z)",
         r"\1" + MASK),
        # Tokens with a known prefix: OpenAI/Anthropic, GitHub, GitLab, npm, Slack, AWS, Google.
        (r"\b(sk-|gh[pousr]_|github_pat_|glpat-|npm_|xox[abeoprs]-)[A-Za-z0-9_-]{20,}", r"\1" + MASK),
        (r"\b(AKIA|ASIA)[0-9A-Z]{16}\b", r"\1" + MASK),
        (r"\b(AIza|ya29\.)[A-Za-z0-9_-]{30,}", r"\1" + MASK),
        # JSON web tokens.
        (r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]+", MASK),
        (r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]{20,}", r"\1" + MASK),
        # scheme://user:password@host
        (r"(://[^\s:/@]{1,100}:)[^\s:/@]{3,200}(?=@)", r"\1" + MASK),
        # SOME_API_KEY=value, "password": "value": only values that mix letters and digits.
        (r"(?i)((?:secret|token|passw(?:or)?d|api_?key|access_?key|private_?key)[a-z0-9_]{0,40}"
         r"[\\\"']{0,3}\s{0,4}[=:]\s{0,4}[\\\"']{0,3})"
         r"(?=[a-z0-9_/+=.-]{0,200}[0-9])(?=[a-z0-9_/+=.-]{0,200}[a-z])[a-z0-9_/+=.-]{16,}", r"\1" + MASK),
    )
)


def mask_secrets(value: Any) -> Any:
    """``value`` with anything that looks like a credential replaced, in nested strings too."""
    if isinstance(value, str):
        for pattern, replacement in _SECRETS:
            value = pattern.sub(replacement, value)
        return value
    if isinstance(value, dict):
        return {k: mask_secrets(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [mask_secrets(v) for v in value]
    return value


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
        entry.update(mask_secrets(fields))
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
    extra = set(files[: max(len(files) - keep, 0)])
    cutoff = time.time() - KEEP_DAYS * 86400
    for file in files:
        try:
            if file in extra or file.stat().st_mtime < cutoff:
                file.unlink()
        except OSError:
            pass

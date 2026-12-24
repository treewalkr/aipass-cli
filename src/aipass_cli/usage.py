"""Per-model daily request counts and quota state, shared by ge, ge-serve and ge-eval.

Every model request is counted in ``~/.cache/aipass-cli/usage.json`` (local dates).
A model whose daily quota ran out is "exhausted" until it answers again or
``QUOTA_COOLDOWN_S`` passes (the reset time is unknown); fallback skips it meanwhile.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Iterator

from .auth import DEFAULT_CACHE_DIR
from .models import ModelOption, resolve_model

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

USAGE_FILE = DEFAULT_CACHE_DIR / "usage.json"
QUOTA_COOLDOWN_S = 3600.0
KEEP_DAYS = 30
# Tried in order after the chosen model when its quota runs out (settings.json "fallback").
DEFAULT_FALLBACK: tuple[str, ...] = ("gemini-4-neon", "gemini-3.5-flash")

_QUOTA_RE = re.compile(r"daily (usage )?limit|quota", re.IGNORECASE)


def is_quota_exhausted(exc: BaseException) -> bool:
    """A 429 for a used-up daily quota: retrying the same model can never succeed."""
    status = getattr(exc, "status_code", None)
    return status == 429 and bool(_QUOTA_RE.search(str(exc)))


def model_key(model_id: str) -> str:
    return model_id or "auto"


@dataclass(frozen=True)
class ModelUsage:
    model: str
    requests: int = 0
    errors: int = 0
    quota_errors: int = 0
    exhausted: bool = False
    quota_hit_at: str = ""


class UsageStore:
    """Thread- and process-safe JSON counter file."""

    def __init__(self, path: Path | None = None, cooldown_s: float = QUOTA_COOLDOWN_S) -> None:
        self.path = Path(path) if path is not None else USAGE_FILE
        self.cooldown_s = cooldown_s
        self._lock = threading.Lock()
        self._cache: tuple[float, dict[str, Any]] | None = None

    # --- storage ---------------------------------------------------------------

    def _read(self) -> dict[str, Any]:
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            return {}
        if self._cache and self._cache[0] == mtime:
            return self._cache[1]
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        if not isinstance(data, dict):
            data = {}
        self._cache = (mtime, data)
        return data

    @contextlib.contextmanager
    def _file_lock(self) -> Iterator[None]:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with open(self.path.with_suffix(".lock"), "a") as fh:
            if fcntl is not None:
                fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(fh, fcntl.LOCK_UN)

    def _write(self, data: dict[str, Any]) -> None:
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".usage-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=1, sort_keys=True)
                fh.write("\n")
            os.replace(tmp, self.path)
        except OSError:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise
        self._cache = None

    # --- recording -------------------------------------------------------------

    def record(self, model_id: str, outcome: str, *, now: datetime | None = None) -> None:
        """Count one request: ``outcome`` is "ok", "error" or "quota". Never raises."""
        now = now or datetime.now().astimezone()
        key = model_key(model_id)
        try:
            with self._lock, self._file_lock():
                self._cache = None
                data = dict(self._read())
                days = data.setdefault("days", {})
                day = days.setdefault(now.date().isoformat(), {})
                counts = day.setdefault(key, {})
                field = {"ok": "requests", "error": "errors", "quota": "quota_errors"}[outcome]
                counts[field] = counts.get(field, 0) + 1
                state = data.setdefault("models", {}).setdefault(key, {})
                stamp = now.isoformat(timespec="seconds")
                if outcome == "quota":
                    state["quota_hit_at"] = stamp
                elif outcome == "ok":
                    state.pop("quota_hit_at", None)
                    state["last_ok_at"] = stamp
                cutoff = (now.date() - timedelta(days=KEEP_DAYS)).isoformat()
                for old in [d for d in days if d < cutoff]:
                    del days[old]
                self._write(data)
        except (OSError, KeyError, TypeError, ValueError):
            pass

    # --- queries ---------------------------------------------------------------

    def is_exhausted(self, model_id: str, *, now: datetime | None = None) -> bool:
        with self._lock:
            state = self._read().get("models", {}).get(model_key(model_id), {})
        hit = state.get("quota_hit_at") if isinstance(state, dict) else None
        if not hit:
            return False
        try:
            hit_at = datetime.fromisoformat(hit)
        except ValueError:
            return False
        now = now or datetime.now().astimezone()
        return (now - hit_at).total_seconds() < self.cooldown_s

    def day(self, on: date | None = None, *, now: datetime | None = None) -> list[ModelUsage]:
        """Counts for one local day, busiest model first."""
        now = now or datetime.now().astimezone()
        on = on or now.date()
        with self._lock:
            data = self._read()
        day = data.get("days", {}).get(on.isoformat(), {})
        models = data.get("models", {})
        keys = set(day) | {k for k, v in models.items() if isinstance(v, dict) and v.get("quota_hit_at")}
        rows = []
        for key in keys:
            c = day.get(key, {})
            rows.append(ModelUsage(
                model=key,
                requests=int(c.get("requests", 0)),
                errors=int(c.get("errors", 0)),
                quota_errors=int(c.get("quota_errors", 0)),
                exhausted=self.is_exhausted("" if key == "auto" else key, now=now),
                quota_hit_at=str(models.get(key, {}).get("quota_hit_at", "")),
            ))
        rows = [r for r in rows if r.requests or r.errors or r.quota_errors or r.exhausted]
        return sorted(rows, key=lambda r: (-r.requests, r.model))

    def requests_today(self, model_id: str) -> int:
        for row in self.day():
            if row.model == model_key(model_id):
                return row.requests
        return 0

    def history(self, days: int = 7, *, now: datetime | None = None) -> list[tuple[str, dict[str, int]]]:
        """[(date, {model: requests})] for the last ``days`` days, oldest first."""
        now = now or datetime.now().astimezone()
        with self._lock:
            stored = self._read().get("days", {})
        out = []
        for i in range(days - 1, -1, -1):
            d = (now.date() - timedelta(days=i)).isoformat()
            out.append((d, {k: int(v.get("requests", 0)) for k, v in stored.get(d, {}).items()}))
        return out

    def snapshot(self) -> dict[str, Any]:
        """JSON-ready summary (ge-serve /v1/usage)."""
        return {
            "today": [r.__dict__ for r in self.day()],
            "history": [{"date": d, "requests": m} for d, m in self.history()],
            "cooldown_s": self.cooldown_s,
        }


# --- fallback ---------------------------------------------------------------------


def parse_fallback(value: Any) -> tuple[str, ...] | None:
    """settings.json / flag value → model names. None when unset or invalid."""
    if isinstance(value, str):
        value = [v for v in value.split(",")]
    if not isinstance(value, list):
        return None
    return tuple(v.strip() for v in value if isinstance(v, str) and v.strip())


def resolve_fallback(names: Iterable[str], models: list[ModelOption]) -> tuple[tuple[str, ...], list[str]]:
    """Model names or aliases → (model ids, names not in the catalog)."""
    ids: list[str] = []
    unknown: list[str] = []
    for name in names:
        m = resolve_model(name, models)
        if m is None:
            unknown.append(name)
        elif m.model_id not in ids:
            ids.append(m.model_id)
    return tuple(ids), unknown


def configured_fallback(saved: dict[str, Any], flag: str | None, models: list[ModelOption]) -> tuple[tuple[str, ...], list[str]]:
    """The fallback chain from a flag ("" disables), else settings.json, else the default."""
    names = parse_fallback(flag) if flag is not None else parse_fallback(saved.get("fallback"))
    if names is None:
        names = DEFAULT_FALLBACK
        ids, _ = resolve_fallback(names, models)
        return ids, []  # defaults missing from this catalog are not worth a warning
    return resolve_fallback(names, models)


def fallback_chain(
    primary_id: str, fallback_ids: Iterable[str], usage: UsageStore | None = None
) -> list[str]:
    """Model ids to try, in order: primary first, then fallbacks, minus duplicates.

    Models known to be out of quota go last (they may have reset), so a request
    is never refused just because the counter file says so.
    """
    chain: list[str] = []
    for mid in [primary_id, *fallback_ids]:
        if mid not in chain:
            chain.append(mid)
    if usage is None:
        return chain
    fresh = [m for m in chain if not usage.is_exhausted(m)]
    return fresh + [m for m in chain if m not in fresh]


def format_age(iso: str) -> str:
    try:
        secs = time.time() - datetime.fromisoformat(iso).timestamp()
    except ValueError:
        return iso
    if secs < 90:
        return "just now"
    if secs < 5400:
        return f"{secs / 60:.0f}m ago"
    return f"{secs / 3600:.1f}h ago"

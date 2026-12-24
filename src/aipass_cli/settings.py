"""Persisted user preferences (last model and effort) for the `ge` CLI."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .auth import DEFAULT_CACHE_DIR

SETTINGS_FILE = DEFAULT_CACHE_DIR / "settings.json"


def load_settings(path: Path) -> dict[str, Any]:
    """Return saved settings, or ``{}`` when the file is missing or unreadable."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_settings(path: Path, **updates: Any) -> None:
    """Merge ``updates`` into the saved settings. Failures are ignored."""
    data = load_settings(path)
    data.update(updates)
    try:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".settings-", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
        os.replace(tmp, path)
    except OSError:
        pass

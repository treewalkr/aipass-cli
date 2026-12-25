"""Project instructions (AGENTS.md / CLAUDE.md) for ``ge`` agent mode.

Only ``ge``'s own agent loop uses this. ``ge-serve`` must not: its clients (pi, and T3 Code
through pi) already put these files in the prompts they send.

The files follow pi's rules, so a project behaves the same in both: one file per directory,
the first of ``CONTEXT_FILES`` that exists, outermost directory first. Unlike pi, the search
stops at the repository root and skips per-user files such as ``~/.pi/agent/AGENTS.md`` and
``~/.claude/CLAUDE.md``, which are written for those agents.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .policy import secret_reason

CONTEXT_FILES = ("AGENTS.override.md", "AGENTS.md", "CLAUDE.md")
MAX_CONTEXT_BYTES = 64_000  # for all files together

INTRO = (
    "Project instructions, written by the project's maintainers for any coding agent. Follow "
    "them unless they conflict with the rules above or the task. Skip parts about tools, "
    "commands or agents you do not have here."
)


@dataclass(frozen=True)
class ContextFile:
    path: Path
    label: str  # relative to the repository root
    text: str


def _search_dirs(cwd: Path) -> list[Path]:
    """The repository root down to ``cwd``; just ``cwd`` outside a repository."""
    for root in (cwd, *cwd.parents):
        if (root / ".git").exists():  # a directory, or a file in a linked worktree
            dirs = [cwd, *cwd.parents]
            return dirs[: dirs.index(root) + 1][::-1]
    return [cwd]


def load_context_files(cwd: Path) -> list[ContextFile]:
    dirs = _search_dirs(Path(cwd).resolve())
    found: list[ContextFile] = []
    seen: set[Path] = set()
    left = MAX_CONTEXT_BYTES
    for directory in dirs:
        for name in CONTEXT_FILES:
            path = directory / name
            try:
                real = path.resolve()
                if not real.is_file():
                    continue
                # A link in a cloned repository must not send a private key to the model.
                if real in seen or secret_reason(real):
                    break
                data = real.read_bytes()
            except (OSError, RuntimeError):
                continue
            seen.add(real)
            text = data[:left].decode("utf-8", errors="ignore").lstrip("\ufeff").strip()
            if len(data) > left:
                text += f"\n[truncated: {path.name} is too long; read the file for the rest]"
            left = max(0, left - len(data))
            if text:
                found.append(ContextFile(path, str(path.relative_to(dirs[0])), text))
            break
    return found


def render_context(files: list[ContextFile]) -> str:
    if not files:
        return ""
    blocks = [f'<project_instructions path="{f.path}">\n{f.text}\n</project_instructions>' for f in files]
    return "\n\n".join([INTRO, *blocks])

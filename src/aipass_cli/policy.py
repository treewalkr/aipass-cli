"""Permission policy for agent-mode tools.

Decides, before a tool runs, whether to allow it, ask the user, or refuse:

- secret files (``.env``, ``~/.ssh``, keys, credential files) are refused for every tool;
- ``edit`` and ``write`` must stay inside the working directory and out of ``.git``
  (its config and hooks run commands);
- read-only mode refuses ``edit``, ``write`` and ``bash``;
- ``bash`` commands on a safe allowlist run without asking, but only as plain commands
  (no ``;``, pipes, redirects, substitutions or globs) that touch no secret files; for
  ``rg`` and ``git diff/show/log``, the files they would print are listed and checked first;
- destructive ``bash`` commands are flagged when asking and refused under ``--yes``.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .auth import DEFAULT_CACHE_DIR

# --- secret files ----------------------------------------------------------------

_SECRET_DIRS = (".ssh", ".gnupg", ".aws", ".azure", ".kube", ".docker")
_SECRET_HOME_PATHS = (
    Path(".config") / "gcloud",
    Path(".pi") / "agent" / "auth.json",
)
_SECRET_NAMES = {
    ".netrc", ".pgpass", ".npmrc", ".pypirc", ".git-credentials",
    "auth.json", "credentials.json", "credentials", "secrets.json", "secrets.yaml", "secrets.yml",
}
_SECRET_NAME_RE = re.compile(
    r"^(\.env(\..+)?|id_(rsa|dsa|ecdsa|ed25519)(\.pub)?|.*\.(pem|key|p12|pfx|keystore|jks))$",
    re.IGNORECASE,
)
_ENV_EXAMPLES = re.compile(r"^\.env\.(example|sample|template|dist)$", re.IGNORECASE)


def secret_reason(path: Path) -> str | None:
    """Why ``path`` (absolute, resolved) is a secret file, or None."""
    # Compared in lower case: macOS opens ``~/.SSH/ID_RSA`` as ``~/.ssh/id_rsa``.
    path = Path(str(path).lower())
    name = path.name
    if _ENV_EXAMPLES.match(name):
        return None
    if name in _SECRET_NAMES or _SECRET_NAME_RE.match(name):
        return f"{name} looks like a secret file"
    if any(part in _SECRET_DIRS for part in path.parts):
        return "path is inside a credentials directory"
    home = Path(str(Path.home()).lower())
    for rel in _SECRET_HOME_PATHS:
        if path == home / rel or (home / rel) in path.parents:
            return "path holds cloud or agent credentials"
    cache = DEFAULT_CACHE_DIR.resolve() if DEFAULT_CACHE_DIR.exists() else DEFAULT_CACHE_DIR
    cache = Path(str(cache).lower())
    if path == cache or cache in path.parents:
        return "path is aipass-cli's own auth cache and logs"
    return None


def inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


# --- bash classification ---------------------------------------------------------

# Commands that only read. Matched on whole leading words.
SAFE_COMMANDS: tuple[str, ...] = (
    "ls", "pwd", "cat", "head", "tail", "wc", "echo", "which", "file", "stat", "du", "tree",
    "rg", "grep", "date", "uname", "whoami",
    "git status", "git diff", "git log", "git show", "git rev-parse", "git ls-files", "git blame",
)
# Shell syntax that can chain, redirect, substitute or expand into other commands/files.
_SHELL_META = re.compile(r"[;&|<>`$(){}\n\\*?\[\]]")
# Options that make an otherwise read-only command write files or run programs.
_UNSAFE_OPTIONS = ("--output", "--pre", "--hostname-bin", "-exec", "--exec", "--ext-diff", "-o")
# Searches of a whole tree, hidden files included, would print secret files that are never
# named in the command. Plain ``rg`` skips hidden and ignored files, so it stays allowed.
_BROAD_SEARCH = {
    "grep": re.compile(r"-[^-]*[rRd]|--(r|de|di)"),
    "rg": re.compile(r"-[^-]*[u.]|--(hidden|no-ignore|unrestricted)"),
}

_DESTRUCTIVE: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(p, re.IGNORECASE), why)
    for p, why in (
        (r"\brm\s+(-\S*\s+)*-\S*[rf]", "rm -r/-f deletes files without asking"),
        (r"\bgit\s+push\b.*(\s--force\b|\s-f\b|\s--force-with-lease\b|\s\+\S)", "force push rewrites remote history"),
        (r"\bgit\s+reset\s+.*--hard\b", "git reset --hard discards uncommitted work"),
        (r"\bgit\s+clean\s+(-\S*\s+)*-\S*f", "git clean -f deletes untracked files"),
        (r"\bgit\s+(checkout|restore)\s+(.*\s)?(--\s|\.\s*$|--worktree)", "discards uncommitted changes"),
        (r"\bgit\s+branch\s+.*-D\b", "git branch -D deletes an unmerged branch"),
        (r"\bgit\s+stash\s+(drop|clear)\b", "deletes stashed work"),
        (r"\bsudo\b", "runs as root"),
        (r"\bdd\b.*\bof=", "dd writes raw data"),
        (r"\bmkfs\b", "formats a filesystem"),
        (r"\b(chmod|chown)\s+(-\S*\s+)*-\S*R", "recursive permission change"),
        (r"\b(curl|wget)\b[^|]*\|\s*(sudo\s+)?(ba|z|da)?sh\b", "pipes a download into a shell"),
        (r">\s*/dev/(sd|disk|nvme)", "writes to a raw disk"),
        (r"\b(shutdown|reboot|halt)\b", "shuts down the machine"),
        (r":\(\)\s*\{", "fork bomb"),
        (r"\bkill(all)?\s+-(9|KILL)\b", "force-kills processes"),
        (r"\bdrop\s+(table|database|schema)\b", "drops database objects"),
        (r"\bfind\b.*\s-delete\b", "find -delete removes files"),
    )
)


def destructive_reason(command: str) -> str | None:
    for pattern, why in _DESTRUCTIVE:
        if pattern.search(command):
            return why
    return None


def _tokens(command: str) -> list[str] | None:
    try:
        return shlex.split(command)
    except ValueError:
        return None


def secret_reference(command: str, cwd: Path) -> str | None:
    """A secret file mentioned in the command, if any (best effort)."""
    for token in _tokens(command) or command.split():
        for piece in re.split(r"[=:]", token):
            if not piece or piece.startswith("-"):
                continue
            try:
                candidate = Path(piece).expanduser()
                if not candidate.is_absolute():
                    candidate = cwd / candidate
                reason = secret_reason(candidate.resolve())
            except (OSError, ValueError, RuntimeError):
                continue  # not a usable path (unknown ~user, NUL byte, too long)
            if reason:
                return f"{piece}: {reason}"
    return None


def _matches_prefix(words: list[str], prefix: str) -> bool:
    want = prefix.split()
    return bool(want) and words[: len(want)] == want


def allowlisted(command: str, extra: tuple[str, ...] | list[str] = ()) -> str | None:
    """The allowlist entry that permits ``command`` without asking, or None."""
    if _SHELL_META.search(command):
        return None
    words = _tokens(command)
    if not words:
        return None
    if any(w == opt or w.startswith(opt + "=") or (opt.startswith("--") and w.startswith(opt)) for w in words for opt in _UNSAFE_OPTIONS):
        return None
    broad = _BROAD_SEARCH.get(words[0])
    for prefix in (*SAFE_COMMANDS, *extra):
        if not _matches_prefix(words, prefix):
            continue
        if prefix in SAFE_COMMANDS and broad and any(broad.match(w) for w in words[1:]):
            continue
        return prefix
    return None


# --- commands that print files they do not name ------------------------------------

LISTING_TIMEOUT_S = 5.0
_NAME_OPTIONS = ("--name-only", "--name-status")
_GIT_PRINTERS = (["git", "diff"], ["git", "show"], ["git", "log"])
# ``git log`` with nothing but these prints no file contents, so it needs no check.
_LOG_WITHOUT_CONTENTS = re.compile(
    r"-\d+|-n\d*|--(oneline|stat|shortstat|numstat|graph|all|abbrev-commit|reverse|follow|merges|"
    r"no-merges|first-parent|name-only|name-status)|"
    r"--(decorate|format|pretty|author|since|until|after|before|grep|date|max-count)(=.*)?"
)
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class ListingFailed(Exception):
    """The files a command would print could not be listed."""


def _run_listing(argv: list[str], cwd: Path) -> str:
    try:
        proc = subprocess.run(
            argv, cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True, timeout=LISTING_TIMEOUT_S,
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
        )
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        raise ListingFailed(str(exc)) from exc
    if proc.returncode not in (0, 1):  # 1: no match (rg), differences found (git)
        raise ListingFailed(proc.stderr.decode("utf-8", "replace"))
    return proc.stdout.decode("utf-8", "replace")


def printed_secret(command: str, cwd: Path) -> str | None:
    """A secret file whose contents ``rg`` or ``git diff/show/log`` would print, if any.

    Runs the same command in its "names only" form, so paths, revisions and ignore rules
    count exactly as they will for the real one. Raises ListingFailed when that fails.
    """
    words = _tokens(command) or []
    if words[:1] == ["rg"]:
        if "--" in words:
            raise ListingFailed("cannot tell options from patterns")
        out = _run_listing([*words, "--files-with-matches", "--color=never"], cwd)
    elif words[:2] in _GIT_PRINTERS:
        sub, args = words[1], words[2:]
        options = args[: args.index("--")] if "--" in args else args
        if sub == "log" and all(_LOG_WITHOUT_CONTENTS.fullmatch(w) for w in options if w.startswith("-")):
            return None
        for word in options:
            # A bare object id can be a file's contents, printed without any name.
            if re.fullmatch(r"[0-9a-fA-F]{4,64}", word):
                kind = _run_listing(["git", "rev-parse", "--verify", "--quiet", f"{word}^{{commit}}"], cwd)
                if not kind.strip():
                    raise ListingFailed(f"{word} is not a commit")
        names = [] if any(o in options for o in _NAME_OPTIONS) else ["--name-only"]
        if names and sub != "diff":
            names.append("--format=")
        out = _run_listing(["git", "-c", "core.quotePath=false", sub, *names, *args], cwd)
    else:
        return None
    for line in _ANSI.sub("", out).splitlines():
        for name in {line, line.split("\t")[-1]}:
            name = name.strip().strip('"')
            if not name:
                continue
            try:
                reason = secret_reason((cwd / name).resolve())
            except (OSError, ValueError, RuntimeError):
                continue
            if reason:
                return f"{name}: {reason}"
    return None


# --- decisions -------------------------------------------------------------------


@dataclass
class Decision:
    action: str  # "allow" | "ask" | "deny"
    reason: str = ""
    warning: str = ""  # shown when asking (destructive / secret reference)


@dataclass
class Policy:
    cwd: Path
    auto_approve: bool = False
    read_only: bool = False
    bash_allow: tuple[str, ...] = ()
    # Shared across turns of an interactive session: exact bash commands, or "edit"/"write".
    session_allow: set[str] = field(default_factory=set)

    def check_path(self, tool: str, path: Path) -> Decision | None:
        reason = secret_reason(path)
        if reason:
            return Decision("deny", f"Refused: {reason} ({path}). Secret files are off limits to the agent.")
        if tool in ("edit", "write") and not inside(path, self.cwd.resolve()):
            return Decision(
                "deny",
                f"Refused: {tool} outside the working directory ({path}). "
                f"Only files under {self.cwd.resolve()} may be changed.",
            )
        if tool in ("edit", "write") and ".git" in (
            part.lower() for part in path.relative_to(self.cwd.resolve()).parts
        ):
            return Decision(
                "deny", f"Refused: {tool} inside .git ({path}). Git's config and hooks can run commands."
            )
        return None

    def decide(self, tool: str, args: dict, path: Path | None = None) -> Decision:
        if path is not None:
            refused = self.check_path(tool, path)
            if refused:
                return refused
        if tool in ("read", "grep", "glob"):
            return Decision("allow")
        if self.read_only:
            return Decision("deny", f"Refused: read-only mode is on, so {tool} is not available. Use read, grep and glob.")

        if tool == "bash":
            command = args.get("command", "") if isinstance(args.get("command"), str) else ""
            danger = destructive_reason(command)
            secret = secret_reference(command, self.cwd)
            rule = allowlisted(command, self.bash_allow)
            if rule in SAFE_COMMANDS and not secret and command not in self.session_allow:
                try:
                    secret = printed_secret(command, self.cwd)
                except ListingFailed:
                    rule = None  # unknown: treat it like any other command
            warning = "; ".join(w for w in (danger and f"destructive: {danger}", secret and f"touches a secret file: {secret}") if w)
            if warning:
                if self.auto_approve:
                    return Decision(
                        "deny",
                        f"Refused under --yes ({warning}). Ask the user to run it themselves, "
                        "or to rerun without --yes so they can approve it.",
                    )
                return Decision("ask", warning=warning)
            if command in self.session_allow:
                return Decision("allow", "allowed earlier this session")
            if rule:
                return Decision("allow", f"allowlisted: {rule}")
            return Decision("allow") if self.auto_approve else Decision("ask")

        # edit / write
        if tool in self.session_allow:
            return Decision("allow", f"{tool} allowed for this session")
        return Decision("allow") if self.auto_approve else Decision("ask")

    def remember(self, tool: str, args: dict) -> None:
        """Record an "always" answer for the rest of the session."""
        if tool == "bash" and isinstance(args.get("command"), str):
            self.session_allow.add(args["command"])
        elif tool in ("edit", "write"):
            self.session_allow.add(tool)

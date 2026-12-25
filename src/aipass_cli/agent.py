"""Agent mode: a prompt-based local tool loop over Gemini Enterprise.

The model writes ``<tool_call name="...">{json}</tool_call>`` tags in its reply; this
module parses them, runs the tools locally and sends the results back in
``<tool_result>`` tags on the same server session until a reply has no tool call.
"""

from __future__ import annotations

import contextlib
import fnmatch
import json
import os
import re
import signal
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import httpx

from .client import ApiError
from .models import EffortOption
from .policy import Policy, secret_reason
from .stream_parser import StreamEvent
from .usage import fallback_chain, is_quota_exhausted, model_key

if TYPE_CHECKING:
    from .client import GeminiEnterpriseClient
    from .transcript import Transcript

AGENT_PREAMBLE = """\
You are connected to a local coding-agent client (aipass-cli) running in the user's terminal. \
You cannot reach the user's machine directly, and you do not need to: when you write a \
tool_call tag in your reply, the client parses it, runs the tool on the user's machine, and \
sends the output back to you in a <tool_result> tag in the next message. Writing the tag is \
how you read files and run commands, so never say you lack file or terminal access.

Tools:
- read: read lines of a text file. Arguments: {"path": string, "offset"?: integer (first line, 1-based, default 1), "limit"?: integer (default 2000)}
- edit: replace an exact string in an existing file. Arguments: {"path": string, "old_string": string, "new_string": string, "replace_all"?: boolean (default false)}. old_string must match the file exactly (including indentation) and be unique unless replace_all is true.
- write: create a new file or overwrite a whole file. Arguments: {"path": string, "content": string}
- grep: search file contents with a regular expression. Arguments: {"pattern": string, "path"?: string (default "."), "glob"?: string (file name filter, e.g. "*.py"), "ignore_case"?: boolean}
- glob: list files matching a pattern. Arguments: {"pattern": string (e.g. "src/**/*.py"), "path"?: string (default ".")}
- bash: run a shell command in the working directory. Arguments: {"command": string, "timeout"?: integer (seconds, default 30)}
Working directory: {cwd}

To call a tool, output one tag per call with JSON arguments, outside any code block:
<tool_call name="read">{"path": "src/app.py", "offset": 1, "limit": 80}</tool_call>
You may output several tool_call tags in one reply; they run in order. Continue calling \
tools until the task is done, then answer in plain text with no tool_call tags. Read a file \
before changing it, and pass offset and limit for large files. Prefer edit over write for \
changes to existing files, and grep/glob over bash for finding code.

Language: write every reply in English. A task written in another language is NOT a request \
to answer in that language; switch languages only when the user explicitly names one (for \
example "answer in Thai")."""

TOOL_CALL_RE = re.compile(r'<tool_call\s+name="([^"]+)"\s*>(.*?)</tool_call>', re.DOTALL)
_OPEN_TAG_RE = re.compile(r'<tool_call\s+name="([^"]+)"\s*>')
_CLOSE_TAG = "</tool_call>"
_FENCE_RE = re.compile(r"^[ \t]*```.*?^[ \t]*```[ \t]*$", re.DOTALL | re.MULTILINE)
_JSON = json.JSONDecoder()
_LENIENT_JSON = json.JSONDecoder(strict=False)  # allows raw newlines/tabs inside strings
_ESCAPE_RE = re.compile(r"\\(.)", re.S)
_VALID_ESCAPES = set('"\\/bfnrtu')


def _lenient_args(body: str) -> Any:
    """Parse tool arguments with the slips models make: a lone backslash such as ``\\d`` in a
    command (meant literally) and raw control characters inside strings. None if still invalid."""
    fixed = _ESCAPE_RE.sub(
        lambda m: m.group(0) if m.group(1) in _VALID_ESCAPES else "\\\\" + m.group(1), body)
    try:
        return _LENIENT_JSON.decode(fixed.strip())
    except json.JSONDecodeError:
        return None


TOOL_NAMES = ("read", "edit", "write", "grep", "glob", "bash")
NEEDS_APPROVAL = ("edit", "write", "bash")
# Steps made only of repeated calls (same tool, same args, nothing changed since)
# before the task is stopped with stop_reason "loop".
LOOP_STRIKES = 3
DUPLICATE_NOTE = (
    "[duplicate call: you already made this exact call and nothing has run since that "
    "could change its result, so it was not run again. Use the earlier result, or try "
    "something different.]"
)
SKIP_DIRS = {".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__",
             ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox", "dist", "build"}
MAX_MATCHES = 200
MAX_GLOB_RESULTS = 500
MAX_SEARCH_FILE_BYTES = 2_000_000
MAX_LINES = 2000
MAX_BYTES = 50_000
DEFAULT_BASH_TIMEOUT = 30
MAX_BASH_TIMEOUT = 600


class AgentError(RuntimeError):
    """Raised when the model stream reports an error during an agent turn."""


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: dict[str, Any]
    error: str | None = None


@dataclass(frozen=True)
class ToolResult:
    name: str
    output: str
    is_error: bool = False


@dataclass
class AgentConfig:
    cwd: str = "."
    max_steps: int = 12
    auto_approve: bool = False
    web_search: bool = True
    model_id: str = ""
    effort: EffortOption | None = None
    # Delay before each retry of a failed model request; its length is the retry count.
    retry_delays: tuple[float, ...] = (2.0, 5.0, 15.0)
    read_only: bool = False
    # Extra bash command prefixes that run without asking (from settings.json).
    bash_allow: tuple[str, ...] = ()
    # "Always" answers, shared across the turns of one interactive session.
    session_allow: set[str] = field(default_factory=set)
    # Model ids to switch to, in order, when the current model's daily quota runs out.
    fallback: tuple[str, ...] = ()
    # Rendered AGENTS.md / CLAUDE.md text to send with the task ("": none).
    instructions: str = ""


@dataclass
class AgentRunResult:
    steps: int
    final_text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "done"  # "done" | "max_steps" | "loop"
    model_id: str = ""  # the model that gave the final reply (differs after a fallback)


_sleep = time.sleep  # patched in tests


class _RetryableError(Exception):
    """A model request failure worth retrying (server skip, 429/5xx, network)."""


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, _RetryableError | httpx.TransportError):
        return True
    if isinstance(exc, ApiError):
        if is_quota_exhausted(exc):
            return False
        return exc.status_code is None or exc.status_code == 429 or exc.status_code >= 500
    return False


def _call_key(call: ToolCall) -> str:
    return call.name + " " + json.dumps(call.args, sort_keys=True, ensure_ascii=False)


# Called as approve(call, warning); returns True, False or "always" (allow for the session).
Approver = Callable[[ToolCall, str], "bool | str"]


# --- protocol ----------------------------------------------------------------------


def _scan_tool_calls(text: str) -> list[tuple[ToolCall, int, int]]:
    """Find tool calls with their (start, end) spans.

    The JSON body is read with a real JSON decoder, so ``</tool_call>`` inside a string
    argument does not end the tag. Tags inside fenced code blocks are examples, not calls.
    """
    fences = [m.span() for m in _FENCE_RE.finditer(text)]
    found: list[tuple[ToolCall, int, int]] = []
    pos = 0
    while True:
        m = _OPEN_TAG_RE.search(text, pos)
        if m is None:
            break
        if any(a <= m.start() < b for a, b in fences):
            pos = m.end()
            continue
        name, body_start = m.group(1), m.end()
        idx = body_start
        while idx < len(text) and text[idx].isspace():
            idx += 1
        try:
            args, json_end = _JSON.raw_decode(text, idx)
        except json.JSONDecodeError as exc:
            close = text.find(_CLOSE_TAG, body_start)
            if close == -1:
                found.append((ToolCall("parse_error", {}, "Unclosed <tool_call> tag"), m.start(), len(text)))
                break
            lenient = _lenient_args(text[idx:close])
            if isinstance(lenient, dict):
                found.append((ToolCall(name, lenient), m.start(), close + len(_CLOSE_TAG)))
                pos = close + len(_CLOSE_TAG)
                continue
            error = f"Invalid JSON in tool_call: {exc.msg}"
            found.append((ToolCall(name, {}, error), m.start(), close + len(_CLOSE_TAG)))
            pos = close + len(_CLOSE_TAG)
            continue
        after = json_end
        while after < len(text) and text[after].isspace():
            after += 1
        if text.startswith(_CLOSE_TAG, after):
            end = after + len(_CLOSE_TAG)
            if isinstance(args, dict):
                found.append((ToolCall(name, args), m.start(), end))
            else:
                error = "Invalid JSON in tool_call: expected an object"
                found.append((ToolCall(name, {}, error), m.start(), end))
            pos = end
            continue
        close = text.find(_CLOSE_TAG, json_end)
        if close == -1:
            found.append((ToolCall("parse_error", {}, "Unclosed <tool_call> tag"), m.start(), len(text)))
            break
        error = "Invalid JSON in tool_call: extra text after the JSON object"
        found.append((ToolCall(name, {}, error), m.start(), close + len(_CLOSE_TAG)))
        pos = close + len(_CLOSE_TAG)
    return found


def parse_tool_calls(text: str) -> list[ToolCall]:
    return [call for call, _, _ in _scan_tool_calls(text)]


# Markers of a turn the model has no business writing: a tool result or the start/end of
# a transcript turn. A model that writes one has started imagining the client's answer.
_FAKE_TURN_RE = re.compile(r"<tool_result\b|</?assistant>|</?user>|<client_instruction>")


def cut_fabricated_turn(text: str) -> tuple[str, bool]:
    """Drop everything from the first invented turn boundary on.

    Some models write their tool calls, then a made-up ``<tool_result>`` and more calls
    based on it. Only what comes before the invented result is real. Markers inside tool
    call arguments (a file being written) or code fences (an example) don't count.
    """
    skip = [(a, b) for _, a, b in _scan_tool_calls(text)]
    skip += [m.span() for m in _FENCE_RE.finditer(text)]
    for m in _FAKE_TURN_RE.finditer(text):
        if not any(a <= m.start() < b for a, b in skip):
            return text[: m.start()], True  # no rstrip: streamed text must stay a prefix
    return text, False


def fabrication_started(chunks: list[str]) -> bool:
    """True once a reply still streaming in has begun an invented turn, so reading on is a waste.

    Call it after each chunk; it looks closely only when a marker has just arrived.
    """
    recent = "".join(chunks[-2:]) if len(chunks[-1]) >= 24 else "".join(chunks[-24:])
    if not _FAKE_TURN_RE.search(recent):
        return False
    kept, cut = cut_fabricated_turn("".join(chunks))
    # An open code fence may still close, which makes the marker an example.
    return cut and len(re.findall(r"^[ \t]*```", kept, re.MULTILINE)) % 2 == 0


def _strip_spans(text: str, spans: list[tuple[int, int]]) -> str:
    out, pos = [], 0
    for a, b in spans:
        out.append(text[pos:a])
        pos = b
    out.append(text[pos:])
    return "".join(out)


def format_tool_results(results: list[ToolResult]) -> str:
    parts = []
    for r in results:
        attr = ' is_error="true"' if r.is_error else ""
        parts.append(f'<tool_result name="{r.name}"{attr}>{r.output}</tool_result>')
    return "\n\n".join(parts)


# --- tools ---------------------------------------------------------------------------


class _ArgError(Exception):
    pass


def _require_str(args: dict[str, Any], name: str) -> str:
    value = args.get(name)
    if not isinstance(value, str):
        raise _ArgError(f"Missing required argument: {name}")
    return value


def _positive_int(args: dict[str, Any], name: str, default: int) -> int:
    value = args.get(name, default)
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise _ArgError(f"{name} must be an integer >= 1")
    return value


def _resolve_path(raw: str, cwd: Path) -> Path:
    cleaned = raw.strip().strip("`")
    if cleaned.startswith("@"):
        cleaned = cleaned[1:]
    path = Path(cleaned).expanduser()
    if not path.is_absolute():
        path = cwd / path
    return path.resolve()


def _cut_bytes(text: str, limit: int, *, keep_end: bool = False) -> str:
    data = text.encode("utf-8")
    if len(data) <= limit:
        return text
    data = data[-limit:] if keep_end else data[:limit]
    return data.decode("utf-8", errors="ignore")


def _tool_read(args: dict[str, Any], cwd: Path) -> ToolResult:
    path = _resolve_path(_require_str(args, "path"), cwd)
    offset = _positive_int(args, "offset", 1)
    limit = _positive_int(args, "limit", MAX_LINES)
    if not path.exists():
        return ToolResult("read", f"File not found: {path}", True)
    if not path.is_file():
        return ToolResult("read", f"Not a file: {path}", True)
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return ToolResult("read", str(exc), True)

    total = len(lines)
    requested = lines[offset - 1 : offset - 1 + limit]
    selected = requested[:MAX_LINES]
    if not selected:
        return ToolResult("read", f"(no lines at offset {offset}; file has {total} lines)")

    out: list[str] = []
    size = 0
    for n, line in enumerate(selected, start=offset):
        rendered = f"{n:>6}\t{line}"
        cost = len(rendered.encode("utf-8")) + (1 if out else 0)
        if size + cost > MAX_BYTES:
            if not out:
                out.append(_cut_bytes(rendered, MAX_BYTES))
            break
        out.append(rendered)
        size += cost

    text = "\n".join(out)
    shown = len(out)
    more_in_file = offset - 1 + shown < total
    if shown < len(requested) or (more_in_file and "limit" not in args):
        text += f"\n[truncated: showed {shown} of {total} lines]"
    return ToolResult("read", text)


def _tool_write(args: dict[str, Any], cwd: Path) -> ToolResult:
    path = _resolve_path(_require_str(args, "path"), cwd)
    content = _require_str(args, "content")
    data = content.encode("utf-8")  # before opening: a failure must not empty the file
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    except OSError as exc:
        return ToolResult("write", str(exc), True)
    return ToolResult("write", f"Wrote {len(data)} bytes to {path}")


def _optional_bool(args: dict[str, Any], name: str) -> bool:
    value = args.get(name, False)
    if not isinstance(value, bool):
        raise _ArgError(f"{name} must be a boolean")
    return value


def _tool_edit(args: dict[str, Any], cwd: Path) -> ToolResult:
    path = _resolve_path(_require_str(args, "path"), cwd)
    old = _require_str(args, "old_string")
    new = _require_str(args, "new_string")
    replace_all = _optional_bool(args, "replace_all")
    if not old:
        raise _ArgError("old_string must not be empty (use write to create a file)")
    if old == new:
        raise _ArgError("old_string and new_string are identical")
    if not path.exists():
        return ToolResult("edit", f"File not found: {path}", True)
    if not path.is_file():
        return ToolResult("edit", f"Not a file: {path}", True)
    try:
        content = path.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        return ToolResult("edit", f"Not a UTF-8 text file: {path}", True)
    # read shows lines without their endings, so old_string never has the "\r" of a CRLF
    # file. Match on "\n" and put the endings back, leaving untouched lines as they were.
    crlf = content.count("\r\n")
    if crlf and crlf == content.count("\n"):
        content, old, new = (s.replace("\r\n", "\n") for s in (content, old, new))
    elif crlf and old not in content:
        crlf = 0
        old, new = (s.replace("\r\n", "\n").replace("\n", "\r\n") for s in (old, new))
    else:
        crlf = 0
    count = content.count(old)
    if count == 0:
        return ToolResult(
            "edit",
            f"old_string not found in {path}. Read the file and copy the text exactly, "
            "including whitespace.",
            True,
        )
    if count > 1 and not replace_all:
        return ToolResult(
            "edit",
            f"old_string occurs {count} times in {path}. Add surrounding lines to make it "
            "unique, or set replace_all to true.",
            True,
        )
    updated = content.replace(old, new) if replace_all else content.replace(old, new, 1)
    if crlf:
        updated = updated.replace("\n", "\r\n")
    path.write_bytes(updated.encode("utf-8"))
    replaced = count if replace_all else 1
    noun = "occurrence" if replaced == 1 else "occurrences"
    return ToolResult("edit", f"Edited {path}: replaced {replaced} {noun}")


def _walk_files(base: Path):
    """Yield files under ``base`` in sorted order, skipping VCS, venv and cache dirs."""
    if base.is_file():
        yield base
        return
    for root, dirs, files in os.walk(base):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for name in sorted(files):
            yield Path(root) / name


def _display_path(path: Path, cwd: Path) -> str:
    try:
        return str(path.relative_to(cwd.resolve()))
    except ValueError:
        return str(path)


def _tool_grep(args: dict[str, Any], cwd: Path) -> ToolResult:
    pattern = _require_str(args, "pattern")
    base = _resolve_path(args.get("path", ".") if isinstance(args.get("path", "."), str) else ".", cwd)
    name_glob = args.get("glob")
    if name_glob is not None and not isinstance(name_glob, str):
        raise _ArgError("glob must be a string")
    flags = re.IGNORECASE if _optional_bool(args, "ignore_case") else 0
    try:
        regex = re.compile(pattern, flags)
    except re.error as exc:
        return ToolResult("grep", f"Invalid regular expression: {exc}", True)
    if not base.exists():
        return ToolResult("grep", f"Path not found: {base}", True)

    matches: list[str] = []
    total = 0
    for file in _walk_files(base):
        if name_glob and not fnmatch.fnmatch(file.name, name_glob):
            continue
        if secret_reason(file.resolve()):
            continue
        try:
            if file.stat().st_size > MAX_SEARCH_FILE_BYTES:
                continue
            data = file.read_bytes()
        except OSError:
            continue
        if b"\0" in data[:8192]:
            continue  # binary
        text = data.decode("utf-8", errors="replace")
        for n, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                total += 1
                if len(matches) < MAX_MATCHES:
                    shown = line if len(line) <= 300 else line[:300] + "…"
                    matches.append(f"{_display_path(file, cwd)}:{n}:{shown}")
    if not matches:
        return ToolResult("grep", "No matches.")
    out = "\n".join(matches)
    if total > len(matches):
        out += f"\n[truncated: showed {len(matches)} of {total} matches; narrow the pattern or path]"
    return ToolResult("grep", out)


def _tool_glob(args: dict[str, Any], cwd: Path) -> ToolResult:
    pattern = _require_str(args, "pattern")
    base = _resolve_path(args.get("path", ".") if isinstance(args.get("path", "."), str) else ".", cwd)
    if not base.is_dir():
        return ToolResult("glob", f"Not a directory: {base}", True)
    if Path(pattern).is_absolute() or ".." in Path(pattern).parts:
        raise _ArgError("pattern must be relative to path and must not contain '..'")
    results: list[str] = []
    for match in sorted(base.glob(pattern)):
        rel_parts = match.relative_to(base).parts
        if not match.is_file() or any(part in SKIP_DIRS for part in rel_parts):
            continue
        results.append(_display_path(match, cwd))
    if not results:
        return ToolResult("glob", "No files matched.")
    out = "\n".join(results[:MAX_GLOB_RESULTS])
    if len(results) > MAX_GLOB_RESULTS:
        out += f"\n[truncated: showed {MAX_GLOB_RESULTS} of {len(results)} files]"
    return ToolResult("glob", out)


def _as_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _tail(text: str) -> str:
    lines = text.splitlines()
    total = len(lines)
    kept_lines = lines[-MAX_LINES:]
    body = _cut_bytes("\n".join(kept_lines), MAX_BYTES, keep_end=True)
    kept = len(body.splitlines())
    if kept < total:
        return f"[truncated: kept the last {kept} of {total} lines]\n{body}"
    return body


def _kill_tree(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        proc.kill()


def _tool_bash(args: dict[str, Any], cwd: Path) -> ToolResult:
    command = _require_str(args, "command")
    timeout = args.get("timeout", DEFAULT_BASH_TIMEOUT)
    if not isinstance(timeout, int) or isinstance(timeout, bool):
        raise _ArgError("timeout must be an integer")
    timeout = max(1, min(MAX_BASH_TIMEOUT, timeout))

    # Own process group, so a timeout kills the whole command tree instead of
    # leaving grandchildren holding the output pipes open.
    proc = subprocess.Popen(
        command,
        shell=True,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_tree(proc)
        stdout, stderr = proc.communicate()
        out = f"$ {command}\n{_as_text(stdout)}{_as_text(stderr)}\n[timeout after {timeout}s]"
        return ToolResult("bash", _tail(out), True)
    except BaseException:
        # Ctrl+C reaches only our own process group: stop the command too.
        _kill_tree(proc)
        proc.wait()
        raise

    code = proc.returncode
    out = f"$ {command}\n{_as_text(stdout)}{_as_text(stderr)}\n[exit {code}]"
    return ToolResult("bash", _tail(out), code != 0)


_TOOLS: dict[str, Callable[[dict[str, Any], Path], ToolResult]] = {
    "read": _tool_read,
    "edit": _tool_edit,
    "write": _tool_write,
    "grep": _tool_grep,
    "glob": _tool_glob,
    "bash": _tool_bash,
}


def _target_path(call: ToolCall, cwd: Path) -> Path | None:
    raw = call.args.get("path")
    if call.name in ("grep", "glob") and raw is None:
        raw = "."
    if call.name in ("read", "edit", "write", "grep", "glob") and isinstance(raw, str) and raw.strip():
        return _resolve_path(raw, cwd)
    return None


def execute_tool(
    call: ToolCall,
    cwd: Path,
    *,
    auto_approve: bool = False,
    approve: Approver | None = None,
    policy: Policy | None = None,
) -> ToolResult:
    if call.error:
        return ToolResult(call.name, call.error, True)
    tool = _TOOLS.get(call.name)
    if tool is None:
        return ToolResult(call.name, f"Unknown tool: {call.name}", True)
    policy = policy or Policy(Path(cwd), auto_approve=auto_approve)
    try:
        decision = policy.decide(call.name, call.args, _target_path(call, Path(cwd)))
    except (OSError, ValueError, RuntimeError) as exc:  # e.g. unknown ~user, NUL byte
        return ToolResult(call.name, f"Invalid arguments: {exc}", True)
    if decision.action == "deny":
        return ToolResult(call.name, decision.reason, True)
    if decision.action == "ask":
        answer = approve(call, decision.warning) if approve is not None else False
        if answer == "always":
            policy.remember(call.name, call.args)
        elif not answer:
            return ToolResult(call.name, f"Denied by user: {call.name} requires approval", True)
    try:
        return tool(call.args, Path(cwd))
    except (_ArgError, OSError, ValueError, RuntimeError) as exc:
        return ToolResult(call.name, str(exc), True)


# --- loop ----------------------------------------------------------------------------


def run_agent_turn(
    client: GeminiEnterpriseClient,
    prompt: str,
    *,
    config: AgentConfig,
    session_name: str,
    approve: Approver | None = None,
    on_event: Callable[[StreamEvent], None] | None = None,
    transcript: Transcript | None = None,
) -> AgentRunResult:
    def emit(kind: str, text: str) -> None:
        if on_event is not None:
            on_event(StreamEvent(kind=kind, text=text))

    def log(type_: str, **fields: Any) -> None:
        if transcript is not None:
            transcript.record(type_, **fields)

    cwd = Path(config.cwd)
    preamble = AGENT_PREAMBLE.replace("{cwd}", str(cwd.resolve()))
    if config.read_only:
        preamble += (
            "\n\nRead-only mode is on: only read, grep and glob will run. edit, write and bash "
            "are refused, so do not call them; describe the changes instead."
        )
    if config.instructions:
        preamble += f"\n\n{config.instructions}"
    policy = Policy(
        cwd,
        auto_approve=config.auto_approve,
        read_only=config.read_only,
        bash_allow=tuple(config.bash_allow),
        session_allow=config.session_allow,
    )
    message = f"{preamble}\n\nTask: {prompt}"
    executed: list[ToolCall] = []
    step = 0
    log(
        "task_start",
        prompt=prompt,
        cwd=str(cwd.resolve()),
        session_name=session_name,
        model_id=config.model_id,
        effort=config.effort.slug if config.effort else None,
        web_search=config.web_search,
        max_steps=config.max_steps,
        auto_approve=config.auto_approve,
    )

    def finish(result: AgentRunResult) -> AgentRunResult:
        result.model_id = current
        log(
            "task_end",
            model_id=current,
            steps=result.steps,
            stop_reason=result.stop_reason,
            tool_calls=len(result.tool_calls),
            final_text=result.final_text,
        )
        return result

    # Loop detection: key -> epoch after the call last ran. A call is a duplicate when
    # its key was last run in the current epoch (no edit/write/bash since).
    seen: dict[str, int] = {}
    epoch = 0
    strikes = 0

    # Quota fallback: models still to try, current first; known-exhausted ones last.
    chain = fallback_chain(config.model_id, config.fallback, getattr(client, "usage", None))
    current = chain.pop(0)
    if current != config.model_id:
        log("model_fallback", step=0, from_model=model_key(config.model_id),
            to_model=model_key(current), error="quota used up earlier")
        emit("agent_fallback", f"{model_key(config.model_id)} is out of quota; using {model_key(current)}")

    def request_reply(msg: str) -> str:
        nonlocal current
        delays = list(config.retry_delays)
        attempt = 0
        while True:
            attempt += 1
            chunks: list[str] = []
            try:
                stream = client.stream_message(
                    msg,
                    session_name=session_name,
                    model_id=current,
                    web_search=config.web_search,
                    effort=config.effort,
                )
                with contextlib.closing(stream):
                    for ev in stream:
                        if ev.kind == "text" and ev.text:
                            chunks.append(ev.text)
                            if fabrication_started(chunks):
                                break
                        elif ev.kind == "error":
                            raise _RetryableError(ev.text)
                reply = "".join(chunks)
                if not reply.strip():
                    raise _RetryableError("empty reply from Gemini Enterprise")
                return reply
            except Exception as exc:
                if is_quota_exhausted(exc) and chain:
                    nxt = chain.pop(0)
                    log("model_fallback", step=step, from_model=model_key(current),
                        to_model=model_key(nxt), error=str(exc))
                    emit("agent_fallback", f"{model_key(current)} is out of quota; switching to {model_key(nxt)}")
                    current = nxt
                    continue
                if not _is_retryable(exc):
                    raise
                error = str(exc) or type(exc).__name__
                if not delays:
                    raise AgentError(
                        f"{error} (gave up after {attempt} attempts)"
                    ) from exc
                delay = delays.pop(0)
                log("model_retry", step=step, attempt=attempt, error=error, delay_s=delay,
                    partial_text="".join(chunks))
                emit("agent_retry", f"{error}; retrying in {delay:g}s ({attempt}/{len(config.retry_delays)})")
                _sleep(delay)

    try:
        while True:
            step += 1
            emit("agent_step", f"Step {step}/{config.max_steps}")
            log("model_request", step=step, message=message)

            started = time.monotonic()
            text = request_reply(message)
            log("model_reply", step=step, text=text, elapsed_s=round(time.monotonic() - started, 3))
            text, cut = cut_fabricated_turn(text)
            if cut:
                log("fabricated_turn_cut", step=step, kept_chars=len(text))

            scanned = _scan_tool_calls(text)
            calls = [c for c, _, _ in scanned]
            if not calls:
                return finish(AgentRunResult(steps=step, final_text=text, tool_calls=executed))
            if step >= config.max_steps:
                final = f"{text}\n\n[agent stopped: max steps ({step}) reached]"
                return finish(
                    AgentRunResult(
                        steps=step, final_text=final, tool_calls=executed, stop_reason="max_steps"
                    )
                )

            narration = _strip_spans(text, [(a, b) for _, a, b in scanned]).strip()
            if narration:
                emit("agent_narration", narration)

            results: list[ToolResult] = []
            duplicates = 0
            for call in calls:
                args_json = json.dumps(call.args, ensure_ascii=False, sort_keys=True)[:200]
                key = None if call.error else _call_key(call)
                duplicate = key is not None and seen.get(key) == epoch
                emit("agent_tool", f"{call.name} {args_json}" + (" (duplicate)" if duplicate else ""))
                log(
                    "tool_call", step=step, name=call.name, args=call.args,
                    error=call.error, duplicate=duplicate,
                )
                started = time.monotonic()
                if duplicate:
                    duplicates += 1
                    result = ToolResult(call.name, DUPLICATE_NOTE)
                else:
                    result = execute_tool(
                        call, cwd, auto_approve=config.auto_approve, approve=approve, policy=policy
                    )
                    # Anything that may have changed files makes earlier results stale.
                    if call.name == "bash" or (
                        call.name in ("edit", "write") and not result.is_error
                    ):
                        epoch += 1
                    if key is not None:
                        seen[key] = epoch
                log(
                    "tool_result",
                    step=step,
                    name=result.name,
                    output=result.output,
                    is_error=result.is_error,
                    duplicate=duplicate,
                    elapsed_s=round(time.monotonic() - started, 3),
                )
                results.append(result)
                executed.append(call)

            if duplicates == len(calls):
                strikes += 1
                if strikes >= LOOP_STRIKES:
                    final = (
                        f"{narration}\n\n[agent stopped: repeated the same tool calls "
                        f"{strikes} times without progress]"
                    ).strip()
                    return finish(
                        AgentRunResult(
                            steps=step, final_text=final, tool_calls=executed, stop_reason="loop"
                        )
                    )
            message = format_tool_results(results)
    except KeyboardInterrupt:
        log("task_end", steps=step, stop_reason="interrupted", tool_calls=len(executed))
        raise
    except Exception as exc:
        log(
            "task_end",
            steps=step,
            stop_reason="error",
            tool_calls=len(executed),
            error=f"{type(exc).__name__}: {exc}",
        )
        raise

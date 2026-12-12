"""Agent mode: a prompt-based local tool loop (read / write / bash) over Gemini Enterprise.

The model writes ``<tool_call name="...">{json}</tool_call>`` tags in its reply; this
module parses them, runs the tools locally and sends the results back in
``<tool_result>`` tags on the same server session until a reply has no tool call.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from .models import EffortOption
from .stream_parser import StreamEvent

if TYPE_CHECKING:
    from .client import GeminiEnterpriseClient

AGENT_PREAMBLE = """\
You are connected to a local coding-agent client (aipass-cli) running in the user's terminal. \
You cannot reach the user's machine directly, and you do not need to: when you write a \
tool_call tag in your reply, the client parses it, runs the tool on the user's machine, and \
sends the output back to you in a <tool_result> tag in the next message. Writing the tag is \
how you read files and run commands, so never say you lack file or terminal access.

Tools:
- read: read lines of a text file. Arguments: {"path": string, "offset"?: integer (first line, 1-based, default 1), "limit"?: integer (default 2000)}
- write: create or overwrite a file. Arguments: {"path": string, "content": string}
- bash: run a shell command in the working directory. Arguments: {"command": string, "timeout"?: integer (seconds, default 30)}
Working directory: {cwd}

To call a tool, output one tag per call with JSON arguments, outside any code block:
<tool_call name="read">{"path": "src/app.py", "offset": 1, "limit": 80}</tool_call>
You may output several tool_call tags in one reply; they run in order. Continue calling \
tools until the task is done, then answer in plain text with no tool_call tags. Read a file \
before changing it, and pass offset and limit for large files.

Language: write every reply in English. A task written in another language is NOT a request \
to answer in that language; switch languages only when the user explicitly names one (for \
example "answer in Thai")."""

TOOL_CALL_RE = re.compile(r'<tool_call\s+name="([^"]+)"\s*>(.*?)</tool_call>', re.DOTALL)

TOOL_NAMES = ("read", "write", "bash")
NEEDS_APPROVAL = ("write", "bash")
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


@dataclass
class AgentRunResult:
    steps: int
    final_text: str
    tool_calls: list[ToolCall] = field(default_factory=list)


Approver = Callable[[ToolCall], bool]


# --- protocol ----------------------------------------------------------------------


def parse_tool_calls(text: str) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for match in TOOL_CALL_RE.finditer(text):
        name, body = match.group(1), match.group(2)
        try:
            args = json.loads(body)
        except json.JSONDecodeError as exc:
            calls.append(ToolCall(name, {}, f"Invalid JSON in tool_call: {exc.msg}"))
            continue
        if not isinstance(args, dict):
            calls.append(ToolCall(name, {}, "Invalid JSON in tool_call: expected an object"))
            continue
        calls.append(ToolCall(name, args))
    if not calls and "<tool_call" in text:
        return [ToolCall("parse_error", {}, "Unclosed <tool_call> tag")]
    return calls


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
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    except OSError as exc:
        return ToolResult("write", str(exc), True)
    return ToolResult("write", f"Wrote {len(content.encode('utf-8'))} bytes to {path}")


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
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
        stdout, stderr = proc.communicate()
        out = f"$ {command}\n{_as_text(stdout)}{_as_text(stderr)}\n[timeout after {timeout}s]"
        return ToolResult("bash", _tail(out), True)

    code = proc.returncode
    out = f"$ {command}\n{_as_text(stdout)}{_as_text(stderr)}\n[exit {code}]"
    return ToolResult("bash", _tail(out), code != 0)


_TOOLS: dict[str, Callable[[dict[str, Any], Path], ToolResult]] = {
    "read": _tool_read,
    "write": _tool_write,
    "bash": _tool_bash,
}


def execute_tool(
    call: ToolCall,
    cwd: Path,
    *,
    auto_approve: bool = False,
    approve: Approver | None = None,
) -> ToolResult:
    if call.error:
        return ToolResult(call.name, call.error, True)
    tool = _TOOLS.get(call.name)
    if tool is None:
        return ToolResult(call.name, f"Unknown tool: {call.name}", True)
    if call.name in NEEDS_APPROVAL and not auto_approve:
        if approve is None or not approve(call):
            return ToolResult(call.name, f"Denied by user: {call.name} requires approval", True)
    try:
        return tool(call.args, Path(cwd))
    except _ArgError as exc:
        return ToolResult(call.name, str(exc), True)
    except OSError as exc:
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
) -> AgentRunResult:
    def emit(kind: str, text: str) -> None:
        if on_event is not None:
            on_event(StreamEvent(kind=kind, text=text))

    cwd = Path(config.cwd)
    preamble = AGENT_PREAMBLE.replace("{cwd}", str(cwd.resolve()))
    message = f"{preamble}\n\nTask: {prompt}"
    executed: list[ToolCall] = []
    step = 0

    while True:
        step += 1
        emit("agent_step", f"Step {step}/{config.max_steps}")

        chunks: list[str] = []
        for ev in client.stream_message(
            message,
            session_name=session_name,
            model_id=config.model_id,
            web_search=config.web_search,
            effort=config.effort,
        ):
            if ev.kind == "text":
                chunks.append(ev.text)
            elif ev.kind == "error":
                raise AgentError(ev.text)
        text = "".join(chunks)

        calls = parse_tool_calls(text)
        if not calls:
            return AgentRunResult(steps=step, final_text=text, tool_calls=executed)
        if step >= config.max_steps:
            final = f"{text}\n\n[agent stopped: max steps ({step}) reached]"
            return AgentRunResult(steps=step, final_text=final, tool_calls=executed)

        narration = TOOL_CALL_RE.sub("", text).strip()
        if narration:
            emit("agent_narration", narration)

        results: list[ToolResult] = []
        for call in calls:
            args_json = json.dumps(call.args, ensure_ascii=False, sort_keys=True)[:200]
            emit("agent_tool", f"{call.name} {args_json}")
            results.append(
                execute_tool(call, cwd, auto_approve=config.auto_approve, approve=approve)
            )
            executed.append(call)
        message = format_tool_results(results)

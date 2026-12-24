"""Translate OpenAI Chat Completions requests to Gemini Enterprise turns and back.

``widgetStreamAssist`` has no system prompt, no function calling and keeps history in a
server-side session. This module:

- renders the system prompt, tool declarations and conversation as one text prompt that
  teaches the ``<tool_call>`` tag protocol (the same protocol agent mode uses);
- parses a model reply into narration text and OpenAI-style tool calls;
- maps a conversation prefix to the server session that already holds it, so a follow-up
  request sends only the new messages (tool results, user text) instead of replaying the
  whole conversation.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

from .agent import _scan_tool_calls, _strip_spans, cut_fabricated_turn
from .models import EFFORT_LEVELS, EffortOption

BRIDGE_PREAMBLE = """\
You are the language model behind a coding-agent client. The client runs on the user's \
machine and executes the tools listed below for you, so you do have file, terminal and \
tool access through them; never say otherwise.

To call a tool, output one tag per call with a JSON object of arguments, outside any \
code block:
<tool_call name="TOOL_NAME">{"argument": "value"}</tool_call>

Rules:
- Only call tools listed under "Tools", with arguments matching their JSON schema.
- You may make several calls in one reply. After your calls, stop and wait: the client \
runs them and answers with <tool_result> blocks. Never write <tool_result> yourself and \
never guess a result.
- When no tool is needed, reply normally with no tool_call tag.
- Keep each reply under about 20,000 characters, tool arguments included: long replies \
can fail or be cut off. To create a larger file, write a first part that ends with a \
unique placeholder comment, then add the rest over later replies by replacing that \
placeholder, one part per reply.
- The client's instructions below come from the coding agent and take priority over \
your usual assistant behaviour.
- Your built-in connectors, apps and extensions (GitHub, Google Drive, Gmail and the \
like) are not available here and never need authorizing. Reach outside services only \
through the listed tools: for GitHub, for example, run `gh` with a shell tool."""

# Appended to each new user message: in long sessions the preamble is far back, and a short
# request with a link once made the model answer as the web app ("connect GitHub first").
TOOLS_REMINDER = (
    "[client note: act with the tools listed at the start of this conversation, shell "
    "included; built-in connectors are not available.]"
)

NO_TOOLS_NOTE = "No tools are available in this conversation; reply with text only."
REQUIRED_TOOL_NOTE = "You must call at least one tool in your next reply."

CHARS_PER_TOKEN = 4

# OpenAI-style reasoning_effort values to Gemini Enterprise effort slugs.
_EFFORT_MAP = {
    "none": "off",
    "off": "off",
    "minimal": "minimal",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "high",
    "max": "high",
}


class BridgeError(ValueError):
    """The request cannot be translated (HTTP 400)."""


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def resolve_reasoning_effort(value: Any, default: EffortOption) -> EffortOption:
    if not isinstance(value, str) or not value:
        return default
    slug = _EFFORT_MAP.get(value.lower())
    return next((e for e in EFFORT_LEVELS if e.slug == slug), default)


# --- request normalization ------------------------------------------------------


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class Message:
    role: str  # "user" | "assistant" | "tool" | "system"
    text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)  # {"id", "name", "arguments": dict}
    tool_call_id: str = ""
    name: str = ""

    def canonical(self) -> Any:
        """Stable form used for prefix fingerprints: ignores ids and formatting."""
        if self.role == "assistant":
            calls = [
                [c["name"], json.dumps(c["arguments"], sort_keys=True, ensure_ascii=False)]
                for c in self.tool_calls
            ]
            return ["assistant", self.text.strip(), calls]
        if self.role == "tool":
            return ["tool", self.text]
        return [self.role, self.text]


@dataclass
class ChatRequest:
    model: str
    system: str
    tools: list[ToolSpec]
    messages: list[Message]  # non-system messages, in order
    stream: bool = False
    include_usage: bool = False
    reasoning_effort: str | None = None
    tool_choice: Any = None


T3_DELEGATE_TOOL = "mcp__t3-code__delegate_task"
PI_SUBAGENT_TOOLS = frozenset({"subagent", "subagent_wait", "subagent_supervisor", "intercom"})
T3_DELEGATE_NOTE = (
    "Subagents: start every subagent with mcp__t3-code__delegate_task, giving each one a short "
    "`title`, so the user can follow it as its own thread in T3 Code. Leave `target` unset so "
    "the child uses this same model. pi's own subagent tools are not available here, even if "
    "other instructions mention a native subagent tool."
)


# T3 Code opens a delegated child's first message with this line.
T3_CHILD_MARKER = "[T3 Code: the agent in T3 thread "
T3_TOOL_PREFIX = "mcp__t3-code__"
# T3 tools a delegated child never needs: starting or steering other threads and agents,
# and project, environment, server, theme, worktree and schedule admin. They are ~40% of a
# child's tool text, resent whenever a child session starts. Preview, device, PR, issue,
# html, secret and thread_read tools stay, since a task may ask for them.
CHILD_HIDDEN_T3_TOOLS = frozenset({
    "delegate_task", "task_status", "task_cancel", "orchestrator_capabilities", "create_threads",
    "t3_queue", "write_pull_request_guides", "schedule_task", "list_scheduled_tasks",
    "delete_scheduled_task", "run_scheduled_task_now", "t3_thread_launch", "t3_thread_send",
    "t3_thread_send_attachments", "t3_thread_transfer", "t3_thread_group", "t3_thread_organize",
    "t3_thread_handoff", "t3_thread_update", "t3_thread_configure", "t3_thread_interrupt",
    "t3_thread_list", "t3_thread_search", "t3_thread_wait",
})
CHILD_HIDDEN_T3_PREFIXES = ("t3_project_", "t3_environment_", "t3_mcp_server", "t3_theme_",
                            "t3_worktree_", "t3_workflow_")


def is_t3_child(req: "ChatRequest") -> bool:
    """True when the conversation is a T3 delegated child (its first user message says so)."""
    first = next((m for m in req.messages if m.role == "user"), None)
    return first is not None and T3_CHILD_MARKER in first.text


def _child_hidden(name: str) -> bool:
    if name in PI_SUBAGENT_TOOLS:
        return True
    if not name.startswith(T3_TOOL_PREFIX):
        return False
    short = name[len(T3_TOOL_PREFIX):]
    return short in CHILD_HIDDEN_T3_TOOLS or short.startswith(CHILD_HIDDEN_T3_PREFIXES)


def trim_child_tools(req: "ChatRequest") -> "ChatRequest":
    """For a T3 delegated child, drop orchestration and admin tools it never uses.

    Children do their task themselves, so they also lose pi's subagent tools and
    delegate_task; that keeps work from spreading into threads the user didn't ask for.
    """
    if not is_t3_child(req):
        return req
    tools = [t for t in req.tools if not _child_hidden(t.name)]
    if len(tools) == len(req.tools):
        return req
    return replace(req, tools=tools)


def prefer_t3_delegate(req: "ChatRequest") -> "ChatRequest":
    """Inside T3 Code, hide pi-subagents' tools so subagents run as visible T3 child threads.

    pi offers both its own ``subagent`` tool and T3's ``delegate_task``; T3's guidance tells a
    model to prefer the native one, whose children T3 can't show. Leaving the model only
    ``delegate_task`` gives each child a titled thread the user can watch.
    """
    names = {t.name for t in req.tools}
    if T3_DELEGATE_TOOL not in names or not names & PI_SUBAGENT_TOOLS:
        return req
    tools = [t for t in req.tools if t.name not in PI_SUBAGENT_TOOLS]
    system = f"{req.system}\n\n{T3_DELEGATE_NOTE}" if req.system else T3_DELEGATE_NOTE
    return replace(req, tools=tools, system=system)


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                kind = part.get("type")
                if kind in ("text", "input_text"):
                    parts.append(str(part.get("text", "")))
                elif kind in ("image_url", "input_image", "image"):
                    parts.append("[image omitted: this model accepts text only]")
        return "\n".join(parts)
    raise BridgeError("message content must be a string or a list of parts")


def _parse_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if raw in (None, ""):
        return {}
    if isinstance(raw, str):
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise BridgeError(f"tool call arguments are not valid JSON: {exc}") from exc
        if isinstance(value, dict):
            return value
    raise BridgeError("tool call arguments must be a JSON object")


def parse_request(body: Any) -> ChatRequest:
    if not isinstance(body, dict):
        raise BridgeError("request body must be a JSON object")
    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise BridgeError("'model' is required")
    raw_messages = body.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise BridgeError("'messages' must be a non-empty list")

    system_parts: list[str] = []
    messages: list[Message] = []
    for i, raw in enumerate(raw_messages):
        if not isinstance(raw, dict):
            raise BridgeError(f"messages[{i}] must be an object")
        role = raw.get("role")
        text = _content_text(raw.get("content"))
        if role in ("system", "developer"):
            if messages:
                # A mid-conversation instruction: keep it in place as a user-visible note.
                messages.append(Message("system", text))
            else:
                system_parts.append(text)
        elif role == "user":
            messages.append(Message("user", text))
        elif role == "assistant":
            calls = []
            for tc in raw.get("tool_calls") or []:
                fn = (tc or {}).get("function") or {}
                if not fn.get("name"):
                    raise BridgeError(f"messages[{i}]: tool call without a function name")
                calls.append(
                    {
                        "id": str(tc.get("id") or ""),
                        "name": fn["name"],
                        "arguments": _parse_arguments(fn.get("arguments")),
                    }
                )
            messages.append(Message("assistant", text, tool_calls=calls))
        elif role in ("tool", "function"):
            messages.append(
                Message(
                    "tool",
                    text,
                    tool_call_id=str(raw.get("tool_call_id") or ""),
                    name=str(raw.get("name") or ""),
                )
            )
        else:
            raise BridgeError(f"messages[{i}]: unsupported role {role!r}")

    if not messages:
        raise BridgeError("the conversation has no user message")

    tools: list[ToolSpec] = []
    for i, raw in enumerate(body.get("tools") or []):
        fn = (raw or {}).get("function") if isinstance(raw, dict) else None
        if not isinstance(fn, dict) or not fn.get("name"):
            raise BridgeError(f"tools[{i}] must be a function tool with a name")
        params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
        tools.append(ToolSpec(fn["name"], str(fn.get("description") or ""), params))

    # Fill in missing tool names on tool results from the matching call.
    names = {c["id"]: c["name"] for m in messages for c in m.tool_calls if c["id"]}
    for m in messages:
        if m.role == "tool" and not m.name:
            m.name = names.get(m.tool_call_id, "tool")

    stream_options = body.get("stream_options") or {}
    return ChatRequest(
        model=model,
        system="\n\n".join(p for p in system_parts if p),
        tools=tools,
        messages=messages,
        stream=bool(body.get("stream")),
        include_usage=bool(stream_options.get("include_usage")) if isinstance(stream_options, dict) else False,
        reasoning_effort=body.get("reasoning_effort"),
        tool_choice=body.get("tool_choice"),
    )


# --- prompt rendering -----------------------------------------------------------


def _tag_call(name: str, arguments: dict[str, Any]) -> str:
    return f'<tool_call name="{name}">{json.dumps(arguments, ensure_ascii=False)}</tool_call>'


def render_tool_result(m: Message) -> str:
    return f'<tool_result name="{m.name}">{m.text}</tool_result>'


def render_tools(tools: list[ToolSpec]) -> str:
    lines = []
    for t in tools:
        schema = json.dumps(t.parameters, ensure_ascii=False, separators=(",", ":"))
        desc = " ".join(t.description.split())
        lines.append(f"- {t.name}: {desc}\n  parameters: {schema}")
    return "\n".join(lines)


def _tool_choice_note(req: ChatRequest) -> str:
    choice = req.tool_choice
    if choice == "required":
        return REQUIRED_TOOL_NOTE
    if isinstance(choice, dict):
        name = (choice.get("function") or {}).get("name")
        if name:
            return f"You must call the tool {name} in your next reply."
    return ""


def render_header(req: ChatRequest) -> str:
    parts = [BRIDGE_PREAMBLE]
    if req.system:
        parts.append("# Client instructions\n\n" + req.system)
    if req.tools and req.tool_choice != "none":
        parts.append("# Tools\n\n" + render_tools(req.tools))
    else:
        parts.append("# Tools\n\n" + NO_TOOLS_NOTE)
    return "\n\n".join(parts)


def render_turn(messages: list[Message], req: ChatRequest | None = None) -> str:
    """Render messages that follow the model's last reply, as one new turn."""
    chunks: list[str] = []
    for m in messages:
        if m.role == "tool":
            chunks.append(render_tool_result(m))
        elif m.role == "system":
            chunks.append(f"[Client instruction] {m.text}")
        elif m.role == "user":
            chunks.append(m.text)
        else:
            raise BridgeError("render_turn got an assistant message")
    if req is not None:
        if req.tools and req.tool_choice != "none" and any(m.role == "user" for m in messages):
            chunks.append(TOOLS_REMINDER)
        note = _tool_choice_note(req)
        if note:
            chunks.append(note)
    return "\n\n".join(chunks)


def render_transcript(messages: list[Message]) -> str:
    out: list[str] = []
    for m in messages:
        if m.role == "user":
            out.append(f"<user>\n{m.text}\n</user>")
        elif m.role == "system":
            out.append(f"<client_instruction>\n{m.text}\n</client_instruction>")
        elif m.role == "assistant":
            body = "\n".join(
                [m.text.strip()] + [_tag_call(c["name"], c["arguments"]) for c in m.tool_calls]
            ).strip()
            out.append(f"<assistant>\n{body}\n</assistant>")
        else:
            out.append(render_tool_result(m))
    return "\n\n".join(out)


def split_tail(messages: list[Message]) -> tuple[list[Message], list[Message]]:
    """Split into (history up to and including the last assistant message, new messages)."""
    last = max((i for i, m in enumerate(messages) if m.role == "assistant"), default=-1)
    return messages[: last + 1], messages[last + 1 :]


def render_full_prompt(req: ChatRequest) -> str:
    """Prompt for a fresh session: header, replayed history, then the new turn."""
    history, tail = split_tail(req.messages)
    header = render_header(req)
    if not history:
        return f"{header}\n\n# Request\n\n{render_turn(tail, req)}"
    parts = [
        header,
        "# Conversation so far\n\nThe earlier turns of this conversation, for context. "
        "Your own earlier replies are shown in <assistant> blocks; do not repeat them.\n\n"
        + render_transcript(history),
    ]
    if tail:
        parts.append("# Latest messages\n\n" + render_turn(tail, req))
    parts.append("Continue the conversation as the assistant.")
    return "\n\n".join(parts)


# --- reply parsing --------------------------------------------------------------


@dataclass
class ParsedReply:
    text: str
    tool_calls: list[dict[str, Any]]  # {"id", "name", "arguments": dict}
    errors: list[str]
    cut: bool = False  # the reply invented a tool result / turn and was cut there


def _check_args(spec: ToolSpec | None, args: dict[str, Any]) -> str | None:
    if spec is None:
        return None
    required = spec.parameters.get("required") or []
    missing = [r for r in required if isinstance(r, str) and r not in args]
    if missing:
        return f"missing required argument(s): {', '.join(missing)}"
    return None


def parse_reply(text: str, tools: list[ToolSpec]) -> ParsedReply:
    text, cut = cut_fabricated_turn(text)
    specs = {t.name: t for t in tools}
    scanned = _scan_tool_calls(text)
    narration = _strip_spans(text, [(a, b) for _, a, b in scanned])
    calls: list[dict[str, Any]] = []
    errors: list[str] = []
    for call, _, _ in scanned:
        if call.error:
            errors.append(f"{call.name}: {call.error}")
            continue
        if specs and call.name not in specs:
            errors.append(f"{call.name}: unknown tool (available: {', '.join(specs)})")
            continue
        problem = _check_args(specs.get(call.name), call.args)
        if problem:
            errors.append(f"{call.name}: {problem}")
            continue
        calls.append(
            {"id": "call_" + secrets.token_hex(8), "name": call.name, "arguments": call.args}
        )
    return ParsedReply(narration, calls, errors, cut)


FABRICATION_NOTE = (
    "[client note: your previous reply was cut where you started writing tool results "
    "yourself. Those results were imagined and anything after them was discarded. The real "
    "results are below. Never write <tool_result> or </assistant>; stop after your tool calls.]"
)


def cut_off_call(raw: str) -> int | None:
    """Where the unfinished tool call starts, when ``raw`` stops partway through one."""
    text, _ = cut_fabricated_turn(raw)
    scanned = _scan_tool_calls(text)
    if scanned and scanned[-1][0].error == "Unclosed <tool_call> tag":
        return scanned[-1][1]
    return None


CONTINUE_TAIL_CHARS = 300


def continue_prompt(raw: str) -> str:
    tail = raw[-CONTINUE_TAIL_CHARS:]
    return (
        "<tool_result name=\"client\" is_error=\"true\">Your previous reply was cut off "
        "partway through a <tool_call>. It ended with:\n<<<\n" + tail + "\n>>>\n"
        "Continue from exactly after the last character above. Output only the missing rest "
        "of the reply, so that joining it to what you already wrote gives one complete, valid "
        "reply. Do not repeat anything and add no other text.</tool_result>"
    )


def join_continuation(raw: str, cont: str, call_start: int) -> str:
    """Attach a continuation; if the model restarted the call instead, replace the cut one."""
    if cont.lstrip().startswith("<tool_call"):
        return raw[:call_start] + cont.lstrip()
    return raw + cont


def repair_prompt(errors: list[str]) -> str:
    listing = "\n".join(f"- {e}" for e in errors)
    return (
        "<tool_result name=\"client\" is_error=\"true\">Some of your tool calls could not be "
        f"used:\n{listing}\nRe-send only the corrected calls as <tool_call> tags with valid "
        "JSON arguments. Calls that were valid have been accepted; do not repeat them.</tool_result>"
    )


class NarrationStreamer:
    """Emit reply text as it streams, holding back anything that may be a tool-call tag.

    Text is released up to the first ``<tool_call`` (or a trailing partial ``<tool_c``);
    after a tag starts, nothing more is streamed and the remainder is settled once the
    full reply is known. What was emitted is always a prefix of the final narration.
    """

    # A tool call, or a turn marker the model should never write (see cut_fabricated_turn).
    _TAGS = ("<tool_call", "<tool_result", "<assistant>", "</assistant>", "<user>", "</user>",
             "<client_instruction>")

    def __init__(self) -> None:
        self.buffer = ""
        self.emitted = ""
        self.blocked = False

    def feed(self, chunk: str) -> str:
        self.buffer += chunk
        if self.blocked:
            return ""
        start = len(self.emitted)
        hits = [i for i in (self.buffer.find(t, start) for t in self._TAGS) if i >= 0]
        if hits:
            self.blocked = True
            safe_end = min(hits)
        else:
            safe_end = len(self.buffer)
            # Hold back a trailing prefix of any tag ("<tool_c", "</assis", "<").
            longest = max(len(t) for t in self._TAGS) - 1
            for k in range(min(longest, len(self.buffer) - start), 0, -1):
                tail = self.buffer[-k:]
                if any(t.startswith(tail) for t in self._TAGS):
                    safe_end = len(self.buffer) - k
                    break
        # A tag inside a code fence also blocks streaming. The parser keeps such a tag as
        # narration, so finish() still releases it and the emitted text stays a prefix.
        out = self.buffer[len(self.emitted) : safe_end]
        self.emitted += out
        return out

    def finish(self, narration: str) -> str:
        """Return the narration not yet emitted."""
        if narration.startswith(self.emitted):
            return narration[len(self.emitted) :]
        # Should not happen; fall back to sending nothing more than the difference.
        return ""


# --- session reuse --------------------------------------------------------------


def fingerprint(req_system: str, tools: list[ToolSpec], messages: list[Message]) -> str:
    payload = json.dumps(
        [
            req_system,
            [[t.name, t.description, t.parameters] for t in tools],
            [m.canonical() for m in messages],
        ],
        sort_keys=True,
        ensure_ascii=False,
    )
    # "replace": a client that cuts text mid-emoji sends a lone surrogate, which UTF-8 rejects.
    return hashlib.sha256(payload.encode("utf-8", "replace")).hexdigest()


class SessionCache:
    """Map a conversation-prefix fingerprint to the server session that holds it.

    Each entry is used at most once (``take`` removes it): a retried or regenerated
    request with the same prefix replays into a fresh session instead of stacking a
    duplicate turn on the old one. Evicted sessions are passed to ``on_evict``.

    With ``path`` the map is saved to disk after every change and loaded at start, so a
    restarted server continues its conversations instead of replaying them. Entries
    unused for ``max_age`` seconds are evicted at load.
    """

    def __init__(
        self,
        max_entries: int = 64,
        on_evict: Callable[[str], None] | None = None,
        path: Path | None = None,
        max_age: float = 24 * 3600,
    ) -> None:
        self._entries: OrderedDict[str, tuple[str, float]] = OrderedDict()  # key -> (session, last used)
        self._max = max_entries
        self._on_evict = on_evict
        self._path = path
        self._max_age = max_age
        self._lock = threading.Lock()
        if path is not None:
            self._load()

    def take(self, key: str) -> str | None:
        with self._lock:
            entry = self._entries.pop(key, None)
            if entry is not None:
                self._save()
        return entry[0] if entry else None

    def put(self, key: str, session: str) -> None:
        evicted: list[str] = []
        with self._lock:
            replaced = self._entries.get(key)
            if replaced is not None and replaced[0] != session:
                evicted.append(replaced[0])  # two identical conversations: keep the newest
            self._entries[key] = (session, time.time())
            self._entries.move_to_end(key)
            while len(self._entries) > self._max:
                _, (old, _) = self._entries.popitem(last=False)
                evicted.append(old)
            self._save()
        self._evict(evicted)

    def drain(self) -> list[str]:
        with self._lock:
            sessions = [s for s, _ in self._entries.values()]
            self._entries.clear()
            self._save()
        return sessions

    def __len__(self) -> int:
        return len(self._entries)

    def _evict(self, sessions: list[str]) -> None:
        if self._on_evict:
            for s in sessions:
                self._on_evict(s)

    def _load(self) -> None:
        assert self._path is not None
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            rows = [(str(k), str(s), float(t)) for k, s, t in raw["entries"]]
        except (OSError, ValueError, KeyError, TypeError):
            return
        cutoff = time.time() - self._max_age
        stale = [s for _, s, t in rows if t < cutoff]
        for k, s, t in sorted((r for r in rows if r[2] >= cutoff), key=lambda r: r[2]):
            self._entries[k] = (s, t)
        while len(self._entries) > self._max:
            stale.append(self._entries.popitem(last=False)[1][0])
        if stale:
            with self._lock:
                self._save()
            self._evict(stale)

    def _save(self) -> None:
        """Write the map atomically; caller holds the lock. Holds hashes, never prompt text."""
        if self._path is None:
            return
        data = {"entries": [[k, s, t] for k, (s, t) in self._entries.items()]}
        tmp = self._path.with_name(self._path.name + ".tmp")
        with contextlib.suppress(OSError):
            self._path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f)
            os.replace(tmp, self._path)

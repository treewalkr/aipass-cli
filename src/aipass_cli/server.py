"""``ge-serve``: an OpenAI-compatible local server backed by Gemini Enterprise.

Endpoints: ``GET /health``, ``GET /v1/models``, ``POST /v1/chat/completions`` (streaming
and non-streaming, with tool calling emulated through the ``<tool_call>`` tag protocol).
Built for the pi coding agent's ``openai-completions`` provider, but any OpenAI Chat
Completions client works.

Error contract (what pi's retry logic keys on):
- daily quota used up → HTTP 429, message contains "quota exceeded" (pi does not retry);
- transient upstream failure after our own retries → HTTP 503 "service temporarily
  unavailable" (pi retries);
- failures after streaming started → an SSE ``error`` event with the same messages.
"""

from __future__ import annotations

import argparse
import contextlib
import hmac
import json
import os
import re
import secrets
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from . import agent as agent_mod
from .agent import _RetryableError, _is_retryable, fabrication_started
from .auth import (
    AUTH_CACHE_FILE,
    DEFAULT_CACHE_DIR,
    AuthError,
    AuthManager,
    LockedAuth,
    login_warning,
)
from .bridge import (
    BridgeError,
    ChatRequest,
    Message,
    NarrationStreamer,
    SessionCache,
    estimate_tokens,
    prefer_t3_delegate,
    trim_child_tools,
    continue_prompt,
    cut_off_call,
    join_continuation,
    fingerprint,
    parse_reply,
    parse_request,
    render_full_prompt,
    FABRICATION_NOTE,
    render_turn,
    repair_prompt,
    resolve_reasoning_effort,
    split_tail,
)
from .client import DEFAULT_STALL_TIMEOUT, ApiError, GeminiEnterpriseClient
from .models import EFFORT_LEVELS, EffortOption, ModelOption, resolve_effort, resolve_model
from .transcript import TRANSCRIPT_DIR, Transcript
from .settings import SETTINGS_FILE, load_settings
from .usage import UsageStore, configured_fallback, fallback_chain, is_quota_exhausted, model_key

DEFAULT_PORT = 8787
# Log a reply whose longest silence between chunks reached this, to tune --stall-timeout.
SLOW_GAP_S = 30.0
CATALOG_FILE = DEFAULT_CACHE_DIR / "models-catalog.json"
SESSION_FILE = DEFAULT_CACHE_DIR / "sessions.json"
MAX_BODY_BYTES = 32 * 1024 * 1024
LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]", "::1"}


# --- errors ---------------------------------------------------------------------


class UpstreamError(Exception):
    def __init__(self, status: int, type_: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.type = type_
        self.message = message

    def body(self) -> dict[str, Any]:
        return {"error": {"message": self.message, "type": self.type, "code": self.status}}


class ClientGone(Exception):
    """The HTTP client disconnected (pi aborted the request)."""


_UPSTREAM_MESSAGE_RE = re.compile(r'"message"\s*:\s*"((?:[^"\\]|\\.)*)"')


def upstream_message(exc: Exception) -> str:
    """The human-readable message inside a Google API error body, else the exception text."""
    text = str(exc)
    m = _UPSTREAM_MESSAGE_RE.search(text)
    if m:
        with contextlib.suppress(ValueError):
            return json.loads(f'"{m.group(1)}"')
    return " ".join(text.split())[:500]


def map_error(exc: Exception) -> UpstreamError:
    if isinstance(exc, UpstreamError):
        return exc
    if is_quota_exhausted(exc):
        return UpstreamError(
            429, "insufficient_quota", f"Gemini Enterprise quota exceeded: {upstream_message(exc)}"
        )
    if isinstance(exc, AuthError):
        return UpstreamError(
            401, "authentication_error",
            f"Gemini Enterprise authentication failed: {exc}",
        )
    if isinstance(exc, ApiError) and exc.status_code == 401:
        return UpstreamError(401, "authentication_error", f"Gemini Enterprise authentication failed: {exc}")
    if _is_retryable(exc):
        return UpstreamError(
            503, "server_error", f"Gemini Enterprise service temporarily unavailable: {upstream_message(exc)}"
        )
    if isinstance(exc, ApiError):
        status = exc.status_code if isinstance(exc.status_code, int) and 400 <= exc.status_code < 500 else 502
        return UpstreamError(status, "upstream_error", f"Gemini Enterprise request failed: {upstream_message(exc)}")
    return UpstreamError(500, "server_error", f"aipass bridge internal error: {type(exc).__name__}: {exc}")


# --- core -----------------------------------------------------------------------


@dataclass
class Completion:
    text: str
    reasoning: str
    tool_calls: list[dict[str, Any]]
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    session_reused: bool
    dropped_calls: list[str] = field(default_factory=list)
    model: str = ""  # the model that answered (differs from the request after a fallback)


Emit = Callable[[str, str], None]  # (kind: "text" | "reasoning", text)


@dataclass
class BridgeConfig:
    default_effort: EffortOption = field(default_factory=lambda: EFFORT_LEVELS[0])
    web_search: bool = False
    retry_delays: tuple[float, ...] = (2.0, 5.0, 15.0)
    repair_attempts: int = 1
    # Times to ask the model to continue a reply cut off inside a tool call.
    continue_attempts: int = 3
    keep_sessions: bool = False
    max_cached_sessions: int = 64
    # Save the session map here so a restarted server continues conversations (None: memory only).
    session_file: Path | None = None
    # A saved session unused this long is deleted at the next start.
    session_max_age: float = 24 * 3600
    # Model ids tried in order when the requested model's daily quota runs out.
    fallback: tuple[str, ...] = ()
    # In T3 Code, hide pi's subagent tools so subagents become visible T3 child threads.
    t3_delegate: bool = True
    # T3 delegated children get no orchestration/admin tools (see bridge.trim_child_tools).
    trim_child_tools: bool = True


class Bridge:
    """Runs chat completions against Gemini Enterprise; transport independent."""

    def __init__(
        self,
        client: Any,
        models: list[ModelOption],
        config: BridgeConfig | None = None,
        transcript: Transcript | None = None,
    ) -> None:
        self.client = client
        self.models = models
        self.config = config or BridgeConfig()
        self.transcript = transcript
        self._deleter = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ge-delete")
        self.sessions = SessionCache(
            self.config.max_cached_sessions, on_evict=self._discard,
            path=self.config.session_file, max_age=self.config.session_max_age,
        )
        self._log_lock = threading.Lock()
        # Sessions whose last reply was cut at an invented tool result: the next turn says so.
        self._cut_sessions: set[str] = set()

    # housekeeping

    def log(self, type_: str, **fields: Any) -> None:
        if self.transcript is not None:
            with self._log_lock:
                self.transcript.record(type_, **fields)

    def _discard(self, session: str) -> None:
        if self.config.keep_sessions:
            return

        def delete() -> None:
            with contextlib.suppress(Exception):
                self.client.delete_session(session)

        self._deleter.submit(delete)

    def close(self) -> None:
        # Saved sessions outlive the process; only a memory-only map is cleaned up here.
        if self.config.session_file is None:
            for s in self.sessions.drain():
                self._discard(s)
        self._deleter.shutdown(wait=True)

    def resolve_model(self, name: str) -> ModelOption:
        model = resolve_model(name, self.models)
        if model is None:
            raise UpstreamError(
                404, "invalid_request_error",
                f"model {name!r} not found; available: {', '.join(m.slug for m in self.models)}",
            )
        return model

    # one upstream reply, with retries before anything is emitted

    def _stream_reply(
        self, prompt: str, session: str, chain: list[str], effort: EffortOption,
        emit: Emit, streamer: NarrationStreamer, request_id: str,
    ) -> tuple[str, str]:
        """``chain[0]`` is the model to use; a quota error moves on to the next one."""
        delays = list(self.config.retry_delays)
        attempt = 0
        while True:
            attempt += 1
            raw: list[str] = []
            thoughts: list[str] = []
            streamer.buffer = streamer.emitted  # drop text from a failed attempt
            streamer.blocked = False
            emitted_before = len(streamer.emitted)
            emitted_any = False
            last = time.monotonic()
            max_gap = 0.0
            try:
                stream = self.client.stream_message(
                    prompt, session_name=session, model_id=chain[0],
                    web_search=self.config.web_search, effort=effort,
                )
                with contextlib.closing(stream) if hasattr(stream, "close") else contextlib.nullcontext():
                    for ev in stream:
                        now = time.monotonic()
                        max_gap, last = max(max_gap, now - last), now
                        if ev.kind == "thought" and ev.text:
                            thoughts.append(ev.text)
                            emit("reasoning", ev.text)
                            emitted_any = True
                        elif ev.kind == "text" and ev.text:
                            raw.append(ev.text)
                            out = streamer.feed(ev.text)
                            if out:
                                emit("text", out)
                                emitted_any = True
                            if fabrication_started(raw):
                                self.log("fabrication_stopped", request_id=request_id,
                                         raw_chars=sum(map(len, raw)))
                                break
                        elif ev.kind == "error":
                            raise _RetryableError(ev.text)
                if not raw and not thoughts:
                    raise _RetryableError("empty reply from Gemini Enterprise")
                if not raw:
                    raise _RetryableError("reply contained only thinking, no answer")
                if max_gap >= SLOW_GAP_S:
                    self.log("stream_gap", request_id=request_id, max_gap_s=round(max_gap, 1))
                return "".join(raw), "".join(thoughts)
            except ClientGone:
                raise
            except Exception as exc:
                nothing_sent = not emitted_any and len(streamer.emitted) == emitted_before
                if is_quota_exhausted(exc) and len(chain) > 1 and nothing_sent:
                    self.log("model_fallback", request_id=request_id, from_model=model_key(chain[0]),
                             to_model=model_key(chain[1]), error=str(exc))
                    print(f"[ge-serve] {model_key(chain[0])} out of quota; falling back to "
                          f"{model_key(chain[1])}", file=sys.stderr, flush=True)
                    chain.pop(0)
                    continue
                # Thinking already streamed is fine to repeat; answer text is not.
                retry_ok = _is_retryable(exc) and len(streamer.emitted) == emitted_before
                if not retry_ok or not delays:
                    raise map_error(exc) from exc
                delay = delays.pop(0)
                self.log("upstream_retry", request_id=request_id, attempt=attempt,
                         error=str(exc), delay_s=delay)
                agent_mod._sleep(delay)

    def _continue_cut_off(
        self, raw: str, session: str, chain: list[str], effort: EffortOption,
        emit: Emit, request_id: str,
    ) -> tuple[str, str]:
        """Ask the model to finish a reply that stopped inside a tool call, instead of redoing it."""
        reasoning = ""

        def quiet(kind: str, text: str) -> None:
            if kind == "reasoning":  # continuation text is inside a tool call: never narration
                emit(kind, text)

        for attempt in range(1, self.config.continue_attempts + 1):
            start = cut_off_call(raw)
            if start is None:
                break
            self.log("continue_cut_off", request_id=request_id, attempt=attempt,
                     raw_chars=len(raw), tail=raw[-200:])
            cont, thoughts = self._stream_reply(continue_prompt(raw), session, chain, effort,
                                                quiet, NarrationStreamer(), request_id)
            raw = join_continuation(raw, cont, start)
            reasoning += thoughts
        return raw, reasoning

    def complete(self, req: ChatRequest, emit: Emit, request_id: str = "") -> Completion:
        started = time.monotonic()
        if self.config.trim_child_tools:
            req = trim_child_tools(req)  # first: a child loses delegate_task, so gets no note
        if self.config.t3_delegate:
            req = prefer_t3_delegate(req)
        model = self.resolve_model(req.model)
        effort = resolve_reasoning_effort(req.reasoning_effort, self.config.default_effort)
        history, tail = split_tail(req.messages)

        session = None
        reused = False
        if history and tail:
            session = self.sessions.take(fingerprint(req.system, req.tools, history))
        if session is not None:
            reused = True
            prompt = render_turn(tail, req)
            with self._log_lock:
                was_cut = session in self._cut_sessions
                self._cut_sessions.discard(session)
            if was_cut:
                prompt = f"{FABRICATION_NOTE}\n\n{prompt}"
        else:
            try:
                session = self.client.create_session()
            except Exception as exc:
                raise map_error(exc) from exc
            prompt = render_full_prompt(req)

        chain = fallback_chain(model.model_id, self.config.fallback, getattr(self.client, "usage", None))
        if chain[0] != model.model_id:
            self.log("model_fallback", request_id=request_id, from_model=model.slug,
                     to_model=model_key(chain[0]), error="quota used up earlier")

        self.log("request", request_id=request_id, model=model.slug, upstream_model=model_key(chain[0]), effort=effort.slug,
                 messages=len(req.messages), tools=len(req.tools), session=session,
                 session_reused=reused, prompt=prompt)

        ok = False
        try:
            streamer = NarrationStreamer()
            try:
                raw, reasoning = self._stream_reply(prompt, session, chain, effort, emit, streamer, request_id)
            except UpstreamError as exc:
                # A saved session can vanish (deleted in the web app, expired upstream):
                # replay the whole conversation into a new one instead of failing.
                if not (reused and exc.status == 404 and not streamer.emitted):
                    raise
                self.log("session_lost", request_id=request_id, session=session, error=exc.message)
                self._discard(session)
                try:
                    session = self.client.create_session()
                except Exception as exc2:
                    raise map_error(exc2) from exc2
                reused = False
                prompt = render_full_prompt(req)
                streamer = NarrationStreamer()
                raw, reasoning = self._stream_reply(prompt, session, chain, effort, emit, streamer, request_id)
            raw, more_reasoning = self._continue_cut_off(raw, session, chain, effort, emit, request_id)
            reasoning += more_reasoning
            parsed = parse_reply(raw, req.tools)
            cut = parsed.cut
            narration, calls, errors = parsed.text, list(parsed.tool_calls), list(parsed.errors)
            rest = streamer.finish(narration)
            if rest:
                emit("text", rest)
            text = narration
            completion_chars = len(raw) + len(reasoning)

            attempts = 0
            while errors and attempts < self.config.repair_attempts:
                attempts += 1
                self.log("repair", request_id=request_id, errors=errors, raw_chars=len(raw))
                fix_streamer = NarrationStreamer()
                fix_raw, fix_reasoning = self._stream_reply(
                    repair_prompt(errors), session, chain, effort, emit, fix_streamer, request_id
                )
                fixed = parse_reply(fix_raw, req.tools)
                cut = cut or fixed.cut
                rest = fix_streamer.finish(fixed.text)
                if rest:
                    emit("text", rest)
                text += fixed.text
                reasoning += fix_reasoning
                calls += fixed.tool_calls
                errors = fixed.errors
                completion_chars += len(fix_raw) + len(fix_reasoning)

            if errors:
                note = "\n\n[aipass bridge: dropped invalid tool call(s): " + "; ".join(errors) + "]"
                emit("text", note)
                text += note

            prompt_tokens = estimate_tokens(render_full_prompt(req))
            result = Completion(
                text=text,
                reasoning=reasoning,
                tool_calls=calls,
                finish_reason="tool_calls" if calls else "stop",
                prompt_tokens=prompt_tokens,
                completion_tokens=max(1, completion_chars // 4),
                session_reused=reused,
                dropped_calls=errors,
                model=model_key(chain[0]),
            )
            # Remember where this conversation now lives, keyed by its new prefix.
            reply = Message("assistant", text, tool_calls=calls)
            self.sessions.put(fingerprint(req.system, req.tools, req.messages + [reply]), session)
            if cut:
                self.log("fabricated_turn_cut", request_id=request_id)
                with self._log_lock:
                    self._cut_sessions.add(session)
            ok = True
            self.log("reply", request_id=request_id, model=model_key(chain[0]), raw=raw, text=text,
                     tool_calls=[{"name": c["name"], "arguments": c["arguments"]} for c in calls],
                     dropped=errors, repairs=attempts,
                     elapsed_s=round(time.monotonic() - started, 3))
            return result
        except Exception as exc:
            self.log("error", request_id=request_id, error=f"{type(exc).__name__}: {exc}",
                     elapsed_s=round(time.monotonic() - started, 3))
            raise
        finally:
            if not ok:
                # The session may hold a half-finished turn; never continue it.
                self._discard(session)


# --- HTTP -----------------------------------------------------------------------


def _chunk(cid: str, created: int, model: str, delta: dict[str, Any], finish: str | None = None) -> dict:
    return {
        "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def _tool_calls_payload(calls: list[dict[str, Any]], with_index: bool) -> list[dict[str, Any]]:
    out = []
    for i, c in enumerate(calls):
        item = {
            "id": c["id"], "type": "function",
            "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)},
        }
        if with_index:
            item["index"] = i
        out.append(item)
    return out


def _usage(c: Completion) -> dict[str, int]:
    return {
        "prompt_tokens": c.prompt_tokens,
        "completion_tokens": c.completion_tokens,
        "total_tokens": c.prompt_tokens + c.completion_tokens,
    }


class ServerState:
    def __init__(self, bridge: Bridge, *, api_key: str | None, allow_any_host: bool,
                 context_window: int, max_tokens: int) -> None:
        self.bridge = bridge
        self.api_key = api_key
        self.allow_any_host = allow_any_host
        self.context_window = context_window
        self.max_tokens = max_tokens
        self.in_flight = 0
        self.last_activity = time.monotonic()
        self.lock = threading.Lock()

    def touch(self, delta: int) -> None:
        with self.lock:
            self.in_flight += delta
            self.last_activity = time.monotonic()

    def models_payload(self) -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": m.slug, "object": "model", "created": 0, "owned_by": "gemini-enterprise",
                    "name": f"{m.display_name} (Gemini Enterprise)",
                    "context_window": self.context_window, "max_tokens": self.max_tokens,
                }
                for m in self.bridge.models
            ],
        }


def _host_only(header: str) -> str:
    """Strip the port from a Host header value ("[::1]:8787" -> "[::1]")."""
    header = header.strip().lower()
    if header.startswith("["):
        return header.split("]", 1)[0] + "]"
    return header.rsplit(":", 1)[0] if header.count(":") == 1 else header


class Handler(BaseHTTPRequestHandler):
    server_version = "aipass-bridge/0.1"
    state: ServerState  # set on the subclass by make_server

    def log_message(self, fmt: str, *args: Any) -> None:  # quiet by default
        if os.environ.get("AIPASS_SERVE_VERBOSE"):
            super().log_message(fmt, *args)

    # helpers

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8", "replace")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _error(self, err: UpstreamError) -> None:
        self._json(err.status, err.body())

    def _guard(self) -> UpstreamError | None:
        host = _host_only(self.headers.get("Host") or "")
        if not self.state.allow_any_host and host not in LOCAL_HOSTS:
            return UpstreamError(403, "permission_error", f"host {host!r} not allowed")
        if self.state.api_key:
            auth = self.headers.get("Authorization") or ""
            token = auth[7:] if auth.lower().startswith("bearer ") else ""
            if not hmac.compare_digest(token.encode(), self.state.api_key.encode()):
                return UpstreamError(401, "authentication_error", "invalid API key for aipass bridge")
        return None

    # routes

    def do_GET(self) -> None:  # noqa: N802
        err = self._guard()
        if err:
            return self._error(err)
        path = self.path.split("?", 1)[0].rstrip("/")
        if path == "/health":
            st = self.state
            left = getattr(getattr(st.bridge.client, "auth", None), "login_seconds_left", lambda: None)()
            return self._json(200, {
                "status": "ok", "models": len(st.bridge.models), "cached_sessions": len(st.bridge.sessions),
                "in_flight": st.in_flight, "pid": os.getpid(), "login_warning": login_warning(left),
            })
        if path in ("/v1/models", "/models"):
            return self._json(200, self.state.models_payload())
        if path in ("/v1/usage", "/usage"):
            usage = getattr(self.state.bridge.client, "usage", None)
            payload = usage.snapshot() if usage is not None else {"today": [], "history": []}
            payload["fallback"] = [model_key(m) for m in self.state.bridge.config.fallback]
            return self._json(200, payload)
        self._error(UpstreamError(404, "not_found", f"no route for GET {path}"))

    def do_POST(self) -> None:  # noqa: N802
        err = self._guard()
        if err:
            return self._error(err)
        path = self.path.split("?", 1)[0].rstrip("/")
        if path not in ("/v1/chat/completions", "/chat/completions"):
            return self._error(UpstreamError(404, "not_found", f"no route for POST {path}"))
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            return self._error(UpstreamError(415, "invalid_request_error", "Content-Type must be application/json"))
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length <= 0 or length > MAX_BODY_BYTES:
            return self._error(UpstreamError(400, "invalid_request_error", "missing or oversized request body"))
        try:
            body = json.loads(self.rfile.read(length))
            req = parse_request(body)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            return self._error(UpstreamError(400, "invalid_request_error", f"invalid JSON: {exc}"))
        except BridgeError as exc:
            return self._error(UpstreamError(400, "invalid_request_error", str(exc)))
        except (AttributeError, TypeError, RecursionError) as exc:
            return self._error(UpstreamError(400, "invalid_request_error", f"malformed request: {exc}"))

        self.state.touch(+1)
        try:
            if req.stream:
                self._stream(req)
            else:
                self._complete(req)
        finally:
            self.state.touch(-1)

    def _complete(self, req: ChatRequest) -> None:
        rid = "chatcmpl-" + secrets.token_hex(12)
        try:
            c = self.state.bridge.complete(req, lambda kind, text: None, request_id=rid)
        except Exception as exc:
            return self._error(map_error(exc))
        message: dict[str, Any] = {"role": "assistant", "content": c.text or None}
        if c.reasoning:
            message["reasoning_content"] = c.reasoning
        if c.tool_calls:
            message["tool_calls"] = _tool_calls_payload(c.tool_calls, with_index=False)
        self._json(200, {
            "id": rid, "object": "chat.completion", "created": int(time.time()), "model": req.model,
            "choices": [{"index": 0, "message": message, "finish_reason": c.finish_reason}],
            "usage": _usage(c),
        })

    def _stream(self, req: ChatRequest) -> None:
        rid = "chatcmpl-" + secrets.token_hex(12)
        created = int(time.time())
        started = False

        def send(obj: Any) -> None:
            nonlocal started
            try:
                if not started:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    started = True
                    first = _chunk(rid, created, req.model, {"role": "assistant", "content": ""})
                    self.wfile.write(f"data: {json.dumps(first)}\n\n".encode())
                payload = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
                self.wfile.write(f"data: {payload}\n\n".encode("utf-8", "replace"))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                raise ClientGone() from exc

        def emit(kind: str, text: str) -> None:
            field_name = "reasoning_content" if kind == "reasoning" else "content"
            send(_chunk(rid, created, req.model, {field_name: text}))

        try:
            c = self.state.bridge.complete(req, emit, request_id=rid)
        except ClientGone:
            self.state.bridge.log("client_gone", request_id=rid)
            self.close_connection = True
            return
        except Exception as exc:
            err = map_error(exc)
            if not started:
                return self._error(err)
            with contextlib.suppress(ClientGone):
                send(err.body())
                send("[DONE]")
            self.close_connection = True
            return

        with contextlib.suppress(ClientGone):
            if c.tool_calls:
                send(_chunk(rid, created, req.model,
                            {"tool_calls": _tool_calls_payload(c.tool_calls, with_index=True)}))
            send(_chunk(rid, created, req.model, {}, c.finish_reason))
            if req.include_usage:
                send({"id": rid, "object": "chat.completion.chunk", "created": created,
                      "model": req.model, "choices": [], "usage": _usage(c)})
            send("[DONE]")
        self.close_connection = True


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    # The default listen backlog is 5: a 6th simultaneous connect (a T3 thread plus five
    # delegated children) was reset by the OS. Allow plenty of parallel clients.
    request_queue_size = 128


def make_server(state: ServerState, host: str, port: int) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"state": state})
    return _Server((host, port), handler)


# Every Gemini Enterprise model accepted ~930k tokens (3.7M chars) and refused ~1.4M
# when probed on 2026-12-14; 800k leaves room for denser code text and the reply.
DEFAULT_CONTEXT_WINDOW = 800_000


def write_catalog(models: list[ModelOption], context_window: int, max_tokens: int, path: Path = CATALOG_FILE) -> None:
    """Cache the model list so the pi extension can register models while the server is down."""
    with contextlib.suppress(OSError):
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        payload = {
            "updated": int(time.time()),
            "models": [
                {"id": m.slug, "name": f"{m.display_name} (Gemini Enterprise)",
                 "context_window": context_window, "max_tokens": max_tokens}
                for m in models
            ],
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(path)


# --- CLI ------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ge-serve", description="OpenAI-compatible local server for Gemini Enterprise.")
    p.add_argument("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1).")
    p.add_argument("--port", type=int, default=int(os.environ.get("AIPASS_PORT", DEFAULT_PORT)))
    p.add_argument("--api-key", default=os.environ.get("AIPASS_SERVE_KEY"),
                   help="Require this bearer token (default: $AIPASS_SERVE_KEY; required off-localhost).")
    p.add_argument("-e", "--effort", default="auto", help="Default thinking effort when a request sets none.")
    p.add_argument("--web", action="store_true", help="Enable web grounding (off by default).")
    p.add_argument("--keep-sessions", action="store_true", help="Do not delete server-side sessions.")
    p.add_argument("--idle-exit", type=float, default=0, metavar="SECONDS",
                   help="Exit after this many idle seconds (0 = never).")
    p.add_argument("--context-window", type=int, default=DEFAULT_CONTEXT_WINDOW,
                   help="Context window reported to clients, in the bridge's chars/4 tokens "
                   "(default: %(default)s).")
    p.add_argument("--max-tokens", type=int, default=65_536)
    p.add_argument("--no-transcript", action="store_true", help="Do not log requests to a JSONL transcript.")
    p.add_argument("--fallback", default=None, metavar="MODELS",
                   help="Comma-separated models to try when a model's daily quota runs out "
                   "(default: settings.json \"fallback\", else neon,3.5-flash; \"\" disables).")
    p.add_argument("--stall-timeout", type=float, default=DEFAULT_STALL_TIMEOUT, metavar="SECONDS",
                   help="Retry a reply after this long with nothing new from Gemini (default: %(default)s).")
    p.add_argument("--no-trim-child-tools", action="store_true",
                   help="Give T3 delegated children every tool, including orchestration and admin ones.")
    p.add_argument("--no-t3-delegate", action="store_true",
                   help="Keep pi's own subagent tools in T3 Code instead of forcing T3 delegate_task.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    effort = resolve_effort(args.effort)
    if effort is None:
        print(f"error: unknown effort {args.effort!r}", file=sys.stderr)
        return 2
    local = args.host in LOCAL_HOSTS
    if not local and not args.api_key:
        print("error: --api-key is required when binding beyond localhost", file=sys.stderr)
        return 2

    auth = LockedAuth(AuthManager(cache_path=AUTH_CACHE_FILE))
    client = GeminiEnterpriseClient(auth_manager=auth, usage=UsageStore(),  # type: ignore[arg-type]
                                    stall_timeout=args.stall_timeout)
    try:
        auth.get_state()
    except AuthError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    models = client.list_models()
    write_catalog(models, args.context_window, args.max_tokens)
    fallback, unknown = configured_fallback(load_settings(SETTINGS_FILE), args.fallback, models)
    if unknown:
        print(f"warning: unknown fallback model(s) ignored: {', '.join(unknown)}", file=sys.stderr)

    transcript = None if args.no_transcript else Transcript.create(TRANSCRIPT_DIR)
    bridge = Bridge(
        client, models,
        BridgeConfig(default_effort=effort, web_search=args.web, keep_sessions=args.keep_sessions,
                     fallback=fallback, session_file=SESSION_FILE,
                     t3_delegate=not args.no_t3_delegate,
                     trim_child_tools=not args.no_trim_child_tools),
        transcript=transcript,
    )
    state = ServerState(bridge, api_key=args.api_key, allow_any_host=not local,
                        context_window=args.context_window, max_tokens=args.max_tokens)
    try:
        httpd = make_server(state, args.host, args.port)
    except OSError as exc:
        print(f"error: cannot listen on {args.host}:{args.port}: {exc}", file=sys.stderr)
        return 1

    def stop(*_: Any) -> None:
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    def on_sigterm(*_: Any) -> None:
        print("ge-serve stopping: SIGTERM", file=sys.stderr, flush=True)
        stop()

    signal.signal(signal.SIGTERM, on_sigterm)
    if args.idle_exit > 0:
        def watch_idle() -> None:
            while True:
                time.sleep(min(30.0, args.idle_exit))
                with state.lock:
                    idle = state.in_flight == 0 and time.monotonic() - state.last_activity > args.idle_exit
                if idle:
                    print(f"ge-serve stopping: idle for {args.idle_exit:g}s (restarts on next use)",
                          file=sys.stderr, flush=True)
                    stop()
                    return
        threading.Thread(target=watch_idle, daemon=True).start()

    print(
        f"ge-serve listening on http://{args.host}:{args.port}/v1 · {len(models)} models · "
        f"effort {effort.slug} · web {'on' if args.web else 'off'} · "
        f"fallback {', '.join(model_key(m) for m in fallback) or 'off'}"
        + (f" · log {transcript.path}" if transcript else ""),
        file=sys.stderr, flush=True,
    )
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        bridge.close()
        if transcript:
            transcript.close()
        client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

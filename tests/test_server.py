"""End-to-end tests of ge-serve over real HTTP, with a scripted fake Gemini client."""

from __future__ import annotations

import json
import threading

import httpx
import pytest

from aipass_cli.client import ApiError
from aipass_cli.models import DEFAULT_MODELS
from aipass_cli.server import Bridge, BridgeConfig, ServerState, make_server
from aipass_cli.stream_parser import StreamEvent

QUOTA = ApiError(
    "widgetStreamAssist failed (HTTP 429): You've reached your daily usage limit for this feature.",
    status_code=429,
)
SKIP = StreamEvent(kind="error", text="Response skipped by server (CUSTOMER_POLICY_VIOLATION)")

TOOLS = [
    {"type": "function", "function": {
        "name": "read", "description": "Read a file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "bash", "description": "Run a command",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
]


class FakeGE:
    """Scripted Gemini Enterprise client. Each script entry is one upstream request:
    a reply string, a list of StreamEvents, or an exception to raise."""

    def __init__(self, script: list) -> None:
        self.script = list(script)
        self.requests: list[dict] = []
        self.created: list[str] = []
        self.deleted: list[str] = []
        self._lock = threading.Lock()

    def create_session(self) -> str:
        with self._lock:
            name = f"sessions/{len(self.created) + 1}"
            self.created.append(name)
            return name

    def delete_session(self, name: str) -> None:
        self.deleted.append(name)

    def stream_message(self, prompt, *, session_name, model_id="", web_search=True, effort=None):
        self.requests.append({"prompt": prompt, "session": session_name, "model_id": model_id,
                              "web_search": web_search, "effort": effort})
        entry = self.script.pop(0)
        if isinstance(entry, Exception):
            raise entry
        if isinstance(entry, str):
            entry = [StreamEvent(kind="text", text=entry[i : i + 5]) for i in range(0, len(entry), 5)]
        for ev in entry:
            if isinstance(ev, Exception):
                raise ev
            yield ev


@pytest.fixture
def serve():
    servers = []

    def start(script, *, api_key=None, **cfg):
        fake = FakeGE(script)
        bridge = Bridge(fake, list(DEFAULT_MODELS), BridgeConfig(**cfg))
        state = ServerState(bridge, api_key=api_key, allow_any_host=False,
                            context_window=200_000, max_tokens=65_536)
        httpd = make_server(state, "127.0.0.1", 0)
        threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        servers.append((httpd, bridge))
        url = f"http://127.0.0.1:{httpd.server_address[1]}"
        return fake, url

    start.servers = servers
    yield start
    for httpd, bridge in servers:
        httpd.shutdown()
        httpd.server_close()
        bridge.close()


def _sse(resp: httpx.Response) -> list:
    events = []
    for line in resp.text.splitlines():
        if line.startswith("data: "):
            data = line[6:]
            events.append(data if data == "[DONE]" else json.loads(data))
    return events


def _collect(events: list) -> dict:
    """Fold SSE chunks the way pi does: text, reasoning, tool calls, finish, usage."""
    out = {"text": "", "reasoning": "", "tool_calls": {}, "finish": None, "usage": None, "error": None}
    for ev in events:
        if ev == "[DONE]":
            continue
        if "error" in ev:
            out["error"] = ev["error"]
            continue
        if ev.get("usage"):
            out["usage"] = ev["usage"]
        for ch in ev.get("choices", []):
            d = ch["delta"]
            out["text"] += d.get("content") or ""
            out["reasoning"] += d.get("reasoning_content") or ""
            for tc in d.get("tool_calls") or []:
                slot = out["tool_calls"].setdefault(tc["index"], {"id": None, "name": "", "arguments": ""})
                slot["id"] = slot["id"] or tc.get("id")
                slot["name"] += tc["function"].get("name") or ""
                slot["arguments"] += tc["function"].get("arguments") or ""
            if ch.get("finish_reason"):
                out["finish"] = ch["finish_reason"]
    return out


def chat(url, messages, *, stream=True, tools=TOOLS, model="gemini-3.5-flash", headers=None, **extra):
    body = {"model": model, "messages": messages, "tools": tools, "stream": stream,
            "stream_options": {"include_usage": True}, **extra}
    return httpx.post(f"{url}/v1/chat/completions", json=body, headers=headers or {}, timeout=10)


SYSTEM = {"role": "system", "content": "You are pi, a coding agent."}
USER = {"role": "user", "content": "What is in a.py?"}


def test_health_and_models(serve):
    _, url = serve([])
    assert httpx.get(f"{url}/health").json()["status"] == "ok"
    data = httpx.get(f"{url}/v1/models").json()["data"]
    assert data[0]["id"] == "auto"
    assert {"gemini-3.5-flash", "gemini-4-neon"} <= {m["id"] for m in data}
    assert data[0]["context_window"] == 200_000


def test_streaming_text_reply(serve):
    fake, url = serve([[StreamEvent(kind="thought", text="Thinking..."),
                        StreamEvent(kind="text", text="It prints "), StreamEvent(kind="text", text="hi.")]])
    resp = chat(url, [SYSTEM, USER], reasoning_effort="low")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "text/event-stream"
    events = _sse(resp)
    assert events[-1] == "[DONE]"
    out = _collect(events)
    assert out["text"] == "It prints hi."
    assert out["reasoning"] == "Thinking..."
    assert out["finish"] == "stop"
    assert out["usage"]["prompt_tokens"] > 0 and out["usage"]["completion_tokens"] > 0
    req = fake.requests[0]
    assert req["model_id"] == "gemini-3.5-flash" and req["effort"].slug == "low"
    assert req["web_search"] is False
    assert "You are pi, a coding agent." in req["prompt"] and "- read: Read a file" in req["prompt"]


def test_streaming_tool_calls_and_session_reuse(serve):
    reply1 = 'Let me read it.\n<tool_call name="read">{"path": "a.py"}</tool_call>'
    fake, url = serve([reply1, "It prints 1.", "Again: it prints 1."])
    out = _collect(_sse(chat(url, [SYSTEM, USER])))
    assert out["text"] == "Let me read it.\n"
    assert out["finish"] == "tool_calls"
    [call] = out["tool_calls"].values()
    assert call["name"] == "read" and json.loads(call["arguments"]) == {"path": "a.py"}

    # pi echoes the assistant turn (its own formatting) plus the tool result.
    follow = [
        SYSTEM, USER,
        {"role": "assistant", "content": "Let me read it.", "tool_calls": [
            {"id": call["id"], "type": "function",
             "function": {"name": "read", "arguments": '{"path":"a.py"}'}}]},
        {"role": "tool", "tool_call_id": call["id"], "content": "print(1)"},
    ]
    out2 = _collect(_sse(chat(url, follow)))
    assert out2["text"] == "It prints 1." and out2["finish"] == "stop"
    second = fake.requests[1]
    assert second["session"] == fake.requests[0]["session"]  # reused, not replayed
    assert second["prompt"] == '<tool_result name="read">print(1)</tool_result>'

    # Retrying the same request cannot continue the session again: full replay.
    _collect(_sse(chat(url, follow)))
    third = fake.requests[2]
    assert third["session"] != fake.requests[0]["session"]
    assert "# Conversation so far" in third["prompt"]
    assert "<tool_result name=\"read\">print(1)</tool_result>" in third["prompt"]


def test_invalid_tool_call_is_repaired_in_same_session(serve):
    fake, url = serve([
        'Reading.\n<tool_call name="read">{"path": a.py}</tool_call>',
        '<tool_call name="read">{"path": "a.py"}</tool_call>',
    ])
    out = _collect(_sse(chat(url, [SYSTEM, USER])))
    assert out["finish"] == "tool_calls"
    [call] = out["tool_calls"].values()
    assert json.loads(call["arguments"]) == {"path": "a.py"}
    assert fake.requests[1]["session"] == fake.requests[0]["session"]
    assert "could not be used" in fake.requests[1]["prompt"]
    assert "Invalid JSON" in fake.requests[1]["prompt"]


def test_unrepairable_tool_call_is_dropped_with_note(serve):
    fake, url = serve(['<tool_call name="nope">{}</tool_call>', '<tool_call name="nope">{}</tool_call>'])
    out = _collect(_sse(chat(url, [SYSTEM, USER])))
    assert out["finish"] == "stop"
    assert out["tool_calls"] == {}
    assert "dropped invalid tool call(s): nope: unknown tool" in out["text"]


def test_server_skip_is_retried(serve, no_retry_sleep):
    fake, url = serve([[SKIP], "ok"])
    out = _collect(_sse(chat(url, [SYSTEM, USER])))
    assert out["text"] == "ok"
    assert no_retry_sleep == [2.0]
    assert fake.requests[0]["session"] == fake.requests[1]["session"]


def test_quota_exhaustion_is_429_and_not_retried(serve, no_retry_sleep):
    fake, url = serve([QUOTA])
    resp = chat(url, [SYSTEM, USER])
    assert resp.status_code == 429
    err = resp.json()["error"]
    # pi treats "quota exceeded" as a non-retryable limit error.
    assert "quota exceeded" in err["message"].lower()
    assert err["type"] == "insufficient_quota"
    assert no_retry_sleep == []
    assert fake.deleted == ["sessions/1"]


def test_retries_exhausted_is_503(serve, no_retry_sleep):
    fake, url = serve([[SKIP]] * 4)
    resp = chat(url, [SYSTEM, USER])
    assert resp.status_code == 503
    assert "temporarily unavailable" in resp.json()["error"]["message"]
    assert len(no_retry_sleep) == 3


def test_failure_after_streaming_started_sends_sse_error(serve, no_retry_sleep):
    fake, url = serve([[StreamEvent(kind="text", text="Partial answer"),
                        ApiError("boom", status_code=503)]])
    resp = chat(url, [SYSTEM, USER])
    assert resp.status_code == 200
    out = _collect(_sse(resp))
    assert out["text"] == "Partial answer"
    assert "temporarily unavailable" in out["error"]["message"]
    assert no_retry_sleep == []  # cannot retry once text was sent
    assert fake.deleted == ["sessions/1"]


def test_failed_request_session_is_not_reused(serve, no_retry_sleep):
    reply1 = '<tool_call name="read">{"path": "a.py"}</tool_call>'
    fake, url = serve([reply1, QUOTA, "fine"])
    call = _collect(_sse(chat(url, [SYSTEM, USER])))["tool_calls"][0]
    follow = [SYSTEM, USER,
              {"role": "assistant", "content": None, "tool_calls": [
                  {"id": call["id"], "type": "function",
                   "function": {"name": "read", "arguments": call["arguments"]}}]},
              {"role": "tool", "tool_call_id": call["id"], "content": "x"}]
    assert chat(url, follow).status_code == 429
    chat(url, follow)
    assert fake.requests[2]["session"] == "sessions/2"
    assert "# Conversation so far" in fake.requests[2]["prompt"]


def test_non_streaming_completion(serve):
    _, url = serve(['Sure.\n<tool_call name="bash">{"command": "ls"}</tool_call>'])
    resp = chat(url, [SYSTEM, USER], stream=False)
    body = resp.json()
    msg = body["choices"][0]["message"]
    assert body["choices"][0]["finish_reason"] == "tool_calls"
    assert msg["content"] == "Sure.\n"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"command": "ls"}
    assert body["usage"]["total_tokens"] > 0


def test_request_guards(serve):
    _, url = serve(["x"], api_key="sekrit")
    assert chat(url, [USER]).status_code == 401
    ok_headers = {"Authorization": "Bearer sekrit"}
    assert chat(url, [USER], headers={**ok_headers, "Host": "evil.example"}).status_code == 403
    r = httpx.post(f"{url}/v1/chat/completions", content=b"{}", headers={**ok_headers, "Content-Type": "text/plain"})
    assert r.status_code == 415
    r = httpx.post(f"{url}/v1/chat/completions", content=b"{nope", headers={**ok_headers, "Content-Type": "application/json"})
    assert r.status_code == 400
    r = chat(url, [{"role": "assistant", "tool_calls": ["not an object"]}], headers=ok_headers)
    assert r.status_code == 400
    r = chat(url, [USER], model="no-such-model", headers=ok_headers)
    assert r.status_code == 404 and "not found" in r.json()["error"]["message"]
    assert httpx.get(f"{url}/health", headers=ok_headers).status_code == 200


def test_concurrent_requests(serve):
    fake, url = serve([f"answer {i}" for i in range(6)])
    results = []

    def go():
        results.append(_collect(_sse(chat(url, [SYSTEM, USER])))["text"])

    threads = [threading.Thread(target=go) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(results) == sorted(f"answer {i}" for i in range(6))
    assert len(set(fake.created)) == 6


def test_quota_message_is_clean_for_pi():
    from aipass_cli.server import map_error

    raw = ApiError(
        'widgetStreamAssist failed (HTTP 429): [{\n  "error": {\n    "code": 429,\n'
        '    "message": "You\'ve reached your daily usage limit for this feature.",\n'
        '    "status": "RESOURCE_EXHAUSTED"\n  }\n}]',
        status_code=429,
    )
    err = map_error(raw)
    assert err.status == 429
    assert err.message == "Gemini Enterprise quota exceeded: You've reached your daily usage limit for this feature."


def test_usage_route(serve, tmp_path):
    from aipass_cli.usage import UsageStore

    fake, url = serve(["hi"], fallback=("gemini-3.5-flash",))
    fake.usage = UsageStore(tmp_path / "u.json")
    fake.usage.record("gemini-4-neon", "quota")
    body = httpx.get(f"{url}/v1/usage").json()
    assert body["fallback"] == ["gemini-3.5-flash"]
    assert body["today"][0]["model"] == "gemini-4-neon" and body["today"][0]["exhausted"] is True


def _tool_turn(call, result="print(1)"):
    return [SYSTEM, USER,
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": call["id"], "type": "function",
                 "function": {"name": "read", "arguments": call["arguments"]}}]},
            {"role": "tool", "tool_call_id": call["id"], "content": result}]


def _restart(serve, tmp_path, first_script, second_script):
    """Run one turn on a server with a saved session map, stop it, start a new one."""
    reply1 = '<tool_call name="read">{"path": "a.py"}</tool_call>'
    fake1, url1 = serve([reply1, *first_script], session_file=tmp_path / "sessions.json")
    call = _collect(_sse(chat(url1, [SYSTEM, USER])))["tool_calls"][0]
    httpd, bridge = serve.servers.pop()
    httpd.shutdown(); httpd.server_close(); bridge.close()
    assert fake1.deleted == []  # a saved session outlives the server
    fake2, url2 = serve(second_script, session_file=tmp_path / "sessions.json")
    return fake2, url2, call


def test_saved_session_survives_restart(serve, tmp_path):
    fake, url, call = _restart(serve, tmp_path, [], ["It prints 1."])
    out = _collect(_sse(chat(url, _tool_turn(call))))
    assert out["text"] == "It prints 1."
    assert fake.requests[0]["session"] == "sessions/1"  # created by the first server
    assert fake.requests[0]["prompt"] == '<tool_result name="read">print(1)</tool_result>'
    assert fake.created == []


def test_vanished_saved_session_replays(serve, tmp_path, no_retry_sleep):
    gone = ApiError('widgetStreamAssist failed (HTTP 404): Session "x" does not exist.', status_code=404)
    fake, url, call = _restart(serve, tmp_path, [], [gone, "It prints 1."])
    out = _collect(_sse(chat(url, _tool_turn(call))))
    assert out["text"] == "It prints 1." and out["error"] is None
    assert fake.requests[1]["session"] == "sessions/1" and fake.created == ["sessions/1"]
    assert "# Conversation so far" in fake.requests[1]["prompt"]
    assert no_retry_sleep == []


def test_cut_reply_warns_model_on_next_turn(serve):
    fake_reply = ('<tool_call name="read">{"path": "a"}</tool_call>\n<tool_result name="read">imagined</tool_result>'
                  '<tool_call name="bash">{"command": "ls"}</tool_call>')
    fake, url = serve([fake_reply, "real answer"])
    msgs = [{"role": "user", "content": "go"}]
    r1 = httpx.post(f"{url}/v1/chat/completions", json={"model": "auto", "messages": msgs, "tools": TOOLS}).json()
    calls = r1["choices"][0]["message"]["tool_calls"]
    assert [c["function"]["name"] for c in calls] == ["read"]
    msgs += [r1["choices"][0]["message"] | {"content": r1["choices"][0]["message"]["content"] or ""},
             {"role": "tool", "tool_call_id": calls[0]["id"], "content": "real"}]
    r2 = httpx.post(f"{url}/v1/chat/completions", json={"model": "auto", "messages": msgs, "tools": TOOLS}).json()
    assert r2["choices"][0]["message"]["content"] == "real answer"
    assert fake.requests[1]["session"] == fake.requests[0]["session"]  # session reused
    assert "client note" in fake.requests[1]["prompt"]


def test_t3_delegate_preferred_in_prompt(serve):
    tools = TOOLS + [
        {"type": "function", "function": {"name": n, "description": n, "parameters": {"type": "object"}}}
        for n in ("subagent", "mcp__t3-code__delegate_task")
    ]
    fake, url = serve(["ok"])
    httpx.post(f"{url}/v1/chat/completions",
               json={"model": "auto", "messages": [{"role": "user", "content": "go"}], "tools": tools})
    prompt = fake.requests[0]["prompt"]
    assert "- mcp__t3-code__delegate_task:" in prompt and "- subagent:" not in prompt


def test_stall_after_thinking_is_retried(serve, no_retry_sleep):
    # Upstream went silent after streaming some thinking: retry, since no answer text was sent.
    stalled = [StreamEvent(kind="thought", text="planning"), httpx.ReadTimeout("The read operation timed out")]
    fake, url = serve([stalled, "ok"])
    out = _collect(_sse(chat(url, [SYSTEM, USER])))
    assert out["text"] == "ok" and out["error"] is None
    assert no_retry_sleep == [2.0]
    assert fake.requests[0]["session"] == fake.requests[1]["session"]


def test_t3_child_gets_trimmed_tools(serve):
    extra = ("subagent", "mcp__t3-code__delegate_task", "mcp__t3-code__t3_project_update",
             "mcp__t3-code__preview_open", "mcp__t3-code__send_to_user")
    tools = TOOLS + [
        {"type": "function", "function": {"name": n, "description": n, "parameters": {"type": "object"}}}
        for n in extra
    ]
    child = {"role": "user", "content": '[T3 Code: the agent in T3 thread "abc" sent this message, not the user.]\n\nWrite ch 1.'}
    fake, url = serve(["ok", "ok"])
    for msg in (child, {"role": "user", "content": "go"}):
        httpx.post(f"{url}/v1/chat/completions", json={"model": "auto", "messages": [msg], "tools": tools})
    child_prompt, parent_prompt = fake.requests[0]["prompt"], fake.requests[1]["prompt"]
    for gone in ("subagent", "mcp__t3-code__delegate_task", "mcp__t3-code__t3_project_update"):
        assert f"- {gone}:" not in child_prompt
    for kept in ("read", "mcp__t3-code__preview_open", "mcp__t3-code__send_to_user"):
        assert f"- {kept}:" in child_prompt
    assert "Subagents: start every subagent" not in child_prompt  # no delegate note without the tool
    assert "- mcp__t3-code__delegate_task:" in parent_prompt and "- mcp__t3-code__t3_project_update:" in parent_prompt


def test_child_trim_can_be_disabled(serve):
    tools = TOOLS + [{"type": "function", "function": {"name": "mcp__t3-code__t3_project_update",
                                                       "description": "x", "parameters": {"type": "object"}}}]
    child = {"role": "user", "content": '[T3 Code: the agent in T3 thread "abc" sent this message, not the user.]\n\nhi'}
    fake, url = serve(["ok"], trim_child_tools=False)
    httpx.post(f"{url}/v1/chat/completions", json={"model": "auto", "messages": [child], "tools": tools})
    assert "- mcp__t3-code__t3_project_update:" in fake.requests[0]["prompt"]


def test_cut_off_tool_call_is_continued(serve):
    fake, url = serve(['Writing it.<tool_call name="read">{"path": "a.', 'py"}</tool_call>'])
    out = _collect(_sse(chat(url, [SYSTEM, USER])))
    assert [json.loads(c["arguments"]) for c in out["tool_calls"].values()] == [{"path": "a.py"}]
    assert out["text"] == "Writing it."
    assert len(fake.requests) == 2 and fake.requests[1]["session"] == fake.requests[0]["session"]
    assert "cut off" in fake.requests[1]["prompt"] and '{"path": "a.' in fake.requests[1]["prompt"]


def test_restarted_call_replaces_cut_one(serve):
    fake, url = serve(['<tool_call name="read">{"path": "a.', '<tool_call name="read">{"path": "b.py"}</tool_call>'])
    out = _collect(_sse(chat(url, [SYSTEM, USER])))
    assert [json.loads(c["arguments"]) for c in out["tool_calls"].values()] == [{"path": "b.py"}]


def test_continuation_gives_up_then_repairs(serve):
    cut = '<tool_call name="read">{"path": "a'
    fake, url = serve([cut, "b", "c", "d", '<tool_call name="read">{"path": "z.py"}</tool_call>'])
    out = _collect(_sse(chat(url, [SYSTEM, USER])))
    assert len(fake.requests) == 5  # reply, 3 continuations, 1 repair
    assert "could not be used" in fake.requests[4]["prompt"]
    assert [json.loads(c["arguments"]) for c in out["tool_calls"].values()] == [{"path": "z.py"}]

"""Stuck replies are given up early, invented turns stop the stream, logs hold no secrets."""

from __future__ import annotations

import json
import os
import time

import httpx
import pytest

from aipass_cli import agent, auth, transcript
from aipass_cli.agent import AgentConfig, fabrication_started, run_agent_turn
from aipass_cli.client import ApiError, GeminiEnterpriseClient
from aipass_cli.models import DEFAULT_MODELS
from aipass_cli.server import Bridge, BridgeConfig
from aipass_cli.bridge import parse_request
from aipass_cli.stream_parser import StreamEvent
from aipass_cli.transcript import KEEP_DAYS, Transcript, mask_secrets, read_transcript

KEEPALIVE = {"streamAssistResponse": {"keepalive": {}}}


def text_chunk(text):
    return {"streamAssistResponse": {"answer": {"replies": [{"groundedContent": {"content": {"text": text}}}]}}}


# --- stalls ------------------------------------------------------------------------


class Clock:
    """Stands in for the ``time`` module in the client: waiting takes no real time."""

    now = 1000.0
    tzname = time.tzname

    def monotonic(self):
        return self.now


def stream(monkeypatch, chunks):
    """Events from a server that sends ``chunks`` (objects, or seconds to wait)."""
    sent = []
    clock = Clock()
    monkeypatch.setattr("aipass_cli.client.time", clock)

    class Body(httpx.SyncByteStream):
        def __iter__(self):
            yield b"["
            for c in chunks:
                if isinstance(c, float):
                    clock.now += c
                    continue
                sent.append(c)
                yield json.dumps(c).encode() + b","

    soon = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + 3600))

    class Auth:
        def get_state(self):
            return auth.AuthState("https://x", "us", "cfg", "1", "A" * 43, "kid", soon, soon)

    client = GeminiEnterpriseClient(auth_manager=Auth(), stall_timeout=180.0)
    client._http = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, stream=Body())))
    return client.stream_message("hi", session_name="s"), sent


def test_keepalives_do_not_hide_a_stalled_reply(monkeypatch):
    events, sent = stream(monkeypatch, [text_chunk("a"), *([50.0, KEEPALIVE] * 20)])
    with pytest.raises(ApiError, match="stalled, nothing new for 200s") as exc:
        list(events)
    assert len(sent) == 5 and agent._is_retryable(exc.value)


def test_a_slow_reply_that_keeps_moving_is_not_a_stall(monkeypatch):
    pause = [100.0, KEEPALIVE, 70.0, KEEPALIVE]
    events, _ = stream(monkeypatch, [*pause, text_chunk("a"), *pause, text_chunk("b"), *pause])
    assert [e.text for e in events] == ["a", "b"]


# --- invented turns ----------------------------------------------------------------

CALL = '<tool_call name="read">{"path": "a.txt"}</tool_call>'


def feed(text, size):
    """The text read before the stream would be stopped."""
    chunks = []
    for i in range(0, len(text), size):
        chunks.append(text[i : i + size])
        if fabrication_started(chunks):
            break
    return "".join(chunks)


@pytest.mark.parametrize("size", [1, 7, 60])
def test_stream_stops_soon_after_an_invented_result(size):
    text = CALL + '\n<tool_result name="read">made up</tool_result>' + "x" * 5000
    assert len(feed(text, size)) < len(CALL) + 80


@pytest.mark.parametrize("size", [1, 7, 60])
@pytest.mark.parametrize(
    "text",
    [
        "Example:\n```\n<tool_result name=\"read\">x</tool_result>\n```\nThat is the format.",
        '<tool_call name="write">{"path": "t.xml", "content": "<user>a</user><tool_result>"}</tool_call> done',
        "a < b and <users> are fine",
    ],
)
def test_examples_and_file_contents_do_not_stop_the_stream(text, size):
    assert feed(text, size) == text


class Endless:
    """A client whose model invents a result and never stops writing."""

    usage = None

    def __init__(self):
        self.sent, self.closed = 0, 0

    def create_session(self):
        return "s"

    def delete_session(self, _):
        pass

    def stream_message(self, prompt, **_):
        first = self.sent == 0
        try:
            for part in ([CALL, "\n<tool_result name=\"read\">"] + ["made up "] * 1000 if first else ["done"]):
                self.sent += 1
                yield StreamEvent(kind="text", text=part)
        finally:
            self.closed += 1


def test_bridge_stops_reading_and_keeps_the_real_call():
    client = Endless()
    bridge = Bridge(client, list(DEFAULT_MODELS), BridgeConfig())
    tool = {"type": "function", "function": {"name": "read", "parameters": {}}}
    req = parse_request({"model": "auto", "tools": [tool], "messages": [{"role": "user", "content": "hi"}]})
    result = bridge.complete(req, lambda kind, text: None)
    bridge.close()
    assert [c["name"] for c in result.tool_calls] == ["read"] and "made up" not in result.text
    assert client.sent <= 3 and client.closed == 1


def test_agent_stops_reading_and_runs_the_real_call(tmp_path):
    (tmp_path / "a.txt").write_text("real")
    client = Endless()
    result = run_agent_turn(client, "x", config=AgentConfig(cwd=str(tmp_path)), session_name="s")
    assert result.final_text == "done" and len(result.tool_calls) == 1
    assert client.sent <= 4 and client.closed == 2


# --- saved logs --------------------------------------------------------------------

# Built from parts so that secret scanners do not flag this file.
R = "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"


@pytest.mark.parametrize(
    "text",
    [
        "sk-" + "proj-" + R, "gh" + "p_" + R, "github" + "_pat_" + R, "AKIA" + "ABCDEFGHIJKLMNOP", "AI" + "za" + R,
        "eyJ" + "hbGciOiJI.eyJ" + "zdWIiOiIx.c2lnbmF0dXJl", "Authorization: Bearer " + R,
        "postgres://app:" + "hunter2x@db/x", "API_KEY=" + R, '"password": "' + R + '"', '{\\"api_key\\": \\"' + R + '\\"}',
        "-----BEGIN RSA " + "PRIVATE KEY-----\nMIIEow" + R + "\n" + R + "\n-----END RSA " + "PRIVATE KEY-----",
        "-----BEGIN " + "PRIVATE KEY-----\\nMIIEow" + R,
    ],
)
def test_credentials_are_masked(text):
    masked = mask_secrets({"a": [f"before {text} after"]})["a"][0]
    assert "[masked]" in masked and masked.startswith("before ")
    assert R not in masked and "hunter2x" not in masked and "c2lnbmF0dXJl" not in masked and "ABCDEFGHIJKLMNOP" not in masked


@pytest.mark.parametrize(
    "text",
    ["token = get_token(request)", "max_tokens: 65536", "api_key: str | None = None", "http://localhost:8787/v1",
     "password = getpass.getpass()", "commit ab90e8212345", "task-sk-list", "see https://a.b/c?d=e@f"],
)
def test_ordinary_code_is_not_masked(text):
    assert mask_secrets(text) == text


def test_records_are_masked_and_still_valid_json(tmp_path):
    t = Transcript(tmp_path / "t.jsonl")
    t.record("request", prompt='key "sk-' + R + '" end', count=3)
    t.close()
    record = read_transcript(t.path)[0]
    assert record["prompt"] == 'key "sk-[masked]" end' and record["count"] == 3


def test_masking_a_huge_prompt_is_quick():
    text = ("token " * 5 + "x = 'aaaaaaaaaaaaaaaa'\n" + "-----BEGIN " + "://" + "a" * 90 + " ") * 6000
    started = time.monotonic()
    mask_secrets(text)
    assert time.monotonic() - started < 20  # about 0.1s; a badly behaved pattern takes minutes


def test_old_transcripts_are_deleted(tmp_path):
    for name, days in (("old", KEEP_DAYS + 1), ("recent", KEEP_DAYS - 1)):
        f = tmp_path / f"{name}.jsonl"
        f.write_text("{}\n")
        os.utime(f, (time.time() - days * 86400,) * 2)
    Transcript.create(tmp_path)
    assert [p.name for p in tmp_path.glob("*.jsonl")] == ["recent.jsonl"]
    assert transcript.KEEP_DAYS == 14

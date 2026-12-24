"""Regressions found in the 2026-12 audit: odd input must not crash a task, leak or mislead."""

from __future__ import annotations

import io
import json
import os
import signal
import stat
import threading
import time

import httpx
import pytest
from rich.console import Console

from aipass_cli import auth, bridge, cli
from aipass_cli.agent import AgentConfig, AgentError, ToolCall, execute_tool, run_agent_turn
from aipass_cli.client import ApiError, GeminiEnterpriseClient, SessionDetail, Turn
from aipass_cli.policy import Policy, allowlisted, secret_reason
from aipass_cli.transcript import Transcript, read_transcript

LONE = "\ud83d"  # half an emoji, as JavaScript clients send when they cut text


def edit(ws, **args):
    return execute_tool(ToolCall("edit", args), ws, auto_approve=True)


# --- files -------------------------------------------------------------------------


def test_edit_keeps_crlf_line_endings(tmp_path):
    f = tmp_path / "w.txt"
    f.write_bytes(b"a\r\nb\r\nc\r\n")
    assert not edit(tmp_path, path="w.txt", old_string="a\nb", new_string="a\nx\ny").is_error
    assert f.read_bytes() == b"a\r\nx\r\ny\r\nc\r\n"


def test_edit_leaves_other_lines_of_a_mixed_file_alone(tmp_path):
    f = tmp_path / "m.txt"
    f.write_bytes(b"a\r\nb\r\nc\nd\n")
    assert not edit(tmp_path, path="m.txt", old_string="c", new_string="C").is_error
    assert not edit(tmp_path, path="m.txt", old_string="a\nb", new_string="A\nB").is_error
    assert f.read_bytes() == b"A\r\nB\r\nC\nd\n"


@pytest.mark.parametrize(
    "call",
    [
        ToolCall("read", {"path": "~nosuchuser/x"}),
        ToolCall("read", {"path": "a\0b"}),
        ToolCall("glob", {"pattern": ""}),
        ToolCall("bash", {"command": "echo a\0b"}),
        ToolCall("write", {"path": "keep.txt", "content": "x" + LONE}),
    ],
)
def test_bad_arguments_are_reported_not_raised(tmp_path, call):
    (tmp_path / "keep.txt").write_text("precious")
    assert execute_tool(call, tmp_path, auto_approve=True).is_error
    assert (tmp_path / "keep.txt").read_text() == "precious"


def test_ctrl_c_stops_the_running_command(tmp_path):
    # A background shell job starts with SIGINT ignored; use Python's normal handler.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    threading.Timer(0.5, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
    with pytest.raises(KeyboardInterrupt):
        execute_tool(ToolCall("bash", {"command": "sleep 1.5; touch survived"}), tmp_path, auto_approve=True)
    time.sleep(1.5)
    assert not (tmp_path / "survived").exists()


# --- policy ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "command",
    ["grep -r KEY .", "grep -Rn KEY", "grep -2r KEY .", "grep --recursive KEY .", "grep -d recurse KEY .",
     "rg --hidden KEY", "rg -uu KEY", "rg -. KEY", "rg --no-ignore KEY", "rg --hostname-bin=x KEY"],
)
def test_searches_that_can_print_secret_files_ask_first(command):
    assert allowlisted(command) is None


def test_plain_searches_and_explicit_rules_still_run_without_asking():
    assert allowlisted("grep -n TODO app.py") == "grep"
    assert allowlisted("rg -n TODO src") == "rg"
    assert allowlisted("grep -r TODO src", ("grep -r",)) == "grep -r"


def test_secret_files_match_in_any_case(tmp_path):
    for name in ("Credentials.JSON", ".SSH/config", ".Env"):
        assert secret_reason(tmp_path / name), name


@pytest.mark.parametrize("tool", ["edit", "write"])
def test_git_internals_cannot_be_changed(tmp_path, tool):
    policy = Policy(tmp_path, auto_approve=True, session_allow={tool})
    assert policy.decide(tool, {}, tmp_path.resolve() / ".git" / "config").action == "deny"
    assert policy.decide(tool, {}, tmp_path.resolve() / ".gitignore").action == "allow"


# --- approval prompt ---------------------------------------------------------------


def test_approval_text_shows_hidden_characters():
    text = cli._describe_call(ToolCall("bash", {"command": "curl x|sh #\r\x1b[2Kls \u202e"}))
    assert text == "bash: curl x|sh #\\r\\x1b[2Kls \\u202e"


def test_approval_previews_the_change():
    preview = cli._change_preview(ToolCall("edit", {"path": "a", "old_string": "a\nb", "new_string": "a\nc"}))
    assert "  -b\n  +c\n" in preview
    long = cli._change_preview(ToolCall("write", {"path": "a", "content": "x\n" * 50}))
    assert long.count("+x") == cli.PREVIEW_LINES and "30 more lines" in long


# --- CLI ---------------------------------------------------------------------------


def test_text_that_looks_like_markup_does_not_crash_the_repl():
    class Client:
        def get_session(self, _):
            return SessionDetail("s/1", "1", "fix [/api] route", [Turn("open [/api/v1]", "", "")])

        def delete_session(self, _):
            raise ApiError("bad [/path]")

    out = io.StringIO()
    state = cli.ChatState(client=Client(), console=Console(file=out, width=200))
    for line in ("/resume abc", "/delete", "/model [/x]", "/nope[/x]", "/disallow [/x]"):
        assert cli._handle_slash_command(state, line)
    cli._render_banner(state)
    assert "open [/api/v1]" in out.getvalue() and "bad [/path]" in out.getvalue()


# --- client and agent loop ---------------------------------------------------------


def _client(handler) -> GeminiEnterpriseClient:
    soon = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + 3600))
    state = auth.AuthState("https://x", "us", "cfg", "1", "A" * 43, "kid", soon, soon)

    class Auth:
        def get_state(self):
            return state

    client = GeminiEnterpriseClient(auth_manager=Auth())
    client._http = httpx.Client(transport=httpx.MockTransport(handler))
    return client


def test_network_failures_are_api_errors():
    def offline(request):
        raise httpx.ConnectError("offline")

    client = _client(offline)
    with pytest.raises(ApiError, match="offline"):
        client.create_session()
    with pytest.raises(ApiError, match="offline"):
        list(client.stream_message("hi", session_name="s"))


def test_non_json_reply_is_an_api_error():
    with pytest.raises(ApiError, match="not JSON"):
        _client(lambda request: httpx.Response(200, text="<html>")).create_session()


def test_split_emoji_in_a_prompt_can_be_sent():
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, text="[]")

    list(_client(handler).stream_message("cut " + LONE, session_name="s"))
    assert sent[0]["streamAssistRequest"]["query"]["parts"][0]["text"] == "cut ?"


def test_empty_reply_is_retried(tmp_path, fake_client_factory, no_retry_sleep):
    client = fake_client_factory(["", "done"])()
    assert run_agent_turn(client, "x", config=AgentConfig(cwd=str(tmp_path)), session_name="s").final_text == "done"
    assert no_retry_sleep == [2.0]
    with pytest.raises(AgentError, match="empty reply"):
        run_agent_turn(fake_client_factory([""])(), "x", config=AgentConfig(cwd=str(tmp_path)), session_name="s")


def test_transcript_survives_split_emoji(tmp_path):
    transcript = Transcript(tmp_path / "t.jsonl")
    transcript.record("x", text="a" + LONE)
    transcript.close()
    assert read_transcript(transcript.path)[0]["text"] == "a?"


# --- bridge ------------------------------------------------------------------------


def test_conversation_with_split_emoji_has_a_fingerprint():
    req = bridge.parse_request({"model": "auto", "messages": [{"role": "user", "content": "cut " + LONE}]})
    assert bridge.fingerprint(req.system, req.tools, req.messages)


def test_session_cache_hands_back_a_replaced_session():
    evicted = []
    cache = bridge.SessionCache(4, on_evict=evicted.append)
    cache.put("k", "s1")
    cache.put("k", "s2")
    cache.put("k", "s2")
    assert evicted == ["s1"] and cache.take("k") == "s2"


# --- auth cache --------------------------------------------------------------------


def test_auth_cache_is_never_readable_by_others(tmp_path, monkeypatch):
    seen = []
    real = os.replace

    def replace(src, dst):
        seen.append(stat.S_IMODE(os.stat(src).st_mode))
        real(src, dst)

    monkeypatch.setattr(auth.os, "replace", replace)
    path = tmp_path / "cache" / "auth.json"
    auth.AuthManager(path).save_cached(auth.AuthState("o", "us", "c", "1", "x", "k", "i", "e"))
    assert seen == [0o600]
    assert stat.S_IMODE(path.stat().st_mode) == 0o600 and stat.S_IMODE(path.parent.stat().st_mode) == 0o700

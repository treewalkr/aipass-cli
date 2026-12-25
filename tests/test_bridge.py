from __future__ import annotations

import json

import pytest

from aipass_cli.bridge import (
    BRIDGE_PREAMBLE,
    BridgeError,
    Message,
    NarrationStreamer,
    SessionCache,
    fingerprint,
    parse_reply,
    parse_request,
    render_full_prompt,
    render_turn,
    resolve_reasoning_effort,
    split_tail,
)
from aipass_cli.models import EFFORT_LEVELS

READ_TOOL = {
    "type": "function",
    "function": {
        "name": "read",
        "description": "Read a file.\n  Returns its text.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
}


def _body(messages, **extra):
    return {"model": "gemini-3.5-flash", "messages": messages, "tools": [READ_TOOL], **extra}


def test_parse_request_normalizes_roles_content_and_tool_calls():
    req = parse_request(
        _body(
            [
                {"role": "system", "content": "You are pi."},
                {"role": "developer", "content": "Be brief."},
                {"role": "user", "content": [{"type": "text", "text": "look"},
                                             {"type": "image_url", "image_url": {"url": "data:"}}]},
                {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "call_1", "type": "function",
                     "function": {"name": "read", "arguments": '{"path": "a.py"}'}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"},
            ],
            stream=True,
            stream_options={"include_usage": True},
            reasoning_effort="low",
        )
    )
    assert req.system == "You are pi.\n\nBe brief."
    assert [m.role for m in req.messages] == ["user", "assistant", "tool"]
    assert "[image omitted" in req.messages[0].text
    assert req.messages[1].tool_calls == [{"id": "call_1", "name": "read", "arguments": {"path": "a.py"}}]
    assert req.messages[2].name == "read"  # filled from the matching call
    assert req.stream and req.include_usage and req.reasoning_effort == "low"
    assert req.tools[0].name == "read"


@pytest.mark.parametrize(
    "body,match",
    [
        ({"messages": [{"role": "user", "content": "x"}]}, "model"),
        ({"model": "m", "messages": []}, "messages"),
        ({"model": "m", "messages": [{"role": "wizard", "content": "x"}]}, "unsupported role"),
        ({"model": "m", "messages": [{"role": "assistant", "tool_calls": [
            {"id": "c", "function": {"name": "read", "arguments": "{bad"}}]}]}, "not valid JSON"),
        ({"model": "m", "messages": [{"role": "system", "content": "only system"}]}, "no user message"),
    ],
)
def test_parse_request_rejects_bad_input(body, match):
    with pytest.raises(BridgeError, match=match):
        parse_request(body)


def test_first_turn_prompt_has_preamble_instructions_tools_and_request():
    req = parse_request(_body([{"role": "system", "content": "SYS"}, {"role": "user", "content": "hello"}]))
    prompt = render_full_prompt(req)
    assert prompt.startswith(BRIDGE_PREAMBLE)
    assert "# Client instructions\n\nSYS" in prompt
    assert '- read: Read a file. Returns its text.' in prompt
    assert '"required":["path"]' in prompt
    from aipass_cli.bridge import TOOLS_REMINDER

    assert prompt.endswith("# Request\n\nhello\n\n" + TOOLS_REMINDER)


def test_replay_prompt_contains_history_and_latest_messages():
    req = parse_request(_body([
        {"role": "user", "content": "fix it"},
        {"role": "assistant", "content": "Reading.", "tool_calls": [
            {"id": "c1", "function": {"name": "read", "arguments": '{"path":"a"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "body"},
    ]))
    prompt = render_full_prompt(req)
    assert "<user>\nfix it\n</user>" in prompt
    assert '<assistant>\nReading.\n<tool_call name="read">{"path": "a"}</tool_call>\n</assistant>' in prompt
    assert '# Latest messages\n\n<tool_result name="read">body</tool_result>' in prompt
    assert prompt.endswith("Continue the conversation as the assistant.")


def test_tool_choice_notes():
    req = parse_request(_body([{"role": "user", "content": "x"}], tool_choice="required"))
    assert "must call at least one tool" in render_turn(req.messages, req)
    req = parse_request(_body([{"role": "user", "content": "x"}], tool_choice="none"))
    assert "No tools are available" in render_full_prompt(req)


def test_split_tail():
    msgs = [Message("user", "a"), Message("assistant", "b"), Message("tool", "c"), Message("user", "d")]
    history, tail = split_tail(msgs)
    assert [m.text for m in history] == ["a", "b"]
    assert [m.text for m in tail] == ["c", "d"]
    assert split_tail([Message("user", "a")]) == ([], [Message("user", "a")])


def test_parse_reply_validates_against_tools():
    tools = parse_request(_body([{"role": "user", "content": "x"}])).tools
    text = (
        "Let me look.\n"
        '<tool_call name="read">{"path": "a.py"}</tool_call>\n'
        '<tool_call name="nope">{}</tool_call>\n'
        '<tool_call name="read">{}</tool_call>\n'
        '<tool_call name="read">{oops}</tool_call>\n'
        "```\n<tool_call name=\"read\">{\"path\": \"example\"}</tool_call>\n```\n"
    )
    r = parse_reply(text, tools)
    assert [(c["name"], c["arguments"]) for c in r.tool_calls] == [("read", {"path": "a.py"})]
    assert r.tool_calls[0]["id"].startswith("call_")
    assert len(r.errors) == 3
    assert any("unknown tool" in e for e in r.errors)
    assert any("missing required argument(s): path" in e for e in r.errors)
    assert any("Invalid JSON" in e for e in r.errors)
    assert r.text.startswith("Let me look.")
    assert '"path": "example"' in r.text  # fenced example stays as text


def _stream(text: str, size: int) -> tuple[str, NarrationStreamer]:
    s = NarrationStreamer()
    out = "".join(s.feed(text[i : i + size]) for i in range(0, len(text), size))
    return out, s


@pytest.mark.parametrize("size", [1, 3, 7, 100])
def test_narration_streamer_never_leaks_tags(size):
    tools = parse_request(_body([{"role": "user", "content": "x"}])).tools
    text = 'Checking <b> now.\n<tool_call name="read">{"path": "a"}</tool_call>\nafter'
    out, s = _stream(text, size)
    assert "<tool_call" not in out and "<tool_c" not in out
    assert out == "Checking <b> now.\n"
    narration = parse_reply(text, tools).text
    assert out + s.finish(narration) == narration


@pytest.mark.parametrize("size", [1, 2, 5])
def test_narration_streamer_releases_lookalikes(size):
    text = "a <tool_cabinet> b <tool"
    out, s = _stream(text, size)
    assert out == "a <tool_cabinet> b "  # trailing "<tool" is held until the end
    assert s.finish(text) == "<tool"


def test_fingerprint_ignores_ids_and_argument_formatting():
    a = [Message("user", "x"),
         Message("assistant", "Reading. ", tool_calls=[{"id": "1", "name": "read", "arguments": {"b": 1, "a": 2}}])]
    b = [Message("user", "x"),
         Message("assistant", "Reading.", tool_calls=[{"id": "zz", "name": "read", "arguments": {"a": 2, "b": 1}}])]
    assert fingerprint("s", [], a) == fingerprint("s", [], b)
    assert fingerprint("s", [], a) != fingerprint("other", [], a)


def test_session_cache_takes_once_and_evicts():
    evicted = []
    cache = SessionCache(max_entries=2, on_evict=evicted.append)
    cache.put("k1", "s1")
    cache.put("k2", "s2")
    cache.put("k3", "s3")
    assert evicted == ["s1"]
    assert cache.take("k2") == "s2"
    assert cache.take("k2") is None
    assert cache.drain() == ["s3"]


def test_resolve_reasoning_effort():
    auto = EFFORT_LEVELS[0]
    assert resolve_reasoning_effort("none", auto).slug == "off"
    assert resolve_reasoning_effort("xhigh", auto).slug == "high"
    assert resolve_reasoning_effort("medium", auto).slug == "medium"
    assert resolve_reasoning_effort(None, auto) is auto
    assert resolve_reasoning_effort("weird", auto) is auto


def test_session_cache_persists_and_expires(tmp_path):
    path = tmp_path / "sessions.json"
    cache = SessionCache(path=path)
    cache.put("k1", "s1")
    cache.put("k2", "s2")
    assert cache.take("k1") == "s1"
    assert path.stat().st_mode & 0o777 == 0o600

    reloaded = SessionCache(path=path)
    assert reloaded.take("k1") is None and reloaded.take("k2") == "s2"

    SessionCache(path=path).put("k3", "s3")
    evicted = []
    SessionCache(path=path, max_age=-1, on_evict=evicted.append)
    assert evicted == ["s3"]
    assert SessionCache(path=path).take("k3") is None


def test_session_cache_ignores_corrupt_file(tmp_path):
    path = tmp_path / "sessions.json"
    path.write_text("{nope")
    cache = SessionCache(path=path)
    cache.put("k", "s")
    assert SessionCache(path=path).take("k") == "s"


# --- invented tool results ----------------------------------------------------------

FAKE = (
    'Writing it.<tool_call name="write">{"path": "a.md", "content": "x </assistant> <tool_result>"}</tool_call>\n'
    '</assistant>\n<tool_result name="write">Successfully wrote to a.md</tool_result>\n'
    '<tool_call name="read">{"path": "a.md"}</tool_call> All done!'
)


def test_reply_cut_at_invented_tool_result():
    from aipass_cli.bridge import parse_reply

    p = parse_reply(FAKE, [])
    assert p.cut
    assert [c["name"] for c in p.tool_calls] == ["write"]  # the call made on a fake result is dropped
    assert p.tool_calls[0]["arguments"]["content"] == "x </assistant> <tool_result>"  # args untouched
    assert p.text.strip() == "Writing it."


def test_markers_in_code_fence_are_not_a_cut():
    from aipass_cli.bridge import parse_reply

    text = "The client replies like:\n```\n<tool_result name=\"read\">hi</tool_result>\n```\nThat's it."
    p = parse_reply(text, [])
    assert not p.cut and p.text == text


def test_streamer_never_emits_invented_turn():
    from aipass_cli.bridge import NarrationStreamer, parse_reply

    text = "Done, here is the result.\n</assistant>\n<tool_result name=\"x\">fake</tool_result> more"
    st = NarrationStreamer()
    out = "".join(st.feed(text[i : i + 3]) for i in range(0, len(text), 3))
    p = parse_reply(text, [])
    out += st.finish(p.text)
    assert out == p.text and "fake" not in out and "</assistant" not in out


# --- T3 delegate preference ---------------------------------------------------------


def _tool(name):
    return {"type": "function", "function": {"name": name, "description": name, "parameters": {"type": "object"}}}


def test_t3_delegate_hides_pi_subagent_tools():
    from aipass_cli.bridge import T3_DELEGATE_NOTE, parse_request, prefer_t3_delegate

    req = parse_request({"model": "auto", "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
                         "tools": [_tool("read"), _tool("subagent"), _tool("subagent_wait"), _tool("subagent_supervisor"), _tool("intercom"),
                                   _tool("mcp__t3-code__delegate_task")]})
    out = prefer_t3_delegate(req)
    assert [t.name for t in out.tools] == ["read", "mcp__t3-code__delegate_task"]
    assert out.system.startswith("sys") and T3_DELEGATE_NOTE in out.system
    assert prefer_t3_delegate(out) is out  # stable, so session fingerprints match across turns


def test_t3_delegate_untouched_outside_t3():
    from aipass_cli.bridge import parse_request, prefer_t3_delegate

    req = parse_request({"model": "auto", "messages": [{"role": "user", "content": "hi"}],
                         "tools": [_tool("read"), _tool("subagent")]})
    assert prefer_t3_delegate(req) is req


def test_trim_child_tools_only_for_t3_children():
    from aipass_cli.bridge import parse_request, trim_child_tools

    tools = [_tool("read"), _tool("intercom"), _tool("mcp__t3-code__t3_thread_launch"),
             _tool("mcp__t3-code__t3_environment_read"), _tool("mcp__t3-code__t3_thread_read"),
             _tool("mcp__t3-code__html_render")]
    child = parse_request({"model": "auto", "tools": tools, "messages": [
        {"role": "user", "content": '[kanban board]\n\n[T3 Code: the agent in T3 thread "t1" sent this message, not the user.]\n\ndo it'}]})
    out = trim_child_tools(child)
    assert [t.name for t in out.tools] == ["read", "mcp__t3-code__t3_thread_read", "mcp__t3-code__html_render"]
    assert trim_child_tools(out) is out  # stable across turns
    top = parse_request({"model": "auto", "tools": tools, "messages": [{"role": "user", "content": "hi"}]})
    assert trim_child_tools(top) is top


def test_client_read_timeout_is_separate():
    from aipass_cli.client import GeminiEnterpriseClient

    c = GeminiEnterpriseClient(stall_timeout=120.0)
    assert c._http.timeout.read == 120.0 and c._http.timeout.write == 300.0
    c.close()


def test_cut_off_call_detection():
    from aipass_cli.bridge import cut_off_call, join_continuation

    assert cut_off_call('hi <tool_call name="w">{"a": "x"}</tool_call>') is None
    assert cut_off_call("plain text") is None
    raw = 'hi <tool_call name="w">{"a": "x"}</tool_call> <tool_call name="w">{"a": "lo'
    start = cut_off_call(raw)
    assert raw[start:].startswith('<tool_call name="w">{"a": "lo')
    assert join_continuation(raw, 'ng"}</tool_call>', start).endswith('{"a": "long"}</tool_call>')
    redo = join_continuation(raw, ' <tool_call name="w">{"a": "new"}</tool_call>', start)
    assert redo.endswith('</tool_call> <tool_call name="w">{"a": "new"}</tool_call>') and "lo" not in redo[start:]


def test_preamble_asks_for_small_replies():
    from aipass_cli.bridge import BRIDGE_PREAMBLE

    assert "20,000 characters" in BRIDGE_PREAMBLE and "placeholder" in BRIDGE_PREAMBLE


def test_lone_backslash_and_raw_newline_parsed_without_repair():
    from aipass_cli.bridge import parse_reply

    raw = ('<tool_call name="bash">{"command": "grep -E \'\\d+\\.\\s\' a.txt"}</tool_call>'
           '<tool_call name="write">{"path": "a", "content": "line1\nline2\\n\\\\d"}</tool_call>')
    p = parse_reply(raw, [])
    assert p.errors == []
    assert p.tool_calls[0]["arguments"] == {"command": "grep -E '\\d+\\.\\s' a.txt"}
    assert p.tool_calls[1]["arguments"] == {"path": "a", "content": "line1\nline2\n\\d"}


def test_unfixable_json_still_reported():
    from aipass_cli.bridge import parse_reply

    p = parse_reply('<tool_call name="bash">{"command": "echo "hi""}</tool_call>', [])
    assert p.tool_calls == [] and "Invalid JSON" in p.errors[0]


def test_tools_reminder_only_on_user_turns_with_tools():
    from aipass_cli.bridge import TOOLS_REMINDER, Message, render_turn

    with_tools = parse_request(_body([{"role": "user", "content": "hi"}]))
    no_tools = parse_request({"model": "m", "messages": [{"role": "user", "content": "hi"}]})
    assert render_turn([Message("user", "go")], with_tools).endswith(TOOLS_REMINDER)
    assert TOOLS_REMINDER not in render_turn([Message("user", "go")], no_tools)
    tool_only = [Message("tool", "out", tool_call_id="c1", name="read")]
    assert TOOLS_REMINDER not in render_turn(tool_only, with_tools)


def test_preamble_rules_out_builtin_connectors():
    assert "connectors" in BRIDGE_PREAMBLE and "`gh`" in BRIDGE_PREAMBLE

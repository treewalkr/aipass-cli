from __future__ import annotations

from pathlib import Path

import pytest

from aipass_cli.agent import (
    AGENT_PREAMBLE,
    AgentConfig,
    AgentError,
    ToolCall,
    ToolResult,
    execute_tool,
    format_tool_results,
    parse_tool_calls,
    run_agent_turn,
)
from aipass_cli.models import EFFORT_LEVELS, resolve_effort
from aipass_cli.stream_parser import StreamEvent

READ_A = '<tool_call name="read">{"path": "a.txt"}</tool_call>'


# --- Step 1: protocol ---------------------------------------------------------


def test_parse_tool_calls_valid():
    calls = parse_tool_calls('<tool_call name="read">{"path": "a.py"}</tool_call> tail')
    assert calls == [ToolCall("read", {"path": "a.py"}, None)]


def test_parse_tool_calls_bad_json_and_unclosed():
    calls = parse_tool_calls('<tool_call name="read">{"path": }</tool_call>')
    assert len(calls) == 1
    assert calls[0].name == "read"
    assert calls[0].args == {}
    assert calls[0].error.startswith("Invalid JSON in tool_call: ")

    assert parse_tool_calls('<tool_call name="bash">{"command": "ls"}') == [
        ToolCall("parse_error", {}, "Unclosed <tool_call> tag")
    ]
    assert parse_tool_calls("no tags") == []


def test_parse_tool_calls_multiple_in_order():
    text = READ_A + "\nthen\n" + '<tool_call name="bash">{"command": "ls"}</tool_call>'
    assert [c.name for c in parse_tool_calls(text)] == ["read", "bash"]


def test_agent_config_defaults():
    cfg = AgentConfig()
    assert cfg.cwd == "."
    assert cfg.max_steps == 12
    assert cfg.auto_approve is False
    assert cfg.web_search is True
    assert cfg.effort is None


def test_agent_preamble_lists_tools():
    text = AGENT_PREAMBLE.replace("{cwd}", "/x")
    for needle in (
        "Working directory: /x",
        '<tool_call name="read">',
        "- write:",
        "- bash:",
        "</tool_call>",
        "write every reply in English",
    ):
        assert needle in text


# --- Step 2: tools --------------------------------------------------------------


def _write_lines(path: Path, n: int, width: int = 0) -> None:
    path.write_text("".join(f"{'x' * width if width else f'line {i}'}\n" for i in range(1, n + 1)))


def test_execute_tool_read_slice(tmp_path):
    _write_lines(tmp_path / "f.txt", 30)
    res = execute_tool(ToolCall("read", {"path": "f.txt", "offset": 10, "limit": 5}), tmp_path)
    lines = res.output.split("\n")
    assert len(lines) == 5
    assert lines[0].startswith("    10\t")
    assert res.is_error is False

    missing = execute_tool(ToolCall("read", {"path": "nope.txt"}), tmp_path)
    assert missing.output == f"File not found: {(tmp_path / 'nope.txt').resolve()}"
    assert missing.is_error is True

    bad = execute_tool(ToolCall("read", {"path": "f.txt", "offset": 0}), tmp_path)
    assert bad.output == "offset must be an integer >= 1"
    assert bad.is_error

    (tmp_path / "a.txt").write_text("hi\n")
    at = execute_tool(ToolCall("read", {"path": "@a.txt"}), tmp_path)
    assert at.output == "     1\thi"


def test_execute_tool_read_truncation(tmp_path):
    _write_lines(tmp_path / "big.txt", 2500)
    res = execute_tool(ToolCall("read", {"path": "big.txt"}), tmp_path)
    body, _, footer = res.output.rpartition("\n")
    assert len(body.split("\n")) == 2000
    assert footer == "[truncated: showed 2000 of 2500 lines]"

    _write_lines(tmp_path / "wide.txt", 100, width=1000)
    wide = execute_tool(ToolCall("read", {"path": "wide.txt"}), tmp_path)
    assert len(wide.output.encode()) <= 50100
    assert "truncated" in wide.output

    _write_lines(tmp_path / "f.txt", 30)
    empty = execute_tool(ToolCall("read", {"path": "f.txt", "offset": 999}), tmp_path)
    assert empty.output == "(no lines at offset 999; file has 30 lines)"


def test_execute_tool_write_approval(tmp_path):
    call = ToolCall("write", {"path": "out.txt", "content": "hello"})
    denied = execute_tool(call, tmp_path)
    assert denied.output == "Denied by user: write requires approval"
    assert denied.is_error
    assert not (tmp_path / "out.txt").exists()

    ok = execute_tool(call, tmp_path, auto_approve=True)
    assert ok.output == f"Wrote 5 bytes to {(tmp_path / 'out.txt').resolve()}"
    assert (tmp_path / "out.txt").read_text() == "hello"


def test_execute_tool_bash(tmp_path):
    ok = execute_tool(
        ToolCall("bash", {"command": "echo hi && echo err >&2"}), tmp_path, auto_approve=True
    )
    assert "hi" in ok.output and "err" in ok.output and "[exit 0]" in ok.output
    assert ok.is_error is False

    fail = execute_tool(ToolCall("bash", {"command": "exit 3"}), tmp_path, auto_approve=True)
    assert "[exit 3]" in fail.output
    assert fail.is_error is True

    long = execute_tool(ToolCall("bash", {"command": "seq 1 3000"}), tmp_path, auto_approve=True)
    assert "kept the last 2000 of 3003 lines" in long.output

    denied = execute_tool(
        ToolCall("bash", {"command": "touch x"}), tmp_path, approve=lambda call, warning: False
    )
    assert denied.output == "Denied by user: bash requires approval"


def test_execute_tool_unknown_and_missing_args(tmp_path):
    assert execute_tool(ToolCall("frobnicate", {}), tmp_path).output == "Unknown tool: frobnicate"
    missing = execute_tool(ToolCall("read", {}), tmp_path)
    assert missing.output == "Missing required argument: path"
    assert missing.is_error
    boom = execute_tool(ToolCall("read", {"path": "a"}, "boom"), tmp_path)
    assert boom.output == "boom"
    assert boom.is_error is True


# --- Step 3: loop -------------------------------------------------------------------


def test_format_tool_results():
    out = format_tool_results([ToolResult("read", "ok"), ToolResult("bash", "boom", True)])
    assert out == (
        '<tool_result name="read">ok</tool_result>\n\n'
        '<tool_result name="bash" is_error="true">boom</tool_result>'
    )


@pytest.fixture
def a_txt(tmp_path):
    (tmp_path / "a.txt").write_text("hi\n")
    return tmp_path


def test_run_agent_turn_loops_until_no_tool_call(a_txt, fake_client_factory):
    client = fake_client_factory([READ_A, "The file says hi"])()
    result = run_agent_turn(
        client,
        "what is in a.txt?",
        config=AgentConfig(cwd=str(a_txt), auto_approve=True),
        session_name="s",
    )
    assert result.steps == 2
    assert result.final_text == "The file says hi"
    assert result.tool_calls == [ToolCall("read", {"path": "a.txt"})]
    assert client.prompts[0].startswith("You are connected to a local coding-agent client")
    assert client.prompts[0].endswith("Task: what is in a.txt?")
    assert client.prompts[1] == '<tool_result name="read">     1\thi</tool_result>'


def test_run_agent_turn_stops_at_max_steps(a_txt, fake_client_factory):
    client = fake_client_factory([READ_A])()
    result = run_agent_turn(
        client, "loop", config=AgentConfig(cwd=str(a_txt), max_steps=3), session_name="s"
    )
    assert result.steps == 3
    assert len(client.prompts) == 3
    assert len(result.tool_calls) == 2
    assert result.final_text.endswith("[agent stopped: max steps (3) reached]")


def test_run_agent_turn_propagates_stream_error(tmp_path, fake_client_factory):
    client = fake_client_factory([StreamEvent(kind="error", text="boom")])()
    with pytest.raises(AgentError, match="boom"):
        run_agent_turn(client, "x", config=AgentConfig(cwd=str(tmp_path)), session_name="s")


def test_run_agent_turn_emits_events(a_txt, fake_client_factory):
    client = fake_client_factory(["I'll read it.\n" + READ_A, "done"])()
    events: list[StreamEvent] = []
    run_agent_turn(
        client,
        "x",
        config=AgentConfig(cwd=str(a_txt)),
        session_name="s",
        on_event=events.append,
    )
    assert [e.kind for e in events] == ["agent_step", "agent_narration", "agent_tool", "agent_step"]
    assert [e.text for e in events] == [
        "Step 1/12",
        "I'll read it.",
        'read {"path": "a.txt"}',
        "Step 2/12",
    ]


def test_run_agent_turn_feeds_denial_back(tmp_path, fake_client_factory):
    client = fake_client_factory(['<tool_call name="bash">{"command": "touch x"}</tool_call>', "ok"])()
    run_agent_turn(
        client,
        "x",
        config=AgentConfig(cwd=str(tmp_path)),
        session_name="s",
        approve=lambda call, warning: False,
    )
    assert client.prompts[1] == (
        '<tool_result name="bash" is_error="true">'
        "Denied by user: bash requires approval</tool_result>"
    )


def test_run_agent_turn_passes_request_options(tmp_path, fake_client_factory):
    client = fake_client_factory(["done"])()
    run_agent_turn(
        client,
        "x",
        config=AgentConfig(
            cwd=str(tmp_path),
            web_search=True,
            model_id="gemini-4-neon",
            effort=resolve_effort("high"),
        ),
        session_name="s",
    )
    assert client.calls[0] == {
        "session_name": "s",
        "model_id": "gemini-4-neon",
        "web_search": True,
        "effort": EFFORT_LEVELS[5],
    }

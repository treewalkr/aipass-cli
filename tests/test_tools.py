from __future__ import annotations

import json

from aipass_cli.agent import (
    AGENT_PREAMBLE,
    ToolCall,
    _scan_tool_calls,
    _strip_spans,
    execute_tool,
    parse_tool_calls,
)


def _tag(name: str, args: dict) -> str:
    return f'<tool_call name="{name}">{json.dumps(args)}</tool_call>'


# --- parser hardening -----------------------------------------------------------


def test_close_tag_inside_json_string_does_not_end_the_call():
    content = 'example: <tool_call name="read">{"path": "x"}</tool_call> done'
    calls = parse_tool_calls(_tag("write", {"path": "doc.md", "content": content}))
    assert calls == [ToolCall("write", {"path": "doc.md", "content": content})]


def test_tags_inside_code_fences_are_ignored():
    text = (
        "Here is how a call looks:\n"
        "```\n"
        '<tool_call name="bash">{"command": "rm -rf /"}</tool_call>\n'
        "```\n"
        "Done."
    )
    assert parse_tool_calls(text) == []


def test_real_call_after_a_fence_still_runs():
    text = "```\nexample\n```\n" + _tag("read", {"path": "a.txt"})
    assert parse_tool_calls(text) == [ToolCall("read", {"path": "a.txt"})]


def test_extra_text_after_json_is_an_error():
    calls = parse_tool_calls('<tool_call name="read">{"path": "a"} oops</tool_call>')
    assert calls[0].error == "Invalid JSON in tool_call: extra text after the JSON object"


def test_valid_json_without_close_tag_is_unclosed():
    assert parse_tool_calls('<tool_call name="read">{"path": "a"}') == [
        ToolCall("parse_error", {}, "Unclosed <tool_call> tag")
    ]


def test_bad_call_does_not_swallow_the_next_one():
    text = '<tool_call name="read">{bad}</tool_call>\n' + _tag("glob", {"pattern": "*.py"})
    calls = parse_tool_calls(text)
    assert [c.name for c in calls] == ["read", "glob"]
    assert calls[0].error and calls[1].error is None


def test_strip_spans_removes_tags_for_narration():
    text = "Let me look.\n" + _tag("read", {"path": "a"}) + "\nThen this."
    spans = [(a, b) for _, a, b in _scan_tool_calls(text)]
    assert _strip_spans(text, spans).split() == ["Let", "me", "look.", "Then", "this."]


def test_preamble_lists_new_tools():
    for needle in ("- edit:", "- grep:", "- glob:", "Prefer edit over write"):
        assert needle in AGENT_PREAMBLE


# --- edit -------------------------------------------------------------------------------


def test_edit_replaces_unique_string(tmp_path):
    f = tmp_path / "app.py"
    f.write_text("def a():\n    return 1\n")
    call = ToolCall("edit", {"path": "app.py", "old_string": "return 1", "new_string": "return 2"})
    res = execute_tool(call, tmp_path, auto_approve=True)
    assert res.is_error is False
    assert res.output == f"Edited {f.resolve()}: replaced 1 occurrence"
    assert f.read_text() == "def a():\n    return 2\n"


def test_edit_needs_approval(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    call = ToolCall("edit", {"path": "a.txt", "old_string": "x", "new_string": "y"})
    res = execute_tool(call, tmp_path)
    assert res.output == "Denied by user: edit requires approval"
    assert (tmp_path / "a.txt").read_text() == "x"


def test_edit_errors(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("x = 1\nx = 1\n")

    def run(**args):
        return execute_tool(ToolCall("edit", {"path": "a.txt", **args}), tmp_path, auto_approve=True)

    assert "not found" in run(old_string="y = 2", new_string="z").output
    many = run(old_string="x = 1", new_string="x = 2")
    assert many.is_error and "occurs 2 times" in many.output
    assert f.read_text() == "x = 1\nx = 1\n"
    assert run(old_string="", new_string="a").output.startswith("old_string must not be empty")
    assert run(old_string="x", new_string="x").output == "old_string and new_string are identical"
    assert run(old_string="x", new_string="y", replace_all="yes").output == (
        "replace_all must be a boolean"
    )

    every = run(old_string="x = 1", new_string="x = 2", replace_all=True)
    assert every.output.endswith("replaced 2 occurrences")
    assert f.read_text() == "x = 2\nx = 2\n"

    missing = execute_tool(
        ToolCall("edit", {"path": "nope.txt", "old_string": "a", "new_string": "b"}),
        tmp_path,
        auto_approve=True,
    )
    assert missing.output.startswith("File not found:")


# --- grep ---------------------------------------------------------------------------------


def _tree(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("import os\ndef main():\n    TODO = 1\n")
    (tmp_path / "src" / "util.py").write_text("# todo: later\n")
    (tmp_path / "README.md").write_text("TODO list\n")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "lib.py").write_text("TODO hidden\n")
    (tmp_path / "blob.bin").write_bytes(b"TODO\x00\x01")


def test_grep_finds_matches_and_skips_noise(tmp_path):
    _tree(tmp_path)
    res = execute_tool(ToolCall("grep", {"pattern": "TODO"}), tmp_path)
    assert res.is_error is False
    assert res.output.splitlines() == ["README.md:1:TODO list", "src/app.py:3:    TODO = 1"]

    ci = execute_tool(
        ToolCall("grep", {"pattern": "todo", "ignore_case": True, "glob": "*.py"}), tmp_path
    )
    assert ci.output.splitlines() == ["src/app.py:3:    TODO = 1", "src/util.py:1:# todo: later"]

    scoped = execute_tool(ToolCall("grep", {"pattern": "import", "path": "src"}), tmp_path)
    assert scoped.output == "src/app.py:1:import os"


def test_grep_edge_cases(tmp_path):
    _tree(tmp_path)
    assert execute_tool(ToolCall("grep", {"pattern": "zzz"}), tmp_path).output == "No matches."
    bad = execute_tool(ToolCall("grep", {"pattern": "("}), tmp_path)
    assert bad.is_error and bad.output.startswith("Invalid regular expression")

    (tmp_path / "many.txt").write_text("hit\n" * 250)
    many = execute_tool(ToolCall("grep", {"pattern": "hit"}), tmp_path)
    assert len(many.output.splitlines()) == 201
    assert "showed 200 of 250 matches" in many.output


# --- glob ---------------------------------------------------------------------------------


def test_glob_lists_files(tmp_path):
    _tree(tmp_path)
    res = execute_tool(ToolCall("glob", {"pattern": "**/*.py"}), tmp_path)
    assert res.output.splitlines() == ["src/app.py", "src/util.py"]  # .venv skipped
    scoped = execute_tool(ToolCall("glob", {"pattern": "*.py", "path": "src"}), tmp_path)
    assert scoped.output.splitlines() == ["src/app.py", "src/util.py"]
    assert execute_tool(ToolCall("glob", {"pattern": "*.rs"}), tmp_path).output == (
        "No files matched."
    )
    escape = execute_tool(ToolCall("glob", {"pattern": "../*"}), tmp_path)
    assert escape.is_error


def test_read_only_tools_need_no_approval(tmp_path):
    _tree(tmp_path)
    for call in (
        ToolCall("grep", {"pattern": "TODO"}),
        ToolCall("glob", {"pattern": "*.md"}),
        ToolCall("read", {"path": "README.md"}),
    ):
        assert not execute_tool(call, tmp_path, approve=lambda c, w: False).is_error

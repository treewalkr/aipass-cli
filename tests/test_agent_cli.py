from __future__ import annotations

import io
import sys

import pytest

import aipass_cli.cli as cli
from aipass_cli.models import EFFORT_LEVELS

READ_A = '<tool_call name="read">{"path": "a.txt"}</tool_call>'
SESSION = "collections/default/sessions/1"


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    (tmp_path / "a.txt").write_text("hi\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    return tmp_path


@pytest.fixture
def use_fake(monkeypatch, fake_client_factory):
    def install(script):
        fake = fake_client_factory(script)
        monkeypatch.setattr(cli, "GeminiEnterpriseClient", fake)
        return fake

    return install


def test_main_agent_oneshot_runs_tool_loop(workdir, use_fake, capsys):
    fake = use_fake([READ_A, "The file says hi"])
    argv = ["-p", "what is in a.txt?", "--yes", "--max-steps", "5", "-e", "low"]
    assert cli.main(argv) == 0
    out = capsys.readouterr()
    assert "The file says hi" in out.out
    assert '[tool] read {"path": "a.txt"}' in out.err
    inst = fake.instances[0]
    assert "what is in a.txt?" in inst.prompts[0]
    assert inst.calls[0]["effort"] == EFFORT_LEVELS[3]
    assert inst.deleted == [SESSION]

    assert cli.main(argv + ["--keep-session"]) == 0
    assert fake.instances[1].deleted == []


def test_main_agent_oneshot_denies_without_yes(workdir, use_fake):
    fake = use_fake(
        ['<tool_call name="write">{"path": "out.txt", "content": "x"}</tool_call>', "ok"]
    )
    assert cli.main(["-p", "write it", "--max-steps", "5"]) == 0
    assert "Denied by user: write requires approval" in fake.instances[0].prompts[1]
    assert not (workdir / "out.txt").exists()


def test_main_plain_oneshot_with_no_agent(workdir, use_fake):
    fake = use_fake(["hello"])
    assert cli.main(["--no-agent", "-p", "hi"]) == 0
    inst = fake.instances[0]
    assert inst.prompts == ["hi"]
    assert inst.calls[0]["web_search"] is True
    assert inst.calls[0]["effort"] == EFFORT_LEVELS[0]

    assert cli.main(["--no-agent", "-p", "hi", "--no-web"]) == 0
    assert fake.instances[1].calls[0]["web_search"] is False


def test_main_repl_agent_commands(workdir, use_fake, monkeypatch, capsys):
    fake = use_fake([READ_A, "The file says hi"])
    lines = [
        "/max-steps x",
        "/max-steps 3",
        "/web",
        "/effort high",
        "what is in a.txt?",
        "/agent",
        "/agent",
    ]

    class FakePromptSession:
        def __init__(self, *a, **kw):
            self._lines = list(lines)

        def prompt(self, *a, **kw):
            if not self._lines:
                raise EOFError
            return self._lines.pop(0)

    monkeypatch.setattr(cli, "PromptSession", FakePromptSession)
    monkeypatch.setattr(cli, "HISTORY_FILE", workdir / "history")

    assert cli.main([]) == 0
    out = capsys.readouterr().out
    assert "Agent: on" in out
    for needle in (
        "Agent mode on",
        "Usage: /max-steps <n>",
        "Max steps set to 3",
        "The file says hi",
        "Agent mode off.",
    ):
        assert needle in out
    calls = fake.instances[0].calls
    assert len(calls) == 2
    for call in calls:
        assert call["session_name"] == SESSION
        assert call["web_search"] is False
        assert call["effort"] == EFFORT_LEVELS[5]


def test_main_repl_no_agent_starts_in_plain_chat(workdir, use_fake, monkeypatch, capsys):
    fake = use_fake(["hello"])

    class FakePromptSession:
        def __init__(self, *a, **kw):
            self._lines = ["hi"]

        def prompt(self, *a, **kw):
            if not self._lines:
                raise EOFError
            return self._lines.pop(0)

    monkeypatch.setattr(cli, "PromptSession", FakePromptSession)
    monkeypatch.setattr(cli, "HISTORY_FILE", workdir / "history")
    assert cli.main(["--no-agent"]) == 0
    assert "Agent: off" in capsys.readouterr().out
    assert fake.instances[0].prompts == ["hi"]


def test_main_rejects_non_positive_max_steps(workdir, use_fake, capsys):
    fake = use_fake(["unused"])
    assert cli.main(["-p", "x", "--max-steps", "0"]) == 2
    assert "--max-steps must be >= 1" in capsys.readouterr().out
    assert fake.instances == []


def _toolbar_plain(state, width=100) -> str:
    return "".join(text for _, text in cli._toolbar_text(state, width))


def test_toolbar_shows_mode_model_and_effort():
    from rich.console import Console

    from aipass_cli.models import DEFAULT_MODELS

    state = cli.ChatState(client=None, console=Console(), agent_mode=True)
    state.current_model = DEFAULT_MODELS[2]
    state.effort = EFFORT_LEVELS[5]
    line = _toolbar_plain(state)
    assert line.startswith("▸▸ agent mode on (shift+tab to toggle) · web on")
    assert line.rstrip().endswith("Gemini 4 Hydrogen · ◐ high · /effort")
    assert len(line) == 99  # padded to the terminal width, minus one column

    state.agent_mode = False
    state.web_search = False
    assert _toolbar_plain(state).startswith("▸▸ plain chat (shift+tab to toggle) · web off")


def test_shift_tab_toggles_agent_mode():
    from types import SimpleNamespace

    from prompt_toolkit.keys import Keys
    from rich.console import Console

    state = cli.ChatState(client=None, console=Console(), agent_mode=True)
    kb = cli._make_key_bindings(state)
    bindings = kb.get_bindings_for_keys((Keys.BackTab,))
    assert len(bindings) == 1
    event = SimpleNamespace(app=SimpleNamespace(invalidate=lambda: None))
    bindings[0].handler(event)
    assert state.agent_mode is False
    bindings[0].handler(event)
    assert state.agent_mode is True


# --- permissions (#5) ------------------------------------------------------------

WRITE_B = '<tool_call name="write">{"path": "b.txt", "content": "x"}</tool_call>'


def _repl(monkeypatch, workdir, lines):
    class FakePromptSession:
        def __init__(self, *a, **kw):
            self._lines = list(lines)

        def prompt(self, *a, **kw):
            if not self._lines:
                raise EOFError
            return self._lines.pop(0)

    monkeypatch.setattr(cli, "PromptSession", FakePromptSession)
    monkeypatch.setattr(cli, "HISTORY_FILE", workdir / "history")


def test_read_only_flag_refuses_writes(workdir, use_fake):
    fake = use_fake([WRITE_B, "ok"])
    assert cli.main(["-p", "write it", "--yes", "--read-only"]) == 0
    prompts = fake.instances[0].prompts
    assert "Read-only mode is on" in prompts[0]
    assert "read-only mode is on, so write is not available" in prompts[1]
    assert not (workdir / "b.txt").exists()


def test_repl_allow_disallow_and_read_only(workdir, use_fake, monkeypatch, capsys, isolated_settings):
    use_fake(["unused"])
    _repl(monkeypatch, workdir, [
        "/allow", "/allow uv  run pytest", "/allow", "/disallow uv run pytest",
        "/disallow nope", "/read-only", "/read-only",
    ])
    assert cli.main([]) == 0
    out = capsys.readouterr().out
    assert "built in: ls, pwd, cat" in out
    assert "saved:    none" in out
    assert "Saved: commands starting with uv run pytest" in out
    assert "saved:    uv run pytest" in out
    assert "Removed uv run pytest." in out
    assert "No saved rule 'nope'" in out
    assert "Read-only mode on" in out and "Read-only mode off." in out
    import json
    assert json.loads(isolated_settings.read_text())["bash_allow"] == []


def test_saved_allow_rule_is_used(workdir, use_fake, isolated_settings):
    import json
    isolated_settings.write_text(json.dumps({"bash_allow": ["touch"]}))
    fake = use_fake(['<tool_call name="bash">{"command": "touch made.txt"}</tool_call>', "ok"])
    assert cli.main(["-p", "make it"]) == 0  # no --yes and no TTY, yet it runs
    assert (workdir / "made.txt").exists()
    assert "[exit 0]" in fake.instances[0].prompts[1]


def _tty_answers(monkeypatch, *answers):
    replies = list(answers)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda *a: replies.pop(0))


def test_approver_answers(workdir, monkeypatch, capsys):
    from aipass_cli.agent import ToolCall

    approve = cli._make_approver()
    call = ToolCall("bash", {"command": "touch x"})
    _tty_answers(monkeypatch, "y", "a", "n", "")
    assert approve(call, "") is True
    assert approve(call, "") == "always"
    assert approve(call, "") is False
    assert approve(call, "") is False
    err = capsys.readouterr().err
    assert "bash: touch x" in err
    assert "a = always allow this exact command this session" in err


def test_approver_warning_has_no_always(workdir, monkeypatch, capsys):
    from aipass_cli.agent import ToolCall

    approve = cli._make_approver()
    _tty_answers(monkeypatch, "a", "y")
    call = ToolCall("bash", {"command": "rm -rf build"})
    assert approve(call, "destructive: rm -r/-f deletes files without asking") is False
    assert approve(call, "destructive: rm -r/-f deletes files without asking") is True
    err = capsys.readouterr().err
    assert "⚠ destructive: rm -r/-f" in err
    assert "Allow? [y/N] " in err and "always" not in err


def test_approver_scope_text_for_edits(workdir, monkeypatch, capsys):
    from aipass_cli.agent import ToolCall

    _tty_answers(monkeypatch, "a")
    assert cli._make_approver()(ToolCall("write", {"path": "b.txt", "content": "x"}), "") == "always"
    assert "always allow every write this session" in capsys.readouterr().err


def test_toolbar_shows_read_only():
    state = cli.ChatState(client=None, console=None, agent_mode=True, read_only=True)
    text = "".join(t for _, t in cli._toolbar_text(state, 120))
    assert "agent mode on (read-only)" in text

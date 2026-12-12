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
    argv = ["--agent", "-p", "what is in a.txt?", "--yes", "--max-steps", "5", "-e", "low"]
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
    assert cli.main(["--agent", "-p", "write it", "--max-steps", "5"]) == 0
    assert "Denied by user: write requires approval" in fake.instances[0].prompts[1]
    assert not (workdir / "out.txt").exists()


def test_main_plain_oneshot_unchanged(workdir, use_fake):
    fake = use_fake(["hello"])
    assert cli.main(["-p", "hi"]) == 0
    inst = fake.instances[0]
    assert inst.prompts == ["hi"]
    assert inst.calls[0]["web_search"] is True
    assert inst.calls[0]["effort"] == EFFORT_LEVELS[0]

    assert cli.main(["-p", "hi", "--no-web"]) == 0
    assert fake.instances[1].calls[0]["web_search"] is False


def test_main_repl_agent_commands(workdir, use_fake, monkeypatch, capsys):
    fake = use_fake([READ_A, "The file says hi"])
    lines = [
        "/agent",
        "/max-steps x",
        "/max-steps 3",
        "/web",
        "/effort high",
        "what is in a.txt?",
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


def test_main_rejects_non_positive_max_steps(workdir, use_fake, capsys):
    fake = use_fake(["unused"])
    assert cli.main(["--agent", "-p", "x", "--max-steps", "0"]) == 2
    assert "--max-steps must be >= 1" in capsys.readouterr().out
    assert fake.instances == []

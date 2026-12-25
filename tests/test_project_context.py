"""AGENTS.md / CLAUDE.md in ge agent mode, and the warning before a login runs out."""

from __future__ import annotations

import io
import sys
import time

import httpx
import pytest
from rich.console import Console

from aipass_cli import auth, cli, project_context
from aipass_cli.models import DEFAULT_MODELS
from aipass_cli.project_context import load_context_files, render_context
from aipass_cli.server import Bridge, ServerState, make_server


@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = tmp_path / "home" / "repo"
    (root / ".git").mkdir(parents=True)
    (root / "pkg").mkdir()
    (tmp_path / "home" / "AGENTS.md").write_text("OUTSIDE")
    monkeypatch.chdir(root)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    return root


# --- which files -------------------------------------------------------------------


def test_one_file_per_directory_from_the_repo_root_down(repo):
    (repo / "AGENTS.md").write_text("root rules")
    (repo / "CLAUDE.md").write_text("same rules for claude")
    (repo / "pkg" / "CLAUDE.md").write_text("pkg rules")
    files = load_context_files(repo / "pkg")
    assert [(f.label, f.text) for f in files] == [("AGENTS.md", "root rules"), ("pkg/CLAUDE.md", "pkg rules")]


def test_outside_a_repository_only_the_current_directory_counts(tmp_path):
    (tmp_path / "AGENTS.md").write_text("parent")
    (tmp_path / "sub").mkdir()
    assert load_context_files(tmp_path / "sub") == []
    (tmp_path / "sub" / "AGENTS.md").write_text("here")
    assert [f.text for f in load_context_files(tmp_path / "sub")] == ["here"]


def test_linked_and_empty_files(repo, tmp_path):
    (repo / "AGENTS.md").write_text("rules")
    (repo / "pkg" / "CLAUDE.md").symlink_to(repo / "AGENTS.md")
    assert len(load_context_files(repo / "pkg")) == 1  # the same file is sent once
    (repo / "AGENTS.md").write_text("\n")
    assert load_context_files(repo) == [] and render_context([]) == ""


def test_a_link_to_a_secret_file_is_never_loaded(repo, tmp_path):
    (tmp_path / "id_rsa").write_text("PRIVATE KEY")
    (repo / "AGENTS.md").symlink_to(tmp_path / "id_rsa")
    assert load_context_files(repo) == []


def test_long_files_are_cut(repo, monkeypatch):
    monkeypatch.setattr(project_context, "MAX_CONTEXT_BYTES", 10)
    (repo / "AGENTS.md").write_text("0123456789abc")
    assert load_context_files(repo)[0].text.startswith("0123456789\n[truncated: AGENTS.md")


# --- ge agent mode -----------------------------------------------------------------


def run_ge(monkeypatch, factory, *extra):
    fake = factory(["done"])
    monkeypatch.setattr(cli, "GeminiEnterpriseClient", fake)
    assert cli.main(["-p", "task", *extra]) == 0
    return fake.instances[0].prompts[0]


def test_oneshot_agent_sends_the_instructions(repo, monkeypatch, fake_client_factory, capsys):
    (repo / "AGENTS.md").write_text("use tabs")
    prompt = run_ge(monkeypatch, fake_client_factory)
    assert prompt.count("use tabs") == 1 and "OUTSIDE" not in prompt
    assert prompt.index("use tabs") < prompt.index("Task: task")
    assert "[context] AGENTS.md" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--no-context-files", "--no-agent"])
def test_instructions_can_be_turned_off(repo, monkeypatch, fake_client_factory, flag):
    (repo / "AGENTS.md").write_text("use tabs")
    assert "use tabs" not in run_ge(monkeypatch, fake_client_factory, flag)


def test_interactive_sends_them_once_per_session_and_again_when_changed(repo, fake_client_factory):
    (repo / "AGENTS.md").write_text("use tabs")
    client = fake_client_factory(["done"])()
    state = cli.ChatState(client=client, console=Console(file=io.StringIO()), save_transcripts=False)
    for _ in range(2):
        cli._stream_agent_turn(state, "task")
    (repo / "AGENTS.md").write_text("use spaces")
    cli._stream_agent_turn(state, "task")
    state.session_name = "collections/default/sessions/other"
    cli._stream_agent_turn(state, "task")
    assert ["use tabs" in p for p in client.prompts] == [True, False, False, False]
    assert ["use spaces" in p for p in client.prompts] == [False, False, True, True]


# --- pi and T3 Code go through ge-serve, and send these files themselves -----------


def serve_once(client, path, body=None):
    import threading

    bridge = Bridge(client, list(DEFAULT_MODELS))
    httpd = make_server(ServerState(bridge, api_key=None, allow_any_host=False, context_window=1, max_tokens=1),
                        "127.0.0.1", 0)
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{httpd.server_address[1]}{path}"
        return httpx.post(url, json=body) if body else httpx.get(url)
    finally:
        httpd.shutdown()
        httpd.server_close()
        bridge.close()


def test_ge_serve_never_adds_project_files(repo, fake_client_factory):
    (repo / "AGENTS.md").write_text("use tabs")
    client = fake_client_factory(["ok"])()
    system = '<project_instructions path="AGENTS.md">use tabs</project_instructions>'
    body = {"model": "auto", "messages": [{"role": "system", "content": system}, {"role": "user", "content": "hi"}]}
    assert serve_once(client, "/v1/chat/completions", body).status_code == 200
    assert client.prompts[0].count("use tabs") == 1  # pi's own copy, and no second one


# --- login warning -----------------------------------------------------------------


def login(tmp_path, seconds, cookies=None):
    expires = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + seconds))
    manager = auth.AuthManager(tmp_path / "auth.json")
    cookies = {name: "x" for name in auth.LOGIN_COOKIES} if cookies is None else cookies
    manager.save_cached(auth.AuthState("https://x", "us", "c", "1", "k", "kid", expires, expires,
                                       cookies=cookies, login_expires=expires))
    return manager


def test_login_warning_only_near_the_end(tmp_path):
    assert auth.login_warning(login(tmp_path, 5 * 3600).login_seconds_left()) == ""
    assert "runs out in about 45 min" in auth.login_warning(login(tmp_path, 45 * 60).login_seconds_left())
    assert "has run out" in auth.login_warning(login(tmp_path, -60).login_seconds_left())
    assert auth.login_warning(login(tmp_path, 60, cookies={}).login_seconds_left()) == ""


def test_health_and_toolbar_carry_the_warning(tmp_path, fake_client_factory):
    client = fake_client_factory(["ok"])()
    assert serve_once(client, "/health").json()["login_warning"] == ""  # expiry unknown
    client.auth = auth.LockedAuth(login(tmp_path, 45 * 60))
    assert "ge login" in serve_once(client, "/health").json()["login_warning"]
    state = cli.ChatState(client=client, console=Console(file=io.StringIO()))
    assert "login ends in 45 min" in "".join(t for _, t in cli._toolbar_text(state, 120))
    client.auth = login(tmp_path, 5 * 3600)
    assert "login" not in "".join(t for _, t in cli._toolbar_text(state, 120))

from __future__ import annotations

import io
import json
import sys

import aipass_cli.cli as cli
from aipass_cli.models import EFFORT_LEVELS, DEFAULT_MODELS
from aipass_cli.settings import load_settings, save_settings


def test_load_and_save_settings(tmp_path):
    path = tmp_path / "sub" / "settings.json"
    assert load_settings(path) == {}
    save_settings(path, model="gemini-4-neon")
    save_settings(path, effort="high")
    assert load_settings(path) == {"model": "gemini-4-neon", "effort": "high"}

    path.write_text("not json")
    assert load_settings(path) == {}
    path.write_text("[1, 2]")
    assert load_settings(path) == {}


def _install(monkeypatch, fake_client_factory, models, lines):
    fake = fake_client_factory(["hello"])
    fake.list_models = lambda self: list(models)
    monkeypatch.setattr(cli, "GeminiEnterpriseClient", fake)

    class FakePromptSession:
        def __init__(self, *a, **kw):
            self._lines = list(lines)

        def prompt(self, *a, **kw):
            if not self._lines:
                raise EOFError
            return self._lines.pop(0)

    monkeypatch.setattr(cli, "PromptSession", FakePromptSession)
    return fake


def test_repl_remembers_model_and_effort(
    tmp_path, monkeypatch, fake_client_factory, isolated_settings
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    monkeypatch.setattr(cli, "HISTORY_FILE", tmp_path / "history")

    # First run: switch model and effort in the chat; both are saved.
    _install(monkeypatch, fake_client_factory, DEFAULT_MODELS, ["/model neon", "/effort high"])
    assert cli.main(["--no-agent"]) == 0
    assert json.loads(isolated_settings.read_text()) == {
        "model": "gemini-4-neon",
        "effort": "high",
    }

    # Second run: a one-shot picks the saved model and effort up.
    fake = _install(monkeypatch, fake_client_factory, DEFAULT_MODELS, [])
    assert cli.main(["--no-agent", "-p", "hi"]) == 0
    call = fake.instances[0].calls[0]
    assert call["model_id"] == "gemini-4-neon"
    assert call["effort"] == EFFORT_LEVELS[5]

    # Flags override for one run without changing what is saved.
    fake = _install(monkeypatch, fake_client_factory, DEFAULT_MODELS, [])
    assert cli.main(["--no-agent", "-p", "hi", "-m", "3.5-flash", "-e", "low"]) == 0
    call = fake.instances[0].calls[0]
    assert call["model_id"] == "gemini-3.5-flash"
    assert call["effort"] == EFFORT_LEVELS[3]
    assert json.loads(isolated_settings.read_text())["model"] == "gemini-4-neon"


def test_saved_model_missing_from_catalog_falls_back(
    tmp_path, monkeypatch, fake_client_factory, isolated_settings
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    isolated_settings.write_text(json.dumps({"model": "gemini-retired", "effort": "bogus"}))
    fake = _install(monkeypatch, fake_client_factory, DEFAULT_MODELS, [])
    assert cli.main(["--no-agent", "-p", "hi"]) == 0
    call = fake.instances[0].calls[0]
    assert call["model_id"] == ""
    assert call["effort"] == EFFORT_LEVELS[0]

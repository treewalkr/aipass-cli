import io

import pytest
from rich.console import Console

from aipass_cli.cli import ChatState, SlashCompleter, _build_parser, _handle_slash_command
from aipass_cli.client import GeminiEnterpriseClient
from aipass_cli.models import (
    EFFORT_LEVELS,
    build_thinking_config,
    resolve_effort,
)


def test_resolve_effort_variants():
    assert resolve_effort("auto").slug == "auto"
    assert resolve_effort("default").slug == "auto"
    assert resolve_effort("1").slug == "auto"
    assert resolve_effort("off").slug == "off"
    assert resolve_effort("none").slug == "off"
    assert resolve_effort("2").slug == "off"
    assert resolve_effort("min").slug == "minimal"
    assert resolve_effort("minimal").slug == "minimal"
    assert resolve_effort("low").slug == "low"
    assert resolve_effort("lo").slug == "low"
    assert resolve_effort("med").slug == "medium"
    assert resolve_effort("medium").slug == "medium"
    assert resolve_effort("high").slug == "high"
    assert resolve_effort("h").slug == "high"
    assert resolve_effort("6").slug == "high"

    # Ambiguous single-letter prefix ("m" matches minimal & medium) and invalid inputs
    assert resolve_effort("m") is None
    assert resolve_effort("0") is None
    assert resolve_effort("99") is None
    assert resolve_effort("ultra") is None
    assert resolve_effort("") is None


def test_build_thinking_config():
    assert build_thinking_config(None) is None
    assert build_thinking_config("") is None
    assert build_thinking_config("auto") is None
    assert build_thinking_config("default") is None
    assert build_thinking_config("off") == {"thinkingBudget": 0}
    assert build_thinking_config("minimal") == {"thinkingLevel": "MINIMAL"}
    assert build_thinking_config("low") == {"thinkingLevel": "LOW"}
    assert build_thinking_config("medium") == {"thinkingLevel": "MEDIUM"}
    assert build_thinking_config("high") == {"thinkingLevel": "HIGH"}

    with pytest.raises(ValueError, match="Unknown effort level"):
        build_thinking_config("extreme")


def test_build_stream_payload_with_effort():
    client = GeminiEnterpriseClient()
    try:
        default_payload = client.build_stream_payload(
            config_id="cfg-1",
            prompt="Hi",
            session_name="collections/default/sessions/1",
            model_id="gemini-4-neon",
        )
        assert "generationSpec" not in default_payload["streamAssistRequest"]

        high_payload = client.build_stream_payload(
            config_id="cfg-1",
            prompt="Hi",
            session_name="collections/default/sessions/1",
            model_id="gemini-4-neon",
            effort="high",
        )
        req = high_payload["streamAssistRequest"]
        assert req["assistGenerationConfig"] == {"modelId": "gemini-4-neon"}
        assert req["generationSpec"] == {"thinkingConfig": {"thinkingLevel": "HIGH"}}

        off_payload = client.build_stream_payload(
            config_id="cfg-1",
            prompt="Hi",
            session_name="collections/default/sessions/1",
            effort=resolve_effort("off"),
        )
        assert off_payload["streamAssistRequest"]["generationSpec"] == {
            "thinkingConfig": {"thinkingBudget": 0}
        }
    finally:
        client.close()


def test_slash_effort_command_and_cli_flag():
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False)
    client = GeminiEnterpriseClient()
    try:
        state = ChatState(client=client, console=console)
        assert state.effort == EFFORT_LEVELS[0]

        # List efforts without changing state
        assert _handle_slash_command(state, "/effort") is True
        assert state.effort.slug == "auto"

        # Switch to high
        assert _handle_slash_command(state, "/effort high") is True
        assert state.effort.slug == "high"

        # Switch via alias
        assert _handle_slash_command(state, "/effort none") is True
        assert state.effort.slug == "off"

        # Invalid value preserves previous effort
        assert _handle_slash_command(state, "/effort bogus") is True
        assert state.effort.slug == "off"
    finally:
        client.close()

    args = _build_parser().parse_args(["-e", "medium", "-p", "hello"])
    assert args.effort == "medium"


def test_slash_completer_effort():
    from prompt_toolkit.document import Document

    completer = SlashCompleter(lambda: [])
    completions = list(completer.get_completions(Document("/effort h"), None))
    assert [c.text for c in completions] == ["high"]

    all_completions = list(completer.get_completions(Document("/effort "), None))
    assert [c.text for c in all_completions] == [opt.slug for opt in EFFORT_LEVELS]

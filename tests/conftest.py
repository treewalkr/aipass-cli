from __future__ import annotations

import pytest

from aipass_cli.models import DEFAULT_MODELS
from aipass_cli.stream_parser import StreamEvent

SESSION = "collections/default/sessions/1"


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    """Keep every test away from the real ~/.cache/aipass-cli/settings.json."""
    path = tmp_path / "settings.json"
    monkeypatch.setattr("aipass_cli.cli.SETTINGS_FILE", path)
    return path


@pytest.fixture(autouse=True)
def isolated_transcripts(tmp_path, monkeypatch):
    """Keep every test away from the real ~/.cache/aipass-cli/transcripts/."""
    path = tmp_path / "transcripts"
    monkeypatch.setattr("aipass_cli.cli.TRANSCRIPT_DIR", path)
    return path


@pytest.fixture(autouse=True)
def isolated_usage(tmp_path, monkeypatch):
    """Keep every test away from the real ~/.cache/aipass-cli/usage.json."""
    path = tmp_path / "usage.json"
    monkeypatch.setattr("aipass_cli.usage.USAGE_FILE", path)
    return path


class _FakeAuth:
    def get_state(self):
        return None

    def refresh(self):
        return None


@pytest.fixture
def fake_client_factory():
    """Build fake GeminiEnterpriseClient classes that replay a reply script.

    Each script entry is a reply string (yielded as two ``text`` events) or a
    ``StreamEvent`` (yielded as is). Once the script runs out the last entry repeats.
    """

    def make(script: list) -> type:
        class FakeClient:
            instances: list["FakeClient"] = []

            def __init__(self, auth_manager=None, usage=None) -> None:
                self.auth = _FakeAuth()
                self.usage = usage
                self.prompts: list[str] = []
                self.calls: list[dict] = []
                self.deleted: list[str] = []
                self._idx = 0
                FakeClient.instances.append(self)

            def list_models(self):
                return [DEFAULT_MODELS[0]]

            def create_session(self) -> str:
                return SESSION

            def delete_session(self, name: str) -> None:
                self.deleted.append(name)

            def close(self) -> None:
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc) -> None:
                return None

            def stream_message(
                self,
                prompt,
                *,
                session_name,
                model_id="",
                web_search=True,
                effort=None,
                retry_on_401=True,
            ):
                self.prompts.append(prompt)
                self.calls.append(
                    {
                        "session_name": session_name,
                        "model_id": model_id,
                        "web_search": web_search,
                        "effort": effort,
                    }
                )
                entry = script[min(self._idx, len(script) - 1)]
                self._idx += 1
                yield StreamEvent(kind="session", session_name=SESSION)
                if isinstance(entry, StreamEvent):
                    yield entry
                    return
                half = len(entry) // 2
                yield StreamEvent(kind="text", text=entry[:half])
                yield StreamEvent(kind="text", text=entry[half:])

        return FakeClient

    return make


@pytest.fixture(autouse=True)
def no_retry_sleep(monkeypatch):
    """Record agent retry delays instead of sleeping through them."""
    slept: list[float] = []
    monkeypatch.setattr("aipass_cli.agent._sleep", slept.append)
    return slept

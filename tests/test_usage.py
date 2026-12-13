"""Usage counter (usage.json) and quota fallback across ge, the agent and ge-serve."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest

from aipass_cli import cli
from aipass_cli.agent import AgentConfig, run_agent_turn
from aipass_cli.client import ApiError, GeminiEnterpriseClient
from aipass_cli.models import DEFAULT_MODELS
from aipass_cli.server import Bridge, BridgeConfig
from aipass_cli.bridge import parse_request
from aipass_cli.stream_parser import StreamEvent
from aipass_cli.transcript import Transcript, read_transcript
from aipass_cli.usage import (
    DEFAULT_FALLBACK,
    UsageStore,
    configured_fallback,
    fallback_chain,
    is_quota_exhausted,
)

NEON, FLASH = "gemini-4-neon", "gemini-3.5-flash"
QUOTA = ApiError(
    "widgetStreamAssist failed (HTTP 429): You've reached your daily usage limit for this feature.",
    status_code=429,
)
NOW = datetime(2026, 12, 13, 15, 0).astimezone()


@pytest.fixture
def store(tmp_path):
    return UsageStore(tmp_path / "usage.json")


# --- store -----------------------------------------------------------------------


def test_counts_per_model_and_day(store):
    store.record(FLASH, "ok", now=NOW)
    store.record(FLASH, "ok", now=NOW)
    store.record(FLASH, "error", now=NOW)
    store.record("", "ok", now=NOW)
    store.record(FLASH, "ok", now=NOW - timedelta(days=1))
    rows = {r.model: r for r in store.day(NOW.date(), now=NOW)}
    assert rows[FLASH].requests == 2 and rows[FLASH].errors == 1
    assert rows["auto"].requests == 1
    hist = dict(store.history(2, now=NOW))
    assert hist[(NOW.date() - timedelta(days=1)).isoformat()] == {FLASH: 1}


def test_quota_marks_model_exhausted_until_it_answers_or_cooldown(store):
    store.record(NEON, "quota", now=NOW)
    assert store.is_exhausted(NEON, now=NOW + timedelta(minutes=5))
    assert not store.is_exhausted(FLASH, now=NOW)
    assert not store.is_exhausted(NEON, now=NOW + timedelta(seconds=store.cooldown_s + 1))
    store.record(NEON, "ok", now=NOW + timedelta(minutes=6))
    assert not store.is_exhausted(NEON, now=NOW + timedelta(minutes=7))


def test_exhausted_model_listed_even_without_requests_today(store):
    midnight = NOW.replace(hour=0, minute=0)
    store.record(NEON, "quota", now=midnight - timedelta(minutes=10))
    rows = store.day(midnight.date(), now=midnight + timedelta(minutes=10))
    assert [(r.model, r.exhausted) for r in rows] == [(NEON, True)]


def test_old_days_pruned(store):
    store.record(FLASH, "ok", now=NOW - timedelta(days=60))
    store.record(FLASH, "ok", now=NOW)
    days = json.loads(store.path.read_text())["days"]
    assert list(days) == [NOW.date().isoformat()]


def test_corrupt_or_missing_file_is_harmless(store):
    assert store.day() == [] and not store.is_exhausted(NEON)
    store.path.write_text("{not json")
    assert store.day() == []
    store.record(FLASH, "ok")
    assert store.requests_today(FLASH) == 1


def test_second_store_on_same_file_sees_writes(store):
    other = UsageStore(store.path)
    store.record(NEON, "quota")
    assert other.is_exhausted(NEON)


def test_is_quota_exhausted():
    assert is_quota_exhausted(QUOTA)
    assert not is_quota_exhausted(ApiError("rate limited, slow down", status_code=429))
    assert not is_quota_exhausted(ApiError("quota", status_code=500))


# --- chain -----------------------------------------------------------------------


def test_chain_order_and_exhausted_models_last(store):
    assert fallback_chain(NEON, [FLASH, NEON, ""]) == [NEON, FLASH, ""]
    store.record(NEON, "quota")
    assert fallback_chain(NEON, [FLASH], store) == [FLASH, NEON]
    store.record(FLASH, "quota")
    assert fallback_chain(NEON, [FLASH], store) == [NEON, FLASH]


def test_configured_fallback():
    models = list(DEFAULT_MODELS)
    assert configured_fallback({}, None, models) == (DEFAULT_FALLBACK, [])
    assert configured_fallback({"fallback": ["3.8-flash", "auto"]}, None, models) == (("gemini-3.8-flash", ""), [])
    assert configured_fallback({"fallback": ["neon"]}, "", models) == ((), [])
    assert configured_fallback({}, "neon, nope", models) == ((NEON,), ["nope"])


# --- client records every request --------------------------------------------------


def _http_client(store, status: int, body: str):
    state = SimpleNamespace(
        config_id="c", api_base="https://ge.test/v1", api_origin="https://ge.test",
        origin="https://ge.test", mint_jwt=lambda audience: "jwt",
    )
    client = GeminiEnterpriseClient(auth_manager=SimpleNamespace(get_state=lambda: state), usage=store)
    client._http = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(status, text=body)))
    return client


def test_client_records_ok_quota_and_error(store):
    ok = '[{"streamAssistResponse": {"answer": {"replies": [{"groundedContent": {"content": {"text": "hi"}}}]}}}]'
    list(_http_client(store, 200, ok).stream_message("p", session_name="s", model_id=FLASH))
    quota_body = json.dumps({"error": {"code": 429, "message": "You've reached your daily usage limit."}})
    with pytest.raises(ApiError):
        list(_http_client(store, 429, quota_body).stream_message("p", session_name="s", model_id=NEON))
    with pytest.raises(ApiError):
        list(_http_client(store, 503, "down").stream_message("p", session_name="s", model_id=FLASH))
    rows = {r.model: r for r in store.day()}
    assert rows[FLASH].requests == 1 and rows[FLASH].errors == 1
    assert rows[NEON].quota_errors == 1 and rows[NEON].exhausted


# --- agent -----------------------------------------------------------------------


class QuotaClient:
    """Fake client: models in ``empty`` answer with the daily-quota 429."""

    def __init__(self, empty: set[str], reply: str = "done", usage: UsageStore | None = None) -> None:
        self.empty = empty
        self.reply = reply
        self.usage = usage
        self.models: list[str] = []

    def stream_message(self, prompt, *, session_name, model_id="", web_search=True, effort=None):
        self.models.append(model_id)
        if model_id in self.empty:
            if self.usage:
                self.usage.record(model_id, "quota")
            raise QUOTA
        if self.usage:
            self.usage.record(model_id, "ok")
        yield StreamEvent(kind="text", text=self.reply)


def _agent(client, tmp_path, **kw):
    events = []
    t = Transcript(tmp_path / "t.jsonl")
    result = run_agent_turn(client, "task", config=AgentConfig(cwd=str(tmp_path), auto_approve=True, **kw),
                            session_name="s", on_event=events.append, transcript=t)
    t.close()
    return result, events, read_transcript(tmp_path / "t.jsonl")


def test_agent_falls_back_on_quota_without_retry_delay(tmp_path, store, no_retry_sleep):
    client = QuotaClient({NEON}, usage=store)
    result, events, records = _agent(client, tmp_path, model_id=NEON, fallback=(FLASH,))
    assert result.final_text == "done" and result.model_id == FLASH
    assert client.models == [NEON, FLASH]
    assert no_retry_sleep == []
    fb = [r for r in records if r["type"] == "model_fallback"]
    assert fb[0]["from_model"] == NEON and fb[0]["to_model"] == FLASH
    assert any(e.kind == "agent_fallback" for e in events)


def test_agent_skips_model_known_to_be_exhausted(tmp_path, store):
    store.record(NEON, "quota")
    client = QuotaClient(set(), usage=store)
    result, events, _ = _agent(client, tmp_path, model_id=NEON, fallback=(FLASH,))
    assert client.models == [FLASH] and result.model_id == FLASH
    assert any(e.kind == "agent_fallback" for e in events)


def test_agent_quota_error_raised_when_chain_used_up(tmp_path):
    client = QuotaClient({NEON, FLASH})
    with pytest.raises(ApiError):
        _agent(client, tmp_path, model_id=NEON, fallback=(FLASH,))
    assert client.models == [NEON, FLASH]


# --- ge-serve ----------------------------------------------------------------------


def test_bridge_falls_back_and_reports_model(store):
    client = QuotaClient({NEON}, reply="hello", usage=store)
    client.create_session = lambda: "sessions/1"
    client.delete_session = lambda name: None
    bridge = Bridge(client, list(DEFAULT_MODELS), BridgeConfig(fallback=(FLASH,)))
    try:
        req = parse_request({"model": "gemini-4-neon", "messages": [{"role": "user", "content": "hi"}]})
        out = bridge.complete(req, lambda kind, text: None)
    finally:
        bridge.close()
    assert out.text == "hello" and out.model == FLASH
    assert client.models == [NEON, FLASH]


def test_bridge_without_fallback_returns_quota_error():
    client = QuotaClient({NEON})
    client.create_session = lambda: "sessions/1"
    client.delete_session = lambda name: None
    bridge = Bridge(client, list(DEFAULT_MODELS), BridgeConfig())
    try:
        req = parse_request({"model": "gemini-4-neon", "messages": [{"role": "user", "content": "hi"}]})
        with pytest.raises(Exception) as info:
            bridge.complete(req, lambda kind, text: None)
    finally:
        bridge.close()
    assert getattr(info.value, "status", None) == 429


# --- ge ----------------------------------------------------------------------------


def test_cli_plain_stream_falls_back():
    client = QuotaClient({NEON})
    switches = []
    events = list(cli._fallback_stream(client, "p", model_id=NEON, fallback=(FLASH,),
                                       on_switch=lambda a, b: switches.append((a, b)), session_name="s"))
    assert [e.text for e in events] == ["done"]
    assert switches == [(NEON, FLASH)]


def test_cli_usage_and_fallback_commands(store, isolated_settings):
    from io import StringIO

    from rich.console import Console

    store.record(FLASH, "ok")
    store.record(NEON, "quota")
    out = StringIO()
    state = cli.ChatState(client=SimpleNamespace(usage=store), console=Console(file=out, width=120),
                          models=list(DEFAULT_MODELS))
    cli._handle_slash_command(state, "/fallback 3.8-flash, auto")
    assert state.fallback == ("gemini-3.8-flash", "")
    assert json.loads(isolated_settings.read_text())["fallback"] == ["gemini-3.8-flash", "auto"]
    cli._handle_slash_command(state, "/usage")
    text = out.getvalue()
    assert FLASH in text and "used up" in text and "gemini-3.8-flash → auto" in text
    cli._handle_slash_command(state, "/fallback off")
    assert state.fallback == ()

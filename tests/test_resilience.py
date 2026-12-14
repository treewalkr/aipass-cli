"""Retries of failed model requests and loop detection in run_agent_turn."""

from __future__ import annotations

import httpx
import pytest

from aipass_cli.agent import (
    DUPLICATE_NOTE,
    LOOP_STRIKES,
    AgentConfig,
    AgentError,
    run_agent_turn,
)
from aipass_cli.client import ApiError
from aipass_cli.stream_parser import StreamEvent
from aipass_cli.transcript import Transcript, read_transcript

READ_A = '<tool_call name="read">{"path": "a.txt"}</tool_call>'
SKIP = StreamEvent(kind="error", text="Response skipped by server (CUSTOMER_POLICY_VIOLATION)")


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "a.txt").write_text("hi\n")
    return tmp_path


def _run(client, ws, **kw):
    events: list[StreamEvent] = []
    transcript = Transcript(ws / "t.jsonl")
    result = run_agent_turn(
        client,
        "task",
        config=AgentConfig(cwd=str(ws), auto_approve=True, **kw),
        session_name="s",
        on_event=events.append,
        transcript=transcript,
    )
    transcript.close()
    return result, events, read_transcript(ws / "t.jsonl")


# --- retries -------------------------------------------------------------------


def test_server_skip_is_retried_with_same_message(ws, fake_client_factory, no_retry_sleep):
    client = fake_client_factory([READ_A, SKIP, "done"])()
    result, events, records = _run(client, ws)
    assert result.final_text == "done"
    assert result.stop_reason == "done"
    # The retried request resends the same tool results.
    assert client.prompts[1] == client.prompts[2]
    assert no_retry_sleep == [2.0]
    retries = [r for r in records if r["type"] == "model_retry"]
    assert len(retries) == 1
    assert retries[0]["attempt"] == 1 and "CUSTOMER_POLICY_VIOLATION" in retries[0]["error"]
    assert any(e.kind == "agent_retry" for e in events)


def test_gives_up_after_all_retries(ws, fake_client_factory, no_retry_sleep):
    client = fake_client_factory([SKIP])()
    with pytest.raises(AgentError, match=r"CUSTOMER_POLICY_VIOLATION.*gave up after 4 attempts"):
        _run(client, ws)
    assert no_retry_sleep == [2.0, 5.0, 15.0]
    assert len(client.prompts) == 4


def test_retry_count_follows_config(ws, fake_client_factory, no_retry_sleep):
    client = fake_client_factory([SKIP])()
    with pytest.raises(AgentError, match="gave up after 1 attempts"):
        _run(client, ws, retry_delays=())
    assert no_retry_sleep == []


def _raising_client(fake_client_factory, exc_seq):
    """A fake client whose first requests raise the given exceptions, then answer 'ok'."""
    client = fake_client_factory(["ok"])()
    original = client.stream_message
    pending = list(exc_seq)

    def stream_message(prompt, **kw):
        if pending:
            client.prompts.append(prompt)
            exc = pending.pop(0)
            yield StreamEvent(kind="text", text="partial <tool_call name=\"bash\">{")
            raise exc
        yield from original(prompt, **kw)

    client.stream_message = stream_message
    return client


@pytest.mark.parametrize(
    "exc",
    [
        ApiError("widgetStreamAssist failed (HTTP 503): unavailable", status_code=503),
        ApiError("rate limited", status_code=429),
        httpx.ReadTimeout("read timed out"),
        httpx.RemoteProtocolError("peer closed connection"),
    ],
)
def test_transient_errors_are_retried_and_partial_text_dropped(ws, fake_client_factory, exc):
    client = _raising_client(fake_client_factory, [exc])
    result, _, records = _run(client, ws)
    assert result.final_text == "ok"
    # The half-streamed tool call from the failed attempt never ran.
    assert result.tool_calls == []
    retry = next(r for r in records if r["type"] == "model_retry")
    assert retry["partial_text"].startswith("partial")


@pytest.mark.parametrize("status", [400, 403, 404])
def test_client_errors_are_not_retried(ws, fake_client_factory, no_retry_sleep, status):
    client = _raising_client(fake_client_factory, [ApiError("bad", status_code=status)])
    with pytest.raises(ApiError):
        _run(client, ws)
    assert no_retry_sleep == []


# --- loop detection ------------------------------------------------------------


def test_duplicate_call_in_one_reply_runs_once(ws, fake_client_factory):
    client = fake_client_factory([READ_A + "\n" + READ_A, "done"])()
    result, _, records = _run(client, ws)
    results = [r for r in records if r["type"] == "tool_result"]
    assert [r["duplicate"] for r in results] == [False, True]
    assert results[1]["output"] == DUPLICATE_NOTE
    assert len(result.tool_calls) == 2
    assert result.stop_reason == "done"


def test_repeat_after_write_is_not_a_duplicate(ws, fake_client_factory):
    write = '<tool_call name="write">{"path": "a.txt", "content": "new"}</tool_call>'
    client = fake_client_factory([READ_A, write, READ_A, "done"])()
    _, _, records = _run(client, ws)
    reads = [r for r in records if r["type"] == "tool_result" and r["name"] == "read"]
    assert [r["duplicate"] for r in reads] == [False, False]
    assert "new" in reads[1]["output"]


def test_failed_edit_does_not_reset_duplicates(ws, fake_client_factory):
    bad_edit = '<tool_call name="edit">{"path": "a.txt", "old_string": "nope", "new_string": "x"}</tool_call>'
    client = fake_client_factory([bad_edit, bad_edit, "done"])()
    _, _, records = _run(client, ws)
    edits = [r for r in records if r["type"] == "tool_result"]
    assert edits[0]["is_error"] and not edits[0]["duplicate"]
    assert edits[1]["duplicate"]


def test_bash_reruns_after_bash_are_duplicates_only_when_identical(ws, fake_client_factory):
    ls = '<tool_call name="bash">{"command": "ls"}</tool_call>'
    pwd = '<tool_call name="bash">{"command": "pwd"}</tool_call>'
    client = fake_client_factory([ls, ls, pwd, ls, "done"])()
    _, _, records = _run(client, ws)
    flags = [r["duplicate"] for r in records if r["type"] == "tool_result"]
    # ls, ls (nothing ran since) dup, pwd runs, ls again: pwd may have changed state.
    assert flags == [False, True, False, False]


def test_parse_errors_are_never_deduplicated(ws, fake_client_factory):
    broken = '<tool_call name="read">{not json}</tool_call>'
    client = fake_client_factory([broken, broken, "done"])()
    _, _, records = _run(client, ws)
    results = [r for r in records if r["type"] == "tool_result"]
    assert all(r["is_error"] and not r["duplicate"] for r in results)


def test_repeated_identical_steps_stop_with_loop(ws, fake_client_factory):
    client = fake_client_factory(["Checking again.\n" + READ_A])()
    result, _, records = _run(client, ws, max_steps=20)
    # Step 1 runs the read; steps 2.. are pure duplicates; stop on the LOOP_STRIKES-th.
    assert result.stop_reason == "loop"
    assert result.steps == 1 + LOOP_STRIKES
    assert result.final_text.startswith("Checking again.")
    assert "repeated the same tool calls" in result.final_text
    end = records[-1]
    assert end["type"] == "task_end" and end["stop_reason"] == "loop"


def test_progress_between_duplicates_keeps_counting_strikes(ws, fake_client_factory):
    """Strikes are cumulative, so an alternating dup/new pattern still terminates."""
    reads = [f'<tool_call name="glob">{{"pattern": "*{i}"}}</tool_call>' for i in range(5)]
    script = []
    for r in reads[:LOOP_STRIKES]:
        script += [r, READ_A]
    client = fake_client_factory(script)()
    result, _, _ = _run(client, ws, max_steps=30)
    assert result.stop_reason == "loop"


def test_daily_quota_429_is_not_retried(ws, fake_client_factory, no_retry_sleep):
    quota = ApiError(
        "widgetStreamAssist failed (HTTP 429): You've reached your daily usage limit for this feature.",
        status_code=429,
    )
    client = _raising_client(fake_client_factory, [quota])
    with pytest.raises(ApiError, match="daily usage limit"):
        _run(client, ws)
    assert no_retry_sleep == []


def test_agent_ignores_calls_after_invented_result(ws, fake_client_factory):
    reply = (READ_A + '\n<tool_result name="read">imagined</tool_result>\n'
             '<tool_call name="bash">{"command": "touch boom"}</tool_call>')
    client = fake_client_factory([reply, "done"])()
    result, _, records = _run(client, ws)
    assert result.final_text == "done"
    assert [c.name for c in result.tool_calls] == ["read"]
    assert not (ws / "boom").exists()
    assert any(r["type"] == "fabricated_turn_cut" for r in records)

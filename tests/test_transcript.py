from __future__ import annotations

import io
import stat
import sys

import pytest

import aipass_cli.cli as cli
from aipass_cli.agent import AgentConfig, AgentError, run_agent_turn
from aipass_cli.stream_parser import StreamEvent
from aipass_cli.transcript import Transcript, read_transcript

READ_A = '<tool_call name="read">{"path": "a.txt"}</tool_call>'


def test_run_agent_turn_writes_full_transcript(tmp_path, fake_client_factory):
    (tmp_path / "a.txt").write_text("hi\n")
    client = fake_client_factory([READ_A, "The file says hi"])()
    transcript = Transcript(tmp_path / "logs" / "t.jsonl")
    run_agent_turn(
        client,
        "what is in a.txt?",
        config=AgentConfig(cwd=str(tmp_path)),
        session_name="s",
        transcript=transcript,
    )
    transcript.close()
    records = read_transcript(transcript.path)
    assert [r["type"] for r in records] == [
        "task_start",
        "model_request",
        "model_reply",
        "tool_call",
        "tool_result",
        "model_request",
        "model_reply",
        "task_end",
    ]
    start, end = records[0], records[-1]
    assert start["prompt"] == "what is in a.txt?"
    assert start["session_name"] == "s"
    assert start["effort"] is None
    assert records[1]["message"].endswith("Task: what is in a.txt?")
    assert records[2]["text"] == READ_A
    assert records[3] == {**records[3], "name": "read", "args": {"path": "a.txt"}, "error": None}
    assert records[4]["output"] == "     1\thi" and records[4]["is_error"] is False
    assert end["stop_reason"] == "done"
    assert end["steps"] == 2
    assert end["final_text"] == "The file says hi"
    assert all("ts" in r for r in records)
    mode = stat.S_IMODE(transcript.path.stat().st_mode)
    assert mode == 0o600


def test_transcript_records_errors_and_max_steps(tmp_path, fake_client_factory):
    client = fake_client_factory([StreamEvent(kind="error", text="boom")])()
    t = Transcript(tmp_path / "err.jsonl")
    with pytest.raises(AgentError):
        run_agent_turn(client, "x", config=AgentConfig(cwd=str(tmp_path)), session_name="s", transcript=t)
    end = read_transcript(t.path)[-1]
    assert end["stop_reason"] == "error"
    assert end["error"] == "AgentError: boom (gave up after 4 attempts)"

    (tmp_path / "a.txt").write_text("hi\n")
    client = fake_client_factory([READ_A])()
    t2 = Transcript(tmp_path / "max.jsonl")
    run_agent_turn(
        client, "x", config=AgentConfig(cwd=str(tmp_path), max_steps=2), session_name="s", transcript=t2
    )
    assert read_transcript(t2.path)[-1]["stop_reason"] == "max_steps"


def test_transcript_create_prunes_old_files(tmp_path):
    for i in range(5):
        (tmp_path / f"2020010{i}-000000-aaaaaa.jsonl").write_text("{}\n")
    t = Transcript.create(tmp_path, keep=3)
    t.record("task_start")
    t.close()
    names = sorted(p.name for p in tmp_path.glob("*.jsonl"))
    assert len(names) == 3
    assert names[0] == "20200103-000000-aaaaaa.jsonl"
    assert t.path.name in names


def test_transcript_write_failure_is_silent(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("not a dir")
    t = Transcript(blocker / "sub" / "t.jsonl")
    t.record("task_start")  # must not raise
    t.close()


def test_cli_oneshot_saves_transcript_and_reports_path(
    tmp_path, monkeypatch, fake_client_factory, isolated_transcripts, capsys
):
    (tmp_path / "a.txt").write_text("hi\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    monkeypatch.setattr(cli, "GeminiEnterpriseClient", fake_client_factory([READ_A, "done"]))

    assert cli.main(["-p", "what is in a.txt?"]) == 0
    files = list(isolated_transcripts.glob("*.jsonl"))
    assert len(files) == 1
    assert f"[transcript] {files[0]}" in capsys.readouterr().err
    assert read_transcript(files[0])[-1]["stop_reason"] == "done"

    assert cli.main(["-p", "again", "--no-transcript"]) == 0
    assert len(list(isolated_transcripts.glob("*.jsonl"))) == 1
    assert "[transcript]" not in capsys.readouterr().err

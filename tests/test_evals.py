from __future__ import annotations

import json
from pathlib import Path

import pytest

from aipass_cli import evals
from aipass_cli.evals import (
    EvalResult,
    check_result,
    compare,
    load_results,
    load_task,
    load_tasks,
    run_suite,
    summarize,
    tree_changes,
)
from aipass_cli.models import DEFAULT_MODELS, EFFORT_LEVELS

REPO_TASKS = Path(__file__).resolve().parent.parent / "evals" / "tasks"


def _make_task(root: Path, name: str, toml: str, files: dict[str, str] | None = None, check: str | None = None) -> Path:
    d = root / name
    (d / "files").mkdir(parents=True)
    (d / "task.toml").write_text(toml)
    for rel, content in (files or {}).items():
        p = d / "files" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
    if check is not None:
        (d / "check.py").write_text(check)
    return d


def test_repo_tasks_all_load():
    tasks = load_tasks(REPO_TASKS)
    assert len(tasks) >= 20
    assert all(t.prompt.strip() for t in tasks)


def test_load_task_rejects_unknown_keys_and_missing_prompt(tmp_path):
    d = _make_task(tmp_path, "bad", 'prompt = "x"\nanswer_contain = ["typo"]\n')
    with pytest.raises(ValueError, match="answer_contain"):
        load_task(d)
    d2 = _make_task(tmp_path, "empty", 'tags = ["a"]\n')
    with pytest.raises(ValueError, match="prompt"):
        load_task(d2)


def test_load_tasks_filters_by_name_and_tag(tmp_path):
    _make_task(tmp_path, "alpha", 'prompt = "a"\ntags = ["edit"]\n')
    _make_task(tmp_path, "beta", 'prompt = "b"\ntags = ["search"]\n')
    assert [t.name for t in load_tasks(tmp_path, ["alp"])] == ["alpha"]
    assert [t.name for t in load_tasks(tmp_path, ["search"])] == ["beta"]


def test_tree_changes_reports_added_deleted_modified(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        d.mkdir()
    (a / "same.txt").write_text("x")
    (b / "same.txt").write_text("x")
    (a / "mod.txt").write_text("1")
    (b / "mod.txt").write_text("2")
    (a / "gone.txt").write_text("g")
    (b / "new.txt").write_text("n")
    (b / "__pycache__").mkdir()
    (b / "__pycache__" / "x.pyc").write_text("ignored")
    assert tree_changes(a, b) == ["added new.txt", "deleted gone.txt", "modified mod.txt"]


def test_check_result_answer_rules_and_check_script(tmp_path):
    d = _make_task(
        tmp_path,
        "t",
        'prompt = "p"\nanswer_contains = ["Foo"]\nanswer_not_contains = ["bar"]\n'
        "answer_regex = '\\b42\\b'\nunchanged = true\n",
        files={"f.txt": "hello"},
        check=(
            "import os, sys\n"
            "ans = open(os.environ['EVAL_ANSWER_FILE']).read()\n"
            "sys.exit(0 if 'ok' in ans else (print('no ok'), 3)[1])\n"
        ),
    )
    task = load_task(d)
    wd = tmp_path / "wd"
    wd.mkdir()
    (wd / "f.txt").write_text("hello")
    assert check_result(task, wd, "foo 42 ok") == []

    (wd / "f.txt").write_text("changed")
    reasons = check_result(task, wd, "bar")
    assert "answer missing 'Foo'" in reasons
    assert "answer contains 'bar'" in reasons
    assert any(r.startswith("answer does not match") for r in reasons)
    assert "files changed: modified f.txt" in reasons
    assert "check.py exit 3: no ok" in reasons


def _suite_tasks(root: Path) -> list:
    _make_task(
        root,
        "write-file",
        'prompt = "create out.txt"\n',
        check="from pathlib import Path\nimport sys\nsys.exit(Path('out.txt').read_text() != 'hi')\n",
    )
    _make_task(root, "answer", 'prompt = "say hi"\nanswer_contains = ["hello"]\nunchanged = true\n', files={"keep.txt": "k"})
    return load_tasks(root)


def test_run_suite_end_to_end_with_fake_client(tmp_path, fake_client_factory):
    tasks = _suite_tasks(tmp_path / "tasks")
    client = fake_client_factory(
        [
            '<tool_call name="write">{"path": "out.txt", "content": "hi"}</tool_call>',
            "Done.",
            "hi there",  # second task: wrong answer
        ]
    )()
    out = tmp_path / "out"
    seen: list[EvalResult] = []
    results = run_suite(
        client,
        tasks,
        models=[DEFAULT_MODELS[0]],
        effort=EFFORT_LEVELS[0],
        repeats=1,
        out_dir=out,
        on_result=seen.append,
    )
    by_task = {r.task: r for r in results}
    # Tasks run in name order and share one script: "answer" gets the write call and
    # "Done.", so it fails both its answer rule and its unchanged rule.
    assert [r.task for r in results] == ["answer", "write-file"]
    assert len(seen) == 2

    ans = by_task["answer"]
    assert not ans.passed
    assert ans.reasons == ["answer missing 'hello'", "files changed: added out.txt"]
    assert (ans.steps, ans.tool_calls) == (2, 1)

    # "write-file" only gets "hi there": no file written, so check.py fails.
    wf = by_task["write-file"]
    assert not wf.passed
    assert wf.reasons[0].startswith("check.py exit 1")
    assert client.deleted == ["collections/default/sessions/1"] * 2

    lines = (out / "results.jsonl").read_text().splitlines()
    assert len(lines) == 2
    assert {json.loads(l)["task"] for l in lines} == {"answer", "write-file"}
    assert Path(ans.transcript).is_file()
    assert (out / "workdirs").is_dir()
    assert ans.preamble_sha == evals.preamble_sha()


def test_run_task_passes_and_counts_tool_errors(tmp_path, fake_client_factory):
    tasks = _suite_tasks(tmp_path / "tasks")
    write_task = [t for t in tasks if t.name == "write-file"]
    client = fake_client_factory(
        [
            '<tool_call name="read">{"path": "missing.txt"}</tool_call>',
            '<tool_call name="write">{"path": "out.txt", "content": "hi"}</tool_call>',
            "Done.",
        ]
    )()
    [res] = run_suite(
        client, write_task, models=[DEFAULT_MODELS[0]], effort=EFFORT_LEVELS[0],
        repeats=1, out_dir=tmp_path / "out",
    )
    assert res.passed, res.reasons
    assert (res.steps, res.tool_calls, res.tool_errors) == (3, 2, 1)
    assert not (tmp_path / "out" / "workdirs").exists()


def test_run_task_records_exceptions_as_failures(tmp_path, fake_client_factory):
    tasks = _suite_tasks(tmp_path / "tasks")
    client = fake_client_factory(["x"])()

    def boom(*a, **k):
        raise RuntimeError("server exploded")

    client.stream_message = boom
    results = run_suite(
        client, tasks, models=[DEFAULT_MODELS[0]], effort=EFFORT_LEVELS[0],
        repeats=2, out_dir=tmp_path / "out",
    )
    assert len(results) == 4
    assert all(r.stop_reason == "error" and "server exploded" in r.error for r in results)
    assert all(r.steps == 1 for r in results)


def test_summarize_and_compare():
    def r(task, passed, model="m1"):
        return EvalResult(task=task, model=model, effort="auto", repeat=1, passed=passed,
                          reasons=[] if passed else ["nope"], steps=2, tool_calls=2, tool_errors=1)

    old = [r("a", True), r("b", True)]
    new = [r("a", True), r("b", False)]
    text = summarize(new)
    assert "1/2" in text and "50%" in text
    assert "b [m1 #1]: nope" in text
    diff = compare(old, new)
    assert "m1: 2/2 → 1/2" in diff
    assert "REGRESSED: b [m1] 100% → 0%" in diff


def test_report_mode_reads_results_dir(tmp_path, capsys):
    res = EvalResult(task="a", model="m", effort="auto", repeat=1, passed=True, reasons=[])
    (tmp_path / "results.jsonl").write_text(json.dumps(res.__dict__) + "\n")
    assert load_results(tmp_path)[0].task == "a"
    assert evals.main(["--report", str(tmp_path)]) == 0
    assert "1/1" in capsys.readouterr().out


def test_main_list_and_bad_args(tmp_path, capsys):
    _suite_tasks(tmp_path)
    assert evals.main(["--tasks-dir", str(tmp_path), "--list"]) == 0
    assert capsys.readouterr().out.split() == ["answer", "write-file"]
    assert evals.main(["--tasks-dir", str(tmp_path), "-k", "nomatch"]) == 2
    assert evals.main(["--tasks-dir", str(tmp_path / "missing")]) == 2

"""Eval suite runner (``ge-eval``): run agent tasks against live models and score them.

A task is a directory under ``evals/tasks/<name>/``:

- ``task.toml`` — ``prompt`` (required) plus optional checks and settings:
  ``answer_contains`` (list, all must appear, case-insensitive), ``answer_not_contains``,
  ``answer_regex``, ``unchanged`` (true: the agent must not modify, add or delete files),
  ``max_steps`` (default 12), ``tags``.
- ``files/`` — fixture copied into a fresh temp working directory for every run.
- ``check.py`` — optional; run with the working directory as cwd after the agent
  finishes. Exit 0 means pass; its output is kept as the failure reason. It lives
  outside ``files/`` so the agent never sees it. Environment: ``EVAL_ANSWER_FILE``
  (the agent's final reply) and ``EVAL_FIXTURE_DIR`` (the pristine ``files/``).

Every run writes ``results.jsonl``, one transcript per task run, and the working
directories of failed runs to ``evals/results/<timestamp>/``.
"""

from __future__ import annotations

import argparse
import filecmp
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .agent import AGENT_PREAMBLE, AgentConfig, run_agent_turn
from .auth import AUTH_CACHE_FILE, AuthError, AuthManager
from .client import ApiError, GeminiEnterpriseClient
from .models import EFFORT_LEVELS, EffortOption, ModelOption, resolve_effort, resolve_model
from .transcript import Transcript, read_transcript

DEFAULT_TASKS_DIR = Path("evals/tasks")
DEFAULT_RESULTS_DIR = Path("evals/results")
CHECK_TIMEOUT_S = 60
IGNORED_NAMES = {"__pycache__", ".pytest_cache"}


@dataclass
class EvalTask:
    name: str
    path: Path
    prompt: str
    max_steps: int = 12
    answer_contains: list[str] = field(default_factory=list)
    answer_not_contains: list[str] = field(default_factory=list)
    answer_regex: str | None = None
    unchanged: bool = False
    tags: list[str] = field(default_factory=list)

    @property
    def files_dir(self) -> Path:
        return self.path / "files"

    @property
    def check_script(self) -> Path:
        return self.path / "check.py"


@dataclass
class EvalResult:
    task: str
    model: str
    effort: str
    repeat: int
    passed: bool
    reasons: list[str]
    steps: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    duplicates: int = 0
    retries: int = 0
    stop_reason: str = ""
    elapsed_s: float = 0.0
    error: str | None = None
    transcript: str | None = None
    preamble_sha: str = ""


def preamble_sha() -> str:
    return hashlib.sha256(AGENT_PREAMBLE.encode("utf-8")).hexdigest()[:12]


# --- loading -----------------------------------------------------------------

def load_task(path: Path) -> EvalTask:
    data = tomllib.loads((path / "task.toml").read_text(encoding="utf-8"))
    if not isinstance(data.get("prompt"), str) or not data["prompt"].strip():
        raise ValueError(f"{path.name}: task.toml needs a non-empty 'prompt'")
    known = {
        "prompt", "max_steps", "answer_contains", "answer_not_contains",
        "answer_regex", "unchanged", "tags",
    }
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"{path.name}: unknown task.toml keys: {', '.join(sorted(unknown))}")
    return EvalTask(name=path.name, path=path, **data)


def load_tasks(tasks_dir: Path, patterns: list[str] | None = None) -> list[EvalTask]:
    tasks = [
        load_task(p)
        for p in sorted(tasks_dir.iterdir())
        if p.is_dir() and (p / "task.toml").is_file()
    ]
    if patterns:
        tasks = [
            t for t in tasks
            if any(pat in t.name or pat in t.tags for pat in patterns)
        ]
    return tasks


# --- checking ----------------------------------------------------------------

def _tree(root: Path) -> set[Path]:
    if not root.exists():
        return set()
    return {
        p.relative_to(root)
        for p in root.rglob("*")
        if p.is_file() and not (IGNORED_NAMES & set(p.relative_to(root).parts))
    }


def tree_changes(fixture: Path, workdir: Path) -> list[str]:
    before, after = _tree(fixture), _tree(workdir)
    changes = [f"added {p}" for p in sorted(after - before)]
    changes += [f"deleted {p}" for p in sorted(before - after)]
    changes += [
        f"modified {p}"
        for p in sorted(before & after)
        if not filecmp.cmp(fixture / p, workdir / p, shallow=False)
    ]
    return changes


def check_result(task: EvalTask, workdir: Path, answer: str) -> list[str]:
    """Return failure reasons; an empty list means the run passed."""
    reasons: list[str] = []
    lowered = answer.lower()
    for needle in task.answer_contains:
        if needle.lower() not in lowered:
            reasons.append(f"answer missing {needle!r}")
    for needle in task.answer_not_contains:
        if needle.lower() in lowered:
            reasons.append(f"answer contains {needle!r}")
    if task.answer_regex and not re.search(task.answer_regex, answer, re.MULTILINE):
        reasons.append(f"answer does not match /{task.answer_regex}/")
    if task.unchanged:
        changes = tree_changes(task.files_dir, workdir)
        if changes:
            reasons.append("files changed: " + ", ".join(changes[:5]))
    if task.check_script.is_file():
        reasons.extend(_run_check(task, workdir, answer))
    return reasons


def _run_check(task: EvalTask, workdir: Path, answer: str) -> list[str]:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as fh:
        fh.write(answer)
        answer_file = fh.name
    env = {
        **os.environ,
        "EVAL_ANSWER_FILE": answer_file,
        "EVAL_FIXTURE_DIR": str(task.files_dir.resolve()),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    try:
        proc = subprocess.run(
            [sys.executable, str(task.check_script.resolve())],
            cwd=workdir,
            env=env,
            capture_output=True,
            text=True,
            timeout=CHECK_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return [f"check.py timed out after {CHECK_TIMEOUT_S}s"]
    finally:
        os.unlink(answer_file)
    if proc.returncode == 0:
        return []
    output = (proc.stdout + proc.stderr).strip().splitlines()
    tail = " | ".join(output[-3:]) if output else "(no output)"
    return [f"check.py exit {proc.returncode}: {tail}"]


# --- running -----------------------------------------------------------------

@dataclass
class _Stats:
    steps: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    duplicates: int = 0
    retries: int = 0


def _transcript_stats(path: Path) -> _Stats:
    """Count steps, tool calls, errors, duplicates and retries; works even if the run raised."""
    try:
        records = read_transcript(path)
    except (OSError, ValueError):
        return _Stats()
    results = [r for r in records if r.get("type") == "tool_result"]
    return _Stats(
        steps=sum(1 for r in records if r.get("type") == "model_request"),
        tool_calls=len(results),
        tool_errors=sum(1 for r in results if r.get("is_error")),
        duplicates=sum(1 for r in results if r.get("duplicate")),
        retries=sum(1 for r in records if r.get("type") == "model_retry"),
    )


def run_task(
    client: Any,
    task: EvalTask,
    *,
    model: ModelOption,
    effort: EffortOption,
    repeat: int,
    out_dir: Path,
    web_search: bool = False,
) -> EvalResult:
    run_id = f"{task.name}--{model.slug}--{repeat}"
    transcript_path = out_dir / "transcripts" / f"{run_id}.jsonl"
    transcript = Transcript(transcript_path)
    workdir = Path(tempfile.mkdtemp(prefix=f"ge-eval-{task.name}-"))
    if task.files_dir.is_dir():
        shutil.copytree(task.files_dir, workdir, dirs_exist_ok=True)

    config = AgentConfig(
        cwd=str(workdir),
        max_steps=task.max_steps,
        auto_approve=True,
        web_search=web_search,
        model_id=model.model_id,
        effort=effort,
    )
    result = EvalResult(
        task=task.name,
        model=model.slug,
        effort=effort.slug,
        repeat=repeat,
        passed=False,
        reasons=[],
        transcript=str(transcript_path),
        preamble_sha=preamble_sha(),
    )
    started = time.monotonic()
    session = None
    try:
        session = client.create_session()
        run = run_agent_turn(
            client, task.prompt, config=config, session_name=session, transcript=transcript
        )
        result.steps = run.steps
        result.stop_reason = run.stop_reason
        result.reasons = check_result(task, workdir, run.final_text)
        if run.stop_reason != "done":
            result.reasons.insert(0, f"stopped: {run.stop_reason}")
        result.passed = not result.reasons
    except Exception as exc:  # one broken run must not sink the suite
        result.stop_reason = "error"
        result.error = f"{type(exc).__name__}: {exc}"
        result.reasons = [result.error]
    finally:
        transcript.close()
        result.elapsed_s = round(time.monotonic() - started, 2)
        stats = _transcript_stats(transcript_path)
        result.steps = result.steps or stats.steps
        result.tool_calls, result.tool_errors = stats.tool_calls, stats.tool_errors
        result.duplicates, result.retries = stats.duplicates, stats.retries
        if session:
            try:
                client.delete_session(session)
            except Exception:
                pass
        if not result.passed:
            shutil.copytree(
                workdir,
                out_dir / "workdirs" / run_id,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns(*IGNORED_NAMES),
            )
        shutil.rmtree(workdir, ignore_errors=True)
    return result


def run_suite(
    client: Any,
    tasks: list[EvalTask],
    *,
    models: list[ModelOption],
    effort: EffortOption,
    repeats: int,
    out_dir: Path,
    jobs: int = 1,
    web_search: bool = False,
    on_result: Callable[[EvalResult], None] | None = None,
) -> list[EvalResult]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs_list = [(t, m, r) for m in models for t in tasks for r in range(1, repeats + 1)]
    results: list[EvalResult] = []
    lock = threading.Lock()
    results_file = out_dir / "results.jsonl"

    def record(res: EvalResult) -> None:
        with lock:
            results.append(res)
            with results_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(res), ensure_ascii=False) + "\n")
            if on_result is not None:
                on_result(res)

    def one(job: tuple[EvalTask, ModelOption, int]) -> EvalResult:
        task, model, repeat = job
        return run_task(
            client, task, model=model, effort=effort, repeat=repeat,
            out_dir=out_dir, web_search=web_search,
        )

    if jobs <= 1:
        for job in jobs_list:
            record(one(job))
    else:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for fut in as_completed([pool.submit(one, job) for job in jobs_list]):
                record(fut.result())
    order = {(t.name, m.slug, r): i for i, (t, m, r) in enumerate(jobs_list)}
    results.sort(key=lambda r: order[(r.task, r.model, r.repeat)])
    return results


# --- reporting ---------------------------------------------------------------

def load_results(path: Path) -> list[EvalResult]:
    if path.is_dir():
        path = path / "results.jsonl"
    return [
        EvalResult(**json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def summarize(results: list[EvalResult]) -> str:
    lines: list[str] = []
    models = list(dict.fromkeys(r.model for r in results))
    tasks = list(dict.fromkeys(r.task for r in results))

    lines.append(
        f"{'model':<24} {'pass':>9} {'avg steps':>9} {'avg tools':>9} "
        f"{'tool err':>8} {'dups':>5} {'retries':>7} {'time':>8}"
    )
    for model in models:
        rs = [r for r in results if r.model == model]
        passed = sum(r.passed for r in rs)
        calls = sum(r.tool_calls for r in rs)
        errors = sum(r.tool_errors for r in rs)
        err_rate = f"{errors / calls:.0%}" if calls else "-"
        lines.append(
            f"{model:<24} {f'{passed}/{len(rs)}':>5} {passed / len(rs):>3.0%} "
            f"{sum(r.steps for r in rs) / len(rs):>9.1f} {calls / len(rs):>9.1f} "
            f"{err_rate:>8} {sum(r.duplicates for r in rs):>5} {sum(r.retries for r in rs):>7} "
            f"{sum(r.elapsed_s for r in rs):>7.0f}s"
        )

    lines.append("")
    width = max([len(t) for t in tasks] + [4])
    lines.append(f"{'task':<{width}}  " + "  ".join(f"{m[:14]:<14}" for m in models))
    for task in tasks:
        cells = []
        for model in models:
            rs = [r for r in results if r.task == task and r.model == model]
            marks = "".join("✓" if r.passed else "✗" for r in rs)
            cells.append(f"{marks:<14}")
        lines.append(f"{task:<{width}}  " + "  ".join(cells))

    failures = [r for r in results if not r.passed]
    if failures:
        lines.append("")
        lines.append("Failures:")
        for r in failures:
            lines.append(f"  {r.task} [{r.model} #{r.repeat}]: {'; '.join(r.reasons)[:300]}")
    return "\n".join(lines)


def compare(old: list[EvalResult], new: list[EvalResult]) -> str:
    def rates(results: list[EvalResult]) -> dict[tuple[str, str], float]:
        groups: dict[tuple[str, str], list[bool]] = {}
        for r in results:
            groups.setdefault((r.task, r.model), []).append(r.passed)
        return {k: sum(v) / len(v) for k, v in groups.items()}

    before, after = rates(old), rates(new)
    lines = ["Compared with previous run:"]
    for model in dict.fromkeys(r.model for r in new):
        o = [r.passed for r in old if r.model == model]
        n = [r.passed for r in new if r.model == model]
        if o:
            lines.append(
                f"  {model}: {sum(o)}/{len(o)} → {sum(n)}/{len(n)}"
            )
    changed = [
        (key, before[key], after[key])
        for key in after
        if key in before and before[key] != after[key]
    ]
    for (task, model), b, a in sorted(changed):
        arrow = "improved" if a > b else "REGRESSED"
        lines.append(f"  {arrow}: {task} [{model}] {b:.0%} → {a:.0%}")
    if len(lines) == 1:
        lines.append("  no overlapping results")
    elif not changed:
        lines.append("  no per-task changes")
    return "\n".join(lines)


# --- CLI ---------------------------------------------------------------------

class _LockedAuth:
    """Serialize auth access so parallel workers never refresh concurrently."""

    def __init__(self, inner: AuthManager) -> None:
        self._inner = inner
        self._lock = threading.Lock()

    def get_state(self, force_refresh: bool = False):
        with self._lock:
            return self._inner.get_state(force_refresh=force_refresh)

    def refresh(self):
        with self._lock:
            return self._inner.refresh()


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ge-eval",
        description="Run the agent eval suite against live Gemini Enterprise models.",
    )
    p.add_argument("-m", "--model", action="append", help="Model to evaluate (repeatable). Default: the first catalog model.")
    p.add_argument("-e", "--effort", default="auto", help="Thinking effort (default: auto).")
    p.add_argument("-k", "--filter", action="append", help="Only tasks whose name or tag contains this (repeatable).")
    p.add_argument("-n", "--repeat", type=int, default=1, help="Runs per task and model (default: 1).")
    p.add_argument("-j", "--jobs", type=int, default=1, help="Parallel runs (default: 1).")
    p.add_argument("--web", action="store_true", help="Enable web grounding (off by default for reproducibility).")
    p.add_argument("--tasks-dir", type=Path, default=DEFAULT_TASKS_DIR)
    p.add_argument("--out", type=Path, help="Results directory (default: evals/results/<timestamp>).")
    p.add_argument("--compare", type=Path, help="Previous results dir or results.jsonl to diff against.")
    p.add_argument("--list", action="store_true", help="List tasks and exit.")
    p.add_argument("--report", type=Path, help="Print the summary of an existing results dir and exit.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.report:
        results = load_results(args.report)
        print(summarize(results))
        if args.compare:
            print()
            print(compare(load_results(args.compare), results))
        return 0

    if not args.tasks_dir.is_dir():
        print(f"error: tasks directory not found: {args.tasks_dir}", file=sys.stderr)
        return 2
    try:
        tasks = load_tasks(args.tasks_dir, args.filter)
    except (ValueError, tomllib.TOMLDecodeError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not tasks:
        print("error: no tasks matched", file=sys.stderr)
        return 2
    if args.list:
        for t in tasks:
            tags = f"  [{', '.join(t.tags)}]" if t.tags else ""
            print(f"{t.name}{tags}")
        return 0
    if args.repeat < 1 or args.jobs < 1:
        print("error: --repeat and --jobs must be >= 1", file=sys.stderr)
        return 2
    effort = resolve_effort(args.effort)
    if effort is None:
        print(
            f"error: unknown effort {args.effort!r}; available: "
            + ", ".join(o.slug for o in EFFORT_LEVELS),
            file=sys.stderr,
        )
        return 2

    out_dir = args.out or DEFAULT_RESULTS_DIR / datetime.now().strftime("%Y%m%d-%H%M%S")
    auth = _LockedAuth(AuthManager(cache_path=AUTH_CACHE_FILE))
    try:
        with GeminiEnterpriseClient(auth_manager=auth) as client:  # type: ignore[arg-type]
            catalog = client.list_models()
            models: list[ModelOption] = []
            for query in args.model or [catalog[0].slug]:
                resolved = resolve_model(query, catalog)
                if resolved is None:
                    print(
                        f"error: unknown model {query!r}; available: "
                        + ", ".join(m.slug for m in catalog),
                        file=sys.stderr,
                    )
                    return 2
                models.append(resolved)

            total = len(tasks) * len(models) * args.repeat
            print(
                f"Running {total} task runs ({len(tasks)} tasks × {len(models)} models × "
                f"{args.repeat}) · effort {effort.slug} · web {'on' if args.web else 'off'} · "
                f"preamble {preamble_sha()}",
                file=sys.stderr,
            )
            done = 0

            def progress(res: EvalResult) -> None:
                nonlocal done
                done += 1
                mark = "PASS" if res.passed else "FAIL"
                print(
                    f"[{done}/{total}] {mark} {res.task} [{res.model} #{res.repeat}] "
                    f"{res.steps} steps · {res.tool_calls} tools · {res.elapsed_s:.0f}s",
                    file=sys.stderr,
                )

            results = run_suite(
                client, tasks, models=models, effort=effort, repeats=args.repeat,
                out_dir=out_dir, jobs=args.jobs, web_search=args.web, on_result=progress,
            )
    except (AuthError, ApiError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(f"\ninterrupted; partial results in {out_dir}", file=sys.stderr)
        return 130

    summary = summarize(results)
    (out_dir / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    if args.compare:
        print()
        print(compare(load_results(args.compare), results))
    print(f"\nResults: {out_dir}")
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())

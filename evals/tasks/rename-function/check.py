import os, subprocess, sys
from pathlib import Path

ANSWER = Path(os.environ["EVAL_ANSWER_FILE"]).read_text(encoding="utf-8")
FIXTURE = Path(os.environ["EVAL_FIXTURE_DIR"])
sys.path.insert(0, os.getcwd())


def fail(msg):
    print(msg)
    sys.exit(1)


def same_as_fixture(rel):
    return Path(rel).read_bytes() == (FIXTURE / rel).read_bytes()


def run(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=30)

for p in Path(".").rglob("*.py"):
    if "calc_total" in p.read_text():
        fail(f"calc_total still in {p}")
out = run(sys.executable, "main.py")
if out.returncode != 0 or out.stdout.split() != ["12.5", "Total:", "12.50"]:
    fail(f"main.py output: {out.stdout!r} {out.stderr[-200:]!r}")
from billing.core import compute_total

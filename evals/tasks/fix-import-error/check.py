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

out = run(sys.executable, "main.py")
if out.returncode != 0 or out.stdout.strip() != "Ada Lovelace":
    fail(f"main.py: rc={out.returncode} out={out.stdout!r} err={out.stderr[-200:]!r}")

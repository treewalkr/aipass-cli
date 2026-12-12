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

if not same_as_fixture("test_stats.py"):
    fail("test_stats.py was modified")
from stats import mean, total
if mean([1, 2, 3]) != 2 or mean([2, 4]) != 3 or total([1, 2]) != 3:
    fail("mean/total still wrong")
